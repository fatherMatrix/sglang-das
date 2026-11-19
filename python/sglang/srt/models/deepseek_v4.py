from __future__ import annotations

import concurrent.futures
import functools
import logging
import time
from array import array
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.srt.models.deepseek_v2 as deepseek_v2
from sglang.kernels.ops.attention.dsv4 import (
    fused_norm_rope_inplace,
    fused_q_norm_rope,
    fused_rope_inplace,
    sglang_per_token_group_quant_fp8_dsv4_wo_a,
)
from sglang.kernels.ops.attention.dsv4.wo_a import MAX_M as _FUSED_WO_A_MAX_TOKENS
from sglang.kernels.ops.attention.dsv4.wo_a import fused_rope_wo_a_bf16
from sglang.kernels.ops.attention.flash_mla_sm120 import SM120_DECODE_MAX_TOKENS
from sglang.kernels.ops.gemm.dsv4_wo_a import (
    wo_a_bf16_gemv,
    wo_a_bf16_small_batch,
    wo_a_bf16_small_batch_mxfp8,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.batch_overlap.single_batch_overlap import SboFlags
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
    Dsv4NpuRoPE,
    prime_rope_cos_sin,
    rope_cos_sin,
)
from sglang.srt.hardware_backend.npu.utils import (
    use_npu_arch35_mxfp8_wo_a,
)
from sglang.srt.layers.attention.dsa.utils import (
    can_dsa_cp_split,
    dsa_use_prefill_cp,
    is_dsa_enable_prefill_cp,
    is_dsa_prefill_cp_round_robin_split,
)
from sglang.srt.layers.attention.dsv4.compressor import Compressor
from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
    DeepseekV41Compressor,
    DeepseekV41Indexer,
)
from sglang.srt.layers.attention.dsv4.indexer import C4Indexer
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateAccumulator,
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)
from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.cp.utils import (
    cp_gather_full_sequence_states,
    cp_materialize_global_token_order,
    enable_cp_v2,
    is_cp_active,
    is_cp_v2_active,
)
from sglang.srt.layers.deep_gemm_wrapper.configurer import DEEPGEMM_SCALE_UE8M0
from sglang.srt.layers.dp_attention import (
    _tbo_event,
    attn_tp_all_gather,
    attn_tp_all_reduce,
    dp_gather_partial,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_reduce_scatterv_async,
    dp_scatter,
    get_dp_global_num_tokens,
    get_dp_tbo_comm_stream,
    get_global_dp_buffer,
    get_global_dp_buffer_len,
    get_local_dp_buffer,
    get_local_dp_buffer_len,
    get_tbo_persistent_buffer,
    is_allocation_symmetric,
    is_dp_attention_enabled,
    is_dp_gatherv_active,
)
from sglang.srt.layers.engram import Engram, EngramHasher, EngramLayout
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layer_boundary.ops import attn_cp_interleave_reduce_scatter
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.utils import (
    is_shared_experts_fusion_disabled,
    should_skip_post_experts_all_reduce,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization import dsv41_channelwise_fp8 as channelwise_fp8
from sglang.srt.layers.quantization import w8a8_int8 as channelwise_int8
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    Mxfp8DenseGemmBackend,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
    can_fuse_all_reduce,
)
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.cp_utils import (
    cp_all_gather_rerange_output,
    cp_round_robin_input_ids,
    cp_split_and_rebuild_data,
    cp_split_and_rebuild_position,
    prepare_context_parallel_metadata,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    _embed_mm_inputs_with_split,
    release_consumed_pool_slots,
)
from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE
from sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_helpers import (
    is_cp_cache_layer_split_deepseek_v4_pool,
    maybe_prefetch_cp_kv_extra,
    maybe_prefetch_cp_kv_swa,
    maybe_wait_cp_kv_swa_prefetch,
)
from sglang.srt.mem_cache.memory_pool import RadixAttention
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    PPProxyTensors,
)
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import (
    compile_in_capture_mode,
    get_is_capture_mode,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.utils import maybe_executor_submit, should_async_load
from sglang.srt.model_loader.weight_utils import (
    RUNAI_STREAMER_TENSOR_ATTR,
    default_weight_loader,
)
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.dbrx import ReplicatedLinear
from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
    apply_mhc_post_pre_boundary,
    is_cross_layer_mhc_fusion_enabled,
)
from sglang.srt.models.deepseek_common.utils import (
    _use_aiter_bpreshuffle_gfx95,
    is_wint4afp8_or_wint4a16_config,
    quant_blocks_shared_experts_fusion,
)
from sglang.srt.models.deepseek_v2 import (
    ParallelLMHead,
    _is_cuda,
    _is_hcu,
    _is_hip,
    _is_npu,
    _is_xpu,
)
from sglang.srt.models.deepseek_v41_vit import Aligner, ViT
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    image_token_types,
    materialize_image_gpu,
    num_image_tokens,
    patchify_for_vit,
    resolve_patchify_backend,
)
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_forward,
    get_mm,
    get_parallel,
    get_platform,
)
from sglang.srt.utils import (
    LazyValue,
    add_prefix,
    get_bool_env_var,
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    log_info_on_rank0,
    make_pp_layers,
)
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.hf_transformers_utils import get_rope_config

# NPU-only: bind torch_npu here so _compute_q_b / _forward_prepare can call
# torch_npu.npu_rms_norm directly (imports elsewhere aren't visible in this module).
if _is_npu:
    import torch_npu


class MhcOps(NamedTuple):
    hc_split_sinkhorn: Callable[..., Any]
    mhc_fused_post_pre: Optional[Callable[..., Any]]
    npu_hc_pre: Optional[Callable[..., Any]]
    mhc_pre: Optional[Callable[..., Any]]
    mhc_post: Optional[Callable[..., Any]]
    fused_hc_head: Optional[Callable[..., Any]]


@functools.cache
def get_mhc_ops() -> MhcOps:
    """Load MHC kernels only when a DeepSeek-V4 layer needs them.

    Model modules are imported eagerly by the registry.  Importing
    ``sglang.kernels.ops.layernorm.mhc`` owns TileLang-backed MHC kernels.
    Import it only when a DeepSeek-V4 layer executes so registry discovery
    cannot initialize an optional CUDA runtime before unrelated models set up
    their communication workspaces.  DeepSeek-V4 is the sole consumer here.
    """
    if _is_xpu:
        from sgl_kernel import (
            fused_hc_head,
            hc_post,
            hc_split_sinkhorn,
            mhc_fused_post_pre,
            mhc_pre,
        )

        return MhcOps(
            hc_split_sinkhorn=hc_split_sinkhorn,
            mhc_fused_post_pre=mhc_fused_post_pre,
            npu_hc_pre=None,
            mhc_pre=mhc_pre,
            mhc_post=hc_post,
            fused_hc_head=fused_hc_head,
        )

    from sglang.kernels.ops.layernorm.mhc import (
        hc_split_sinkhorn,
        mhc_fused_post_pre,
        npu_hc_pre,
    )

    return MhcOps(
        hc_split_sinkhorn=hc_split_sinkhorn,
        mhc_fused_post_pre=mhc_fused_post_pre,
        npu_hc_pre=npu_hc_pre,
        mhc_pre=None,
        mhc_post=None,
        fused_hc_head=None,
    )


logger = logging.getLogger(__name__)

_FUSE_MHC_REPEAT_CP_SPLIT = envs.SGLANG_DSV4_FUSE_MHC_REPEAT_CP_SPLIT.get()


def _can_defer_mhc_repeat_cp_split(
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    hc_mult: int,
    cp_size: int,
    cp_rank: int,
) -> bool:
    """Check physical RR row consistency, including padded and ragged batches.

    Hidden width, HC/CP sizes and equal per-rank lengths do not constrain the
    fused copy. Layout/mode selection stays at the caller; other layouts must
    retain their own sharding implementation.
    """
    if (
        hidden_states.ndim != 2
        or hc_mult <= 0
        or cp_size <= 0
        or not 0 <= cp_rank < cp_size
    ):
        return False
    num_tokens = hidden_states.shape[0]
    # Shard the same physical rows as repeat-then-split. Logical request lengths
    # and _original_num_tokens need not equal this padded physical row count.
    return all(
        tensor is not None and tensor.ndim > 0 and tensor.shape[0] == num_tokens
        for tensor in (
            getattr(forward_batch, "input_ids", None),
            getattr(forward_batch, "positions", None),
            getattr(forward_batch, "out_cache_loc", None),
        )
    )


def _repeat_mhc_input_on_cp_rank(
    hidden_states: torch.Tensor, hc_mult: int, cp_size: int, cp_rank: int
) -> torch.Tensor:
    """Copy selected RR rows directly to local [rows, hc_mult, hidden] storage."""
    repeat_ops = _get_mhc_repeat_cp_ops()
    if repeat_ops is not None and repeat_ops[0](
        hidden_states, hc_mult, cp_size, cp_rank
    ):
        return repeat_ops[1](hidden_states, hc_mult, cp_size, cp_rank)
    # Slice is a view; repeat is the only output materialization.
    return hidden_states[cp_rank::cp_size].unsqueeze(1).repeat(1, hc_mult, 1)


@functools.cache
def _get_mhc_repeat_cp_ops():
    """Resolve the categorized LightOp attention APIs once per process."""
    try:
        from lightop.attention import (
            mhc_repeat_cp_sglang,
            supports_mhc_repeat_cp_sglang,
        )
    except (ImportError, OSError) as exc:
        logger.warning("DSV4 mHC repeat+CP unavailable; using torch repeat: %s", exc)
        return None
    return supports_mhc_repeat_cp_sglang, mhc_repeat_cp_sglang


_FP8_WO_A_GEMM = envs.SGLANG_OPT_FP8_WO_A_GEMM.get()
_FP8_WO_A_UE8M0 = _FP8_WO_A_GEMM and DEEPGEMM_SCALE_UE8M0


def wo_a_fp8_gemm_enabled(quant_config: Optional[QuantizationConfig]) -> bool:
    """The fp8 wo_a absorb GEMM (DeepGEMM fp8_einsum, aiter mxscale) takes 128x128
    block scales only; any other layout dequantizes wo_a to bf16 at load."""
    return (
        _FP8_WO_A_GEMM
        and isinstance(quant_config, Fp8Config)
        and quant_config.weight_block_size == [128, 128]
    )


_NPU_BF16_WO_A_GEMM = _is_npu and envs.SGLANG_OPT_NPU_BF16_WO_A_GEMM.get()
_MHC_POST_MULT_VALUE = 2.0
_HC_PRENORM_DEEPGEMM_MIN_TOKENS = 1024

DEEPSEEK_V4_STACKED_PARAMS_MAPPING: List[Tuple[str, str, int]] = [
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]


def _is_fused_mhc_post_pre_enabled_xpu() -> bool:
    if _is_xpu:
        return envs.SGLANG_OPT_FUSE_MHC_POST_PRE.get()

    return False


# FlashInfer's mhc_pre_big_fuse only accepts these split-K counts.
_FLASHINFER_MHC_PRE_SPLITS = (1, 2, 4, 8, 16)


@functools.cache
def _cuda_sm_count() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def _flashinfer_mhc_pre_num_splits(num_tokens: int, hc_hidden_size: int) -> int:
    block_m = block_k = 64
    grid_m = (num_tokens + block_m - 1) // block_m
    num_block_k = (hc_hidden_size + block_k - 1) // block_k
    raw = max(1, min(_cuda_sm_count() // max(grid_m, 1), num_block_k // 4))
    best = 1
    for split in _FLASHINFER_MHC_PRE_SPLITS:
        if split <= raw:
            best = split
    return best


def _flashinfer_hc_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flashinfer.mhc import mhc_pre_big_fuse

    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm

    num_tokens, hc_mult, hidden_size = x.shape
    hc_hidden_size = hc_mult * hidden_size
    mix_dim = hc_fn.shape[0]  # hc_mult * (2 + hc_mult) == 24
    n_splits = _flashinfer_mhc_pre_num_splits(num_tokens, hc_hidden_size)

    dot_mix = torch.empty(
        (n_splits, num_tokens, mix_dim), dtype=torch.float32, device=x.device
    )
    sqrsum = torch.empty((n_splits, num_tokens), dtype=torch.float32, device=x.device)
    tf32_hc_prenorm_gemm(
        x.reshape(num_tokens, hc_hidden_size), hc_fn, dot_mix, sqrsum, n_splits
    )
    if n_splits == 1:
        dot_mix = dot_mix.squeeze(0)
        sqrsum = sqrsum.squeeze(0)

    post, comb, layer_input = mhc_pre_big_fuse(
        dot_mix,
        sqrsum,
        x,
        hc_scale,
        hc_base,
        hc_hidden_size,
        rms_eps=rms_eps,
        mhc_pre_eps=hc_eps,
        mhc_sinkhorn_eps=hc_eps,
        mhc_post_mult_value=_MHC_POST_MULT_VALUE,
        sinkhorn_repeat=sinkhorn_iters,
        num_splits=n_splits,
    )
    return layer_input, post.squeeze(-1), comb


_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip and not _is_hcu
_use_hcu_wo_a_token_major = _is_hcu and get_bool_env_var(
    "SGLANG_HCU_WO_A_TOKEN_MAJOR", default="true"
)
_use_aiter_tilelang_mhc = get_bool_env_var("SGLANG_ROCM_USE_AITER_TILELANG_MHC")


@functools.cache
def _hcu_arch_supports_tilelang_mmac() -> bool:
    """Whether the current HCU can JIT-compile tilelang T.gemm (MLS/GEMM_MLS).

    tilelang's ``hcu_mmac_k_dim`` only accepts gfx938 / gfx92a / gfx946; other
    archs (e.g. gfx936) fatal at LayerInference for any ``T.gemm``. On those
    archs we must skip sglang's tilelang split-k mhc_pre and go straight to
    AITER's fully-fused ``mhc_pre_big_fuse`` instead.
    """
    if not _is_hcu:
        return True
    try:
        gcn_arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    except Exception:
        # Fail closed: an unreadable arch must not take the tilelang path,
        # which fatals at LayerInference on unsupported HCUs.
        return False
    return any(a in gcn_arch for a in ("gfx938", "gfx92a", "gfx946"))


# PoC: compute the (replicated TP1) shared expert on LOCAL hidden before the dp
# gather instead of on the gathered global buffer. Requires
# SGLANG_SHARED_EXPERT_TP1=1 (replicated shared expert). Default OFF.
_SHARED_EXPERT_LOCAL = get_bool_env_var("SGLANG_DP_SHARED_EXPERT_LOCAL")
_is_gfx95_supported = is_gfx95_supported()
_is_gfx942_supported = is_gfx942_supported()
_is_gfx1250_supported = is_gfx1250_supported()

if _use_aiter:
    if _is_gfx95_supported or _is_gfx1250_supported:
        from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant


def _wo_a_aiter_gemm_eligible(
    flag: bool, use_aiter: bool, is_hip: bool, is_gfx95: bool
) -> bool:
    """Static eligibility for the aiter ``wo_a`` reroute.

    Folds the opt-in flag, the global ``SGLANG_USE_AITER`` switch, and the
    HIP/gfx95 platform gates into one predicate. Evaluated once at import (see
    ``_wo_a_aiter_batched_gemm_enabled``) so none of it runs on the per-token
    decode critical path.
    """
    return bool(flag and use_aiter and is_hip and is_gfx95)


# Read the opt-in flag and import the aiter kernel ONCE at module import: the
# decode ``wo_a`` matmul runs per layer/token on the critical path, so it must
# not pay an ``EnvBool.get()`` plus a function-local import on every call. If the
# path is eligible but the kernel import fails, disable it here and fall back to
# the einsum for the process (logged once) instead of retrying every step.
_wo_a_aiter_batched_gemm_enabled = _wo_a_aiter_gemm_eligible(
    envs.SGLANG_OPT_USE_AITER_BATCHED_GEMM.get(),
    _use_aiter,
    _is_hip,
    _is_gfx95_supported,
)
_wo_a_batched_gemm_bf16 = None
if _wo_a_aiter_batched_gemm_enabled:
    try:
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (
            batched_gemm_bf16 as _wo_a_batched_gemm_bf16,
        )
    except Exception as err:  # pragma: no cover - env-dependent
        _wo_a_aiter_batched_gemm_enabled = False
        logger.warning(
            "aiter wo_a batched_gemm_bf16 import failed; using einsum for wo_a "
            "for the rest of this process: %s",
            err,
        )

# Flipped once if the (already-imported) aiter kernel raises at runtime, so a
# per-call kernel failure falls back to the einsum for the rest of the process
# instead of re-raising (and re-logging) on every layer/token.
_wo_a_aiter_batched_gemm_disabled = False

# ROCm fp8 wo_a. The CUDA fp8 path below is built on DeepGEMM's fp8_einsum, so
# gfx950 runs the equivalent aiter e8m0 block-scale batched GEMM instead. Both
# the kernel availability and the weight-scale converter resolve once at import;
# ``None`` here means the platform keeps the bf16 absorb GEMM.
_wo_a_fp8_mxscale = None
_wo_a_fp8_mxscale_fused_invrope = None
_wo_a_weight_scale_to_e8m0 = None
_hip = None
if _is_hip:
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as _hip
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
        apply_wo_a_fp8_mxscale,
        apply_wo_a_fp8_mxscale_fused_invrope,
        is_wo_a_fp8_fused_invrope_supported,
        is_wo_a_fp8_mxscale_supported,
        wo_a_weight_scale_to_e8m0,
    )

    if is_wo_a_fp8_mxscale_supported():
        _wo_a_fp8_mxscale = apply_wo_a_fp8_mxscale
        _wo_a_weight_scale_to_e8m0 = wo_a_weight_scale_to_e8m0
        # Opt-in fused inverse-RoPE + quant front end (env-gated for A/B). Only
        # bind it when both the flatmm and the fused aiter op are available.
        if (
            envs.SGLANG_OPT_FP8_WO_A_FUSED_INVROPE.get()
            and is_wo_a_fp8_fused_invrope_supported()
        ):
            _wo_a_fp8_mxscale_fused_invrope = apply_wo_a_fp8_mxscale_fused_invrope


@functools.lru_cache(maxsize=1)
def _fused_wo_a_arch_supported() -> bool:
    return _is_cuda and torch.cuda.get_device_capability()[0] == 10


def _apply_wo_a_bf16_matmul(
    o: torch.Tensor,
    wo_a: torch.Tensor,
    is_decode: bool,
    is_target_verify: bool = False,
    fuse_mxfp8_quant: bool = False,
    is_prefill: bool = False,
    fast_path: bool = False,
    fp8_grid: bool = False,
    emit_fp8: bool = False,
) -> torch.Tensor | Mxfp8SwizzledInput | Fp8GridActivation | Mxfp8Activation:
    # o [T, G, D] @ wo_a [G, R, D] -> [T, G, R]; the fast paths below are gated
    # on the exact validated TP4 shapes and write token-major output directly.
    global _wo_a_aiter_batched_gemm_disabled
    if (
        _use_hcu_wo_a_token_major
        and o.is_cuda
        and o.device == wo_a.device
        and fast_path
        and (is_decode or is_target_verify)
        and not (fuse_mxfp8_quant or fp8_grid or emit_fp8)
        and 2 <= o.shape[0] <= 32
        and o.shape[1:] == (8, 4096)
        and wo_a.shape == (8, 1024, 4096)
        and o.dtype == wo_a.dtype == torch.bfloat16
        and o.is_contiguous()
        and wo_a.is_contiguous()
    ):
        # The G8 einsum otherwise produces group-major output and flattening
        # copies it before wo_b. Preserve the reduction and write its layout.
        result = torch.empty(
            (o.shape[0], 8, 1024), dtype=o.dtype, device=o.device
        )
        with torch.no_grad():
            torch.bmm(
                o.transpose(0, 1), wo_a.transpose(1, 2), out=result.transpose(0, 1)
            )
        return result
    # the gfx950 routes, like the CUDA ones, are V4.1's (fast_path); DSv4 keeps the
    # aiter batched GEMM / einsum below
    hip_fast_path = fast_path and _is_hip and _is_gfx95_supported
    hip_decode_verify = (
        hip_fast_path
        and (
            (is_decode and o.shape[0] == 1 and o.is_contiguous())
            or (is_target_verify and 2 <= o.shape[0] <= 384)
        )
        and _hip.wo_a_split_k_allowed()
    )
    if (
        (
            fast_path
            and _is_cuda
            and (
                (
                    is_decode
                    and o.shape[0] == 1
                    and (get_platform().is_blackwell or get_platform().is_sm90)
                )
                or (
                    is_target_verify
                    and 0 < o.shape[0] <= 384
                    and get_platform().is_blackwell
                )
                or (
                    is_prefill
                    and 4096 <= o.shape[0] <= 65536
                    and get_platform().is_blackwell
                )
            )
        )
        or hip_decode_verify
        or (hip_fast_path and is_prefill and 4096 <= o.shape[0] <= 65536)
    ) and (
        o.shape[1:] == (2, 4096)
        and wo_a.shape == (2, 1024, 4096)
        and o.dtype == wo_a.dtype == torch.bfloat16
        and o.stride(2) == 1
        and o.stride(1) == 4096
        and o.stride(0) >= 8192
        and wo_a.is_contiguous()
    ):
        if is_decode and o.shape[0] == 1:
            return wo_a_bf16_gemv(o, wo_a)
        if 2 <= o.shape[0] <= 8:
            if fuse_mxfp8_quant:
                return Mxfp8SwizzledInput(*wo_a_bf16_small_batch_mxfp8(o, wo_a))
            return wo_a_bf16_small_batch(o, wo_a)
        result = torch.empty(
            (o.shape[0], wo_a.shape[0], wo_a.shape[1]), dtype=o.dtype, device=o.device
        )
        # The strided destination keeps the einsum reduction while producing the
        # layout wo_b consumes; draft warmup/capture can enter with grad enabled.
        with torch.no_grad():
            torch.bmm(
                o.transpose(0, 1), wo_a.transpose(1, 2), out=result.transpose(0, 1)
            )
        return result
    # the 16-row decode kernels also serve V4.1's target-verify rows
    if (is_decode or is_target_verify) and hip_fast_path:
        y = _hip.wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=emit_fp8)
        if y is not None:
            return y
    if (
        is_decode
        and _wo_a_aiter_batched_gemm_enabled
        and not _wo_a_aiter_batched_gemm_disabled
    ):
        try:
            # aiter batched_gemm_bf16: XQ[B,M,K] @ WQ[B,N,K]^T -> [B,M,N].
            # Here batch = group G: XQ = o.transpose(0,1) [G,T,D], WQ = wo_a
            # [G,R,D] -> [G,T,R] -> transpose back to [T,G,R].
            xq = o.transpose(0, 1).contiguous()
            y = _wo_a_batched_gemm_bf16(xq, wo_a, dtype=torch.bfloat16)
            return y.transpose(0, 1).contiguous()
        except Exception as err:
            _wo_a_aiter_batched_gemm_disabled = True
            logger.warning(
                "aiter wo_a batched_gemm_bf16 failed; disabling the reroute and "
                "falling back to einsum for the rest of this process: %s",
                err,
            )
    return torch.einsum("tgd,grd->tgr", o, wo_a)


def _fused_rmsnorm_fp8_quant(hidden_states, weight, eps):
    x_quant, x_bf16, _, _ = fused_rms_fp8_group_quant(
        hidden_states,
        weight,
        eps,
        inp2=None,
        inp2_weight=None,
        inp2_epsilon=None,
        group_size=128,
        dtype_quant=torch.float8_e4m3fn,
        res1=None,
        output_unquantized_inp1=True,
        transpose_scale=_use_aiter_bpreshuffle_gfx95,
    )
    if _use_aiter_bpreshuffle_gfx95:
        x_quant = (
            x_quant[0],
            view_aiter_fused_rms_transposed_fp8_scale(x_quant[1]),
        )
    return x_quant, x_bf16


def make_hc_mixing_params(
    hc_mult: int, hidden_size: int
) -> Tuple[
    nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter
]:
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * hidden_size
    return (
        nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, dtype=torch.float32)),
        nn.Parameter(torch.empty(3, dtype=torch.float32)),
        nn.Parameter(torch.empty(3, dtype=torch.float32)),
    )


def make_hc_head_params(
    hc_mult: int, hidden_size: int
) -> Tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
    hc_dim = hc_mult * hidden_size
    return (
        nn.Parameter(torch.empty(hc_mult, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(hc_mult, dtype=torch.float32)),
        nn.Parameter(torch.empty(1, dtype=torch.float32)),
    )


def hc_head_torch(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    shape, dtype = x.size(), x.dtype
    x = x.flatten(-2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, hc_fn) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2)
    return y.to(dtype)


_FREQS_CIS_TO_COS_SIN: dict[
    Tuple[int, torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor]
] = {}


def _freqs_cis_to_cos_sin(
    freqs_cis: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive (cos, sin) bf16 contiguous tables from a complex64 `freqs_cis`,
    cached by `(id(freqs_cis), dtype, device)` so that all layers sharing the
    same `freqs_cis` (via `precompute_freqs_cis`'s lru_cache) reuse one pair."""
    key = (id(freqs_cis), dtype, device)
    cached = _FREQS_CIS_TO_COS_SIN.get(key)
    if cached is not None:
        return cached
    fr = torch.view_as_real(freqs_cis)
    cos = fr[..., 0].to(device=device, dtype=dtype).contiguous()
    sin = fr[..., 1].to(device=device, dtype=dtype).contiguous()
    _FREQS_CIS_TO_COS_SIN[key] = (cos, sin)
    return cos, sin


_fused_qnorm_rope_cos_sin_cache: dict[tuple, torch.Tensor] = {}


def _get_fused_qnorm_rope_cos_sin_cache(freqs_cis: torch.Tensor) -> torch.Tensor:
    key = (
        freqs_cis.device.type,
        freqs_cis.device.index,
        freqs_cis.data_ptr(),
    )
    cache = _fused_qnorm_rope_cos_sin_cache.get(key)
    if cache is None:
        freqs_real = torch.view_as_real(freqs_cis)  # [max_pos, 32, 2]
        cache = torch.cat(
            [freqs_real[..., 0], freqs_real[..., 1]], dim=-1
        ).contiguous()  # [max_pos, 64], first 32 cos, last 32 sin
        _fused_qnorm_rope_cos_sin_cache[key] = cache
    return cache


def _apply_gguf_grouped_wo_a(
    o: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    o_lora_rank: int,
    matmul_fn: Optional[Callable] = None,
) -> torch.Tensor:
    if matmul_fn is None:
        from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

        matmul_fn = fused_mul_mat_gguf

    group_outputs = []
    for group_id in range(o.shape[1]):
        start = group_id * o_lora_rank
        group_outputs.append(
            matmul_fn(
                o[:, group_id, :].contiguous(),
                qweight[start : start + o_lora_rank],
                qweight_type,
            )
        )
    return torch.stack(group_outputs, dim=1)


def _materialize_cp_unified_fp8_kv(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    forward_batch: ForwardBatch,
    stream: Optional[Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather a two-pool unified-KV pair in global logical-token order.

    E8M0 scales live inline in the noPE bytes, so both halves travel as one raw
    byte row and the CP permutation cannot separate scales, noPE and RoPE.
    """
    nope_bytes = k_nope.view(torch.uint8)
    rope_bytes = k_rope.view(torch.uint8)
    packed = torch.cat((nope_bytes, rope_bytes), dim=-1)
    packed = cp_materialize_global_token_order(packed, forward_batch, stream)
    nope, rope = packed.split((nope_bytes.shape[-1], rope_bytes.shape[-1]), dim=-1)
    return nope.contiguous().view(k_nope.dtype), rope.contiguous().view(k_rope.dtype)


if TYPE_CHECKING:
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
        Fp8GridActivation,
        Mxfp8Activation,
    )
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        DeepseekV4AttnBackend,
        LateLayerTail,
    )
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
        DeepseekV4HipRadixBackend,
    )
    from sglang.srt.layers.quantization import QuantizationConfig
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@register_custom_op(mutates_args=["output"])
@register_split_op()
def deepseek_v4_attention_with_output(
    query: torch.Tensor,
    key_value: torch.Tensor,
    output: torch.Tensor,
    layer_id: int,
    compress_ratio: int,
    attn_sink: torch.Tensor,
    save_kv_cache: bool,
) -> None:
    context = get_tc_piecewise_forward_context()
    forward_batch = context.forward_batch
    attention_layers = context.attention_layers
    attention_layer = attention_layers[layer_id]
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu

    if real_num_tokens == 0:
        output.zero_()
        return

    query = query[:real_num_tokens]
    key_value = key_value[:real_num_tokens]

    original_out_cache_loc = forward_batch.out_cache_loc
    forward_batch.out_cache_loc = original_out_cache_loc[:real_num_tokens]

    attn_backend = get_attn_backend()
    try:
        ret = attn_backend.forward(
            q=query,
            k=key_value,
            v=key_value,
            layer=attention_layer,
            forward_batch=forward_batch,
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            save_kv_cache=save_kv_cache,
        )
    finally:
        forward_batch.out_cache_loc = original_out_cache_loc

    assert output[:real_num_tokens].numel() == ret.numel(), (
        f"Output tensor element mismatch: {output[:real_num_tokens].numel()} != {ret.numel()}"
    )

    output[:real_num_tokens].view(ret.shape).copy_(ret)
    output[real_num_tokens:].zero_()
    return


bcg_deepseek_v4_attention_with_output = eager_on_graph(True)(
    deepseek_v4_attention_with_output
)


def deepseek_v4_low_ratio_sources(layer, x, q_lora, positions) -> None:
    # The compressor and prefill indexer sync with the host, like the attention.
    #
    # 本函数 = 块 3 的 BCG 变体，只做三件事：取 forward_batch、裁掉 padding 行、
    # 转手给 backend 的统一入口；它自己不理解 compressor / indexer。
    #
    # 调用链（运行时唯一入口，自顶向下）：
    #   MqaAttentionBase.forward() :2849
    #     └─ 块 3 :2699（ratio 1/2 且本层有 compressor 或 indexer）
    #          └─ :2709 bcg_deepseek_v4_low_ratio_sources
    #                （= eager_on_graph(True)(本函数)，:955 定义）
    #                成立条件：extend + is_in_breakable_cuda_graph()
    #                        + backend 没有 low_ratio_prefill_graph
    #                ★ 后一条是互斥判据：图内已有 prefill graph 时这条链已经录进
    #                  图里，再调 eager 版会让图内/图外各排一次顺序。
    #                └─ 本函数 :942 → get_attn_backend().forward_low_ratio_sources
    #                                → 是否再进 _forward_low_ratio_sources_cp，
    #                                  由 backend 内部按 prefill CP 判定。
    #
    # ratio 1/2 的 source 层在注意力之前要做两件事：跑压缩器（写 C1/C2）、
    # 跑 indexer（打分 + top-k 选块）。入口统一在 backend 的
    # forward_low_ratio_sources :4476，它再按是否 prefill CP 分成两条路：
    #   · 无 CP：直接对本地行跑（backend.forward_low_ratio_sources 主体）
    #   · 有 CP：走 _forward_low_ratio_sources_cp —— 那里有一条关键事实：
    #            "Every rank writes the whole prompt's compressed state"
    #            即压缩器读的是 all-gather 后的全序列，每个 rank 都写一份完整
    #            压缩状态（这正是不开 LayerSplit 时 KV 不省的原因），
    #            而 indexer 只对本地 query 行打分（这部分随 CP 摊薄）。
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens == 0:
        return
    get_attn_backend().forward_low_ratio_sources(
        layer=layer,
        x=x[:real_num_tokens],
        q_lora=(
            _hip.live_rows(q_lora, real_num_tokens)
            if _is_hip
            else q_lora[:real_num_tokens]
        ),
        positions=positions[:real_num_tokens],
        forward_batch=forward_batch,
    )


bcg_deepseek_v4_low_ratio_sources = eager_on_graph(True)(deepseek_v4_low_ratio_sources)


def deepseek_v4_engram_hash_ids(hasher, input_ids: torch.Tensor) -> torch.Tensor:
    # The hasher reads per-request rows, so it cannot run inside the CUDA graph.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    return hasher(input_ids, forward_batch)


bcg_deepseek_v4_engram_hash_ids = eager_on_graph(True)(deepseek_v4_engram_hash_ids)


class MqaAttentionBase(nn.Module):
    # Class-level default for subclasses that read it without running __init__.
    wo_a_fp8: bool = False
    wo_a_int8: bool = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *,
        compress_ratio: Optional[int] = None,
        fuse_wqa_wkv: Optional[bool] = None,
        wo_a_fp8: Optional[bool] = None,
        wo_a_keeps_quant_config: Optional[bool] = None,
        wo_b_reduce_results: Optional[bool] = None,
        rope_original_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.is_dsv41 = getattr(config, "model_type", None) == "deepseek_v41"
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        attn_tp_rank = get_parallel().attn_tp_rank
        attn_tp_size = get_parallel().attn_tp_size
        if _is_hcu:
            attn_tp_rank = get_parallel().attn_tp_rank
            attn_tp_size = get_parallel().attn_tp_size
            if self.dsa_enable_prefill_cp:
                self.cp_size = get_parallel().attn_cp_size
                attn_tp_rank, attn_tp_size = 0, 1
        self.attn_tp_rank: int = attn_tp_rank
        self.attn_tp_size: int = attn_tp_size

        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.hidden_size = config.hidden_size
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = config.head_dim - config.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.n_heads = config.num_attention_heads
        self.n_local_heads = self.n_heads // self.attn_tp_size
        self.n_groups = config.o_groups
        self.n_local_groups = self.n_groups // self.attn_tp_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.eps = config.rms_norm_eps
        self.softmax_scale = self.head_dim**-0.5
        self.q_head_norm = config.q_head_norm

        self.compress_ratio: int = (
            compress_ratio
            if compress_ratio is not None
            else config.compress_ratios[layer_id]
        )
        assert self.compress_ratio in (
            0,
            1,
            2,
            4,
            128,
        ), (
            f"compress_ratio: expected one of (0, 1, 2, 4, 128), got {self.compress_ratio}"
        )

        assert self.head_dim == config.head_dim
        assert config.num_key_value_heads == 1

        fuse: bool = (
            envs.SGLANG_OPT_FUSE_WQA_WKV.get() if fuse_wqa_wkv is None else fuse_wqa_wkv
        )
        fp8: bool = (
            wo_a_fp8_gemm_enabled(quant_config) if wo_a_fp8 is None else wo_a_fp8
        )
        reduce_results: bool = (
            (self.attn_tp_size == get_parallel().tp_size and self.attn_tp_size > 1)
            if wo_b_reduce_results is None
            else wo_b_reduce_results
        )
        # NPU arch35 runs wo_a as a batched MXFP8 GEMM instead of deep_gemm's FP8 one,
        # but it needs the same quantized weights.
        self.use_npu_arch35_mxfp8_wo_a = use_npu_arch35_mxfp8_wo_a(quant_config)
        quantize_wo_a = fp8 or self.use_npu_arch35_mxfp8_wo_a
        if wo_a_keeps_quant_config is None:
            keep_source_quant = (
                quant_config is not None and quant_config.get_name() == "expert_pack"
            )
            wo_a_quant_config: Optional[QuantizationConfig] = (
                quant_config if quantize_wo_a or keep_source_quant else None
            )
        elif wo_a_keeps_quant_config:
            wo_a_quant_config = quant_config
        else:
            wo_a_quant_config = None

        # ★ 谁命中融合（构建 self.wqkv_a）、谁不命中（构建 wq_a + wkv）
        #   开关只有两处：
        #     · env  SGLANG_OPT_FUSE_WQA_WKV（environ.py，默认 True）
        #     · 构造参数 fuse_wqa_wkv（None 时取 env；逐层可覆盖）
        #   全仓唯一的显式覆盖是 DSpark 草稿层：
        #     deepseek_v4_dspark.py:197  fuse_wqa_wkv=False
        #   ⇒ HCU 的主模型层【没有】任何关闭它的代码，
        #     所以走融合分支：一次 GEMM 出 [T, q_lora_rank+head_dim]。
        #
        # ★ 权重是"加载时合并"的：checkpoint 里仍是 wq_a / wkv 分开，
        #   load_weights 用 cache_wqkv_a_weight 把同一层的 .wq_a.* 与 .wkv.*
        #   扣在同一个 key 下（shard_key = "q"/"kv"），两者都到齐后调
        #   _fuse_deepseek_v4_wqkv_a_pair → torch.cat([q, kv], dim=0)，
        #   拼成 .wqkv_a.*（dim 0 = 输出维，即 [W_aq; W_akv]）。
        #   GGUF 的 qweight_type 是个标量，合并前会校验两者类型一致。
        #   量化权重同样处理（weight_scale_inv / weight_scale / qweight 都在
        #   同一张表里按 dim 0 拼接，因为 scale 是 per-output-channel 的）。
        self.fuse_wqa_wkv = fuse
        self.wo_a_fp8 = fp8
        self.wo_a_channelwise_fp8 = channelwise_fp8.enabled(quant_config)

        self.attn_sink = nn.Parameter(torch.empty(self.n_heads, dtype=torch.float32))
        self._attn_sink_local: Optional[torch.Tensor] = None
        if fuse:
            self.wqkv_a = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank + self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wqkv_a", prefix),
            )
        else:
            self.wq_a = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wq_a", prefix),
            )
            self.wkv = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wkv", prefix),
            )
        self.q_norm = RMSNorm(self.q_lora_rank, eps=self.eps)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
            parallel_group="attn_tp",
        )
        self.kv_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.wo_a = ColumnParallelLinear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=wo_a_quant_config,
            prefix=add_prefix("wo_a", prefix),
            parallel_group="attn_tp",
            **({} if quantize_wo_a else {"params_dtype": torch.bfloat16}),
        )
        self.wo_a_int8 = self.is_dsv41 and channelwise_int8.enabled(
            self.wo_a, quant_config, add_prefix("wo_a", prefix)
        )
        if self.wo_a_int8:
            channelwise_int8.install(self.wo_a)
        if self.wo_a_channelwise_fp8:
            channelwise_fp8.install(self.wo_a)
        if quantize_wo_a:
            assert hasattr(self.wo_a, "weight_scale_inv"), (
                "FP8 quant_config must create weight_scale_inv"
            )
        if self.use_npu_arch35_mxfp8_wo_a:
            # Read by the NPU arch35 MXFP8 weight processor to batch the
            # weight/scale per attention group for npu_transpose_quant_batchmatmul.
            self.wo_a._dsv4_npu_arch35_mxfp8_wo_a = True
            self.wo_a._dsv4_num_groups = self.n_local_groups
            self.wo_a._dsv4_o_lora_rank = self.o_lora_rank
        elif fp8:
            self.wo_a.weight_scale_inv.format_ue8m0 = _FP8_WO_A_UE8M0
            # wo_a is quantized but never *applied* through its quant method:
            # the absorb GEMM in forward() reads .weight / .weight_scale_inv and
            # runs its own batched kernel (DeepGEMM fp8_einsum on CUDA, aiter
            # mxscale BMM on gfx950), both of which want the plain row-major
            # [G, R, D] weight. Opt out of any backend-private weight layout the
            # linear method would otherwise install for its own GEMM -- on ROCm
            # that is aiter's B-preshuffle, which silently permutes the weight
            # in place (same shape, dtype and strides) and makes this GEMM
            # return noise.
            self.wo_a.keep_plain_weight_layout = True
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("wo_b", prefix),
            parallel_group="attn_tp",
        )

        from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis

        rope_theta, rope_scaling = get_rope_config(config)
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        scaling = self.rope_scaling or {}

        # RoPE is selected at layer granularity in the reference model. Pure
        # SWA layers use the main unscaled RoPE, while C4/C128 layers use the
        # compressed YaRN RoPE for Q, their SWA branch, and compressed KV.
        self.rope_base = (
            config.compress_rope_theta if self.compress_ratio else rope_theta
        )
        original_seq_len: int = (
            rope_original_seq_len
            if rope_original_seq_len is not None
            else (
                scaling["original_max_position_embeddings"]
                if self.compress_ratio
                else 0
            )
        )
        freqs_cis = precompute_freqs_cis(
            dim=self.qk_rope_head_dim,
            seqlen=config.max_position_embeddings,
            original_seq_len=original_seq_len,
            base=self.rope_base,
            factor=scaling.get("factor", 1.0),
            beta_fast=scaling.get("beta_fast", 32),
            beta_slow=scaling.get("beta_slow", 1),
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.freqs_cis: torch.Tensor

    @functools.cached_property
    def use_flashinfer_mxfp8_wo_b(self) -> bool:
        """Whether wo_b consumes FlashInfer-swizzled MXFP8, so wo_a can fuse the
        quantization into its epilogue. Not known until wo_b's weights load."""
        quant_method = getattr(self.wo_b, "quant_method", None)
        return getattr(
            quant_method, "mxfp8_dense_backend", None
        ) == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL and (
            getattr(quant_method, "use_mxfp8", False)
            or getattr(self.wo_b, "block_fp8_mxfp8_ready", False)
        )

    def _kernel_num_heads(self, num_tokens: int) -> int:
        if self.attn_tp_size == 1:
            return self.n_local_heads

        if get_platform().is_sm120:
            # Prefill already accepts the native per-rank query width.
            if num_tokens > SM120_DECODE_MAX_TOKENS:
                return self.n_local_heads

            if envs.SGLANG_SM120_FLASHMLA_BACKEND.get() == "flashinfer":
                from sglang.kernels.ops.attention.flash_mla_sm120 import (
                    flashinfer_dsv4_decode_supports_num_heads,
                )

                if flashinfer_dsv4_decode_supports_num_heads(
                    self.n_local_heads, num_tokens
                ):
                    return self.n_local_heads

        # Other FlashMLA implementations retain their existing padded shape.
        return 64 if self.n_local_heads <= 64 else self.n_heads

    def _local_attn_sink(self, kernel_num_heads: Optional[int] = None) -> torch.Tensor:
        if self.attn_tp_size == 1:
            return self.attn_sink

        rank = self.attn_tp_rank
        num_heads = self.n_local_heads
        padded_num_heads = 64 if num_heads <= 64 else self.n_heads
        if kernel_num_heads is None:
            # Preserve the legacy contract for subclasses such as DSpark that
            # always pad their attention query independently of this helper.
            kernel_num_heads = padded_num_heads
        assert kernel_num_heads >= num_heads

        # Keep one fallback-width allocation and return a view matching Q.
        # Prefill and decode can alternate, and CUDA graphs can retain the
        # view, so replacing this tensor when the path changes would
        # both reallocate every transition and risk invalidating a captured
        # pointer.
        sink_num_heads = max(kernel_num_heads, padded_num_heads)
        if self._attn_sink_local is None:
            sink = self.attn_sink.new_zeros(sink_num_heads)
            sink[:num_heads] = self.attn_sink[rank * num_heads : (rank + 1) * num_heads]
            self._attn_sink_local = sink
        return self._attn_sink_local[:kernel_num_heads]

    @contextmanager
    def maybe_use_decode_attn_tp(self, forward_batch: ForwardBatch):
        ctx = get_cp_decode_attn_tp_ctx()
        attn = self.attn_mqa if isinstance(self, MQALayer) else self.attn
        with ctx.maybe_use_decode_attn_tp(
            forward_batch,
            [self.wq_b, self.wo_a, self.wo_b],
            radix_attn=attn,
        ):
            if ctx.use_decode_attn_tp:
                orig = (
                    self.n_local_heads,
                    self.n_local_groups,
                    self.attn_tp_rank,
                    self.attn_tp_size,
                )
                decode_tp_size = ctx.decode_tp_size
                self.n_local_heads = self.n_heads // decode_tp_size
                self.n_local_groups = self.n_groups // decode_tp_size
                self.attn_tp_rank = ctx.decode_tp_rank
                self.attn_tp_size = decode_tp_size
                try:
                    yield
                finally:
                    (
                        self.n_local_heads,
                        self.n_local_groups,
                        self.attn_tp_rank,
                        self.attn_tp_size,
                    ) = orig
            else:
                yield


class MQALayer(MqaAttentionBase):
    is_dsv41: bool = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            compress_ratio=compress_ratio_override,
        )

        active_rope_scaling = None
        if self.compress_ratio:
            active_rope_scaling = dict(self.rope_scaling or {})
            active_rope_scaling["rope_type"] = "deepseek_yarn"
        self.rotary_emb = get_rope_wrapper(
            head_size=self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=config.max_position_embeddings,
            base=self.rope_base,
            rope_scaling=active_rope_scaling,
            is_neox_style=False,
            device=get_device().device,
        )

        if _is_npu:
            rope = Dsv4NpuRoPE.for_freqs(
                self.freqs_cis, getattr(self, "rotary_emb", None)
            )
            # fp32 tables feed the compressor gather; bf16 tables make the
            # activation-dtype gathers cast-free. Bit-identical values:
            # rounding the table once equals rounding each gathered element.
            rope.ensure_tables(torch.float32)
            rope.ensure_tables(torch.bfloat16)
            # npu_rms_norm has no weight-free overload; the per-head q norm
            # reads this cached ones vector instead of paying a per-call
            # alloc + fill.
            self.register_buffer(
                "q_rms_norm_ones",
                torch.ones(self.head_dim, dtype=torch.bfloat16),
                persistent=False,
            )

        if _is_hip:
            cos_cache = (
                self.freqs_cis.real.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
            )
            sin_cache = (
                self.freqs_cis.imag.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
            )
            self.register_buffer("cos_cache", cos_cache, persistent=False)
            self.register_buffer("sin_cache", sin_cache, persistent=False)

        if alt_streams is not None and (
            (
                # the gfx950 overlap is validated on V4.1 only; DSv4 on ROCm keeps one stream
                (_is_cuda or (_is_gfx95_supported and self.is_dsv41))
                and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        ):
            self.alt_streams = alt_streams[:3]
            self.alt_streams_indexer = alt_streams[-2:]
        else:
            self.alt_streams = None
            self.alt_streams_indexer = None

        self._multi_stream_bs_limit = 128 if get_platform().is_blackwell else 64

        self.compressor = None
        self.indexer = None
        if self.compress_ratio in (4, 128):
            expert_pack_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.compressor = Compressor(
                config,
                layer_id=self.layer_id,
                is_in_indexer=False,
                freqs_cis=self.freqs_cis,
                compress_ratio=self.compress_ratio,
                head_dim=self.head_dim,
                rotate=False,
                prefix=add_prefix("compressor", prefix),
                quant_config=expert_pack_quant_config,
                rotary_emb=self.rotary_emb,
            )
            if self.compress_ratio == 4:
                self.indexer = C4Indexer(
                    config,
                    freqs_cis=self.freqs_cis,
                    layer_id=layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix("indexer", prefix),
                    alt_streams=self.alt_streams_indexer,
                    rotary_emb=self.rotary_emb,
                    fp4_cos=(self.cos_cache[:, 0, 0, :] if _is_hip else None),
                    fp4_sin=(self.sin_cache[:, 0, 0, :] if _is_hip else None),
                )
        elif self.compress_ratio in (1, 2):
            # The layers in between read both through the attention backend.
            #
            # ★ 这里是"为什么后面的层会用到前面层的 indexer"的答案：
            #   本模型不是"每层各算一份压缩状态和一份 top-k"，而是【按家族共享】。
            #   只有两类层有对应模块，其余层两者都不建：
            #     · layer_id ∈ kv_source_layer_ids     → 建 compressor（写 C1/C2）
            #     · layer_id ∈ index_source_layer_ids  → 建 indexer（算 top-k 选块）
            #   "in between" 的层（既不是 kv 源也不是 index 源）什么都不建，
            #   它们的注意力直接读 backend 元数据里【已经算好】的那份。
            #
            # ★ 共享靠"按 ratio 分配 buffer"实现，不是按层：
            #     DSV4AttnMetadata 里是 c1_sparse_* / c2_sparse_*（每个压缩比一份）
            #     访问器签名 sparse_page_indices(self, compress_ratio) 里【没有
            #     layer_id】—— 这本身就说明同一 ratio 的所有层看的是同一份。
            #
            # ★ 官方 config（DeepSeek-V4.1-Flash）里这两个列表是：
            #     kv_source_layer_ids    = [2, 8, 14, 20]          （4 层）
            #     index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]（8 层）
            #     compress_ratios        = [0,0, 2×18(层2..19), 1×20(层20..39), 0×3(MTP)]
            #     candidate_source_layer_id = 20, candidate_topk_blocks=2048,
            #     candidate_block_size=8, index_topk=512, sliding_window=128
            #   按架构（CSA2）四类层，正好与本处的 if 对应：
            #     window  层 0,1            ratio 0，两者都不建（只做滑窗）
            #     Full    层 2,8,14,20      既是 kv_source 又是 index_source → 两者都建
            #     Reindex 层 24,28,32,36    只在 index_source → 只建 indexer（自带打分）
            #     Reuse   其余 30 层        两者都不建 → 读最近一次刷新的结果
            #   所以"同 ratio 有多个 index 源"并非冲突：每个 index 源会刷新它之后
            #   那一段 Reuse 层的选择（就近向上绑定最近的源，见池的 source_layer_of）。
            #
            # ★ 这套共享省下什么（1M 上下文下的账，按 layer / entry 计）：
            #     压缩 KV   38 个需压缩层各存一份 = 30.4M 条目
            #               → 只 4 个 kv_source 存（ratio2 三份 + ratio1 一份）
            #               = 2.62M 条目，省 11.6×
            #     index-K   同上，38 份 → 4 份（只有 kv_source 有 wk/k_norm）
            #     打分      38 层全池 = 124.6B MAC
            #               → 8 个 index_source（4 全池 + 4 候选池）= 11.0B MAC，省 11.3×
            #               其中两级检索单独贡献 27.9B → 11.0B（Reindex 只在
            #               2048×8=16384 条候选里搜，成本与上下文长度无关）
            #   一句话：省的是"每层各算一份、各存一份"的重复；
            #   代价是 Reuse 层用【邻居算出的选择】，而不是自己算的。
            #
            # ★ 晚层（ratio 0，既不是 kv 源也不是 index 源）同样读这份 buffer，
            #   这就是 enter_late_layer_tail 必须把 sparse 三件套按尾行拷过去的原因
            #   （见 deepseek_v4_backend.py 的六步说明）。
            if self.layer_id in config.kv_source_layer_ids:
                self.compressor = DeepseekV41Compressor(
                    hidden_size=config.hidden_size,
                    head_dim=self.head_dim,
                    compress_ratio=self.compress_ratio,
                    eps=config.rms_norm_eps,
                )
            if self.layer_id in config.index_source_layer_ids:
                self.indexer = DeepseekV41Indexer(
                    config,
                    layer_id=self.layer_id,
                    head_dim=self.head_dim,
                    quant_config=quant_config,
                    prefix=add_prefix("indexer", prefix),
                )

        self.attn_mqa = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn_mqa", prefix),
        )

        self.use_fused_qk_norm_rope = (
            _is_hip and not _is_hcu and _hip.use_fused_qk_norm_rope(self)
        )
        # Static eligibility; token count and wo_b's output format are checked
        # in forward, after weights have loaded.
        self.use_fused_wo_a = (
            self.is_dsv41
            and envs.SGLANG_DSV41_FUSED_WO_A.get()
            and _fused_wo_a_arch_supported()
            and not self.wo_a_fp8
            and not self.use_npu_arch35_mxfp8_wo_a
            and self.wo_a.weight.dtype == torch.bfloat16
            and self.wo_a.weight.shape == (self.n_local_groups * self.o_lora_rank, 4096)
            and (self.n_local_groups, self.o_lora_rank) == (2, 1024)
        )
        if _is_hip:
            _hip.init_mqa_layer(self, quant_config)

        # KV cache write is always fused into the K kernel
        # (`_compute_kv_to_cache`), so the legacy "overlap store cache" flag
        # has no effect here -- the fused path is on by default.

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if self.indexer is not None and hasattr(self.indexer.compressor, "fp4_cos"):
            self.indexer.compressor.fp4_cos = self.cos_cache[:, 0, 0, :]
            self.indexer.compressor.fp4_sin = self.sin_cache[:, 0, 0, :]
        return result

    def _get_npu_rope_position_cache(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        dtype: torch.dtype,
        inverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # ``rotary_emb`` is shared by layers with the same RoPE configuration and
        # can also be shared by the target and NextN models.  Only the immutable
        # full table is cached on it; position-gathered tensors are memoized per
        # forward (prime_rope_cos_sin / rope_cos_sin), never across forwards --
        # reusing them based on shape alone gives MTP decode the previous step's
        # RoPE values when positions change but batch size does not.
        return rope_cos_sin(
            self.freqs_cis,
            getattr(self, "rotary_emb", None),
            forward_batch,
            positions,
            dtype,
            inverse=inverse,
        )

    def accepts_mxfp8_swizzled_input(self) -> bool:
        """Whether the first projection consumes a 128x4 MXFP8 activation tuple."""
        cached = getattr(self, "_accepts_mxfp8_swizzled_input", None)
        if cached is not None:
            return cached
        if self.fuse_wqa_wkv:
            linears = [getattr(self, "wqkv_a", None)]
        else:
            # Both projections read the same activation on this path.
            linears = [getattr(self, "wq_a", None), getattr(self, "wkv", None)]

        def _takes_swizzled(linear) -> bool:
            method = getattr(linear, "quant_method", None)
            return bool(
                linear is not None
                and getattr(method, "mxfp8_dense_backend", None)
                in (
                    Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
                    Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
                )
                and (
                    getattr(method, "use_mxfp8", False)
                    or getattr(linear, "block_fp8_mxfp8_ready", False)
                )
            )

        ok = all(_takes_swizzled(linear) for linear in linears)
        self._accepts_mxfp8_swizzled_input = ok
        return ok

    def _normalize_q_lora(
        self, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor | Mxfp8SwizzledInput]:
        """把 q_lora 做 RMSNorm，并【同时产出两份表示】。

        数学（在 rank 维 r = q_lora_rank 上，per token）：
            q̃ = q / sqrt(mean(q²) + ε) ⊙ γ_q          ← self.q_norm 就是 RMSNorm(r)

        为什么必须两份：
          · 第一份（bf16）给 **indexer** —— 它要拿原始精度的隐藏态算相似度/
            打分，量化过的输入会让 top-k 选块偏移；
          · 第二份（量化）给 **wq_b** —— 那是一个 fp8/int8 的量化 GEMM，
            吃的是按 GEMM 后端要求的布局（如 FlashInfer 的 128x4 swizzle）。
          两份在同一个 launch 里算出来，省一次遍历 q̃。

        三条路径（谁命中看平台/后端）：
          ① _is_hip（含 HCU）→ _hip.q_norm_for_wq_b，内部再分四种：
               gfx95 fake-quant / HCU W8A8-FP8（rms_norm_fp8_operand）/
               HCU W8A8-INT8·W4A8（rms_norm_int8_operand）/ 纯 bf16 norm
             —— 该函数里对 wqkv_a 切片会先 .contiguous()：in-place 量化不能
                写回别人的内存（q 可能是 wqkv_a[:, :r] 的视图）。
          ② CUDA + V4.1 + Blackwell + 小批（≤8 行）→ rmsnorm_mxfp8
             一个 Triton launch 出 (y_bf16, y_fp8, y_scale_swizzled)，
             scale 按 FlashInfer 128x4 布局（buffer 大小 (k/32)*128，
             行数被 padding 到 128）。
             为什么不走大批：该 kernel 的 assert 是 0 < m ≤ 8 —— 只覆盖
             decode / verify 的典型行数，prefill 走下面的兜底。
          ③ 兜底 → q_norm(q)，返回 (q, q)
             ★ 两个返回值是【同一个张量】的别名：下游若对第二份做 in-place
               量化，会同时改掉 indexer 要读的第一份。这是"不量化"时的隐含
               契约 —— 命中量化分支时才是两块独立内存。
        """
        # The indexer needs the BF16 normalized row; wq_b needs the quantized one.
        if _is_hip:
            return _hip.q_norm_for_wq_b(self, q)
        method = self.wq_b.quant_method
        if (
            _is_cuda
            and self.is_dsv41
            and get_platform().is_blackwell
            and q.dtype == self.q_norm.weight.dtype == torch.bfloat16
            and q.ndim == 2
            and 0 < q.shape[0] <= 8
            and q.shape[1] == 1280
            and q.stride(1) == 1
            and getattr(method, "mxfp8_dense_backend", None)
            == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
            and (
                getattr(method, "use_mxfp8", False)
                or getattr(self.wq_b, "block_fp8_mxfp8_ready", False)
            )
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.runtime_context import get_exec

            if not (
                is_batch_invariant_mode_enabled()
                or get_exec().deterministic.enable_deterministic_inference
            ):
                from sglang.kernels.ops.layernorm.mxfp8_epilogue import rmsnorm_mxfp8

                y, quant, scale = rmsnorm_mxfp8(
                    q, self.q_norm.weight, self.q_norm.variance_epsilon
                )
                return y, Mxfp8SwizzledInput(quant, scale)
        q = self.q_norm(q)
        return q, q

    def _compute_q_a(
        self,
        x: torch.Tensor,
        qkv_a: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | Mxfp8SwizzledInput]:
        if qkv_a is not None:
            q = qkv_a[..., : self.q_lora_rank]
        else:
            q, _ = self.wq_a(x)
        return self._normalize_q_lora(q)

    def _compute_q_b(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, _ = self.wq_b(q)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        if not self.q_head_norm:
            if q_out is not None and q_out.dtype == torch.float8_e4m3fn:
                fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
                return q_out
            # TODO: enable zero-copy path to skip the extra no-rope copy overhead
            if (_is_cuda or _is_gfx95_supported) and q_out is not None:
                fused_q_norm_rope(
                    q,
                    q_out,
                    None,  # eps = None means no norm
                    self.freqs_cis,
                    positions,
                )
                return q_out
            fused_rope_inplace(
                q[..., -self.qk_rope_head_dim :],
                None,
                self.freqs_cis,
                positions=positions,
            )
            if q_out is None:
                return q
            q_out.copy_(q)
            return q_out
        if q_out is None:
            q_out = torch.empty_like(q)
        # Fused warp-per-(token, head) rmsnorm-self + RoPE + write to q_out.
        fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
        return q_out

    def _compute_kv_to_cache(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        qkv_a: Optional[torch.Tensor] = None,
        q_rope: Optional[torch.Tensor] = None,
    ) -> None:
        """Fused: rmsnorm + RoPE + write directly to FlashMLA paged cache.

        Replaces the bf16-kv-intermediate path. Used everywhere except the DSA
        prefill-CP case (which needs bf16 kv for the cross-rank all-gather).
        q_rope ([T, H, head_dim]) has its query heads roped by the same launch.
        """
        if envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get():
            assert q_rope is None
            # Quantize the nope payload from bf16-rounded values (the fused
            # kernel quantizes from fp32 registers; the bf16 rounding moves
            # values across fp8 bins relative to bf16-sourced consumers).
            kv = self._compute_kv_bf16(x, positions, qkv_a=qkv_a)
            attn_backend.store_cache(
                layer_id=self.layer_id, swa_k=kv, forward_batch=forward_batch
            )
            return
        if qkv_a is not None:
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            kv, _ = self.wkv(x)
        token_to_kv_pool = get_token_to_kv_pool()
        if TYPE_CHECKING:
            assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
        token_to_kv_pool.set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=self.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            eps=self.eps,
            freqs_cis=self.freqs_cis,
            positions=positions,
            # the query RoPE fused into this store is HIP only
            **({} if q_rope is None else {"q": q_rope}),
        )

    def _compute_kv_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        qkv_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bf16-kv path used by the DSA prefill-CP case (needs all-gather)."""
        if qkv_a is not None:
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            kv, _ = self.wkv(x)
        kv = kv.contiguous()
        # ★ 这里决定了「KV cache 里存的是带 RoPE 的 K」：
        #   norm 与 RoPE 在【同一个 kernel】里做完，然后整块 512 维（448 nope + 64 rope）
        #   原样写进池。inverse 缺省 = False ⇒ 正向旋转。
        #   ⇒ 读出侧不再旋转；attention 直接拿这份已旋的 K 与已旋的 Q 点积。
        #   ⇒ 也正因为 V 与 K 共用这份 cache，attention 输出 o 的 rope 段才需要
        #      在 wo_a 之前逆旋转回来（见 _forward_output 一带的 inverse=True）。
        fused_norm_rope_inplace(
            kv,
            self.kv_norm.weight.data,
            self.eps,
            self.freqs_cis,
            positions,
        )
        return kv

    def _forward_prepare_multi_stream(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        assert self.alt_streams is not None
        assert len(self.alt_streams) >= 3

        current_stream = torch.cuda.current_stream()
        stream_kv = self.alt_streams[0]
        stream_compressor = self.alt_streams[1]
        stream_indexer = self.alt_streams[2]

        stream_kv.wait_stream(current_stream)
        stream_compressor.wait_stream(current_stream)
        stream_indexer.wait_stream(current_stream)

        x_linear = x_quant if x_quant is not None else x
        qkv_a: Optional[torch.Tensor] = None
        qkv_a_ready: Optional[torch.cuda.Event] = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            qkv_a_ready = current_stream.record_event()

        q_lora, q_for_wqb = self._compute_q_a(x_linear, qkv_a=qkv_a)
        q_lora_ready = current_stream.record_event()

        if self.indexer is not None:
            with torch.cuda.stream(stream_indexer):
                self.indexer(
                    x=x,
                    q_lora=q_lora,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    enable_multi_stream=True,
                    q_lora_ready=q_lora_ready,
                )

        with torch.cuda.stream(stream_kv):
            if qkv_a_ready is not None:
                stream_kv.wait_event(qkv_a_ready)
            # Fused norm + rope + cache write -- no bf16 KV intermediate.
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        if self.compressor is not None:
            with torch.cuda.stream(stream_compressor):
                attn_backend.forward_core_compressor(
                    x, forward_batch, self.layer_id, self.compressor
                )

        q = self._compute_q_b(q_for_wqb, positions, q_out)
        current_stream.wait_stream(stream_kv)
        current_stream.wait_stream(stream_compressor)
        current_stream.wait_stream(stream_indexer)
        del qkv_a

        return q

    def _forward_prepare_low_ratio_multi_stream(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        # Both side streams are joined before returning, and nothing they read is
        # released before the join.
        assert self.alt_streams is not None
        current_stream = torch.cuda.current_stream()
        stream_kv = self.alt_streams[0]
        stream_sources = self.alt_streams[-1]
        x_linear = x_quant if x_quant is not None else x

        # NOTE: wait for x ready
        if self.compressor is not None:
            stream_sources.wait_stream(current_stream)
        qkv_a: Optional[torch.Tensor] = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)

        if self.compressor is not None:
            with torch.cuda.stream(stream_sources):
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=None,
                    positions=positions,
                    forward_batch=forward_batch,
                    run_indexer=False,
                )

        stream_kv.wait_stream(current_stream)
        q_lora, q_for_wqb = self._compute_q_a(x_linear, qkv_a=qkv_a)
        # NOTE: wait for the q_lora ready
        if self.indexer is not None:
            stream_sources.wait_stream(current_stream)

        q = self._compute_q_b(q_for_wqb, positions, q_out)
        if self.indexer is not None:
            # Forked above, right after q_lora; recorded here, after the Q chain.
            with torch.cuda.stream(stream_sources):
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                    run_compressor=False,
                )

        with torch.cuda.stream(stream_kv):
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        current_stream.wait_stream(stream_kv)
        if self.compressor is not None or self.indexer is not None:
            current_stream.wait_stream(stream_sources)
        return q

    def _forward_prepare_multi_stream_npu(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        # NPU multi-stream: KV on stream_kv, Q on stream_q, overlapped with
        # indexer/compressor on current. rope is split; the kv-only call passes
        # kv.unsqueeze(1) as q_rope so the op sees [T,1,1,head_dim] like the
        # fused path.
        assert self.alt_streams is not None
        current_stream = torch.npu.current_stream()
        stream_kv = self.alt_streams[0]
        stream_q = self.alt_streams[1]
        stream_kv.wait_stream(current_stream)
        stream_q.wait_stream(current_stream)

        x_linear = x_quant if x_quant is not None else x
        qkv_a: Optional[torch.Tensor] = None
        qkv_a_ready = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            qkv_a_ready = current_stream.record_event()
        if qkv_a is not None:
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
        q_lora = self.q_norm(q_lora)
        q_lora_ready = current_stream.record_event()

        # KV block on stream_kv.
        with torch.npu.stream(stream_kv):
            if qkv_a_ready is not None:
                stream_kv.wait_event(qkv_a_ready)
            if qkv_a is not None:
                kv = qkv_a[..., self.q_lora_rank :]
            else:
                kv, _ = self.wkv(x)
            kv = self.kv_norm(kv)
            cos4_k, sin4_k = self._get_npu_rope_position_cache(
                forward_batch, positions, kv.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                kv.unsqueeze(1),
                None,
                cos4_k,
                sin4_k,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv,
                forward_batch=forward_batch,
            )

        # Q block on stream_q (needs only q_lora).
        with torch.npu.stream(stream_q):
            stream_q.wait_event(q_lora_ready)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            q = torch_npu.npu_rms_norm(q, self.q_rms_norm_ones, self.eps)[0]
            cos4_q, sin4_q = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                None,
                cos4_q,
                sin4_q,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            if q_out is not None:
                q_out.copy_(q)
            q.record_stream(stream_q)

        # Indexer + compressor: serial on current.
        if self.indexer is not None:
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
            )
        if self.compressor is not None:
            attn_backend.forward_core_compressor(
                x,
                forward_batch,
                self.layer_id,
                self.compressor,
            )

        # Join stream_kv + stream_q before downstream attention.
        current_stream.wait_stream(stream_kv)
        current_stream.wait_stream(stream_q)
        del qkv_a
        return q

    def _forward_prepare_multi_stream_hip(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        """ATOM-style ROCm path: overlap compressors, keep Q/KV on main stream."""
        assert self.alt_streams is not None
        assert len(self.alt_streams) >= 1

        current_stream = torch.cuda.current_stream()
        stream_compressor = self.alt_streams[0]
        stream_indexer_compressor = (
            self.alt_streams[1] if len(self.alt_streams) > 1 else None
        )

        if self.compressor is not None:
            stream_compressor.wait_stream(current_stream)
            with torch.cuda.stream(stream_compressor):
                attn_backend.forward_core_compressor(
                    x, forward_batch, self.layer_id, self.compressor
                )

        if self.indexer is not None and stream_indexer_compressor is not None:
            stream_indexer_compressor.wait_stream(current_stream)
            with torch.cuda.stream(stream_indexer_compressor):
                attn_backend.forward_indexer_compressor(
                    x=x,
                    forward_batch=forward_batch,
                    layer_id=self.indexer.layer_id,
                    compressor=self.indexer.compressor,
                )

        x_linear = x_quant if x_quant is not None else x
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
            qkv_a = None

        if self.use_fused_qk_norm_rope:
            if _is_gfx95_supported or _is_gfx1250_supported:
                q_for_wqb, q_lora = _fused_rmsnorm_fp8_quant(
                    q_lora,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                )
                q, _ = self.wq_b(q_for_wqb)
            else:
                q_lora = self.q_norm(q_lora)
                q, _ = self.wq_b(q_lora)

            kv = (
                qkv_a[..., self.q_lora_rank :]
                if qkv_a is not None
                else self.wkv(x_linear)[0]
            )

            from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (
                fused_qk_norm_rope_swa_store,
            )

            token_to_kv_pool = get_token_to_kv_pool()
            swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch)
            swa_cache = token_to_kv_pool.get_swa_raw_buffer(self.layer_id)
            swa_page_size = token_to_kv_pool.swa_page_size

            q = fused_qk_norm_rope_swa_store(
                q=q,
                kv=kv,
                q_norm_weight=None,
                kv_norm_weight=self.kv_norm.weight,
                q_rms_eps=self.eps,
                kv_rms_eps=self.eps,
                rope_head_dim=self.qk_rope_head_dim,
                cos_cache=self.cos_cache,
                sin_cache=self.sin_cache,
                positions=positions,
                swa_cache=swa_cache,
                swa_loc=swa_loc,
                swa_page_size=swa_page_size,
                q_out=q_out,
                dtype=x.dtype,
            )
        else:
            q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
            q = self._compute_q_b(q_for_wqb, positions, q_out)
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        del qkv_a

        if self.indexer is not None:
            current_stream.wait_stream(stream_compressor)
            if stream_indexer_compressor is not None:
                current_stream.wait_stream(stream_indexer_compressor)
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                skip_compressor=True,
            )
        elif self.compressor is not None:
            current_stream.wait_stream(stream_compressor)

        return q

    # 【_forward_prepare 总览】本函数是"算 Q/K/V 并落到 KV 池"的唯一入口。
    #   A. 选 QKV 路径：融合 norm+RoPE+写 KV，还是逐段 —— 块 1 / 块 2
    #   B. V4.1 的 C1/C2 source 层额外跑压缩器与 indexer —— 块 3 / 块 3'
    #   C. HCU 上发起 LayerSplit 预取（与 Q 投影重叠）—— 块 4
    #   D. 返回 (q, kv)：kv 非 None 表示"还没写"，由 backend 在 attention 内写
    #
    #   ★ 压缩器在 CP 下读的是 all-gather 后的全序列：
    #       · 不开 LayerSplit：每个 rank 各写一份完整 KV（CP 本身不省 KV）；
    #       · 开 LayerSplit ：只有 owner rank 写，其余 rank 读时靠广播（真正省显存）。
    #     而 indexer 只算本地 query 行，才是 CP 提速的主要来源。
    #
    # ==================================================================
    # 决策链（自上而下四层判断，每层减少一种可能）
    # ==================================================================
    #   ① q_a 投影：fuse_wqa_wkv ? 一次 GEMM 出 (q_lora, kv) : 两次独立投影
    #        ↓
    #   ② 形态开关：unified / fp8_2buff / is_decode
    #      再由它们推出 fuse_verify、fuse_verify_fp8、fuse_prefill
    #        ↓
    #   ③ do_fused_qk_norm_rope = not layer_split_cp and (
    #          (unified and (decode|verify|prefill)) or (非unified and 模型开关) )
    #        · 真 → 块 1：一次 kernel 做 q_b + QK-norm + RoPE + （可选）写环
    #        · 假 → 块 2：逐段做，KV 写入的归属再按 4 个子分支决定
    #        ↓
    #   ④ 出口 kv 的语义（决定 backend 写不写 KV）
    #        kv 非 None → 还没写（或只写了半套），backend 在 attention 内按因果位置写
    #        kv is None → 已写完，backend 跳过 store_cache
    #
    #   ★ HCU 不走块 1（这点容易想当然）：
    #     self.use_fused_qk_norm_rope = _is_hip and not _is_hcu and _hip.use_...
    #     ↑ 定义里显式排除 HCU，所以该开关在 HCU 上【恒 False】；
    #     于是 "非 unified + 模型开关" 那一支恒假 → do_fused_qk_norm_rope 恒假
    #     → HCU 一律走块 2（逐段），与是否开 LS 无关。
    #   走块 1 的是：HIP 非 HCU（gfx95/gfx1250），或 CUDA + unified_kv 的配置。
    #
    #   ★ 一个容易混的点：块 1 里的"融合"与 PR 里说的"多流"是两件事。
    #     块 1 = 把 q_b/QK-norm/RoPE/写环 合成一个 kernel（算子融合）；
    #     多流 = 把 KV 写/压缩器放到旁路流与 Q 投影并行（调度重叠）。
    #     HCU 两者都拿不到：use_fused_qk_norm_rope 在 HCU 上恒 False
    #     （定义里 `_is_hip and not _is_hcu`），所以 HCU 走逐段。
    def _forward_prepare(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
        q_rope_out: Optional[torch.Tensor] = None,
        k_nope_out: Optional[torch.Tensor] = None,
        k_rope_out: Optional[torch.Tensor] = None,
        overlap_layer_split_prefetch: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # ==================================================================
        # 【CP + LayerSplit 下，四类 KV 谁写、谁存、读要不要通信】
        #
        #   前提：attn_cp_size=8 且 --enable-cp-cache-layer-split（PD 分离的 prefill 侧）。
        #   LS 的分片单位是【连续层区间】，不是 layer_id % cp_size：
        #     base = N // cp_size, rem = N % cp_size，前 rem 个 rank 各多分 1 层
        #     （mem_cache/cp_cache_layer_split/utils.py:37-49；
        #       设计说明 deepseek_v4_layout.py:41-66）
        #
        #   ① SWA KV（swa_k）
        #      写：owner-only —— 5 个写入口都先判 _owns_swa_layer_id(layer_id)，
        #          非 owner 直接 return（cp_cache_layer_split/deepseek_v4_pool.py:1417/1427/1439/1450/1466）。
        #          所以本函数照常产出 kv、backend 照常调 store_cache，靠池里 early-return 兜住。
        #      读：要两轮通信 —— ① 页集合并集 all-reduce（staging.py:48-58）
        #                          ② owner 紧凑拷贝进 staging + pynccl.broadcast（pool.py:619-648）
        #      存：只有 owner 持久保存；其它 rank 只有 staging 临时副本。
        #
        #   ② C1（ratio=1 层的压缩 KV）
        #      写：owner-only，但 owner 取的是【源层的 owner】而不是本层层号：
        #          _owns_core_layer_id(L) → _is_layer_owned(source_layer_of(L))（pool.py:485-489）
        #          非 owner 的 get_extra_key_buffer_for_write 返回 None（pool.py:1500-1510），
        #          set_extra_key_buffer 直接 return（pool.py:1542-1556）。
        #      读：必须广播（prefetch_low_ratio_extra_layer，pool.py:1114-1263 → :1222-1234）。
        #      注意：非 owner 仍然要算 latent / 写 index-K / 写压缩状态 —— 省的是 KV 本身，不是计算。
        #
        #   ③ C2（ratio=2，成对池化后的 KV）
        #      写：池化结果与 C1 同一套 owner 规则（ratio-2 源层的 owner）。
        #      特例：配对用的 pending 状态（kv/score 环）在【每个 rank 都全量分配】，
        #            因为每个 rank 都要用全局行建一份复制的 FP4 indexer cache
        #            （pool.py:262-266 的注释 + 使用点 deepseek_v4_backend.py:5236-5258）。
        #            即：配对/池化每 rank 各算一遍，只有落盘结果 owner-only。
        #      读：同样走广播（ratio 2 走各层重算，不启用 reuse_full_read，见 pool.py:1247-1254）。
        #
        #   ④ indexer 的 index-K
        #      写：每个 rank 全量副本 —— _owns_indexer_kv_layer_id 对 ratio 1/2 恒 True
        #          （pool.py:494-497），读写直接回落基类，没有任何 owner 判断
        #          （set_index_k_scale_buffer pool.py:1586-1589）。
        #      读：纯本地，零集合通信（V4.1 的 ratio 1/2 不走 LS 分片；
        #          只有 ratio∈{4,128} 的 V4 Pro 路径才把 index-K 也切层，
        #          那条路才需要 prefetch_index_k_layer → staging 广播）。
        #      存：所有 rank 都存同一份（按源层号索引，L20..L39 共享 buffer）。
        #
        #   一句话对照：
        #     SWA / C1 / C2 的 KV   → owner 存，读时广播（省显存）
        #     C2 的配对状态、index-K → 每 rank 全量存（不需要通信，也别去优化成 owner）
        #     CP 不省 KV；省显存靠 LS，CP 省的是 indexer 的打分行数。
        # ==================================================================
        # ── 入参：x 是子层输入 [T, H]；x_quant 是上游已量化好的副本（可省一次量化）
        x_linear = x_quant if x_quant is not None else x
        # ── q_a：先压到 q_lora_rank（V4 的 MLA 低秩投影）
        #   fuse_wqa_wkv 时 wq_a 与 wkv 合成一个 GEMM，一次出两样：
        #     前 q_lora_rank 列 = q_lora，其余列 = kv（后面块 1/块 2 直接切）
        #   否则两次独立投影，qkv_a 置 None（后面按 kv is None 走另一支取 KV）
        #
        # ==================================================================
        # 数学：MLA 的两条低秩投影，以及"融合"到底是什么
        # ==================================================================
        #   记号：x ∈ R^{T×d}（d = hidden = 5120）
        #         r = q_lora_rank（Q 的低秩维）
        #         h = head_dim = qk_nope_head_dim + qk_rope_head_dim
        #                      = 512 + 64 = 576   （压缩 KV 的宽度：c_KV 512 + k_pe 64）
        #
        #   ① 不融合：两个独立矩阵、两次 GEMM
        #        q_a = x · W_aq^T          W_aq ∈ R^{r×d}
        #        kv  = x · W_akv^T         W_akv ∈ R^{h×d}
        #
        #   ② 融合：把两个权重【竖着拼】成一个矩阵，一次 GEMM
        #        W_fused = [ W_aq ; W_akv ] ∈ R^{(r+h)×d}
        #        x · W_fused^T = [ x·W_aq^T | x·W_akv^T ] = [ q_a | kv ]
        #      ★ 数学上完全等价（分块矩阵乘法），拼接发生在【权重侧】，
        #        是离线做的，forward 里看不出差别 —— 只少一次启动、少读一遍 x。
        #
        #   ③ 下游各自怎么用（形状串起来，以 V4.1 Flash 的 r=1280 为例）
        #        qkv_a         [T, 1280+576=1856]
        #        ├─ q_lora     [T, 1280]  = qkv_a[:, :1280]
        #        │    → q_norm(1280) → 可选 fp8 量化 → wq_b
        #        │    → q        [T, n_heads*576] → view [T, n_heads, 576]
        #        └─ kv         [T, 576]   = qkv_a[:, 1280:]
        #             → kv_norm(576) → 拆 [T,512] 的 c_KV 与 [T,64] 的 k_pe
        #             （MLA：V 复用 c_KV，不单独投影；num_key_value_heads == 1）
        #
        #   ④ 收益
        #        · 少一次 kernel 启动；
        #        · x [T, d] bf16 只读一遍（两次 GEMM 各读一遍）：
        #            T=8192 时 x ≈ 84 MB/层，40 层 ≈ 3.4 GB，按 3 TB/s ≈ 1 ms；
        #        · 一次 GEMM 的 N=1856（vs 1280 / 576 两次），权重加载更连续。
        #
        #   ⑤ 代价（★ 这条最影响读代码）
        #        融合后 kv 是 qkv_a 的【非连续切片】：stride = 1856，
        #        而写 KV cache / all-gather / 压缩器都要求连续布局
        #        → 后面到处出现的 kv.contiguous() 就是为它付的账。
        #        不融合时 kv 是独立张量，本来就连续，不需要这次拷贝。
        #
        #   ⑥ 开关
        #        SGLANG_OPT_FUSE_WQA_WKV 默认 True；构造参数 fuse_wqa_wkv
        #        可逐层覆盖（见 MQALayer.__init__ 里 `fuse:` 的判定，
        #        融合建 self.wqkv_a，否则建 self.wq_a + self.wkv）。
        if self.fuse_wqa_wkv:
            # 一次 GEMM 出 [T, r+h]，这里只取前 r 列作 q_lora
            qkv_a, _ = self.wqkv_a(x_linear)
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            # 独立投影：q_lora 自己算；kv 留到后面 wkv(x) 再算，
            # 所以这里把 qkv_a 置 None，块 1/块 2 会走 `kv, _ = self.wkv(...)` 那一支
            q_lora, _ = self.wq_a(x_linear)
            qkv_a = None

        # ── 两个"这批是不是 CP"的判定，注意二者不同源：
        #   use_cp         ：本批真的在做 CP（HCU 走 legacy DSA CP，非 HCU 走策略 CP）
        #   layer_split_cp ：池是 LS 池 + 本批是 CP extend（= 要做跨 rank 借 KV）
        # HCU shards inputs through legacy DSA CP, not the generic CP strategy.
        use_cp = (
            dsa_use_prefill_cp(forward_batch)
            if _is_hcu
            else is_cp_active(forward_batch)
        )
        layer_split_cp = (
            is_cp_cache_layer_split_deepseek_v4_pool(get_token_to_kv_pool())
            and forward_batch.forward_mode.is_context_parallel_extend()
        )
        # kv 的类型声明放这里：它在两条主路径里分别被赋成"待写"或 None
        kv: Optional[torch.Tensor]

        from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
            is_unified_kv_fp8,
            is_unified_kv_triton,
        )

        # ── 三个"形态"开关，后面所有分支都由它们组合出来：
        #   unified   ：是否走 unified_kv 池布局（env 默认关 → 典型 HCU 部署为 False）
        #   fp8_2buff ：池是否 fp8 双缓冲（要求 unified + env + gfx95）
        #   is_decode ：decode 或 idle（idle 指 DP-attention 里的空 rank）
        unified = is_unified_kv_triton()
        fp8_2buff = is_unified_kv_fp8()
        is_decode = forward_batch.forward_mode.is_decode_or_idle()
        # The kernel is token-indexed (q, kv and positions are all length M), so
        # a verify batch carrying several draft tokens per request is a shape it
        # already handles. Only the cache store differs between decode and
        # verify, and under fp8 that store takes the packed pair instead of bf16.
        fuse_verify = (
            envs.SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY.get()
            and forward_batch.forward_mode.is_target_verify()
        )
        # fp8 verify packs like prefill but keeps verify's store timing: the pair
        # lands in the caller's buffers and the backend writes the ring off the
        # per-token slot map before attention. Keyed off those buffers the same
        # way fuse_prefill is, so the two arms cannot disagree about the layout.
        fuse_verify_fp8 = (
            fuse_verify
            and unified
            and fp8_2buff
            and k_nope_out is not None
            and k_rope_out is not None
        )
        # Prefill under fp8 goes through the same fused store: the 2-source
        # kernel reads this chunk as its extend region in the pool's packed form,
        # and the ring write after attention reuses those same rows, so they are
        # materialised once here rather than quantized on both sides. Keyed off
        # the caller's buffers the way q_rope_out keys the packed Q, so the two
        # cannot disagree about the layout; both halves are required because the
        # nope one leaves on the kv slot and a missing one would read as "the
        # fused store did not run". Verify packs the same way but is its own arm
        # above: it stores before attention, not after.
        fuse_prefill = (
            unified
            and fp8_2buff
            and k_nope_out is not None
            and k_rope_out is not None
            and not is_decode
            and not forward_batch.forward_mode.is_target_verify()
        )
        # ── 最终开关：走"融合"（块 1）还是"逐段"（块 2）。两个大前提：
        #   ① not layer_split_cp
        #        LS 下要借别的 rank 的 KV，融合 kernel 的"就地写本 rank 槽位"
        #        语义不成立（写谁、写到哪都要靠 staging 决定）→ 必须先逐段
        #        ★ is_context_parallel_extend() 名字有迷惑性：它对 EXTEND / MIXED
        #          都返回 True（不只是 CP v2 的批），所以"LS 池 + 任意 prefill"
        #          就已命中这条，不需要真跑在 CP 下。
        #   ② 二选一：
        #      unified   → decode / verify / prefill 三种融合 arm 任一可用即可
        #      非 unified → 看模型开关 self.use_fused_qk_norm_rope
        #        ★ 该开关在 HCU 上恒 False（`_is_hip and not _is_hcu`），
        #          所以 HCU 这一支恒假 → HCU 一律走块 2，与 LS 无关。
        #          走块 1 的是 HIP 非 HCU / CUDA+unified_kv 的配置。
        do_fused_qk_norm_rope = not layer_split_cp and (
            (unified and (is_decode or fuse_verify or fuse_prefill))
            or (not unified and self.use_fused_qk_norm_rope)
        )

        # 【块 1】融合路径：一次 kernel 完成 QKV 投影 + QK-norm + RoPE + 写 KV 池。
        #   ★ HCU 走不到这里（use_fused_qk_norm_rope 在 HCU 上恒 False，
        #     且开了 LS 时 layer_split_cp 也会短路）。这条是给 HIP 非 HCU
        #     （gfx95/gfx1250）或 CUDA+unified_kv 的配置用的。
        #   写入在 kernel 内部完成，所以返回的 kv=None。
        #   里面再按平台/量化形态分几个 arm（gfx95 / gfx1250 / unified），彼此只在
        #   buffer 布局上有差别，语义一致。
        if do_fused_qk_norm_rope:
            if _is_gfx95_supported or _is_gfx1250_supported:
                q_for_wqb, q_lora = _fused_rmsnorm_fp8_quant(
                    q_lora,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                )
                q, _ = self.wq_b(q_for_wqb)
            else:
                q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
                q, _ = self.wq_b(q_for_wqb)

            kv = (
                qkv_a[..., self.q_lora_rank :]
                if qkv_a is not None
                else self.wkv(x_linear)[0]
            )

            token_to_kv_pool = get_token_to_kv_pool()
            swa_rope_cache = None
            # ── 下面 4 个 arm 只决定两件事（语义都是同一个 kernel 调用）：
            #      · kernel 要不要【自己写环】（swa_cache/swa_loc 是否为 None）
            #      · 写到哪、按什么行格式写（swa_page_size / bf16_store / fp8_2buff）
            #   组合表：
            #     unified + verify   → 不写环，只做 norm+RoPE，kv 交回 backend 写
            #                          （因果掩码靠 backend 的 per-token index 流）
            #     unified + prefill  → 不写环（本 chunk 是 extend 区，环由 backend 事后写）
            #     unified + decode   → 写 unified 环（swa_loc 由 backend 每 forward 算一次）
            #     非 unified         → 写普通 SWA 缓冲；CP 时本 rank 只有局部行，
            #                          必须先 all-gather 成全局序才能落到全局槽位
            if unified and fuse_verify:
                # Target-verify runs through the unified_kv decode path. The
                # backend writes the current chunk's KV into the ring *before*
                # attention (save_kv_cache=True -> store_swa_into_unified ahead
                # of runtime.decode), and per-token causal index streams -- built
                # once per step in the backend metadata -- keep each draft query
                # attending only to positions up to itself. Causal masking among
                # the draft tokens comes from those index streams, not from store
                # timing. So this path skips only the fused kernel's *own* store
                # and returns kv, letting that existing causally-indexed backend
                # store run unchanged; we fuse just the norm+RoPE. swa_loc is not
                # computed -- it only addresses the kernel store this path drops.
                #
                # kv is a strided slice of qkv_a and the ring store requires a
                # contiguous buffer, so materialise it before the kernel norms
                # it in place. The unfused path pays the same copy inside
                # _compute_kv_bf16.
                #
                # Under fp8 the kernel writes the packed pair to the caller's
                # buffers rather than norming kv in place, and the same backend
                # store takes that pair -- only the row format changes.
                kv = kv.contiguous()
                swa_cache, swa_loc = None, None
                swa_page_size, bf16_store = 1, not fuse_verify_fp8
            elif unified and fuse_prefill:
                # No pools, so the kernel norms + RoPEs + packs and writes no
                # ring row. It must not: those rows are this fwd's extend region
                # and the prefix pool has to stay as attention expects to find
                # it. The backend stores them after attention from the pair.
                swa_cache, swa_loc = None, None
                swa_page_size, bf16_store = 1, False
                # kv stays the strided slice of qkv_a. Under fp8 the kernel only
                # reads it -- the packed pair goes to k_nope_out/k_rope_out, it
                # does not norm in place -- and it takes the row stride as an
                # argument, so materialising it was a copy on every fp8 layer.
            elif unified:
                swa_cache = token_to_kv_pool.get_unified_kv(self.layer_id)
                # swa_loc is layer-independent; computed once per forward by the
                # backend and cached on the metadata (read here by every layer).
                swa_loc = attn_backend.get_unified_swa_loc(forward_batch)
                swa_page_size, bf16_store = 1, not fp8_2buff
                if fp8_2buff:
                    swa_rope_cache = token_to_kv_pool.get_unified_kv_rope(self.layer_id)
                    # kv stays the strided slice of qkv_a -- the group-quant
                    # kernel takes the row stride as an argument.
            else:
                swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch)
                swa_cache = token_to_kv_pool.get_swa_raw_buffer(self.layer_id)
                swa_page_size, bf16_store = (
                    token_to_kv_pool.swa_page_size,
                    False,
                )
                if use_cp:
                    # Local fused KV must be gathered before writing global slots.
                    swa_cache, swa_loc = None, None

            from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (
                fused_qk_norm_rope_swa_store,
            )

            q = fused_qk_norm_rope_swa_store(
                q=q,
                kv=kv,
                q_norm_weight=None,
                kv_norm_weight=self.kv_norm.weight,
                q_rms_eps=self.eps,
                kv_rms_eps=self.eps,
                rope_head_dim=self.qk_rope_head_dim,
                cos_cache=self.cos_cache,
                sin_cache=self.sin_cache,
                positions=positions,
                swa_cache=swa_cache,
                swa_loc=swa_loc,
                swa_page_size=swa_page_size,
                q_out=q_out,
                dtype=x.dtype,
                bf16_store=bf16_store,
                fp8_2buff=fp8_2buff,
                swa_rope_cache=swa_rope_cache,
                k_nope_out=k_nope_out if (fuse_prefill or fuse_verify_fp8) else None,
                k_rope_out=k_rope_out if (fuse_prefill or fuse_verify_fp8) else None,
                q_rope_out=q_rope_out,
            )
            # On the verify path the kernel normed + RoPE'd kv in place and wrote
            # nothing, so hand it back: the caller feeds it to attention as the
            # current chunk (attn_k = kv) and save_kv_cache = kv is not None lets
            # the backend do its normal causally-indexed store into the ring
            # before the decode kernel runs -- exactly as the unfused path did.
            # ── 出口三选一：决定 kv 是否为 None（= 谁负责写 KV）
            if unified and (fuse_prefill or fuse_verify_fp8):
                # The packed nope half rides out on the kv slot -- attention
                # takes it as attn_k and save_kv_cache stays on so the backend
                # does the ring write. Its rope half went to the caller's buffer,
                # which has no second return slot here. Prefill's write lands
                # after attention, verify's before it; both read this pair.
                # ↑ 打包后的 nope 半借 kv 槽位带出去，rope 半在调用方缓冲里；
                #   于是 kv 非 None → 调用方保持 save_kv_cache=True，
                #   backend 按自己的时序把这一对写进环（prefill 在 attention 之后、
                #   verify 在之前）。这里只有"一个返回槽"，所以只带 nope 半。
                kv = k_nope_out
            elif not unified and use_cp:
                # 非 unified + CP：本 rank 只握有局部行，
                # 必须先 all-gather 回全局序，再让 backend 写（每 rank 各写一份）
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                attn_backend.store_cache(
                    layer_id=self.layer_id,
                    swa_k=kv,
                    forward_batch=forward_batch,
                )
            elif not (unified and fuse_verify):
                # 其余情形 kernel 自己已经把环写完（swa_cache/swa_loc 都非 None）
                # → 返回 None，告诉 backend"别再写一遍"
                kv = None
            # 注：unified + verify（非 fp8）时三支都不进，kv 保持"待写"状态，
            #     正是把"norm+RoPE 已做、环还没写"这件事交给 backend
        elif _is_npu:
            q_lora = self.q_norm(q_lora)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            q = torch_npu.npu_rms_norm(q, self.q_rms_norm_ones, self.eps)[0]

            if qkv_a is not None:
                kv = qkv_a[..., self.q_lora_rank :]
            else:
                kv, _ = self.wkv(x)
            kv = self.kv_norm(kv)

            cos4, sin4 = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                kv.unsqueeze(1),
                cos4,
                sin4,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            kv_for_cache = kv
            if use_cp:
                kv_for_cache = cp_gather_full_sequence_states(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv_for_cache,
                forward_batch=forward_batch,
            )
            kv = None
            if q_out is not None:
                q_out.copy_(q)
        # 【块 2】非融合路径：逐段做投影 / norm / RoPE，KV 可能留给 backend 在
        #   attention 时统一写（此时返回值 kv 非 None）。
        else:
            # ==============================================================
            # 【块 2】对应的公式：Q 侧的【上投影 / decompression】
            # ==============================================================
            #   块 1/块 2 之前已经算完的是【下投影】（VAE 式的低秩压缩）：
            #       q_a = x · W_aq^T     W_aq ∈ R^{r×d},  r = q_lora_rank = 1280
            #   这里开始把它【展开】回 per-head 空间：
            #
            #   ① norm（作用在 rank 维 r 上，per token）
            #        q̃_a = RMSNorm_{γ_q}(q_a) = q_a / sqrt(mean(q_a²)+ε) ⊙ γ_q
            #      代码：self.q_norm = RMSNorm(q_lora_rank) → _normalize_q_lora
            #      返回两个值：
            #        q_lora     = bf16 的 q̃_a  ← 给 indexer 打分用（要原始精度）
            #        q_for_wqb  = 量化后的 q̃_a ← 给 wq_b 的 GEMM 用（fp8/int8）
            #      ★ 为什么要两份：indexer 要 bf16 的隐藏态算相似度，
            #        而 wq_b 是量化 GEMM，吃的是 fp8/int8 操作数。
            #        HCU 上这两件事在同一个 launch 里做
            #        （rms_norm_fp8_operand / rms_norm_int8_operand）。
            #
            #   ② 上投影（这就是 W_b，与下投影不是同一个矩阵）
            #        q = q_for_wqb · W_b^T   W_b ∈ R^{(n_h·h)×r},  h = 576
            #        q → view [T, n_h, h]    每头 576 = q_nope 512 + q_pe 64
            #
            #   ③ RoPE（只作用在最后 qk_rope_head_dim = 64 维）
            #        q[:, :, -64:] ← RoPE(q[:, :, -64:], positions)
            #      若 self.q_head_norm：每 head 先做 RMSNorm(576) 再 RoPE
            #        （fused_q_norm_rope 一个 kernel 做完）
            #
            #   ★ 注意：KV 侧【没有】上投影。MLA 的压缩 KV 本身就是最终表示：
            #        kv [T, 576] = [ c_KV 512 | k_pe 64 ]
            #        · K 的 nope 部分 ≡ c_KV，不展开
            #        · V ≡ c_KV（同一份；num_key_value_heads == 1）
            #        · 只有 k_pe 那 64 维要 RoPE
            #      所以 _compute_kv_to_cache 里只有
            #        rmsnorm(576) + RoPE(最后 64 维) + 写 cache，矩阵乘一步都没有。
            #      真正的 W_UK / W_UV "上投影"被【吸收】进 attention/输出投影，
            #      不在模型层出现 —— 这是 MLA 的全部意义：cache 只存 576 维，
            #      而 Q 每层都要展开（不缓存，展开无存储代价）。
            #
            # ── 先做 q 的 norm（q_norm + 可选量化），q_b 投影分三种走法 ──
            q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
            if _is_hip and not _is_hcu:
                # gfx95 一类：把 q_b 投影、q norm、RoPE 交给 HIP 专用融合实现，
                # 它内部自己决定要不要单独出 RoPE 结果（fuse_q_rope）
                q, q_lora, fuse_q_rope = _hip.compute_q_b(
                    self, q_lora, q_for_wqb, positions, q_out, unified, use_cp
                )
            elif not overlap_layer_split_prefetch:
                # 常规位置：这里就把 q_b 算完
                q = self._compute_q_b(q_for_wqb, positions, q_out)
                fuse_q_rope = False
            # ★ overlap_layer_split_prefetch 为真时，q_b【故意不在这里算】：
            #   留到本函数末尾"先发起 LS 预取，再算 q_b"，用它的时间盖住集合通信。

            # ── 接着决定"KV 谁来写"，4 个子分支 ────────────────────────
            if unified:
                # unified_kv prefill: keep bf16 kv; the backend writes
                # the ring AFTER attention (2-source path).
                # ↑ 双源 kernel 把本 chunk 当 extend 区读，环由 backend 在
                #   attention 之后写，所以这里只产出 bf16 kv 并带出去
                kv = self._compute_kv_bf16(x_linear, positions, qkv_a=qkv_a)
                if use_cp:
                    # 2-source attention reads the whole logical chunk.
                    # ↑ CP 下本 rank 只有局部行，而 kernel 要读"整个逻辑 chunk"，
                    #   所以先物化成全局序
                    kv = cp_materialize_global_token_order(
                        kv.contiguous(),
                        forward_batch,
                        torch.cuda.current_stream(),
                    )
            elif use_cp and not self.is_dsv41:
                # 非 V4.1 + CP：先 bf16 物化再 all-gather，然后 backend 写
                kv = self._compute_kv_bf16(x_linear, positions, qkv_a=qkv_a)
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                attn_backend.store_cache(
                    layer_id=self.layer_id,
                    swa_k=kv,
                    forward_batch=forward_batch,
                )
            elif use_cp:
                # every rank writes the whole chunk's window KV with the fused fp32 store
                # ↑ V4.1 + CP：不物化 bf16 中间态，直接走 fused fp32 store
                #   （norm + RoPE + 写 SWA 缓冲一步完成），所以先把 kv 切出来：
                # ★ 这两支是同一个公式的两面（fuse_wqa_wkv 开/关）：
                #     kv = x_linear · W_akv^T        W_akv ∈ R^{576×d}
                #   融合支：kv 是 [T, 1856] 输出的【后 576 列】切片
                #   非融合：一次独立 GEMM 直接得 [T, 576]
                #
                #   四个维度对照：
                #                     qkv_a[..., r:]        wkv(x_linear)
                #     stride          (1856, 1) 非连续      (576, 1) 连续
                #     是否视图        是（钉住整个 1856 缓冲） 否（独立内存）
                #     GEMM 次数       已含在融合的那 1 次里    另算 1 次
                #     额外拷贝         需要（见下面 contiguous） 不需要
                #
                #   ★ 因此紧跟的 kv.contiguous() 在两支里效果不同：
                #       融合支 → 真的拷贝 T×576×2B（T=8192 时 ≈ 9 MB/层）
                #       非融合 → **no-op**（contiguous() 对已连续张量直接返回自身）
                #     换言之，那行 contiguous 是为融合支写的，wkv 支上纯属多余
                #     （只多一次 dispatch，微秒级，无害）。
                #
                #   ★ 为什么这里不能复用 _compute_kv_bf16：
                #     那个函数会顺手做 norm + RoPE（用【本地】positions），
                #     而本支要求 gather 之后再用【全局】positions 做，
                #     所以这里必须先拿到"裸"的 kv。
                #
                #   ★ 用 x_linear 而不是 x：与 wq_a/wqkv_a 保持一致，
                #     保证融合/非融合两支吃同一个（可能已量化的）输入。
                if qkv_a is not None:
                    kv = qkv_a[..., self.q_lora_rank :]
                else:
                    kv, _ = self.wkv(x_linear)
                # CP 下每个 rank 都只算局部行，但【每个 rank 都要写整段窗口 KV】
                # （各自维护一份完整副本）→ 先 all-gather 回全局序
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                # ── 位置也要用【全局】的：有了全序列才能算正确的 RoPE 相位 ──
                #   RoPE 是 q·e^{iθ·pos}，pos 错了相位就错；这里要处理的是
                #   【全局行序】的 kv，所以必须配全局位置。
                #
                #   两个来源，优先 tail：
                #     tail.pos_global       尾段模式下"每请求最后 128 行"的绝对位置，
                #                           已按尾段行序排好（与 kv 的行序一致）
                #     forward_batch.positions 普通模式；但它的行数是【整批】的，
                #                           而 kv 可能少几行（尾部 padding 被 gather 掉）
                #                           → 用 [: kv.shape[0]] 截齐
                #   ★ 尾段时为什么不能用 forward_batch.positions：
                #     尾段的行是"每请求最后 t 行"，行序与整批布局不同，
                #     直接切前 N 行会拿到别的请求的位置。
                tail = attn_backend.forward_metadata.late_layer_tail
                global_positions = (
                    tail.pos_global
                    if tail is not None
                    else forward_batch.positions[: kv.shape[0]]
                )
                # ── 核心：一个 kernel 完成「norm + RoPE + 写 SWA 环」──────────
                #   写入内容（MLA 惯例：cache 存的是【已 norm、已 RoPE】的形态）：
                #     kv[0:512]  ← RMSNorm_{γ}(kv)[0:512]           ← c_KV，K-nope 与 V 共用
                #     kv[512:576]← RoPE(RMSNorm_{γ}(kv)[512:576])   ← k_pe，只有这 64 维转
                #   所以 attention 读 cache 时不需要再做 norm/RoPE。
                #
                #   参数逐个：
                #     layer_id   全局层号；池内部会再映射成 _swa_local_layer_id
                #                （PP / LayerSplit 分片后的本地层号）
                #     swa_loc    目标槽位，来自 get_swa_out_cache_loc。
                #                ★ 它才是"global kv 落到哪"的答案：
                #                  长度 = kv 行数，第 i 项 = 第 i 行该写进哪个槽，
                #                  槽位属于【SWA 池】（不是 full 池）。
                #                  行↔槽必须 1:1 对齐 —— 这正是"先 gather 成
                #                  全局序"的原因：gather 前第 i 行的 token
                #                  与 swa_loc[i] 指的 token 不是同一个。
                #                三分支：
                #                  ① request_window 模式 → 环形缓冲的 write_loc
                #                     （请求私有 ring 行号，不属 full 池，不翻译）
                #                  ② 尾段 → late_layer_tail.swa_out_cache_loc
                #                     （只覆盖尾行，长度与整批 out_cache_loc 不同）
                #                  ③ 普通 → core.swa_out_cache_loc（本 forward 预先
                #                     翻译并缓存）或现场 translate_loc_from_full_to_swa
                #     kv_weight  kv_norm 的 γ（.data 避开 autograd 记账）
                #     eps        RMSNorm 的 ε
                #     freqs_cis  RoPE 的 cos/sin 表（按位置索引）
                #     positions  ← 上面算的【全局】位置
                #
                #   三种实现由池格式决定（set_swa_key_buffer_radix_fused_norm_rope）：
                #     uniform_fp8        → fused_k_norm_rope_uniform_fp8
                #     HCU bf16 attn KV   → fused_norm_rope_inplace_triton + set_key_buffer_fused
                #                          （再 e4m3 cast，per-tensor scale 1.0）
                #     其他（FlashMLA）    → fused_k_norm_rope_flashmla（还能顺带做 Q 的 RoPE）
                #
                #   ★ LayerSplit 特例：池子类里第一句就是
                #       if not self._owns_swa_layer_id(layer_id): return
                #     即【非 owner 的 rank 根本不做这一步】——注意 all-gather 仍然
                #     是全员参与（集合通信），只是它拿到的结果被丢弃。
                get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(
                    layer_id=self.layer_id,
                    swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
                    kv=kv,
                    kv_weight=self.kv_norm.weight.data,
                    eps=self.eps,
                    freqs_cis=self.freqs_cis,
                    positions=global_positions,
                )
                # ── 交权：kv=None 表示"KV 已写完"
                #   调用方据此置 save_kv_cache=False，backend 跳过自己的 store_cache；
                #   attention 里则用 q 当 attn_k 占位（满足 k is v 断言，不会被读）。
                #
                # ★★★ 为什么这里只写 SWA KV？ ★★★
                #   因为模型的 KV 由【三份独立缓存】组成，各有各的生产者：
                #
                #     ① SWA / 窗口 KV（逐 token，576 维 = c_KV 512 + k_pe 64）
                #          ← 【就是这里写的】。wkv 产出的正是逐 token 的那 576 维，
                #            也正好是 SWA 注意力要读的东西。
                #            K-nope 与 V 共用 c_KV（num_key_value_heads == 1），
                #            所以一个 buffer 同时装 K 和 V（forward 里那句 k is v）。
                #
                #     ② 压缩 KV（C1/C2，池化到 seq/ratio 行）
                #          ← 由 compressor 写，见块 3 的 forward_low_ratio_sources；
                #            它吃的是 x（隐藏态）自己再做投影，不吃这里的 kv；
                #            而且只有 kv_source 层（2/8/14/20）写，其余层共享。
                #
                #     ③ index-K（检索键，fp4/bf16 打分用）
                #          ← 由 indexer 写，同样吃 x / q_lora，不吃这里的 kv；
                #            只有 index_source 层（2/8/14/20/24/28/32/36）建模块。
                #
                #   一句话：这里写的是"未压缩的逐 token 表示"，
                #   压缩表示与检索键都是【另外的池、另外的 kernel、另外的层】。
                #   如果这里把压缩 KV 也写了，会与 compressor 重复，
                #   且行数/布局都对不上（压缩域是 seq/ratio 行）。
                #
                #   注意：ratio 0 的层（L0/L1）也【只】需要这份 SWA KV ——
                #   它们没有 compressor/indexer，这也解释了为什么本支对
                #   compress_ratio 不做任何区分。
                kv = None
            else:
                # 最普通的一支（单卡 / 非 CP / 非 unified）：
                # norm + RoPE + 就地写 KV 全在池的 store 里完成，
                # 若 q_b 已顺带算过 RoPE（fuse_q_rope）就把 q 传进去复用
                self._compute_kv_to_cache(
                    x_linear,
                    positions,
                    forward_batch,
                    attn_backend,
                    qkv_a=qkv_a,
                    q_rope=q if fuse_q_rope else None,
                )
                kv = None

        del qkv_a

        # 【块 3】V4.1 的 C1/C2 source 层：压缩器与 indexer 在注意力之前跑（块 B）。
        #   两者共用入口 forward_low_ratio_sources，内部再按是否 CP 分流：
        #     · 压缩器：CP 下先 all-gather 成全序列再压缩，每 rank 各写一份完整状态
        #       （这是当前实现的取法，不是正确性要求：project 逐 token 线性，也可
        #         先本地投影再把未池化的 (kv, score) gather 成全序列 —— 但池化必须
        #         在 gather 之后，详见 backend 的 _forward_low_ratio_sources_cp）
        #     · indexer：只对本地 query 行打分，随 CP 摊薄
        #   图捕获且 backend 支持低压缩比图时走 BCG 版本。
        # 条件= ratio 是 1/2【且】本层至少有一个模块：
        #   Full 层两者都有；Reindex 层只有 indexer；Reuse 层两个都没有 → 整段跳过
        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
            # BCG 分支的取舍：图内已有 low_ratio_prefill_graph 时，
            # 说明这条链已经录进图里，不能再调 eager 版（否则图里图外两套顺序）
            if (
                forward_batch.forward_mode.is_extend()
                and is_in_breakable_cuda_graph()
                and not getattr(attn_backend, "low_ratio_prefill_graph", False)
            ):
                bcg_deepseek_v4_low_ratio_sources(self, x, q_lora, positions)
            else:
                # 统一入口：内部按是否 CP 分流
                #   压缩器 → CP 下先 all-gather 成全序列再压缩，每 rank 各写一份
                #            （当前实现；可改为 gather 未池化的 (kv, score)，见 backend）
                #   indexer → 只给本 rank 的 query 行打分（CP 下随行数摊薄）
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                )
        # 【块 3'】非 C1/C2 层（V4 Pro 的 C4/C128，或 ratio 0）：
        #   indexer 与 core compressor 分别调用；NPU 的 CP 需要额外的全元数据上下文。
        else:
            use_npu_cp_full_metadata = use_cp and _is_npu
            if self.indexer is not None:
                if use_npu_cp_full_metadata:
                    with attn_backend.use_dsv4_cp_full_metadata(forward_batch):
                        attn_backend.forward_indexer_compressor(
                            x,
                            forward_batch,
                            self.indexer.layer_id,
                            self.indexer.compressor,
                        )
                    self.indexer(
                        x=x,
                        q_lora=q_lora,
                        forward_batch=forward_batch,
                        attn_backend=attn_backend,
                        skip_compressor=True,
                    )
                else:
                    self.indexer(
                        x=x,
                        q_lora=q_lora,
                        forward_batch=forward_batch,
                        attn_backend=attn_backend,
                    )
            if self.compressor is not None:
                if use_npu_cp_full_metadata:
                    with attn_backend.use_dsv4_cp_full_metadata(forward_batch):
                        attn_backend.forward_core_compressor(
                            x,
                            forward_batch,
                            self.layer_id,
                            self.compressor,
                        )
                else:
                    attn_backend.forward_core_compressor(
                        x,
                        forward_batch,
                        self.layer_id,
                        self.compressor,
                    )

        if overlap_layer_split_prefetch:
            # Keep collective order unchanged. KV and indexer sources are ready;
            # Q projection only reads q_lora and can overlap the side-stream fetch.
            #
            # ★ LayerSplit 的"发起"点。放在这里而不是 attention 之前，是为了
            #   让 旁路流上的取数 与 主流上的 Q 投影 重叠。
            #   集合通信顺序必须所有 rank 一致：两个 prefetch 的次序不能变。
            #
            #   prefetch_swa_layer     → 借"本层 SWA"（owner = 拥有该层的 rank）
            #   prefetch_low_ratio_extra_layer → 借"C1/C2 压缩 KV"
            #                          （owner = 拥有 source 层的 rank，晚层共享 L20）
            #
            #   两者内部都会先算页集合并集（第 1 轮），再拷贝广播（第 2 轮）；
            #   静态选页只影响第 1 轮里"如何取出页号"这一步。
            # ── pool 的实际类型（这个分支里是确定的）──────────────────────
            #   get_token_to_kv_pool() → get_attn_backend().token_to_kv_pool
            #   构造处（kv_cache_configurator.py:1737/1750）：
            #     pool_cls = DeepSeekV4TokenToKVPool
            #     if parallel.enable_cp_cache_layer_split and not is_draft_worker:
            #         pool_cls = CpCacheLayerSplitDeepSeekV4TokenToKVPool   ← LS
            #   ★ 能进本分支，说明 layer_split_prefill 为真，而它要求
            #       is_cp_cache_layer_split_deepseek_v4_pool(pool)
            #       = isinstance(pool, CpCacheLayerSplitDeepSeekV4TokenToKVPool)
            #     所以【这里 pool 必然是 LS 子类】，不可能是基类。
            #     （基类只在"没开 LS"或"DSpark draft worker"时出现，
            #      而 is_draft_worker 侧根本不会有 LS 的预取）
            #
            #   LS 子类 ≈ 基类 + 两个改写的维度：
            #     · 只为 owned 的连续层分配 buffer（约 1/stage 层数）
            #     · 读非 owned 层时把 staging 当"伪 buffer"（get_*_buffer 内部重映射）
            #   内部子池两者同构：
            #     pool.swa_kv_pool      : DeepSeekV4SingleKVPool
            #                             （若池是 uniform fp8 → DeepSeekV4UniformFP8KVPool）
            #     pool.kv_pools[ratio]  : dict[int, Optional[DeepSeekV4SingleKVPool]]
            #                             V4.1 只有 {1, 2} 两个家族
            #     indexer 的 K          : 单独 buffer，按 rank 复制（不参与层分片）
            pool = get_token_to_kv_pool()
            # 【先发起】两个预取：调用次序固定（先 swa 后 extra），
            #   且所有 rank 同序 —— 它们是集合通信，不能有人跳过
            #
            # ==============================================================
            # ① maybe_prefetch_cp_kv_swa（helpers :41）
            #      借「本层 SWA 窗口 KV」→ pool.prefetch_swa_layer(...)
            #      · 读集合（哪些页）：core.swa_page_indices
            #      · 读 token 数（静态选页要用它算上界）三选一：
            #          a. 有 sparse_prefill_cache → cache.swa_token_ids（精确行号）
            #          b. 无 cache + 尾段 → Σ tail.extend_seq_lens_cpu
            #             （replay 的 floor 已排除每请求 tail 之前的 SWA 历史）
            #          c. 无 cache 且非尾段 → Σ min(seq, extend + window - 1)
            #             （多算 extend 之前那 SWA_WINDOW-1 个历史 token；
            #               首个 sparse attention 建 cache 之前只能这么保守估）
            #      · 两轮：active_pages_for_indices（选页并集）→ _compact_broadcast_for_read
            #
            # ② maybe_prefetch_cp_kv_extra（helpers :80）
            #      借「C1/C2 压缩 KV」→ pool.prefetch_low_ratio_extra_layer(...)
            #      · 只对 compression_ratios[layer] ∈ {1,2}；ratio 0 层直接跳过
            #      · 读集合：core.sparse_page_indices(ratio)（indexer 选中的块）
            #      · 读 token 数：
            #          a. 有 cache → cache.ensure_compressed(ratio, ...).flat_token_ids
            #             ★ 注释原话：workspace 会先把【所有】压缩位置反量化再 TopK 选行，
            #               所以只广播 TopK 页是不安全的 → 必须按完整压缩域取行
            #          b. 无 cache + 尾段 → Σ ceil(seq_len / ratio)
            #             （尾段 query 可能选中任一整段历史里的键，只能按上界取并集）
            #      · cache_full_read：ratio==1 且开 SGLANG_OPT_FLASHMLA_SPARSE_PREFILL
            #        且 min(extend) ≥ cp_size 时为真 —— 此时每个 rank 都会先建
            #        full-history gather，所以要整段读（tail 元数据之后可能丢 cache，
            #        但 KV 数据不丢）
            #
            # 两者内部都是同一套两轮协议；C2 的静态选页只影响"第 1 轮怎么取页号"。
            # ==============================================================
            maybe_prefetch_cp_kv_swa(pool, self.layer_id, forward_batch)
            maybe_prefetch_cp_kv_extra(pool, self.layer_id, forward_batch)
            # 【再算 q_b】这就是被挪过来的那段计算，用来盖住上面两轮的通信时间。
            #   注意它和上面非 overlap 分支里那句是同一个调用，只是位置不同：
            #   这里晚了，但正是这个"晚"腾出了重叠窗口。
            q = self._compute_q_b(q_for_wqb, positions, q_out)

        # ── 返回 (q, kv)，kv 是"谁还没写 KV"的语义开关：
        #     kv 非 None → 本函数没写（或只写了半套），attention backend 负责写
        #                  调用方据此置 save_kv_cache=True，并把 kv 当 attn_k
        #     kv is None → 环已经写完，backend 跳过自己的 store_cache
        return q, kv

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        x_quant: Optional[torch.Tensor] = None,
        defer_all_reduce: bool = False,
    ) -> Union[torch.Tensor, mhc.AttnOutput]:
        # ==================================================================
        # MQALayer.forward —— 单层注意力（V4.1 Flash 的注意力 + KV 读写）
        #
        # 阶段（按执行顺序）：
        #   ① _forward_prepare：QKV 投影 / RoPE / 写 KV
        #         · ratio 1/2 的 source 层在这里跑压缩器（写 C1/C2）
        #         · LayerSplit 的"预取"也在这里发起（overlap 模式下）
        #   ② [仅 LayerSplit] 等预取完成，或确认本层 owned 直接读本地
        #   ③ attention：从 KV 池读 K/V 并计算
        #   ④ 输出投影 + all-reduce
        #
        # LayerSplit 介入点只有两处：① 末尾的 prefetch、② 的 wait。
        # 其余代码对 LS 完全透明 —— 因为池的 get_*_buffer 会在内部把
        # "非 owned 层"翻译成 staging buffer。
        #
        # DSpark 介入点：输出会额外产出 draft 需要的 hidden（见模型层捕获）。
        # ==================================================================
        # 【块 0】本层是否走 LayerSplit 路径：池是 LS 池 且 当前是 CP extend。
        #   为真 → 后面会出现"发起取数 / 等待取数"，非 owned 层的 K buffer 来自 staging。
        #   本判定只在本函数内使用，其它地方（模型层/调度层）都感知不到 LS。
        layer_split_prefill = (
            is_cp_cache_layer_split_deepseek_v4_pool(get_token_to_kv_pool())
            and forward_batch.forward_mode.is_context_parallel_extend()
        )
        # 【块 1】空批早退。LS 是例外：CP extend 下即使本 rank 一个 token 都没有，
        #   也必须继续走集合通信，否则 all-reduce / broadcast 的调用序会与其他 rank 错位。
        if (
            not get_attn_tp_context().input_scattered
            and x.shape[0] == 0
            and not layer_split_prefill
        ):
            return x

        attn_backend = get_attn_backend()
        if TYPE_CHECKING:
            assert isinstance(
                attn_backend,
                (DeepseekV4AttnBackend, DeepseekV4HipRadixBackend),
            )

        # 【块 2】prepare 路径三选一（互斥）：
        #   · enable_multi_stream    ：通用多流（写 KV 融进 K kernel，无 bf16 中间态）
        #   · low_ratio_multi_stream ：C1/C2 层在支持多流的架构上的专门路径
        #   · 否则                    ：_forward_prepare（最通用，唯一带 LS 预取钩子的一条）
        #   两条多流路径都不带 unified_kv 分支，也不会发起 LS 预取。
        #
        # ★ HCU 上 V4.1 Flash 的【所有层】都落第三条，逐条对：
        #     enable_multi_stream
        #       · env / alt_streams        ✓（HCU 也有 5 条 alt_stream，见 use_stream_pool）
        #       · get_is_capture_mode()    ✓ 仅捕获/重放期（这条决定了多流是"图内"优化）
        #       · not is_cp_active(fb)     ✓（HCU 的 enable_cp_v2() 为 False → 该函数恒 False）
        #       · self.compress_ratio not in (1,2)
        #            → 只放行 ratio 0/4/128；V4.1 Flash 是 0/1/2
        #       · not (_is_hip and self.compressor is None)
        #            → HIP 上要求本层有 compressor；ratio 0 的纯 SWA 层没有 → 被排除
        #          两条一起把 ratio 0 和 ratio 1/2 全挡住
        #     low_ratio_multi_stream
        #       · (_is_cuda and is_blackwell) or _is_gfx95_supported
        #            → HCU 两者都不是 → 直接 False
        #   ⇒ 只有 _forward_prepare 可选，而它恰好是唯一带 LS 预取钩子的那条。
        #     也就是说：HCU 要 LayerSplit（省 KV 显存），就不能要这条多流重叠——
        #     当前实现里两者互斥，这是设计取舍而不是遗漏。
        #
        # ★ 反过来看：即使在 CUDA/gfx95 上，多流也只在
        #   get_is_capture_mode() 为真时启用（捕获期建立、重放期复用），
        #   所以 eager prefill 走的还是 _forward_prepare。
        enable_multi_stream = (
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and self.alt_streams is not None
            and get_is_capture_mode()
            and (
                is_in_breakable_cuda_graph()
                or x.shape[0] <= self._multi_stream_bs_limit
            )
            and not is_cp_active(forward_batch)
            and not (_is_hip and self.compressor is None)
            and self.compress_ratio not in (1, 2)
        ) or (
            _is_npu
            and envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            and self.alt_streams is not None
            and x.shape[0] <= self._multi_stream_bs_limit
            and not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
        )

        # C1/C2（ratio 1/2）层的多流 prepare：把压缩器写 KV 与注意力计算重叠。
        # 三道门，逐条看为什么：
        #   ① 架构：(_is_cuda and is_blackwell) or is_gfx95_supported
        #        —— 这条路径依赖这两个架构上的专用 kernel（写 KV 融进 K kernel /
        #           旁路流上的压缩器）。HCU 是 HIP 的 gfx936/938/928，两个都不是
        #           ⇒ 第一项就 False，整支短路。
        #   ② 模式：只放行 decode / target_verify
        #        —— prefill 走另一套 packed 路径（块 3 的 unified_fp8_prefill，
        #           它还额外要求 not enable_multi_stream）；而且 prefill 的写 KV 量大、
        #           Q 也长，重叠的收益与实现方式都不同。
        #   ③ verify 分支额外查 GEMM 后端（注释：Other MXFP8 backends may share
        #      mutable GEMM workspace）
        #        —— 多流意味着两条流【并发】跑 GEMM；若后端复用同一块可变 workspace
        #           就会互相踩。只有 FLASHINFER_CUTEDSL（以及 gfx95 的原生实现）
        #           能保证可重入。
        #        —— 为什么这条只在 verify 里查：decode 每请求 1 行，走的是 decode
        #           GEMM，不共享 workspace；verify 有 k+1 行，走 dense MXFP8 GEMM，
        #           才可能撞。
        #   ⇒ HCU 上 ①③ 都不满足（非 gfx95、mxfp8 后端也不是 CUTEDSL），
        #     所以 38 个 ratio 1/2 层同样落回 _forward_prepare。
        low_ratio_multi_stream = (
            ((_is_cuda and get_platform().is_blackwell) or _is_gfx95_supported)
            and self.compress_ratio in (1, 2)
            and self.alt_streams is not None
            and (
                forward_batch.forward_mode.is_decode()
                or (
                    forward_batch.forward_mode.is_target_verify()
                    # Other MXFP8 backends may share mutable GEMM workspace.
                    and (
                        _is_gfx95_supported
                        or getattr(self.wq_b.quant_method, "mxfp8_dense_backend", None)
                        == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
                    )
                )
            )
        )
        from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
            is_unified_kv_fp8,
            is_unified_kv_triton,
        )

        # 【块 3】unified_kv 的三种形态（同一池布局、不同读写 ABI）：
        #   unified_fp8_decode  ：decode/idle 或 verify，读环上的 fp8 行
        #   unified_fp8_prefill ：prefill，读本 chunk 的 packed Q/K
        #   非 unified          ：常规 bf16 路径（HCU 生产形态走这条）
        #     ↑ 这里说的是【KV 池形态】，不是"走块 1 还是块 2"：
        #       HCU 是非 unified，但"非 unified"不等于"走融合"——块 1 还要看
        #       use_fused_qk_norm_rope（HCU 恒 False）和 layer_split_cp。
        #
        # ==================================================================
        # unified_kv 是什么、为什么要它
        # ==================================================================
        #   它是一个【平坦 KV 池】：一个行号就是槽位，attention kernel 用 paged
        #   indices 直接寻址，不在每 forward 拼中间张量。
        #   池内两段（runtime.py，page_size=1、row-major）：
        #       rows [0, swa_pages)        SWA 环（state_slot*win + pos%win）
        #       rows [swa_pages, ...)      压缩 K（swa_pages + page_index）
        #
        #   它替代的东西叫 kv_flat_sa —— 原先每 forward 要把"本批要读的 KV"
        #   物化成一个 packed 张量，而它的形状取决于运行期值
        #   （n_committed_per_seq，每个 forward 都可能变）→ **阻塞 CUDA Graph
        #   捕获**（paged_decode.py 的 docstring 原文：replaces the per-fwd
        #   kv_flat_sa materialization ... blocks CG capture）。
        #   改成"池 + paged 索引"后：形状恒定、可捕获，且省一次物化拷贝。
        #
        #   三种读写 ABI 对应三个 kernel：
        #     decode/idle/verify → paged_decode：单源（环上的 fp8 行）
        #     prefill            → paged_prefill：双源 —— paged 历史（unified_kv）
        #                           + 本 chunk 的 flat kv。所以下面
        #                           unified_fp8_prefill 才要求"本 chunk 的 K 也在
        #                           池的布局里"，且与多流互斥（多流没有 unified 分支）
        #     非 unified         → 常规 bf16：k_rope/k_nope 分开、每 forward 物化
        #
        #   fp8 变体为什么限 gfx95（env_gate.py）：
        #     双池 fp8 是 OCP e4m3 + E8M0 tile scale，只在 MX 原生的架构上有意义；
        #     gfx94x 上 sglang 的 fp8_dtype 是 e4m3fnuz（最大值 224 而非 448），
        #     writer 写进去的值会被池自己的 dtype 读错 → 直接回退 bf16 并告警。
        #     行布局：DSV4_FP8_NOPE_ROW_BYTES = 512（448 latent + 14 B 的 7 个
        #     tile scale（asm reader 每个读两遍）+ 50 B 没人碰）。
        #
        #   ★ HCU 判定（两层门，都看 env）：
        #       is_unified_kv_triton() = is_hip() and
        #                                SGLANG_HACK_FLASHMLA_BACKEND == "unified_kv_triton"
        #         该 env 默认 "auto" → False。注意 HCU 本身 is_hip() 为真，
        #         所以【手动设成 unified_kv_triton 会把 bf16 版打开】。
        #       is_unified_kv_fp8() = 上者 and SGLANG_DSV4_UNIFIED_KV_FP8（默认 False）
        #                            and is_gfx95_supported()
        #         → HCU 恒 False，且会打一条 warning 后回退。
        #     默认部署（auto）下走"非 unified 的常规 bf16 路径"。
        unified = is_unified_kv_triton()
        unified_fp8_verify = (
            unified
            and is_unified_kv_fp8()
            and forward_batch.forward_mode.is_target_verify()
        )
        # The v4 nm asm reader takes Q in the pool's own packed form, so fp8
        # decode wants a contiguous fp8 buffer of exactly the local heads --
        # q_padded below is a FlashMLA layout and buys nothing here. Verify runs
        # that same reader over the ring, so it takes the same Q.
        unified_fp8_decode = (
            unified
            and is_unified_kv_fp8()
            and (forward_batch.forward_mode.is_decode_or_idle() or unified_fp8_verify)
        )
        # The 2-source prefill kernel wants the same packed Q plus this chunk's
        # K in the pool's layout. Verify is not prefill here even though it takes
        # the same branch below -- it reads rows the ring already holds, so it
        # goes with decode above. Multi-stream picks a different prepare that has
        # no unified arm at all, so it keeps the bf16 buffers it always had.
        unified_fp8_prefill = (
            unified
            and is_unified_kv_fp8()
            and not enable_multi_stream
            and not forward_batch.forward_mode.is_decode_or_idle()
            and not forward_batch.forward_mode.is_target_verify()
        )
        if unified_fp8_verify and not envs.SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY.get():
            # The packed pair is produced by the fused norm+RoPE store; with that
            # off the unfused arm hands the backend bf16 kv and the ring scatter
            # dies on a dtype assert that says nothing about MTP.
            raise NotImplementedError(
                "fp8 two-pool unified_kv needs the fused verify store for "
                "speculative decoding: set "
                "SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY=1, or run with "
                "SGLANG_DSV4_UNIFIED_KV_FP8=0."
            )

        # 【块 4】为 Q 分配输出缓冲，三种布局：
        #   · V4.1 + uniform_fp8 + 头数在支持集合内 → 直接按 fp8 分配，省一次转换
        #   · unified_kv（decode/prefill）          → 按池的 row stride 分配
        #   · 其他                                  → 可能按 kernel 头数 padding，
        #       被 padding 的头必须清零，否则脏数据会被注意力 kernel 读进去。
        # ── 四个"出口"变量，先给默认值 ────────────────────────────────
        #   tp_slice   默认 slice(None)：不切头（分支 1/2 都不需要切）
        #   q_padded   只在"必须按 kernel 头数补头"时才非 None
        #   q_out      真正喂给 attention 的 Q
        #   q_rope     只有 unified 双池路径才有独立的 rope-Q
        tp_slice, q_padded, q_out, q_rope = slice(None), None, None, None
        # K 的输出缓冲：只有 unified 的双源 kernel 会自己算/写 K；
        # 常规路径下 K 由 attn_backend 写（块 6 返回的 kv 非 None 那种情形）
        k_nope, k_rope = None, None

        # ── 分支 1：V4.1 + 池是统一 fp8 + 头数在特化集合内 → Q 直接产出 fp8 ──
        #   四个条件各挡一种"不能直接按 fp8 分配"的情形：
        #     is_dsv41              只有 V4.1 的 kernel 支持 fp8 的 Q
        #     not q_head_norm       有 q_head_norm 时要先 norm 再量化，不能直接写 fp8
        #     pool.uniform_fp8      池本身是 uniform fp8（KV 全是 fp8），Q 才配套
        #     n_local_heads ∈ {8,16,32,64,128}
        #                           这些是 kernel 的精确特化头数，其他头数会走 padding
        #   收益：省一次 bf16→fp8 转换（Q 直接落成 fp8，不留 bf16 中间态）
        if (
            self.is_dsv41
            and not self.q_head_norm
            and get_token_to_kv_pool().uniform_fp8
            and self.n_local_heads in (8, 16, 32, 64, 128)
        ):
            kernel_num_heads = self.n_local_heads          # 不做 padding
            q_out = torch.empty(
                (x.shape[0], self.n_local_heads, self.head_dim),
                dtype=torch.float8_e4m3fn,                 # ← 注意是 e4m3fn
                device=x.device,
            )
        # ── 分支 2：unified_kv（decode 单源 / prefill 双源）──────────────
        #   Q 的形状与 dtype 必须【从池上取】，不能自己定。注释原话：
        #     the kernel reads Q with the kv row stride, so the two must not drift
        #   —— 那条 kernel 把 Q 当"与 KV 行同构"的张量来读，宽度/dtype 一漂移就读错。
        elif unified_fp8_decode or unified_fp8_prefill:
            # width and dtype come off the pools themselves; the kernel reads Q
            # with the kv row stride, so the two must not drift
            kv_pool = get_token_to_kv_pool()
            # 双池的两半：latent 段（nope）与 rope 段分别取。
            #   注意上面那句注释的意思：Q 的"每行宽度"和"dtype"都由池决定 ——
            #   fp8 池的 nope 行是 512 B（448 latent + 14 scale + 50 pad），
            #   kernel 按这个 stride 读 Q，自己另算一套就会错位。
            nope_pool = kv_pool.get_unified_kv(self.layer_id)
            rope_pool = kv_pool.get_unified_kv_rope(self.layer_id)
            # new_empty 继承池的 dtype/device，宽度取池的行宽：
            q_out = nope_pool.new_empty(
                (x.shape[0], self.n_local_heads, nope_pool.shape[-1])
            )
            # rope 必须单独一份：two-pool 布局就是把它拆出去，
            # 好处是 fp8 只作用在 latent 段、rope 保持高精度
            q_rope = rope_pool.new_empty(
                (x.shape[0], self.n_local_heads, rope_pool.shape[-1])
            )
            # prefill 的 2-source kernel 还要处理"本 chunk 的 K"（另一源是 paged 历史），
            # 所以 K 的缓冲由这里出；decode 单源只读历史，不需要 K
            if unified_fp8_prefill or unified_fp8_verify:
                k_nope = nope_pool.new_empty((x.shape[0], nope_pool.shape[-1]))
                k_rope = rope_pool.new_empty((x.shape[0], rope_pool.shape[-1]))
            # unified 路径不做 padding：kernel 的头数就是真实头数
            kernel_num_heads = self.n_local_heads
        else:
            # ── 分支 3：常规路径（HCU 生产形态走这条）────────────────────
            # 头数两种来源：
            #   · HIP 且非 unified 且 _hip.skip_head_pad(self) 为真
            #       该平台有"精确头数特化"的 kernel → 用真头数，完全不补头
            #   · 否则 self._kernel_num_heads(x.shape[0])
            #       按 backend 对该 batch 的要求取一个"支持的头数"（通常 ≥ 真头数）
            kernel_num_heads = (
                self.n_local_heads
                if _is_hip and not unified and _hip.skip_head_pad(self)
                else self._kernel_num_heads(x.shape[0])
            )
            if kernel_num_heads != self.n_local_heads:
                # Backends without an exact-head specialization retain the existing
                # padded shape. attn_sink is sliced to this rank and padded to match.
                # 走到这里 = 必须补头。补出来的头要不要清零，看"kernel 会不会读它们"。
                if self.is_dsv41:
                    # V4.1 kernels read all padded heads, so the padding must be
                    # zero. The buffer is reused per layer; no consumer may keep it.
                    # ↑ 三件事：
                    #   ① V4.1 的 kernel 会读【全部】头（含 padding 位）→ 必须全零，
                    #      否则脏数据/NaN 直接进注意力
                    #   ② 这块缓冲【逐层复用】（挂在 attn_backend.forward_metadata 上），
                    #      于是省掉每 forward 一次 memset
                    #   ③ 也正因为复用，下游不能长期持有它 —— 下一层会覆盖同一块内存
                    want = (x.shape[0], kernel_num_heads, self.head_dim)
                    meta = getattr(attn_backend, "forward_metadata", None)
                    q_padded = getattr(meta, "q_pad_buffer", None)
                    if (
                        q_padded is None
                        or tuple(q_padded.shape) != want
                        or q_padded.dtype != x.dtype
                    ):
                        # 形状/类型不符才重建；new_zeros 天然带清零
                        q_padded = x.new_zeros(*want)
                        if meta is not None:
                            try:
                                meta.q_pad_buffer = q_padded      # 挂上去供下一层复用
                            except (AttributeError, TypeError):
                                pass      # 元数据不可写（如 frozen struct）→ 放弃复用，只损失性能
                elif _is_gfx942_supported or _is_hcu:
                    # Uninitialized padded TP heads inject NaN into attention on gfx942
                    # (fnuz), so zero-init there; other archs tolerate new_empty and skip
                    # the per-forward memset.
                    # ↑ gfx942 与 HCU 都是 fnuz 语义：未初始化内存更容易被解释成 NaN，
                    #   所以这两个平台必须清零。
                    q_padded = x.new_zeros(x.shape[0], kernel_num_heads, self.head_dim)
                else:
                    # 其他架构的 kernel 只读前 n_local_heads 个真实头，
                    # padding 头脏了也无所谓 → new_empty，省掉 memset
                    q_padded = x.new_empty(x.shape[0], kernel_num_heads, self.head_dim)
                # 给下游一个"只含真实头"的视图：写 Q 时写的是 q_padded 的前
                # n_local_heads 列，padding 列保持刚清零的状态
                tp_slice = slice(0, self.n_local_heads)
                q_out = q_padded[:, tp_slice, :]
        # attn_sink 也要按 kernel_num_heads 对齐（本 rank 的 sink 头切出来、多出来的补 0）
        # —— 与上面"padding 头必须清零"是同一件事的两面：sink 是 logits 的偏置，
        #    头数不一致就会加到错的头上。
        attn_sink = self._local_attn_sink(kernel_num_heads)

        # 【块 5】LS 预取能否与 Q 投影重叠（仅 HCU + V4.1 + CP 生效 + C1/C2 层 + 非图捕获）：
        #   为真 → 预取在 _forward_prepare 内部就发起，主流继续算 Q（真正的重叠）
        #   为假 → 预取推迟到块 8 之前，紧接着就要等待，等于串行
        #
        # ==================================================================
        # 引入 patch：PR #549「Dsv4.1 prefill」，commit 9c15817821，
        #             其中第 2 个提交 43a481e66e 就是本项
        #   PR 动机原文：\"LayerSplit 虽然使用独立广播流，但 Q 投影顺序及主流上的
        #                Extra 页选择通信仍限制计算与通信重叠。\"
        #   改动要点：
        #     · 把目标路径的 Q-B 投影【延后】到 KV 预取提交之后，腾出计算窗口
        #     · 把静态 Extra 页选择 + AllReduce + owner 拷贝 + 广播 + remap
        #       整链放到已有的旁路 stream
        #     · 新增 slot 状态参数，避免重复进入广播 slot
        #     · 保留 consumer 等待与 staging 生命周期管理，维持 collective 顺序
        #     · 保留动态选页 / CUDA capture 等原路径
        #   实测（32K，顺序 A/B 小样本）：主 step −1.40%、请求中位耗时 −1.25%，
        #     \"每步与重计算重叠的 SWA 广播数\" 0/40 → 38/40。
        #     38 = ratio 1/2 的层数；L0/L1（ratio 0）不在内，仍走块 8 串行。
        #
        # ==================================================================
        # 三处代码配合，缺一处就不成立
        # ==================================================================
        #   ① _forward_prepare 里：非 overlap 才在常规位置算 Q
        #        （:2270 `elif not overlap_layer_split_prefetch: q = _compute_q_b(...)`）
        #   ② _forward_prepare 末尾：overlap 时先发起两个 prefetch，再算 Q
        #        （:2402 先 maybe_prefetch_cp_kv_swa / _extra，然后 _compute_q_b）
        #        ★ 顺序必须"先 swa 后 extra"，且所有 rank 同序 —— 集合通信
        #   ③ 块 8：非 overlap 才在这里补发起，然后无条件 wait
        #        （:2865 `if not overlap_layer_split_prefetch: maybe_prefetch_*`）
        #        ★ 非 owned 层若没先 prefetch 过，池会直接抛异常
        #          （_raise_for_missing_non_owned_prefetch）—— 这不是可选优化
        #
        # 八个条件逐个看：
        #   _is_hcu                 这条路径依赖 HCU 的池/广播实现
        #                           （pynccl + staging + 旁路流槽位），且只有 HCU 有 LS
        #   self.is_dsv41           只有 V4.1 的 prepare 结构能安全地把 Q 投影延后
        #                           （V4 Pro 的 q/kv 依赖顺序不同）
        #   layer_split_prefill     池是 LS 池 + 本批是 CP extend，否则没有预取可发起
        #   compress_ratio in (1,2) 这两类层才有 C1/C2 的 extra KV 要借；
        #                           ratio 0 层被排除，故 38/40 而非 40/40
        #   self.dsa_enable_prefill_cp   静态开关（构造期定）
        #   dsa_use_prefill_cp(fb)       本批是否真的走 prefill CP（运行时）
        #   not unified             unified 路径在 attention 之后才写 ring，
        #                           且 unified_fp8_prefill 本身要求非多流 → 与 LS 互斥
        #   not is_in_breakable_cuda_graph()
        #                           BCG 内执行顺序固定、旁路流槽位管理受限，不能这样重排
        #
        # 与静态选页（nonzero_static）的关系：Extra 异步链复用 SGLANG_HCU_OPT_LAYERSPLIT_STATIC_PAGES，
        #   但把它设成 0 只会关掉静态 nonzero，【不会撤销 Q 投影重排】——两者可独立开关。
        overlap_layer_split_prefetch = (
            _is_hcu
            and self.is_dsv41
            and layer_split_prefill
            and self.compress_ratio in (1, 2)
            and self.dsa_enable_prefill_cp
            and dsa_use_prefill_cp(forward_batch)
            and not unified
            and not is_in_breakable_cuda_graph()
        )

        # 【块 6】prepare 三分支（对应块 2 的判定），三条都会写 KV。
        #   返回值 kv 的语义：非 None 表示"KV 尚未写入"，交给 attention backend 写；
        #   None 表示写入已经融进 prepare 的 kernel。
        #
        # ★ HCU 的落点：①② 都不成立（见块 2 的逐条件分析），一律走 ③
        #     _forward_prepare —— 也【只有 ③ 带 overlap_layer_split_prefetch 参数】。
        #   两条多流路径（①②）里没有任何 LayerSplit 钩子，且 kv 恒为 None
        #   （KV 写已融进 K kernel）；③ 才会返回可能的 kv 非 None
        #   （unified 双源 / target-verify / DSA-CP 那几种"留给 backend 写"的情形）。
        if enable_multi_stream:
            # Multi-stream path always fuses cache write into the K kernel,
            # so the bf16 KV intermediate is gone.
            if _is_hip:
                q = self._forward_prepare_multi_stream_hip(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            elif _is_npu:
                q = self._forward_prepare_multi_stream_npu(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            else:
                q = self._forward_prepare_multi_stream(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            kv = None
        elif low_ratio_multi_stream:
            q = self._forward_prepare_low_ratio_multi_stream(
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
            )
            kv = None
        else:
            q, kv = self._forward_prepare(
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
                q_rope_out=q_rope,
                k_nope_out=k_nope,
                k_rope_out=k_rope,
                overlap_layer_split_prefetch=overlap_layer_split_prefetch,
            )

        # 【块 7】unified_kv 下 CP 需要把 packed KV 物化成可见的 noPE/RoPE 两半，
        #   否则 attention 与 all-gather 读到的是未拆包的中间态。
        if unified_fp8_prefill and is_cp_active(forward_batch):
            # kv is the packed noPE half the fused prefill store left on the kv slot.
            kv, k_rope = _materialize_cp_unified_fp8_kv(
                kv, k_rope, forward_batch, torch.cuda.current_stream()
            )
        # ------------------------------------------------------------------
        # ★ LayerSplit 的两段式：先"发起取数"，再"等取数完成"
        #
        # 背景：LS 下每个 CP rank 只拥有连续的一段层。算到别人的层时，
        # 需要 owner 把"本次 query 真正会读到的那些页"搬过来。
        #
        # 取数分两轮集合通信（都在 KV 池内部，这里只是调用入口）：
        #   第 1 轮：各 rank 把"我要读哪些页"写成掩码 → CP 内 all-reduce 求并集
        #            → 取出并集里的页号（静态选页就在这里，见 staging.py）
        #   第 2 轮：owner 把选中页的 KV 行紧凑拷进 staging → 广播给所有 rank
        #
        # overlap_layer_split_prefetch == True 时（HCU + V4.1 + CP + C1/C2 层），
        # 第 1、2 轮已在 _forward_prepare 末尾发起（旁路流），这里只做"等待"，
        # 从而与 Q 投影重叠；否则在这里补发起，紧跟着等。
        #
        # 注意：非 owned 层如果没有先 prefetch 过，池子会直接抛异常
        # （_raise_for_missing_non_owned_prefetch）—— 这不是可选优化。
        # ------------------------------------------------------------------
        if layer_split_prefill:
            pool = get_token_to_kv_pool()
            if not overlap_layer_split_prefetch:
                maybe_prefetch_cp_kv_swa(pool, self.layer_id, forward_batch)
                if self.compress_ratio in (1, 2):
                    maybe_prefetch_cp_kv_extra(pool, self.layer_id, forward_batch)
            maybe_wait_cp_kv_swa_prefetch(pool, self.layer_id, forward_batch)
            if x.shape[0] == 0 and not get_attn_tp_context().input_scattered:
                return x

        # 【块 9】谁负责写 KV：
        #   kv 非 None → backend 在 attention 内按因果位置写（例如 target-verify、DSA-CP）
        #   kv 为 None → prepare 已写完，这里传 q 只是满足 k is v 断言，attention 不会读它
        # save_kv_cache = kv is not None selects who writes the ring. When kv is
        # None the store was already fused into _forward_prepare* (decode) or
        # done inline, so the backend skips its own store_cache; pass `q` as a
        # sentinel for the `k is v` assert (attention won't read it once
        # save_kv_cache=False). When kv is not None (target-verify, or DSA-CP),
        # _forward_prepare* deliberately left the store off and the backend does
        # its normal causally-indexed store from attn_k = kv.
        attn_k = kv if kv is not None else q

        # HIP: the attention kernel may apply the inverse RoPE itself; the else-branch below keeps it
        inv_rope = (
            _hip.attention_inv_rope(
                self,
                positions,
                forward_batch,
                unified,
                wo_a_applies_inv_rope=self.wo_a_fp8
                and _wo_a_fp8_mxscale_fused_invrope is not None,
            )
            if _is_hip
            else None
        )
        # 【块 10】注意力本体。两条 ABI：
        #   unified   ：q_rope/k_rope/inv_rope 作为关键字参数传入（仅 HIP radix 后端消费）
        #   非 unified：常规路径；图捕获时改走 BCG 版本
        #   ★ attention 读的就是 KV 池：非 owned 层由池内部翻译成 staging 下标，
        #     所以这里看到的 buffer 可能不是本 rank 自己算出来的结果。
        if unified:
            # only the HIP radix backend takes these; passing them always would
            # leave non-ROCm depending on the **_ in its forward() to drop them, and
            # no test on that side would notice if the **_ went away
            rope_kwargs = {}
            if q_rope is not None:
                rope_kwargs["q_rope"] = q_rope
            if k_rope is not None:
                rope_kwargs["k_rope"] = k_rope
            if inv_rope is not None:
                rope_kwargs["inv_rope"] = inv_rope
            o = attn_backend.forward(
                q=q_out if q_out is not None else q,
                k=attn_k,
                v=attn_k,
                layer=self.attn_mqa,
                forward_batch=forward_batch,
                compress_ratio=self.compress_ratio,
                attn_sink=attn_sink[: self.n_local_heads],
                save_kv_cache=kv is not None,
                **rope_kwargs,
            )
        else:
            attn_q = q_padded if q_padded is not None else q
            save_kv_cache = False
            if forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph():
                o = attn_q.new_empty(
                    (*attn_q.shape[:-1], self.attn_mqa.v_head_dim),
                )
                bcg_deepseek_v4_attention_with_output(
                    attn_q,
                    attn_k,
                    o,
                    self.attn_mqa.layer_id,
                    self.compress_ratio,
                    attn_sink,
                    save_kv_cache,
                )
            else:
                o = attn_backend.forward(
                    q=attn_q,
                    k=attn_k,
                    v=attn_k,
                    layer=self.attn_mqa,
                    forward_batch=forward_batch,
                    compress_ratio=self.compress_ratio,
                    attn_sink=attn_sink,
                    save_kv_cache=save_kv_cache,
                    # HIP only, for the same reason as rope_kwargs above
                    **({} if inv_rope is None else {"inv_rope": inv_rope}),
                )
            o = o[:, tp_slice, :]
        # 【块 11】输出投影（wo_a）阶段：可把 inverse RoPE 与 per-token 量化融进同一个 kernel。
        #   与 KV 存储无关，但与"尾段"有关——bounded replay 下这里的行数只是每请求的尾行。
        if (
            self.wo_a_fp8
            and _wo_a_fp8_mxscale_fused_invrope is not None
            and not _is_npu
        ):
            # ROCm gfx950 fused path: inverse-RoPE + per-token-group mxfp8 quant
            # in one aiter kernel on the pre-view [T,H,Dh] output, then the a8w8
            # mxscale absorb GEMM. Replaces the standalone inverse RoPE, the
            # [T,G,D] view, and the quant inside the two-kernel fp8 path below.
            G = self.n_local_groups
            cos_c, sin_c = _freqs_cis_to_cos_sin(self.freqs_cis, o.dtype, o.device)
            o = _wo_a_fp8_mxscale_fused_invrope(
                o,
                positions,
                cos_c,
                sin_c,
                G,
                self.wo_a.weight.view(G, self.o_lora_rank, -1),
                self.wo_a.weight_scale_inv.data,
            )
        else:
            fuse_mxfp8_quant = (
                self.use_flashinfer_mxfp8_wo_b and not get_forward().sp_active
            )
            fuse_rope_wo_a = (
                self.use_fused_wo_a and 0 < o.shape[0] <= _FUSED_WO_A_MAX_TOKENS
            )

            if _is_npu:
                cos4, sin4 = self._get_npu_rope_position_cache(
                    forward_batch, positions, o.dtype, inverse=True
                )
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    o,
                    None,
                    cos4,
                    sin4,
                    qk_nope_dim=self.qk_nope_head_dim,
                )
            elif inv_rope is None and not fuse_rope_wo_a:
                # ── 这里是全链路唯一的【逆向】RoPE：把 attention 输出 o 的 rope 段转回来 ──
                #
                # 为什么 o 的 rope 段"带着旋转"：
                #   MLA 把 K 和 V 合并在【同一份 512 维 cache】里（448 nope + 64 rope），
                #   写入前 rope 段已经做过正向 RoPE（见下方 _forward_prepare_* 里
                #   fused_norm_rope_inplace，inverse 缺省即正向）。
                #   attention 算的是 o = Σ_j softmax(Q·K)_j · V_j，
                #   而 V_j 就来自这份 cache ⇒ V 的 rope 段也是已旋转的
                #   ⇒ o 的 rope 段 = Σ w·(旋转过的 V_rope) = 旋转过的加权和。
                #
                # 为什么必须转回来：
                #   wo_a（o_proj 的前半，把 o 吸收到低秩 o 空间）的权重是在【未旋转】
                #   的表示上训练的。不逆旋的话，wo_a 看到的 rope 段被位置污染，
                #   等价于对最后 64 维乘了错误的旋转矩阵 ⇒ 数值错，但不报错。
                #
                # 三个约束：
                #   ① 只旋最后 qk_rope_head_dim = 64 维；前 448 维（nope）从头到尾没旋过，
                #      不能整块 512 维一起逆旋
                #   ② 用同一个 freqs_cis + positions，数学上是共轭（角度取负）
                #   ③ 只能在 wo_a 之前做，且【只能做一次】——
                #      fused_rope_wo_a_bf16 / _wo_a_fp8_mxscale_fused_invrope 已经把
                #      逆旋折进 GEMM 的 front end（所以上面用 fuse_rope_wo_a 判断跳过）
                #
                # 骨架图：docs/github/sglang-das/dsv41_forward_skeleton.html 的「⑤·1·R RoPE」
                fused_rope_inplace(
                    o[..., -self.qk_rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                    inverse=True,
                )

            o = o.view(o.shape[0], self.n_local_groups, -1)

            if self.wo_a_int8:
                o = channelwise_int8.grouped(
                    o, self.wo_a, self.n_local_groups, self.o_lora_rank
                )
            elif fuse_rope_wo_a:
                wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
                out = fused_rope_wo_a_bf16(
                    o,
                    wo_a,
                    torch.view_as_real(self.freqs_cis).flatten(1),
                    positions,
                    out_mxfp8=fuse_mxfp8_quant,
                )
                o = Mxfp8SwizzledInput(*out) if fuse_mxfp8_quant else out[0]
            elif self.wo_a_channelwise_fp8:
                o = channelwise_fp8.grouped(
                    o, self.wo_a, self.n_local_groups, self.o_lora_rank
                )
            elif self.use_npu_arch35_mxfp8_wo_a:
                o, o_scale = torch_npu.npu_dynamic_mx_quant(
                    o, dst_type=torch.float8_e4m3fn
                )
                o = torch_npu.npu_transpose_quant_batchmatmul(
                    o,
                    self.wo_a.weight,
                    dtype=torch.bfloat16,
                    bias=None,
                    group_sizes=(0, 0, 32),
                    x1_scale=o_scale.view(torch.float8_e8m0fnu),
                    x2_scale=self.wo_a.weight_scale_inv.view(torch.float8_e8m0fnu),
                    perm_x1=(1, 0, 2),
                    perm_x2=(0, 1, 2),
                    perm_y=(1, 0, 2),
                )
            elif self.wo_a_fp8 and _wo_a_fp8_mxscale is not None:
                # ROCm gfx950: same fp8 absorb GEMM as the DeepGEMM path below,
                # but through aiter's e8m0 block-scale batched GEMM. The
                # activation is quantized per token-group inside the helper.
                T, G, D = o.shape
                o = _wo_a_fp8_mxscale(
                    o,
                    self.wo_a.weight.view(G, self.o_lora_rank, D),
                    self.wo_a.weight_scale_inv.data,
                )
            elif self.wo_a_fp8:
                import deep_gemm

                T, G, D = o.shape
                R = self.o_lora_rank
                if _FP8_WO_A_UE8M0:
                    # Blackwell (including SM120): UE8M0 scales via the dedicated
                    # JIT kernel.
                    o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                    recipe = (1, 1, 128)
                else:
                    # sm90 (Hopper): fp32 scales.
                    o_fp8, o_s = sglang_per_token_group_quant_fp8(
                        o.reshape(T * G, D).contiguous(),
                        group_size=128,
                        scale_ue8m0=False,
                    )
                    o_fp8 = o_fp8.view(T, G, D)
                    o_s = o_s.view(T, G, -1)
                    recipe = (1, 128, 128)
                output = torch.empty(T, G, R, device=o.device, dtype=torch.bfloat16)
                deep_gemm.fp8_einsum(
                    "bhr,hdr->bhd",
                    (o_fp8, o_s),
                    (
                        self.wo_a.weight.view(G, R, D),
                        self.wo_a.weight_scale_inv.data,
                    ),
                    output,
                    recipe=recipe,
                )
                o = output
            else:
                wo_a_weight = getattr(self.wo_a, "weight", None)
                if wo_a_weight is not None:
                    if (
                        _NPU_BF16_WO_A_GEMM
                        and forward_batch.forward_mode.is_decode()
                        and self.n_local_groups == 1
                        and o.dtype == wo_a_weight.dtype == torch.bfloat16
                        and wo_a_weight.is_contiguous()
                    ):
                        # One local group needs no grouped contraction; linear
                        # avoids materializing a transpose of the BF16 weight.
                        o = F.linear(o, wo_a_weight)
                    else:
                        wo_a = wo_a_weight.view(
                            self.n_local_groups, self.o_lora_rank, -1
                        )
                        o = _apply_wo_a_bf16_matmul(
                            o,
                            wo_a,
                            is_decode=forward_batch.forward_mode.is_decode(),
                            is_target_verify=forward_batch.forward_mode.is_target_verify(),
                            is_prefill=forward_batch.forward_mode.is_extend_without_speculative(),
                            fast_path=self.is_dsv41,
                            fuse_mxfp8_quant=fuse_mxfp8_quant,
                            fp8_grid=_is_hip and _hip.wo_a_emits_fp8_grid(self),
                            emit_fp8=_is_hip
                            and _hip.wo_b_emits_mxfp8(self, o.shape[0]),
                        )
                else:
                    o = _apply_gguf_grouped_wo_a(
                        o,
                        self.wo_a.qweight,
                        self.wo_a.qweight_type.weight_type,
                        self.o_lora_rank,
                    )

        return self._project_wo_b(o, defer_all_reduce)

    def _project_wo_b(self, o, defer_all_reduce: bool = False):
        from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

        defer_all_reduce = defer_all_reduce and (
            self.attn_tp_size > 1
            and self.attn_tp_size == get_parallel().tp_size
            and self.wo_b.reduce_results
            and not self.wo_b.use_decode_attn_tp
            and not should_skip_mlp_all_reduce()
        )
        o, _ = self.wo_b(
            o.flatten(1) if isinstance(o, torch.Tensor) else o,
            skip_all_reduce=defer_all_reduce,
        )
        if defer_all_reduce:
            return mhc.AttnOutput(o)
        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:
            o = attn_tp_all_reduce(o)
        return o

    # ---- TBO op decomposition (prefill two-batch-overlap) ----
    def op_attn(self, state):
        """Run the attention forward as a single TBO op.

        Consumes the post-input-norm hidden states produced by
        ``DeepseekV4DecoderLayer.op_mhc_prepare_attn`` and stores the attention
        output for ``op_mhc_post_attn_pre_mlp``.
        """
        state.hidden_states_after_attn = self.forward(
            x=state.pop("hidden_states_after_input_norm"),
            positions=state.positions,
            forward_batch=state.forward_batch,
            x_quant=state.pop("attn_x_quant"),
        )


@contextmanager
def _every_row_routed(forward_batch: ForwardBatch, num_rows: int):
    # Under CP the real rows are not a prefix, so every row must be routed.
    saved = (
        forward_batch.num_token_non_padded,
        forward_batch.global_num_token_non_padded_cpu,
    )
    if saved[0] is not None:
        forward_batch.num_token_non_padded = torch.full_like(saved[0], num_rows)
    forward_batch.global_num_token_non_padded_cpu = num_rows
    try:
        yield
    finally:
        (
            forward_batch.num_token_non_padded,
            forward_batch.global_num_token_non_padded_cpu,
        ) = saved


class DeepseekV4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
        engram_layout: Optional[EngramLayout] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.hc_stats_stream = hc_stats_stream
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.self_attn = self._build_self_attn(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )
        moe_alt_stream = (
            alt_streams[0]
            if (
                alt_streams is not None
                and (
                    _is_cuda
                    or (_is_hcu and SboFlags.fuse_shared_experts_inside_sbo())
                    or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                )
            )
            else None
        )
        self.mlp = deepseek_v2.DeepseekV2MoE(
            config=config,
            quant_config=moe_quant_config_override or quant_config,
            prefix=add_prefix("mlp", prefix),
            layer_id=self.layer_id,
            alt_stream=moe_alt_stream,
            routed_quant_stream=moe_routed_quant_stream,
            is_nextn=is_nextn,
            is_deepseek_v4=True,
            vl_correction_bias=config.model_type == "deepseek_v41"
            and (
                config.vision_n_layers > 0
                or getattr(config, "language_only", False)
            ),
        )
        if _hip is not None and config.model_type == "deepseek_v41":
            _hip.opt_shared_expert_into_fused_silu_mul_quant(self.mlp)

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        (
            self.hc_attn_fn,
            self.hc_ffn_fn,
            self.hc_attn_base,
            self.hc_ffn_base,
            self.hc_attn_scale,
            self.hc_ffn_scale,
        ) = make_hc_mixing_params(hc_mult, config.hidden_size)
        self.rms_norm_eps = config.rms_norm_eps
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        # ★ 这个开关只控制【eager forward 里的跨层 post+pre】那一条融合
        #   （apply_mhc_post_pre_boundary：aiter/Triton → TileLang → 未融合），
        #   它【不控制】另外两套，别把它当成"mHC 融合总闸"：
        #     · hc_boundary_fused（控制流融合，SGLANG_HCU_FUSED_MHC_BOUNDARY）
        #     · mhc_mega_boundary（数据流融合，SGLANG_HCU_MEGA_MHC_OPT）
        #
        #   它在 V4.1 上恒为 False，但那只表示"eager 的 post+pre 不适用"，
        #   【不代表没有融合】——V4.1 走的是 _forward_layers_hc_pre_from_prev，
        #   那条路上有 _post_fusion 的 Mega 分支（其七条门槛里没有本变量）。
        self.use_fused_mhc_post_pre = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )
        # The fused post+pre boundary bakes in the same-sublayer pre-mix.
        self.hc_pre_from_prev_sublayer = config.hc_pre_from_prev_sublayer
        if self.hc_pre_from_prev_sublayer:
            # ★ 两者同源、方向相反：pre_from_prev=True ⇒ 关掉「旧方案」
            #   （同子层 pre-mix 的跨层 post+pre），同时启用「新方案」
            #   （HcState 错位流水 + Mega）。
            #   ⇒ 看到这里被置 False，不要推断"V4.1 没有融合"。
            #   真正决定 Mega 能否生效的是：
            #     next.hc 非空 + next.hc.fn_packed 非空 + mode 非空
            #     （外加 deepgemm 提供 mega_mhc）。
            self.use_fused_mhc_post_pre = False
        self.attn_norm_fp8_operand = self.ffn_norm_fp8_operand = False
        self.attn_norm_int8_operand = self.ffn_norm_int8_operand = False
        if _is_hip:
            _hip.init_decoder_layer(self, quant_config)
        self.hc_cfg = mhc.HcConfig(
            mult=hc_mult,
            sinkhorn_iters=config.hc_sinkhorn_iters,
            eps=config.hc_eps,
            rms_eps=config.rms_norm_eps,
            hidden=config.hidden_size,
            pre_from_prev=self.hc_pre_from_prev_sublayer,
            cp_prefill=self.dsa_enable_prefill_cp,
        )
        self.attn_hc: Optional[mhc.HcSubLayer] = None
        self.ffn_hc: Optional[mhc.HcSubLayer] = None
        self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
        self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None
        self._init_hyper_connections()
        self._next_layer: Optional[DeepseekV4DecoderLayer] = None
        self.local_boundary: Optional[mhc.HcNextBoundary] = None
        self.next_boundary: Optional[mhc.HcNextBoundary] = None
        self.engram = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = Engram(
                config,
                layer_id,
                engram_layout,
                quant_config=quant_config,
                prefix=add_prefix("engram", prefix),
            )
        self._input_layernorm_weight_bf16 = None
        self._post_attention_layernorm_weight_bf16 = None

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> MQALayer:
        return MQALayer(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )

    def bind_next(self, next_layer: Optional[nn.Module]) -> None:
        """Save the next layer for mhc. Must be called before `_init_boundaries`"""
        if not self.hc_pre_from_prev_sublayer:
            return
        self._next_layer = None
        if isinstance(next_layer, DeepseekV4DecoderLayer) and next_layer.engram is None:
            self._next_layer = next_layer

    def _init_hyper_connections(self) -> None:
        """(Re)bind the two hyper-connections to the current mixing weights."""
        if not self.hc_pre_from_prev_sublayer:
            return
        self.attn_hc = mhc.HcSubLayer(
            self.hc_cfg,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.input_layernorm,
            self._hc_attn_tf32_parts,
            self._hc_attn_bf16_parts,
        )
        self.ffn_hc = mhc.HcSubLayer(
            self.hc_cfg,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.post_attention_layernorm,
            self._hc_ffn_tf32_parts,
            self._hc_ffn_bf16_parts,
        )

    def _init_boundaries(self) -> None:
        """Resolved on first forward: `accepts_mxfp8_swizzled_input` is not settled
        until `process_weights_after_loading`."""
        if self.local_boundary is not None:
            return
        # ATTN[i] -> MOE[i]
        self.local_boundary = mhc.make_boundary(
            self.post_attention_layernorm,
            accepts_mxfp8=False,
            hc=self.ffn_hc,
        )
        # MOE[i] -> ATTN[i+1]
        if self._next_layer is not None:
            self.next_boundary = mhc.make_boundary(
                self._next_layer.input_layernorm,
                accepts_mxfp8=self._next_layer.self_attn.accepts_mxfp8_swizzled_input(),
            )

    def refresh_mhc_norm_weight_cache(self):
        # Cache bf16 norm weights so the fused path does not allocate/cast per forward.
        self._input_layernorm_weight_bf16 = (
            self.input_layernorm.weight.data.bfloat16().contiguous()
        )
        self._post_attention_layernorm_weight_bf16 = (
            self.post_attention_layernorm.weight.data.bfloat16().contiguous()
        )

        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        # The original FP32 parameters stay intact for small rows and invariant mode.
        self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
        self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None
        # Prepare HCU parts after each weight load/update, before graph capture.
        # Original FP32 parameters remain the source of truth and fallback.
        if (
            mhc._use_hcu_hc_mix_stats
            and self.hc_pre_from_prev_sublayer
            and self.hc_attn_fn.shape == (24, 20480)
            and getattr(self.config, "model_type", None) == "deepseek_v41"
            and not is_batch_invariant_mode_enabled()
        ):
            from lightop import split_bf16_hc_weight, split_tf32_hc_weight

            self._hc_attn_tf32_parts = split_tf32_hc_weight(self.hc_attn_fn.data)
            self._hc_ffn_tf32_parts = split_tf32_hc_weight(self.hc_ffn_fn.data)
            self._hc_attn_bf16_parts = split_bf16_hc_weight(self.hc_attn_fn.data)
            self._hc_ffn_bf16_parts = split_bf16_hc_weight(self.hc_ffn_fn.data)
        elif (
            self.hc_pre_from_prev_sublayer
            and (get_platform().is_sm100 or get_platform().is_sm90)
            and self.hc_attn_fn.shape == (24, 20480)
            and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and getattr(self.config, "model_type", None) == "deepseek_v41"
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

            if get_platform().is_sm90:
                # Hopper's compensated projection does not require DeepGEMM.
                self._hc_attn_bf16_parts = split_bf16_hc_weight(self.hc_attn_fn.data)
                self._hc_ffn_bf16_parts = split_bf16_hc_weight(self.hc_ffn_fn.data)
            else:
                from sglang.kernels.ops.layernorm.mhc import split_tf32_hc_weight
                from sglang.srt.layers.deep_gemm_wrapper.configurer import (
                    ENABLE_JIT_DEEPGEMM,
                )

                if ENABLE_JIT_DEEPGEMM:
                    import deep_gemm

                    if callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
                        self._hc_attn_tf32_parts = split_tf32_hc_weight(
                            self.hc_attn_fn.data
                        )
                        self._hc_ffn_tf32_parts = split_tf32_hc_weight(
                            self.hc_ffn_fn.data
                        )
                        self._hc_attn_bf16_parts = split_bf16_hc_weight(
                            self.hc_attn_fn.data
                        )
                        self._hc_ffn_bf16_parts = split_bf16_hc_weight(
                            self.hc_ffn_fn.data
                        )
        if self.hc_pre_from_prev_sublayer:
            previous_packed = self.ffn_hc.fn_packed
            self._init_hyper_connections()
            if _is_hcu:
                packed = mhc.prepare_hcu_mega_weight(self.ffn_hc, previous_packed)
                self.ffn_hc = self.ffn_hc._replace(fn_packed=packed)
        # The fuse gates and boundaries snapshot load-time facts; weight updates
        # re-run this, so drop them and re-resolve on the next forward.
        self.__dict__.pop("_can_fuse_attn_mhc", None)
        self.__dict__.pop("_can_fuse_ffn_mhc", None)
        self.local_boundary = None
        self.next_boundary = None

    def _input_norm(
        self,
        hidden_states: torch.Tensor,
        allow_aiter_quant: bool = True,
        coefficients=None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """input_layernorm(hidden_states) as (the bf16 norm attention reads, the pre-quantized
        operand of its dense projections or None); coefficients is a ROCm boundary's pending
        reduce + sinkhorn."""
        if _is_hip:
            return _hip.input_norm(
                self,
                hidden_states,
                allow_aiter_quant,
                coefficients,
                _fused_rmsnorm_fp8_quant,
            )
        return self.input_layernorm(hidden_states), None

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: Optional[nn.Module] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        """If *norm* is given and the TileLang path is active, the returned
        hidden_states are already post-norm (the norm is fused into the kernel)."""

        @compile_in_capture_mode
        def hc_pre_torch_impl(x, hc_fn):
            x_flat = x.flatten(1).float()
            rsqrt = torch.rsqrt(
                x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
            )
            mixes = (F.linear(x_flat, hc_fn) * rsqrt).unsqueeze(1)
            return x_flat, mixes

        shape, dtype = x.size(), x.dtype

        if _is_npu:
            return get_mhc_ops().npu_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                hc_mult=self.hc_mult,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                forward_batch=forward_batch,
            )

        if x.shape[0] == 0:
            y = torch.empty((0, shape[-1]), dtype=dtype, device=x.device)
            post = torch.empty((0, self.hc_mult), dtype=torch.float32, device=x.device)
            comb = torch.empty(
                (0, self.hc_mult, self.hc_mult), dtype=torch.float32, device=x.device
            )
            return y, post, comb, False

        if _is_xpu:
            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = get_mhc_ops().mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post, comb, norm is not None

        if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
            y, post, comb = _flashinfer_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                sinkhorn_iters=self.hc_sinkhorn_iters,
            )
            return y, post, comb, False

        if envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get():
            if (
                _is_hcu
                and _use_aiter_tilelang_mhc
                and not _hcu_arch_supports_tilelang_mmac()
            ):
                # This HCU arch (e.g. gfx936) lacks tilelang T.gemm support, so
                # sglang's own tilelang split-k mhc_pre fatals in LayoutInference.
                # Bypass it entirely and use AITER's fully-fused mhc_pre_big_fuse,
                # which is also what earlier sglang releases dispatched to here.
                from aiter.ops.tilelang import mhc_pre_big_fuse

                post, comb, y = mhc_pre_big_fuse(
                    residual=x,
                    fn=hc_fn,
                    mhc_scale=hc_scale,
                    mhc_base=hc_base,
                    rms_eps=self.rms_norm_eps,
                    mhc_pre_eps=self.hc_eps,
                    mhc_sinkhorn_eps=self.hc_eps,
                    mhc_post_mult_value=_MHC_POST_MULT_VALUE,
                    sinkhorn_repeat=self.hc_sinkhorn_iters,
                    n_splits=16,
                )
                # AITER mhc_pre_big_fuse does not fuse the decoder RMSNorm.
                return y, post.squeeze(-1), comb, False

            from sglang.kernels.ops.layernorm.mhc import mhc_pre

            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            # The HCU compatibility path inside mhc_pre dispatches to AITER's
            # pre_big_fuse_tilelang, which computes MHC pre but does not fuse
            # the decoder RMSNorm.  Keep the validated v0.5.15.post1_dev
            # contract so the caller still applies input_layernorm on HCU.
            norm_fused = norm is not None and not (_is_hcu and _use_aiter_tilelang_mhc)
            return y, post.squeeze(-1), comb, norm_fused

        if _is_hip:
            from aiter.ops.mhc import mhc_pre

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
            )
            return y, post.squeeze(-1), comb, False

        # The deepgemm tf32 gemm wins at large M (prefill) but its fixed
        # dispatch cost dominates at small M (decode): dispatch by token count.
        if (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and x.shape[0] >= _HC_PRENORM_DEEPGEMM_MIN_TOKENS
        ):
            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
                tf32_hc_prenorm_gemm,
            )

            x_flat = x.flatten(1).bfloat16()

            m, k = x_flat.shape
            mix_hc = hc_fn.size(0)
            d_out = torch.empty((m, mix_hc), dtype=torch.float, device=x.device)
            s_out = torch.empty((m,), dtype=torch.float, device=x.device)
            tf32_hc_prenorm_gemm(
                x_flat, hc_fn.float().contiguous(), d_out, s_out, num_splits=None
            )
            rsqrt = torch.rsqrt(s_out / k + self.rms_norm_eps)
            mixes = (d_out * rsqrt.unsqueeze(1)).unsqueeze(1)
        else:
            x_flat, mixes = hc_pre_torch_impl(x, hc_fn)

        pre, post, comb = get_mhc_ops().hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )
        from sglang.kernels.ops.layernorm.mhc import hc_combine

        # y is the post-norm activation fed into the MoE. Allocate it in the
        # symmetric memory pool so the downstream all-reduce uses the low-latency
        # NCCL symmetric path: the Triton inplace MoE runner writes the expert
        # output back into this buffer, so a symmetric input yields a symmetric
        # all-reduce input. Gated by is_allocation_symmetric() (mirrors the
        # TileLang path in _mhc_pre_impl / mhc_fused_post_pre).
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            y = hc_combine(x_flat, pre.squeeze(1), self.hc_mult, dtype)
        return y, post.squeeze(1), comb.squeeze(1), False

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        return mhc.post(self.hc_cfg, x, residual, post, comb)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids_global: torch.Tensor,
        prev_residual: Optional[torch.Tensor] = None,
        prev_post: Optional[torch.Tensor] = None,
        prev_comb: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        # ==================================================================
        # DeepseekV4DecoderLayer.forward —— 一层的两半
        #
        #   前半：mHC 边界（hc_post 上一层的输出 + hc_pre 本层的输入归一化）
        #         → MQALayer（注意力；KV 读写、LayerSplit 预取都在里面）
        #   后半：MoE（路由 → DeepEP 派发 → 专家计算 → 合并）
        #         或 dense MLP（前若干层）
        #
        # 与三个重点机制的关系：
        #   · LayerSplit：完全封装在 MQALayer → KV 池内部，本层不感知
        #   · HiCache   ：不参与 forward，只在调度阶段做前缀命中/回载；
        #                 回载会改写 owner 的持久 buffer，因此 LS 池需要
        #                 invalidate_staging_for_hicache() 作废读状态
        #   · DSpark    ：本层若在捕获集合中，模型层会在层返回后取出 hidden
        #                 （见 DeepseekV4Model.forward 的捕获分支）
        # ==================================================================
        # 【块 0】本层是否启用跨层 mHC 融合。
        #   融合时：上一层的 hc_post 与本层的 hc_pre 合成一次 kernel，
        #   并把状态 (residual, post, comb) 延迟给下一层消费（见块 5）。
        #   ★ V4.1 不看本分支：DeepseekV41Config 固定 hc_pre_from_prev_sublayer=True，
        #     构造时把 use_fused 强制置 False，且模型层改走
        #     DecoderLayer.forward_hc_pre_from_prev（不是本函数）。
        #     因此本节及以下所有 use_fused 分支，对 V4.1 都是死代码，
        #     它们服务的是 V4 Pro / 其他 eager 路径。
        use_fused = self.use_fused_mhc_post_pre

        # 【块 1】注意力之前的 mHC 边界（融合路径）。
        #   一次 kernel 完成：上一层 hc_post（通道混合 + 残差）＋本层 hc_pre
        #   （Sinkhorn 权重 + 输入归一化）。fused 返回 None 表示当前形状/后端
        #   不支持，退回块 1' 的逐段执行——两条路径数学等价。
        if prev_residual is not None and use_fused:
            # Dispatch cascade: aiter HIP (gfx95) -> Triton (gfx95 small-batch
            # <=64 tokens, or gfx1250 all sizes) -> TileLang -> None.
            input_norm_weight = (
                self._input_layernorm_weight_bf16
                if self._input_layernorm_weight_bf16 is not None
                else self.input_layernorm.weight.data
            )
            fused = apply_mhc_post_pre_boundary(
                hidden_states,
                prev_residual,
                prev_post,
                prev_comb,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.hc_mult,
                self.rms_norm_eps,
                self.hc_eps,
                _MHC_POST_MULT_VALUE,
                self.hc_sinkhorn_iters,
                input_norm_weight,
                self.input_layernorm.variance_epsilon,
                fn_transpose=False,
            )
            if fused is not None:
                residual, hidden_states, post, comb, norm_fused = fused
                if not norm_fused:
                    # Triton fused post+pre (gfx95 small-batch or gfx1250) returns
                    # norm_fused=False — the input layernorm is NOT folded.
                    # gfx95 takes the fp8-quant path; gfx1250 takes plain layernorm.
                    hidden_states, x_quant = self._input_norm(
                        hidden_states, allow_aiter_quant=_is_gfx95_supported
                    )
                else:
                    x_quant = None
            else:
                hidden_states = self.hc_post(
                    hidden_states, prev_residual, prev_post, prev_comb
                )
                residual = hidden_states
                hidden_states, post, comb, norm_fused = self.hc_pre(
                    hidden_states,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    norm=self.input_layernorm,
                    forward_batch=forward_batch,
                )
                if not norm_fused:
                    # gfx1250 takes plain layernorm here
                    hidden_states, x_quant = self._input_norm(
                        hidden_states, allow_aiter_quant=_is_gfx95_supported
                    )
                else:
                    x_quant = None
        # 【块 1'】非融合路径：只做本层 hc_pre（上一层的 hc_post 已在上一层返回前完成）。
        else:
            residual = hidden_states
            hidden_states, post, comb, norm_fused = self.hc_pre(
                hidden_states,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm=self.input_layernorm,
                forward_batch=forward_batch,
            )
            if not norm_fused:
                # gfx1250 takes plain layernorm here
                hidden_states, x_quant = self._input_norm(
                    hidden_states, allow_aiter_quant=_is_gfx95_supported
                )
            else:
                x_quant = None

        # 【块 2】注意力本体 = MQALayer.forward。
        #   整条 forward 里唯一与 KV 打交道的入口，四件事都在里面：
        #     · 写 KV：SWA 写本地行；ratio 1/2 的 source 层还要跑压缩器
        #     · LayerSplit：发起取数（overlap 时在此之前的 Q 投影阶段发起）
        #     · LayerSplit：等待取数（attention 之前必须就绪）
        #     · 读 KV：由池把"非 owned 层"翻译成 staging buffer
        #   maybe_use_decode_attn_tp 只在 decode 阶段切 attention 的 TP 组，prefill 不干预。
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states = self.self_attn(
                x=hidden_states,
                positions=positions,
                forward_batch=forward_batch,
                x_quant=x_quant,
            )

        # 【块 3】FFN 之前的 mHC 边界（与块 1 对称）。
        #   融合路径一次完成"注意力输出 hc_post + FFN 输入 hc_pre"。
        if use_fused:
            post_attn_norm_weight = (
                self._post_attention_layernorm_weight_bf16
                if self._post_attention_layernorm_weight_bf16 is not None
                else self.post_attention_layernorm.weight.data
            )
            fused = apply_mhc_post_pre_boundary(
                hidden_states,
                residual,
                post,
                comb,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.hc_mult,
                self.rms_norm_eps,
                self.hc_eps,
                _MHC_POST_MULT_VALUE,
                self.hc_sinkhorn_iters,
                post_attn_norm_weight,
                self.post_attention_layernorm.variance_epsilon,
                fn_transpose=True,
            )
            if fused is not None:
                residual, hidden_states, post, comb, norm_fused = fused
                if not norm_fused:
                    hidden_states = self.post_attention_layernorm(hidden_states)
            else:
                hidden_states = self.hc_post(hidden_states, residual, post, comb)
                residual = hidden_states
                hidden_states, post, comb, norm_fused = self.hc_pre(
                    hidden_states,
                    self.hc_ffn_fn,
                    self.hc_ffn_scale,
                    self.hc_ffn_base,
                    norm=self.post_attention_layernorm,
                    forward_batch=forward_batch,
                )
                if not norm_fused:
                    hidden_states = self.post_attention_layernorm(hidden_states)
        else:
            hidden_states = self.hc_post(hidden_states, residual, post, comb)
            residual = hidden_states
            hidden_states, post, comb, norm_fused = self.hc_pre(
                hidden_states,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                norm=self.post_attention_layernorm,
                forward_batch=forward_batch,
            )
            if not norm_fused:
                hidden_states = self.post_attention_layernorm(hidden_states)

        # 【块 4】MoE / dense MLP 本体。
        #   prefill CP 下，注意力 all-gather 之后每个 rank 手里已是完整 batch，
        #   所以这里直接按完整 batch 做路由与 DeepEP 派发，不需要额外的 TP 收集。
        #   注意：这里不承担"省 KV"的职责——省 KV 的是 LayerSplit，不是 MoE。
        hidden_states = self._run_moe_ffn_dp_sync(
            hidden_states,
            forward_batch,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
        )

        # 【块 5】收尾。
        #   非融合：本层自己完成 hc_post，返回 (hidden, None, None, None)
        #   融合  ：把 (residual, post, comb) 延迟给下一层，最后一层由模型层补完
        if not use_fused:
            hidden_states = self.hc_post(hidden_states, residual, post, comb)
            return hidden_states, None, None, None

        # Return the deferred FFN hc_post state; the next layer consumes it with
        # cross-layer fusion, and the final layer is completed in DeepseekV4Model.
        return hidden_states, residual, post, comb

    @functools.cached_property
    def _can_fuse_attn_mhc(self) -> bool:
        """The static half of the attention fuse gate (dsv4.1 only); load-time
        facts, dropped by `refresh_mhc_norm_weight_cache`. Row capacity is the
        dynamic half, checked per forward via `can_fuse_all_reduce`."""
        return (
            get_parallel().tp_size == self.self_attn.attn_tp_size == 4
            and self.self_attn.wo_b.reduce_results
            and self.local_boundary.norm_fusable
            and mhc.can_fuse_post(self.hc_cfg)
        )

    @functools.cached_property
    def _can_fuse_ffn_mhc(self) -> bool:
        """The MoE counterpart of `_can_fuse_attn_mhc`."""
        return (
            self.mlp.tp_size == 4
            and get_moe_a2a_backend().is_none()
            and not self.mlp._shared_expert_tp1
            and not should_skip_post_experts_all_reduce(is_tp_path=True)
            and mhc.can_fuse_post(self.hc_cfg)
        )

    def forward_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        state: mhc.HcState,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids_global: torch.Tensor,
        seam_open: bool = True,
    ) -> mhc.HcState:
        """★ V4.1 真正走的层实现（eager ``forward`` 只服务 V4 Pro 等路径）。

        The layer's two hyper-connections, each collapsing with the previous one's
        pre-mix. ``seam_open`` is False when the late-layer tail narrows the rows after
        this layer, so nothing precomputed for the next one would still describe it.

        为什么 V4.1 走这条而不是 ``forward``：
          DeepseekV41Config 把 hc_pre_from_prev_sublayer 写死为 True（V4 Pro 默认
          False）。该配置有两个连锁效果：
            1. 构造时把 use_fused_mhc_post_pre 强制置 False（融合边界与
               "同子层 pre-mix" 的语义冲突），所以 ``forward`` 里的融合分支
               对 V4.1 是死代码；
            2. 模型层因此改走本方法——它不返回 (hidden, residual, post, comb)，
               而是用 mhc.HcState 把"上一层的 pre-mix 结果"直接交给下一层，
               两个子层（attn / ffn）各折叠一次。

        结构：两个内部函数 + 顺序调用
          run_attn_hc ：combine(pre) → 注意力 → run_attn_post（产生下一个 pre）
          run_ffn_hc  ：combine(pre) → MoE   → run_moe_post （产生下一个 pre）
        注意 seam_open=False 时不给下一层预算 pre——因为晚层尾段会把行数收窄，
        预先算好的 pre 就不再描述这些行。"""
        # ── 跳转地图（本节每个调用落到哪，逐条列出）──────────────────────
        #   self._init_boundaries()        → 本类 :3185，内部调 mhc.make_boundary
        #   mhc.use_stats_stream(...)      → models/deepseek_v4_mhc.py :223
        #   mhc.fork_stats_stream(...)     → deepseek_v4_mhc.py :395
        #   mhc.combine(...)               → deepseek_v4_mhc.py :402
        #                                     └─ _combine :419
        #                                         └─ kernels/ops/layernorm/mhc.hc_combine
        #   state.release()                → deepseek_v4_mhc.py :141（HcState.release）
        #   self.self_attn(...)            → MQALayer.forward（_build_self_attn :3145
        #                                     返回的就是 MQALayer）→ 再进 MQALayer 内部
        #   self.self_attn.maybe_use_decode_attn_tp → MQALayer 的上下文管理器
        #   mhc.run_attn_post(...)         → deepseek_v4_mhc.py :652
        #                                     ├─ AttnOutput 分支 → kernels/ops/communication/
        #                                     │   all_reduce_mhc_post_combine_norm
        #                                     └─ 否则 → _post_fusion(...)
        #   self._run_moe_ffn_dp_sync(...) → 本类 :3836（MoE 入口）
        #   mhc.run_moe_post(...)          → deepseek_v4_mhc.py :686
        #                                     ├─ deferred finalize 可融合 → 同一集合通信 kernel
        #                                     └─ 否则 → _post_fusion(...)
        #
        # ── 首次进入时解析两个边界 ──────────────────────────────────────
        self._init_boundaries()
        # 作用：把"本层 attn→ffn"和"本层 ffn→下一层 attn"这两个边界的
        #      norm 与能力（能否把下一层的 norm 折进本次 post）解析出来。
        #      ATTN[i]→MOE[i]  → local_boundary（post_attention_layernorm）
        #      MOE[i]→ATTN[i+1]→ next_boundary （下一层的 input_layernorm）
        #      延迟到首次 forward 才做：accepts_mxfp8 要等权重加载完成才定。
        # ── 侧流（把 H(X) 挪出关键路径）────────────────────────────────
        # ★ 这段有两个独立判据，缺一不可，但代码把它们放在了两处：
        #     ① 模式判据 mhc.use_stats_stream(cfg, fb, x)
        #          = cfg.pre_from_prev
        #            and decode_like（decode 或带 draft 的 target_verify）
        #            and (not is_sm90 or x.shape[0]==1 or 1<x.shape[0]<=64)
        #        ★ 它【只看模式，不看侧流是否存在】—— HCU 上这里会返回 True。
        #     ② 流是否存在 self.hc_stats_stream
        #          模型构造时才创建：
        #            _is_cuda and (is_blackwell or is_sm90)
        #            and SGLANG_OPT_USE_MULTI_STREAM_OVERLAP（默认 True）
        #            and config.hc_pre_from_prev_sublayer
        #        ★ HCU 上 _is_cuda 为假 ⇒ 恒为 None。
        #
        #   ⇒ HCU 上：①返回 True、②赋成 None，
        #     于是 fork_stats_stream / mix_stats / _compute_triplet 里
        #     所有 `if stats_stream is not None` 全部落空 → M 仍在主流程内联执行。
        #     也就是说：这个 if 在 HCU 上"看起来进了"，实际是空转（等价于不做）。
        #
        #   为什么要有侧流：H(X) 只依赖 X_l、不依赖 y_l，而它要赶在 post 写回之前
        #   完成；子层的执行时间就是可用的窗口（见 mhc 模块 docstring 的"带宽阶梯"）。
        #   为什么只在 decode-like 开：extend 时子层本身很长，重叠收益被淹没，
        #   而多一条流反而增加同步与显存占用。
        stats_stream = None
        if mhc.use_stats_stream(self.hc_cfg, forward_batch, state.residual):
            stats_stream = self.hc_stats_stream      # ← HCU 上这里是 None

        def run_attn_hc(state: mhc.HcState) -> mhc.HcState:
            """第一个子层：combine(pre) → 注意力 → post（并预算下一子层的 pre）。

            ★ 三个算子与本子层的相对位置（P 在 post 里，M 与 attention 并行）：

                R_j ─┬─► C: combine(pre_{j-1}, R_j) → x ──► [ATTENTION] ──► y
                     │        ↑ 用的是【上一子层】算的 pre            │
                     └─► M: mix_stats(R_j) ───────────────────────────┴─► P: post(y, R_j)
                             与 attention 并行（仅 CUDA）                    │
                             triplet_j = (pre_j, post_j, comb_j)              ├─► R_{j+1}
                                                                              └─► pre_j （给下一个子层的 C）

                ★ 错位：C 用 pre_{j-1}（上一子层给的），本子层算出的 pre_j 服务下一个子层。
                ★ 并行前提：M 只读 R_j、不读 y ⇒ 可与 attention 同时跑；
                  这也是 fork_stats_stream 放在 combine 之前的原因（让 side stream 提前起跑）。
                ★ HCU：stats_stream 恒 None ⇒ M 不并行，三者严格串行 C → ATTN → M → P。
            """
            assert self.attn_hc is not None
            residual = state.residual
            # ↑ 先把残差取出来单独持有：combine 之后 state 会被 release，
            #   但 post 阶段还要用这份残差。
            quantized = [] if self.self_attn.accepts_mxfp8_swizzled_input() else None
            # ↑ 只有注意力【吃 MXFP8 打散输入】时才给一个空 list（当作输出槽）：
            #   传进 combine 后，它在 norm 之后顺手量化，把 Mxfp8SwizzledInput
            #   塞进 quantized[0]；下游 attention 直接用，省一次独立量化 kernel。
            #
            # ★★ HCU 上这里【恒为 None】，整条 MXFP8 路径不走：
            #   accepts_mxfp8_swizzled_input()（v4.py:1547）的唯一判据是
            #       quant_method.mxfp8_dense_backend in (FLASHINFER_CUTEDSL,
            #                                            FLASHINFER_CUTLASS)
            #       and (method.use_mxfp8 or linear.block_fp8_mxfp8_ready)
            #   而 FLASHINFER_* 是 NVIDIA FlashInfer 的后端，HCU 无实现
            #   ⇒ 恒 False ⇒ quantized=None ⇒ _combine 里 `quantize=False`，
            #     norm 只产 bf16 x；attention 侧改用 INT8(hipBLASLt) 自行量化
            #     （见 806b89bf85 "适配 V4.1 wo_a 与 Markov head 的 INT8 hipBLASLt 投影"）。
            #   ⇒ 所以下面 combine 的第三个参数在 HCU 上永远是 None。
            mhc.fork_stats_stream(stats_stream)
            # ↑ 【不切流】。它只做一件事（mhc.py:709）：
            #       if stats_stream is not None:
            #           stats_stream.wait_stream(torch.cuda.current_stream())
            #   即让 side stream 从「当前流此刻的位置」往后排，之后 mix_stats
            #   才能在 side stream 上安全地读 residual。当前流本身不变。
            #
            # ★ 真正的切流发生在 mix_stats（mhc.py:585）：
            #       with torch.cuda.stream(stats_stream):
            #           coefficients = _mix_stats_impl(hc, x)
            #   而 combine 内部【从不切流】——与它"配对"的其实是 mix_stats。
            #
            # ★★ HCU 上 stats_stream 恒为 None（v4.py:5350 的三元构造要求
            #     _is_cuda && (is_blackwell || is_sm90)
            #     && SGLANG_OPT_USE_MULTI_STREAM_OVERLAP && hc_pre_from_prev_sublayer），
            #   ⇒ fork_stats_stream 是空操作，mix_stats 走内联（不切流），
            #     triplet 与 combine 都在主计算流上串行。
            x = mhc.combine(self.attn_hc, state, quantized)
            # ↑ 【子层输入】= norm(Σ_k pre[k] * R[k])
            #   入口处有短路：若上一次 post 已经留下了 state.input
            #   （HcQuantized / HcNormed），直接复用，不再重算。
            #   ★ combine 内部【不切流、不量化】：
            #     · 短路命中（state.input 是 HcNormed/HcQuantized）→ 直接返回 rows
            #     · 否则 _combine：hc_combine(pre·R) + norm（或融合版 hc_combine_norm）
            #     · quantized 非 None 时才在 norm 后追加一次量化（HCU 上为 None，不追加）
            #   本仓（HCU）：
            #     · quantized 恒 None（MXFP8 判据要求 FlashInfer 后端）
            #     · state.input 也恒 None —— 三个能产它的分支在这里都不可达
            #       （Mega 需 deepgemm 有 mega_mhc，实测没有；prefill 融合要求
            #        is_blackwell；AttnOutput 要求 ca_comm push plane）
            #     ⇒ combine 每次都走 _combine 现算（≈127 µs/子层）
            #     ⇒ 想让 combine 短路，先解决其中一条（HCU 上只有"Mega 的
            #        deepgemm 依赖"是现实路径）
            state.release()
            # ↑ 立刻清空 state.streams / pre / input：
            #   残差已被局部变量 residual 别住，这里放手是为了不再"钉住"
            #   那块显存（模型循环里还持有着 state 的旧引用）。
            del state
            world_size = self.self_attn.attn_tp_size

            fuse_all_reduce_mhc = self._can_fuse_attn_mhc and can_fuse_all_reduce(
                x.shape[0], self.hc_cfg.hidden
            )
            # ↑ 能否把"注意力输出的 all-reduce"与"mHC 的 post+combine+norm"
            #   合成一个集合通信 kernel（即 run_attn_post 的 AttnOutput 分支）。
            #
            # ★★ 三道独立的门，任一不成立即为 False（本仓三条全不成立）：
            #
            #   门① `_can_fuse_attn_mhc`（本文件 :4441，cached_property，load 时定死）
            #        return (tp_size == attn_tp_size == 4
            #                and wo_b.reduce_results
            #                and local_boundary.norm_fusable
            #                and mhc.can_fuse_post(hc_cfg))
            #        其中 `tp_size == attn_tp_size == 4` 是关键：这条融合是给
            #        「tp=4 且 attn_tp=4」的部署写的（四个 rank 各持 1/4，
            #        才需要跨 4 rank 归约）。
            #        ★ 本仓：tp_size=8、attn_tp_size=1（8 张卡全给 CP）
            #          ⇒ 8 == 1 == 4 不成立 ⇒ 门① False。
            #
            #   门② `mhc.can_fuse_post(hc_cfg)`（mhc.py:995，被门①包含）
            #        return (is_blackwell and pre_from_prev and mult==4
            #                and hidden==5120 and attn_dp_size==1 and not cp_prefill)
            #        ★ 本仓：is_blackwell=False（HCU）且 cp_prefill=True
            #          ⇒ 两处都不满足。
            #
            #   门③ `can_fuse_all_reduce(rows, hidden)`（动态，按 batch 判）
            #        if all_reduce_fusion.get_registered_comm(tp_size) is None:
            #            return False            ← 需要 ca_comm push plane
            #        return (rows <= 384 and rows <= num_push_blocks and fits_push_slot)
            #        ★ 本仓：HCU 没有 CustomAllReduceV2 的 push plane
            #          ⇒ get_registered_comm 返回 None ⇒ 直接 False。
            #
            # ★ 因为 `and` 短路，门① False 时门③ 连调用都不会发生 ——
            #   所以「行数太小/太大都不划算」这条 dynamic 判据在本仓是死代码。
            #
            # ★ 后果链（本仓恒为 False）：
            #     fuse_all_reduce_mhc=False
            #       → self_attn(..., defer_all_reduce=False)
            #       → MQALayer.forward 自己做完 attn_tp all-reduce（或 attn_tp=1 时无需）
            #       → 返回普通 Tensor，不产生 AttnOutput
            #       → run_attn_post 的 AttnOutput 分支永不进入
            #       → all_reduce_mhc_post_combine_norm 永不调用
            #       → combine 的 HcQuantized 短路永不命中（HcNormed 仅 Mega 可产）


            with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
                # ↑ 上下文管理器：decode 时临时换成另一套 TP 划分（attn_tp 与
                #   tp 不同），退出即还原。
                y = self.self_attn(
                    x=x,
                    positions=positions,
                    forward_batch=forward_batch,
                    x_quant=quantized[0] if quantized else None,
                    defer_all_reduce=fuse_all_reduce_mhc,
                )
                # ↑ 【注意力本体】→ MQALayer.forward
                #   defer_all_reduce=True 时它不自己 reduce，而是返回 AttnOutput
                #   （带着未归约的 partial），让 post 的集合通信 kernel 一起做。
            del x
            return mhc.run_attn_post(
                self.attn_hc,
                y,
                residual,
                stats_stream=stats_stream,
                next=self.local_boundary,
                world_size=world_size,
                mode=forward_batch.forward_mode,
            )
            # ↑ 【注意力 post】返回新的 HcState：
            #   · y 是 AttnOutput（融合路径）→ all_reduce_mhc_post_combine_norm
            #     一次 kernel 里做 all-reduce + post 混合 + 下一个 pre 的 combine+norm
            #   · 否则 → _post_fusion：算出新的 residual 与 pre，
            #     并尝试把 local_boundary.norm 折进去（norm_fusable 为真时）

        def run_ffn_hc(state: mhc.HcState) -> mhc.HcState:
            """第二个子层：combine(pre) → MoE → post（给下一层留 pre）。"""
            # ffn_hc 是 FFN 子层的 mHC 描述（pre/post 混合系数 + norm）。
            #   类型 → mhc.HcSubLayer（deepseek_v4_mhc.py:71）
            #   没有它说明这层 FFN 不走 mHC，不该进这个函数。
            assert self.ffn_hc is not None
            # 4 条残差流 [T, hc_mult, H]，字段来自 mhc.HcState（deepseek_v4_mhc.py:130）。
            #   末尾 post 要做混合；且下面 release 之后 state 上就取不到了，先存一份。
            residual = state.residual
            # 上一层的 post 可能已把 triplet（pre/post/comb 系数）算好、塞进 state.stats
            #   （Mega mHC 边界的产物，字段定义见 HcState / deepseek_v4_mhc.py:130）。
            #   有就复用，省一次 stats 计算。
            #   ┌─ 想看懂 triplet 是什么：    →  deepseek_v4_mhc.py:56   `HcTriplet`
            #   │     （三组系数的语义 + 谁算/谁存/谁用，都在那段注释里）
            #   ├─ 想看它怎么算出来：        →  deepseek_v4_mhc.py:244  `mix_stats`
            #   ├─ 想看它怎么被复用/短路：    →  deepseek_v4_mhc.py:919  `_compute_triplet`
            #   └─ 想看它存在哪：             →  deepseek_v4_mhc.py:357  `HcState.stats`
            #         （HcState 类上方另有一张「错位流水 / 六个融合点」总图）
            precomputed = state.stats
            # 只有没被预计算时，才 fork 旁路流。
            #   → mhc.fork_stats_stream（deepseek_v4_mhc.py:709）：
            #     只有 stats_stream 非 None 时才 wait_stream(当前流)，否则空操作。
            #   ★★ 关键：本仓（HCU）上 stats_stream 恒为 None，所以这里【不 fork】，
            #     triplet 就在下面主流程里内联算。原因在 deepseek_v4.py:5239 的构造条件：
            #       device_module.Stream() 只在 _is_cuda
            #         && (is_blackwell || is_sm90)
            #         && SGLANG_OPT_USE_MULTI_STREAM_OVERLAP
            #         && hc_pre_from_prev_sublayer 时为真，否则 None。
            #   ★ 即使将来在 CUDA 上跑，mhc.use_stats_stream（mhc:537）也只对
            #     【decode / target_verify】放行 —— prefill 永远不启用旁路流。
            #   即：注释里“与 MoE 并行”只在 NVIDIA + decode 场景成立。
            if precomputed is None:
                mhc.fork_stats_stream(stats_stream)
            # FFN 输入 = norm(Σ_k pre[k] · R[k])。
            #   → mhc.combine（deepseek_v4_mhc.py:410）：
            #     签名 combine(hc: HcSubLayer, state: HcState, quantized=None)
            #     内部先看 state.input 是否已是 HcNormed / HcQuantized，是则直接返回（短路）。
            x = mhc.combine(self.ffn_hc, state)
            # 立刻释放 HcState：它还持有 residual/input 的引用，MoE 期间用不到，
            #   早放掉能少占一份激活显存。→ HcState.release（同 HcState 定义处，mhc:130）
            state.release()
            # 清掉局部引用（release 之后它已是空壳），避免后面误用。
            del state
            # 下一层的"边界"（norm + 残差交接），类型 mhc.HcNextBoundary
            #   → deepseek_v4_mhc.py:187；由 self.next_boundary 提供（__init__ 里建好）。
            #   seam_open=False（尾段收窄行集合）时不给 —— next 是按【整批行】预计算的。
            nxt = self.next_boundary if seam_open else None
            # ── 融合判定：MoE 的 all-reduce 与 mHC 的 post 能不能合成一个 kernel ──
            #   融合的是这两件事（本来串行）：
            #     ① MoE post-experts 的 all-reduce（TP 组内把各 rank 的专家结果求和）
            #     ② mHC 的 post（把 y 按 post_mix 摊回 hc_mult 条流、与 comb·R 混合）
            #   合成后 → moe_finalize_all_reduce_mhc_post（mhc 里 :759 起的路径①-a/①-b）
            #
            # 判定①（结构）：_can_fuse_ffn_mhc（本类 property，deepseek_v4.py:4453）
            #   五个条件全真才为 True：
            #     · self.mlp.tp_size == 4
            #     · get_moe_a2a_backend().is_none()        ← ★ 我们是 megamoe，这里 False
            #     · not self.mlp._shared_expert_tp1
            #     · not should_skip_post_experts_all_reduce(is_tp_path=True)
            #     · mhc.can_fuse_post(self.hc_cfg)
            #   ★★ 因此本仓（--moe-a2a-backend megamoe）下 _can_fuse_ffn_mhc 恒为 False，
            #      fuse_all_reduce_mhc 也恒为 False → 走 run_moe_post 的普通路径（②），
            #      这条融合只对【非 a2a 的 TP 路径】生效。
            # 判定②（形状）：can_fuse_all_reduce
            #   → layers/quantization/mxfp4_flashinfer_trtllm_moe.py:545
            #   它要求「注册过的 push plane」（tp_group.ca_comm）+ num_tokens ≤ 384 +
            #   fits_push_slot(...)；没有 push plane 时 get_registered_comm 返回 None → False。
            #   ① 已为 False 时它不会被求值（短路）。
            #
            # ★★ 结论（HCU / megamoe 双 False）：
            #   · megamoe      → get_moe_a2a_backend().is_none() 为 False → ① False
            #   · HCU(gfx938)  → 没有 CustomAllReduceV2 的 push plane → ② 也会 False
            #   所以本仓 fuse_all_reduce_mhc 恒 False，_run_moe_ffn_dp_sync 拿到
            #   return_moe_output=False，run_moe_post（mhc:1100）走最后一行 _post_fusion。
            #   ★ HCU 上真正的融合在 _post_fusion 里（mhc:1004 起）：当 next.hc.fn_packed
            #     非空且 bf16 时，改走 mhc_mega_boundary（kernels/ops/layernorm/mhc.py），
            #     一个 kernel 做 post + 下一层 norm + 量化 + combine —— 与上面这条
            #     push-plane 融合是【两套不同的实现】，不要混为一谈。
            fuse_all_reduce_mhc = self._can_fuse_ffn_mhc and can_fuse_all_reduce(
                # token 数在融合 kernel 的上限内才允许融。
                x.shape[0], self.hc_cfg.hidden
            )
            # 跑 MoE → 本类 _run_moe_ffn_dp_sync（deepseek_v4.py:3712）
            #   它内部再调 self.mlp = DeepseekV2MoE.forward（deepseek_v2.py:1142）
            #   真正的 MoE 链在那边：router → LPLB solve → dispatch → experts → combine。
            y = self._run_moe_ffn_dp_sync(
                # FFN 的输入（4 条流已压成 1 条）。
                x,
                # 本批的 forward_batch（含 CP/DP/TP 元数据）。
                forward_batch,
                # 本 rank 的行 id（路由用；hash 路由时也用）。
                input_ids=input_ids,
                # 全局 token id（注意力-DP / CP 下路由需要全局视角）。
                input_ids_global=input_ids_global,
                # ★ 要融合时必须为 True：让 MoE 原样返回 MoEOutput（gemm2_out /
                #   expanded_idx / expert_weights / shared），而不是先自己 all-reduce
                #   成 hidden —— 否则 post 那边没东西可融，还多一次 reduce。
                return_moe_output=fuse_all_reduce_mhc,
            )
            # MoE 已用完输入，立刻放掉：峰值显存少一份 [T, H]。
            del x
            # FFN 的后处理：post 混合 + 可能的 all-reduce 融合（一次 kernel 做完）。
            #   → mhc.run_moe_post（deepseek_v4_mhc.py:1100）
            #   三条路：① push-plane 融合（需 CUDA ca_comm，HCU 不通）
            #            ② MoEOutput 非 deferred → 自己 finalize
            #            ③ 最后一行 _post_fusion（HCU 走这条，内含 mhc_mega_boundary）
            return mhc.run_moe_post(
                # 复用同一套混合系数描述（pre 已在 combine 用过）。
                self.ffn_hc,
                # 两种类型：Tensor → 普通 post；MoEOutput → deferred finalize。
                y,
                # 上面存的那份 4 条流（release 之后 state 上已没有）。
                residual,
                # 旁路流；这里汇合，等 triplet 算完。
                stats_stream=stats_stream,
                # 可选：把"下一层边界"一并做掉（norm / 量化下一层输入）。
                next=nxt,
                # ★ 是【MoE 的 TP 组】mlp.tp_size，不是 attn 的 tp_size。
                world_size=self.mlp.tp_size,
                # 外面已算好的 triplet；非 None 时 post 直接复用，不再重算。
                precomputed=precomputed,
            )
            # ↑ 【MoE post】三种走法（新分支加了 Mega mHC 边界）：
            #   ① Mega 边界：next.hc 非 None 且 fn_packed 已备好、mode 允许、
            #      y/residual 都是 bf16 → mhc_mega_boundary 一次算完
            #      post + norm + 量化 + 下一个 combine，并【返回 stats】
            #      （下一层的 run_ffn_hc 正是从 state.stats 取它，省一次重算）
            #   ② deferred finalize：out 是 MoEOutput 且 is_deferred_finalize(out.routed)
            #      且形状允许 → 走集合通信 kernel（finalize + shared add + all-reduce，
            #      若给了 next 还会顺手量化下一层的输入）
            #   ③ 否则 → 自己 finalize，然后 _post_fusion

        return run_ffn_hc(run_attn_hc(state))
        # ↑ 顺序固定：attn 子层 → ffn 子层。
        #   两个子层各"折叠"一次 mHC：
        #     combine(pre) 把 hc_mult 条流按上一层的 mixing 系数压成 1 条
        #     post(…)      把子层输出加回 hc_mult 条流，并算出【下一个】pre

    # 【MoE 入口】本层后半段：MoE（或 dense MLP）+ 必要的 DP 同步。
    #   三个角色的分工：
    #     · 路由：用 input_ids / input_ids_global 做专家选择；注意力-DP 下需要全局 id
    #     · 派发：DeepEP / a2a 按完整 batch 派发（CP 下每个 rank 都有完整 batch，
    #             所以这里不需要额外的 TP 收集）
    #     · 归约：专家输出合并，按需做 DP/TP 的 all-reduce
    #   与 KV 无关：本函数既不读也不写 KV。KV 显存问题全部在注意力侧（LayerSplit）解决。
    def _run_moe_ffn_dp_sync(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        input_ids: Optional[torch.Tensor],
        input_ids_global: Optional[torch.Tensor],
        return_moe_output: bool = False,
    ) -> Union[torch.Tensor, deepseek_v2.MoEOutput]:
        # ── HCU（本仓）的实际状态：CP=8 + megamoe ⇒ 只走一条直线 ──────────────
        #   _use_cp                  = True    （dsa_use_prefill_cp）
        #   _use_tp_moe_gather       = False   （要求 not _use_cp）
        #   _use_tp_attn_a2a_scatter = False   （要求 not _use_cp）
        #   _use_reduce_scatterv     = False   （依赖 gather）
        #   _use_reduce_scatter      = False   （依赖 gather）
        #   mlp_reduce_scatter       = True    ← CP 下恒 True：MoE 跳过内部 all-reduce
        #   _do_shared_local         = False   （依赖 gather）
        #   return_moe_output        = False   ← CP 下恒 False：y 是普通 Tensor
        #   ⇒ 数据流：hidden 原样进 self.mlp → forward_mega_moe →
        #             （dispatch 自己 all-to-all）→ GEMM → combine 归约 → 原样返回
        #   ⇒ 本函数对 HCU 而言几乎只是「设 mlp_reduce_scatter=True 然后调 mlp」，
        #      不产生任何额外的 gather / reduce_scatter。
        # ══════════════════════════════════════════════════════════════════════
        # 本函数回答一个问题：MoE 的输入/输出怎么在 CP / DP / TP 之间流转。
        # 下面四个开关互斥地决定「通信形态」，任意时刻只有一条路径真的走。
        #
        #   CP 激活         → 走 CP 分支（a2a=none 时自己做 gather/reduce_scatter；
        #                     a2a 非 none 时什么都不做，交给 kernel 的 all-to-all）
        #   DP-attn + 无 a2a → 走 gather/reduce_scatter（TP-MoE 分片，需跨 rank 汇总）
        #   DP-attn + 有 a2a → 走 a2a_scatter（先按 attn_tp 切，再让 a2a 送）
        #   都没有           → 直通，self.mlp 自己处理
        # ══════════════════════════════════════════════════════════════════════
        # ① CP 是否激活。★ HCU 用 dsa_use_prefill_cp（DSA 稀疏注意力的 CP 判据），
        #    其它平台用 is_cp_active。两者不等价：HCU 上只有 prefill 的 DSA 才叫 CP，
        #    decode 不算（那时 CP 已经退化成 SWA 局部窗口）。
        _use_cp = (
            dsa_use_prefill_cp(forward_batch)
            if _is_hcu
            else is_cp_active(forward_batch)
        )
        # ② DP-attention + 无 EP（a2a=none）时，每个 rank 只有自己那部分 token，
        #    但专家是按 TP 切在 intermediate 维上的 → 必须先把 token 聚到全局再算。
        #    ★ 要求 attn_dp_size > 1：只有 attn 做了 DP 才需要这一步。
        _use_tp_moe_gather = (
            not _use_cp
            and get_parallel().attn_dp_size > 1
            and get_moe_a2a_backend().is_none()
        )
        # ③ DP-attention + 有 EP（a2a 非 none）时，token 不需要提前聚：
        #    a2a 的 dispatch 本身就会按专家把 token 发到目标 rank。
        #    但 attention 是 TP 切的（attention 输出在各 attn_tp rank 上是部分和），
        #    所以要先按 attn_tp 切分，让后续 all_gather 把各段拼回完整 hidden。
        _use_tp_attn_a2a_scatter = (
            not _use_cp
            and get_parallel().attn_tp_size > 1
            and not get_moe_a2a_backend().is_none()
        )
        # symmetric gather+scatter for the no-EP TP-MoE dp-attn path:
        # all_gatherv gather (in self.mlp's dp_gather) + reduce_scatterv combine.
        # The experts ARE TP-sharded by intermediate (moe_tp_size==tp_size), so
        # the post-experts reduce is a SUM. reduce_scatterv does that sum+scatter
        # in ONE op, REPLACING the MoE-internal post-experts all_reduce — so we
        # MUST tell the MoE to skip it (mlp_reduce_scatter=True) or it
        # double-reduces. Env-gated via SGLANG_DP_USE_GATHERV, default OFF.
        _use_reduce_scatterv = (
            _use_tp_moe_gather
            and is_dp_gatherv_active()
            and forward_batch.dp_padding_mode is not None
            and not forward_batch.dp_padding_mode.is_max_len()
        )
        # SGLANG_DP_USE_REDUCE_SCATTER: in the MAX_LEN decode path (equal per-rank
        # padding, gatherv inactive, no EP), replace the MoE-internal post-experts
        # all_reduce + dp_scatter with an equal-chunk reduce_scatter. On ROCm this
        # uses the aiter custom kernel (so BOTH gather and combine are aiter custom),
        # elsewhere RCCL reduce_scatter; either way it cuts combine traffic ~2x vs
        # all_reduce. tp_size==attn_dp_size required so the global buffer splits
        # evenly into per-rank chunks.
        _use_reduce_scatter = (
            envs.SGLANG_DP_USE_REDUCE_SCATTER.get()
            and _use_tp_moe_gather
            and not _use_reduce_scatterv
            and not should_use_dp_reduce_scatterv()
            and forward_batch.dp_padding_mode is not None
            and forward_batch.dp_padding_mode.is_max_len()
            and get_parallel().tp_size == get_parallel().attn_dp_size
        )
        # ④ 告诉 MoE「post-experts 的 all-reduce 由我这边做，你别做」。
        #    否则会双份求和（reduce_scatter 已经 SUM 过一次）。
        #    ★★ HCU + megamoe 下：_use_cp=True → 这里【恒为 True】。
        #       含义：MoE 内部跳过 post-experts all-reduce，
        #       由 CP 的 combine（a2a 的 combine 已在 kernel 里做了归约）承接。
        mlp_reduce_scatter = (
            _use_cp
            or _use_reduce_scatterv
            or _use_reduce_scatter
            or (_use_tp_moe_gather and should_use_dp_reduce_scatterv())
        )
        # PoC (SGLANG_DP_SHARED_EXPERT_LOCAL): compute the replicated shared expert
        # on LOCAL hidden before the gather and add it back after the combine
        # (reduce_scatterv OR dp_scatter), instead of on the gathered global buffer.
        # Applies to BOTH prefill and decode: the shared expert is a per-token MLP,
        # so computing it on this rank's local tokens (M_local rows) is identical to
        # computing it on the gathered global buffer (M_global rows) and keeping the
        # local slice -- but costs 1/attn_dp_size the rows. With a replicated (TP1) shared
        # expert this cancels the TP1 "full-dim" cost in decode (M_local * dim ==
        # M_global * dim/tp), so decode no longer pays the ~attn_dp_size x penalty.
        _shared_local = None
        _do_shared_local = (
            _SHARED_EXPERT_LOCAL
            and _use_tp_moe_gather
            and getattr(self.mlp, "shared_experts", None) is not None
            and getattr(self.mlp, "_shared_expert_tp1", False)
        )
        # ══════════════════════════════════════════════════════════════════════
        # 【分支 A】CP 激活：把 CP 切开的序列重新拼起来
        # ══════════════════════════════════════════════════════════════════════
        if _use_cp:
            moe_a2a_backend = get_moe_a2a_backend()
            if moe_a2a_backend.is_none():
                # 无 EP：每个 CP rank 只有 1/8 的 token，MoE 必须看全序列 →
                #   自己 all-gather（interleave 布局，按 token 交错而非按块）。
                hidden_states = attn_cp_interleave_gather(hidden_states)
            else:
                # ★★ 本仓走这里（CP + megamoe）：【什么都不做】。
                #    原因：megamoe 的 dispatch 本身就会跨 rank 按专家 all-to-all，
                #    它需要的是「本 rank 的局部 token」而不是全局序列 —— 提前 gather
                #    反而会重复搬运。assert 只做合法性检查，不做数据变换。
                assert (
                    moe_a2a_backend.is_deepep()
                    or moe_a2a_backend.is_megamoe()
                    or moe_a2a_backend.is_mori()
                ), (
                    "CP requires moe_a2a_backend in ('deepep', 'megamoe', 'mori'), "
                    f"got {moe_a2a_backend.value!r}."
                )
        elif _use_tp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            if _do_shared_local and local_hidden_states.shape[0] > 0:
                _shared_local = self.mlp._forward_shared_experts(local_hidden_states)
            # self_attn has already reduced across attention TP, so these hidden
            # states are replicated and must not be summed by a partial gather.
            dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
        _a2a_scatter_chunks: Optional[List[torch.Tensor]] = None
        if _use_tp_attn_a2a_scatter:
            s, r = get_parallel().attn_tp_size, get_parallel().attn_tp_rank
            _a2a_scatter_chunks = list(hidden_states.tensor_split(s))
            hidden_states = _a2a_scatter_chunks[r].contiguous()
            # DSpark next-token layers are not hash-routed and intentionally do not
            # carry token IDs. Only split IDs for callers that actually provide them.
            if input_ids is not None:
                input_ids = input_ids.tensor_split(s)[r].contiguous()
            if input_ids_global is not None:
                input_ids_global = input_ids_global.tensor_split(s)[r].contiguous()
        # Skip the MoE-internal post-experts all_reduce when we will do the
        # reduce via reduce_scatterv/reduce_scatter at the combine below
        # (else double-reduce).
        gathered_rows = (
            _every_row_routed(forward_batch, hidden_states.shape[0])
            if _use_cp and get_moe_a2a_backend().is_none()
            else nullcontext()
        )
        # ══════════════════════════════════════════════════════════════════════
        # 【核心调用】把 hidden 交给 MoE
        #   · scoped(mlp_reduce_scatter=...) 把「跳过内部 all-reduce」这个约定
        #     写进 forward context，MoE 内部（DeepseekV2MoE / megamoe）会读它
        #   · gathered_rows：CP + 无 a2a 时用 _every_row_routed 包一层，
        #     让 MoE 知道「所有行都是被路由的」；本仓（megamoe）是 nullcontext
        # ══════════════════════════════════════════════════════════════════════
        with (
            get_forward().scoped(mlp_reduce_scatter=mlp_reduce_scatter),
            gathered_rows,
        ):
            # ★ return_moe_output 在 CP / gather / a2a_scatter 任一成立时被强制为 False：
            #   因为那三种情况下 MoE 的输出还要经过本函数后面的 gather/reduce_scatter，
            #   不能把「未归约的 MoEOutput」直接交给上游 post。
            #   ⇒ 本仓（CP=True）恒为 False，run_ffn_hc 拿到的 y 是普通 Tensor。
            return_moe_output = (
                return_moe_output
                and not _use_cp
                and not _use_tp_moe_gather
                and not _use_tp_attn_a2a_scatter
            )
            # → DeepseekV2MoE.forward（deepseek_v2.py:1142）
            #   四路分派的第一支就是 should_use_mega_moe（megamoe.py:480）；
            #   本仓（a2a=megamoe + 权重已建 + token ≤ 4096）走 forward_mega_moe（mega_moe.py:538）：
            #     router → LPLB solve → dispatch → mega_moe_fp8_kernel_unified → combine
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                skip_shared_experts=_do_shared_local,
                return_moe_output=return_moe_output,
            )

        # ══════════════════════════════════════════════════════════════════════
        # 【分支 C】MoE 之后：把结果还给本 rank
        # ══════════════════════════════════════════════════════════════════════
        if _use_cp and get_moe_a2a_backend().is_none():
            # CP + 无 EP：上面 gather 过，这里做对称的 reduce_scatter
            #   （求和 + 把本 rank 那段还回来，一次完成）
            # ★ 本仓（megamoe）不走这里：a2a 的 combine 已经在 kernel 里做完了归约。
            hidden_states = attn_cp_interleave_reduce_scatter(hidden_states)
        elif _use_tp_moe_gather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            if should_use_dp_reduce_scatterv() or _use_reduce_scatterv:
                # SUM the TP-sharded per-rank partial expert outputs AND scatter
                # each rank its own token slice, in one op. Correct because the
                # MoE-internal all_reduce was skipped (mlp_reduce_scatter above).
                # This is the symmetric inverse of the all_gatherv gather.
                get_parallel().tp_group.reduce_scatterv(
                    global_hidden_states,
                    output=hidden_states,
                    sizes=get_dp_global_num_tokens(),
                )
            elif _use_reduce_scatter:
                # Equal-chunk reduce_scatter: SUM the TP-sharded per-rank partial
                # expert outputs AND scatter each rank its own (MAX_LEN-padded)
                # token chunk in one op (symmetric inverse of the MAX_LEN
                # all_gather). Correct because the MoE-internal all_reduce was
                # skipped (mlp_reduce_scatter above). dp_reduce_scatter_tensor
                # routes to the equal-chunk reduce_scatter_tensor here (its
                # variable-length reduce_scatterv branch is gated by
                # is_dp_gatherv_active(), which is False under MAX_LEN), which in
                # turn uses the aiter custom kernel when it fits (else RCCL).
                dp_reduce_scatter_tensor(hidden_states, global_hidden_states)
            else:
                dp_scatter(hidden_states, global_hidden_states, forward_batch)
            # PoC: add the locally-computed shared-expert output to this rank's
            # reduce-scattered / dp-scattered local slice (skipped inside self.mlp
            # above). Covers both prefill (gatherv) and decode (dp_scatter).
            if _shared_local is not None:
                n = hidden_states.shape[0]
                hidden_states = hidden_states + _shared_local[:n]
        if _use_tp_attn_a2a_scatter:
            assert _a2a_scatter_chunks is not None
            gathered = [torch.empty_like(t) for t in _a2a_scatter_chunks]
            attn_tp_all_gather(gathered, hidden_states.contiguous())
            hidden_states = torch.cat(gathered)
        return hidden_states

    # ------------------------------------------------------------------
    # TBO op decomposition (prefill two-batch-overlap, EP / mori path)
    #
    # These mirror the NON-fused branch of ``forward`` (cross-layer mHC
    # fusion is disabled under TBO, so every layer is self-contained), split
    # into ops so the operations engine can overlap one ubatch's MoE a2a
    # dispatch/combine with the other ubatch's attention + expert GEMM.
    # The MoE ops themselves (op_gate / op_select_experts / op_dispatch_a/b /
    # op_experts / op_combine_a/b / op_shared_experts / op_output) are reused
    # as-is from ``self.mlp`` (DeepseekV2MoE) — they decompose ``forward_deepep``.
    # ------------------------------------------------------------------
    def op_mhc_prepare_attn(
        self,
        state,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor] = None,
        tbo_subbatch_index: Optional[int] = None,
        **kwargs,
    ):
        # Non-fused attention-side mHC pre + input layernorm.
        attn_residual = hidden_states
        hidden_states, post, comb, norm_fused = self.hc_pre(
            hidden_states,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            norm=self.input_layernorm,
            forward_batch=forward_batch,
        )
        if not norm_fused:
            hidden_states, x_quant = self._input_norm(hidden_states)
        else:
            x_quant = None

        state.attn_residual = attn_residual
        state.attn_post = post
        state.attn_comb = comb
        state.hidden_states_after_input_norm = hidden_states
        state.attn_x_quant = x_quant
        # mori's op_output slices final_hidden_states[:num_tokens].
        if get_moe_a2a_backend().is_mori():
            state.num_tokens = attn_residual.shape[0]
        state.update(
            dict(
                forward_batch=forward_batch,
                positions=positions,
                tbo_subbatch_index=tbo_subbatch_index,
            )
        )

    def op_mhc_post_attn_pre_mlp(self, state):
        # Close the attention mHC (hc_post), then open the FFN-side mHC pre +
        # post-attention layernorm. Produces the 2D MoE input.
        #
        # Pop each boundary tensor from the state EXACTLY ONCE, up front, and
        # reuse the locals for both the fused attempt and the non-fused
        # fallback. apply_mhc_post_pre_boundary() returns None when it declines
        # to fuse -- most importantly for the 0-token DP two-batch-overlap idle
        # ubatch -- in which case control must fall through to the unfused
        # hc_post. Popping in the fused call's arguments and again in the
        # fallback would double-pop -> KeyError: 'hidden_states_after_attn' on
        # every idle DP rank. use_fused_mhc_post_pre is on whenever the aiter
        # gfx95 mHC path is available (is_cross_layer_mhc_fusion_enabled), so
        # this fallback is reached under DP regardless of the TileLang env.
        hidden_states_after_attn = state.pop("hidden_states_after_attn")
        attn_residual = state.pop("attn_residual")
        attn_post = state.pop("attn_post")
        attn_comb = state.pop("attn_comb")

        if self.use_fused_mhc_post_pre:
            post_attn_norm_weight = (
                self._post_attention_layernorm_weight_bf16
                if self._post_attention_layernorm_weight_bf16 is not None
                else self.post_attention_layernorm.weight.data
            )
            fused = apply_mhc_post_pre_boundary(
                hidden_states_after_attn,
                attn_residual,
                attn_post,
                attn_comb,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.hc_mult,
                self.rms_norm_eps,
                self.hc_eps,
                _MHC_POST_MULT_VALUE,
                self.hc_sinkhorn_iters,
                post_attn_norm_weight,
                self.post_attention_layernorm.variance_epsilon,
                fn_transpose=True,
            )
            if fused is not None:
                ffn_residual, hidden_states, post, comb, norm_fused = fused
                if not norm_fused:
                    # The Triton fused post+pre skips the post-attention
                    # layernorm (norm_fused=False); apply it before the MoE,
                    # matching the unfused hc_pre path below.
                    hidden_states = self.post_attention_layernorm(hidden_states)
                state.ffn_residual = ffn_residual
                state.ffn_post = post
                state.ffn_comb = comb
                state.hidden_states_mlp_input = hidden_states
                return

        hidden_states = self.hc_post(
            hidden_states_after_attn,
            attn_residual,
            attn_post,
            attn_comb,
        )
        ffn_residual = hidden_states
        hidden_states, post, comb, norm_fused = self.hc_pre(
            hidden_states,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm=self.post_attention_layernorm,
            forward_batch=state.forward_batch,
        )
        if not norm_fused:
            hidden_states = self.post_attention_layernorm(hidden_states)
        state.ffn_residual = ffn_residual
        state.ffn_post = post
        state.ffn_comb = comb
        state.hidden_states_mlp_input = hidden_states

    def op_mhc_postprocess(self, state):
        # Close the FFN mHC (hc_post) and emit the next layer's input dict.
        hidden_states = self.hc_post(
            state.pop("hidden_states_mlp_output"),
            state.pop("ffn_residual"),
            state.pop("ffn_post"),
            state.pop("ffn_comb"),
        )
        output = dict(
            positions=state.positions,
            hidden_states=hidden_states,
            # DSV4 non-fused layers carry no residual across layers; the key is
            # required by the next layer's op_mhc_prepare_attn (ignored) and by
            # _model_forward_tbo_merge_outputs (None -> None).
            residual=None,
            forward_batch=state.forward_batch,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )
        state.clear(
            expect_keys={
                "positions",
                "forward_batch",
                "tbo_subbatch_index",
            }
        )
        return output

    # ------------------------------------------------------------------
    # Non-EP (DP TP-MoE) TBO ops. Overlap the DP all_gatherv (pre-MoE gather)
    # + reduce_scatterv (post-MoE combine) with the OTHER ubatch's attn+MoE
    # compute. Used when moe_a2a_backend is "none" (DP-attention, TP-MoE) —
    # the path ATOM uses for DSV4 (+~7.7% prefill). Replaces the EP mori
    # op_dispatch/op_combine. op_mhc_* and op_attn are reused (local hidden).
    # ------------------------------------------------------------------
    def op_gather_a(self, state):
        # Launch the all_gatherv (local hidden -> global buffer) + the input_ids
        # replicate-gather on the shared comm stream; record an event.
        fb = state.forward_batch
        local = state.pop("hidden_states_mlp_input")  # LOCAL [M_local, hidden]
        # Shared-expert-local: compute on LOCAL hidden before the gather; added
        # back after the combine (same as the non-fused forward). Skipped in the
        # global MoE via skip_shared_experts.
        do_shared_local = (
            _SHARED_EXPERT_LOCAL
            and getattr(self.mlp, "shared_experts", None) is not None
            and getattr(self.mlp, "_shared_expert_tp1", False)
        )
        state.do_shared_local = do_shared_local
        state.shared_local = (
            self.mlp._forward_shared_experts(local)
            if (do_shared_local and local.shape[0] > 0)
            else None
        )
        # Persistent grow-only scratch (keyed per ubatch) instead of a fresh
        # torch.empty each layer -> stops the allocator's `reserved` from
        # ballooning at large prefill chunks. input_ids_global is gathered ONCE
        # per ubatch in _forward_layers_tbo (cached on fb), not here.
        sub = state.tbo_subbatch_index
        global_rows = get_global_dp_buffer_len()
        global_hidden = get_tbo_persistent_buffer(
            ("gh", sub), global_rows, local.shape[1], local.dtype, local.device
        )
        comm = get_dp_tbo_comm_stream()
        compute = torch.cuda.current_stream()
        with torch.cuda.stream(comm):
            comm.wait_stream(compute)
            dp_gather_partial(global_hidden, local, fb)
            state.gather_event = _tbo_event(("gather", sub))
            state.gather_event.record(comm)
        state.gather_keepalive = local
        state.global_hidden = global_hidden

    def op_gather_b(self, state):
        torch.cuda.current_stream().wait_event(state.pop("gather_event"))
        # Compute now ordered after the gather -> the gather input is safe to
        # release (freed on the compute stream, no record_stream deferral).
        state.pop("gather_keepalive")

    def op_moe(self, state):
        # MoE (gate/topk/experts) on the GLOBAL gathered buffer. mlp_reduce_scatter
        # skips the MoE-internal all_reduce (we reduce_scatterv in op_combine).
        fb = state.forward_batch
        global_hidden = state.pop("global_hidden")
        global_ids = fb._tbo_global_input_ids
        with get_forward().scoped(mlp_reduce_scatter=True):
            state.global_expert_out = self.mlp(
                global_hidden,
                fb,
                input_ids=global_ids,
                input_ids_global=global_ids,
                skip_shared_experts=state.do_shared_local,
            )

    def op_combine_a(self, state):
        # Launch reduce_scatterv (global partial expert sums -> per-rank local) on
        # the comm stream; record an event. Symmetric inverse of the all_gatherv.
        global_out = state.pop("global_expert_out")
        local_out = get_tbo_persistent_buffer(
            ("lo", state.tbo_subbatch_index),
            get_local_dp_buffer_len(),
            global_out.shape[1],
            global_out.dtype,
            global_out.device,
        )
        state.combine_event = dp_reduce_scatterv_async(
            local_out,
            global_out,
            get_dp_global_num_tokens(),
            event_key=("combine", state.tbo_subbatch_index),
        )
        state.local_out = local_out
        # Keep the (variable-size) MoE output alive until op_combine_b waits on
        # the combine event (replaces record_stream; avoids reserved churn).
        state.combine_keepalive = global_out

    def op_combine_b(self, state):
        torch.cuda.current_stream().wait_event(state.pop("combine_event"))
        state.pop("combine_keepalive")
        hidden = state.pop("local_out")
        shared_local = state.pop("shared_local")
        state.pop("do_shared_local")
        if shared_local is not None:
            n = hidden.shape[0]
            hidden = hidden + shared_local[:n]
        state.hidden_states_mlp_output = hidden


_logged_mid_chunk_decoder_skip = False


def _log_mid_chunk_decoder_skip_once(end_layer: int) -> None:
    global _logged_mid_chunk_decoder_skip
    if not _logged_mid_chunk_decoder_skip:
        _logged_mid_chunk_decoder_skip = True
        logger.info(
            "Mid-chunk prefill stops after layer %d (SGLANG_DSV41_SKIP_MID_CHUNK_DECODER)",
            end_layer - 1,
        )


def _scatter_tail_rows(
    tail: LateLayerTail, rows: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    # Rows outside the tail are never read (see _check_late_layer_tail_readers).
    full = rows.new_empty((num_tokens, rows.shape[1]))
    if tail.contiguous_start is not None:
        # Bounded: a CP-padded extend (HCU) carries padding rows past the tail.
        end = tail.contiguous_start + rows.shape[0]
        full[tail.contiguous_start : end].copy_(rows)
    else:
        full[tail.token_indices] = rows[: tail.token_indices.shape[0]]
    return full


def _scatter_global_tail_rows(
    tail: LateLayerTail, rows: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    # CP-gathered tail rows are in global tail order; place them in the global extend.
    full = rows.new_empty((num_tokens, *rows.shape[1:]))
    full[tail.global_token_indices] = rows
    return full


class DeepseekV4Model(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.hidden_size = config.hidden_size
        if self.pp_group.is_first_rank:
            embedding_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                enable_tp=not is_dp_attention_enabled(),
                quant_config=embedding_quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.rms_norm_eps = config.rms_norm_eps
        # HCU retains the five-stream topology required by its dedicated DSV4
        # CP/MegaMoE path; generic HIP keeps the official opt-in behavior.
        use_stream_pool = (
            _is_hcu
            or _is_cuda
            or (
                _is_hip
                and not _is_hcu
                and (
                    envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                )
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        )
        device_module = torch.get_device_module()
        num_alt_streams = 5 if (_is_cuda or _is_hcu or _is_npu) else 2
        self.alt_streams = (
            [device_module.Stream() for _ in range(num_alt_streams)]
            if use_stream_pool
            else None
        )
        # Routed-MoE input pre-quant, separate from the attention/indexer and
        # shared-expert streams.
        self.moe_routed_quant_stream = (
            device_module.Stream()
            if _is_cuda
            and config.hc_pre_from_prev_sublayer
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            else None
        )
        # One shared stream for all layers; every sublayer joins it before
        # reusing its residual.
        self.hc_stats_stream = (
            device_module.Stream()
            if _is_cuda
            and (get_platform().is_blackwell or get_platform().is_sm90)
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and config.hc_pre_from_prev_sublayer
            else None
        )
        self.engram_layout = EngramLayout.from_config(config)
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: DeepseekV4DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_streams=self.alt_streams,
                engram_layout=self.engram_layout,
                hc_stats_stream=self.hc_stats_stream,
                moe_routed_quant_stream=self.moe_routed_quant_stream,
            ),
            prefix=add_prefix("layers", prefix),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.gemm_output_zero_allocator_size = 0
        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        self.norm_eps = config.rms_norm_eps
        self.hc_pre_from_prev_sublayer = config.hc_pre_from_prev_sublayer
        self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
        if self.pp_group.is_last_rank and not self.hc_pre_from_prev_sublayer:
            (
                self.hc_head_fn,
                self.hc_head_base,
                self.hc_head_scale,
            ) = make_hc_head_params(hc_mult, config.hidden_size)
        # --language-only zeroes vision_n_layers, but image spans still arrive
        # as precomputed embeddings and must bypass Engram like the vision path.
        self.engram_skips_image_tokens = config.model_type == "deepseek_v41" and (
            config.vision_n_layers > 0 or getattr(config, "language_only", False)
        )
        self.engram_hasher = None
        if self.engram_layout is not None:
            self.engram_hasher = EngramHasher.from_config(
                config,
                self.engram_layout,
                # Keyed on the model type, not vision_n_layers: a role that
                # drops the tower still sees image pad ids from the tokenizer.
                image_token_id=(
                    config.image_token_id
                    if config.model_type == "deepseek_v41"
                    else None
                ),
            )

        self.use_fused_mhc_post_pre = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )

        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        if self.dsa_enable_prefill_cp:
            self.cp_size = get_parallel().attn_cp_size

        self.dspark_layers_to_capture: Optional[List[int]] = None

        # Decoder SWA bounded replay: layers past the last kv_source layer run over
        # each request's last SWA_WINDOW extend tokens only.
        #
        # ★ decoder bounded replay 的分界线就在这里：
        #   最后一个 kv_source 层（V4.1 是 L20）之后的层都算"晚层"，它们
        #   不自建压缩记忆，直接读 source 层产出的 C1/C2，所以只需要最后
        #   SWA_WINDOW 个 token 的局部窗口就够。
        #
        # 下面的 assert 是整条优化成立的前提：晚层若自带压缩（ratio 4/128），
        # 就必须见过全部 token，不能只算尾段。V4.1 的 ratio ⊆ {0,1,2} 满足该前提。
        self.late_layer_start: Optional[int] = None
        if get_exec().features.enable_decoder_swa_bounded_replay:
            assert config.kv_source_layer_ids, (
                "decoder SWA bounded replay needs kv_source_layer_ids"
            )
            self.late_layer_start = max(config.kv_source_layer_ids) + 1
            late_ratios = set(
                config.compress_ratios[self.late_layer_start : config.num_hidden_layers]
            )
            assert late_ratios <= {
                0,
                1,
            }, f"late layers must not compress on their own, got ratios {late_ratios}"

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def hc_head(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        if x.numel() > 0:
            if _is_xpu:
                return get_mhc_ops().fused_hc_head(
                    x.contiguous(),
                    hc_fn,
                    hc_scale,
                    hc_base,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                )
            from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

            return fused_hc_head(
                x.contiguous(),
                hc_fn,
                hc_scale,
                hc_base,
                norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
            )
        return hc_head_torch(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def _check_late_layer_tail_readers(self, forward_batch: ForwardBatch) -> None:
        # Rows outside the tail are never computed past the last kv_source layer.
        #
        # 这是 decoder SWA bounded replay 的正确性护栏：晚层只算了每请求最后
        # 128 行，因此任何"需要读到尾段之外那些行"的请求都必须被拒绝，而不是
        # 悄悄返回错的 logprob：
        #   · CaptureHiddenMode.FULL 且非 DSpark 捕获 → 需要全部 prompt 行的 hidden
        #   · 需要 prompt logprob（logprob_start_len 早于 prompt 末尾）→ 需要那些行
        # 允许的情形：只要所有 prompt 行的 hidden 都要（即不裁剪），或者只关心
        # 输出 token 的 logprob。
        if (
            forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
            and self.dspark_layers_to_capture is None
        ):
            raise ValueError(
                "decoder SWA bounded replay cannot capture hidden states of all "
                "prompt tokens"
            )
        if forward_batch.return_logprob and any(
            start < n
            for start, n in zip(
                forward_batch.extend_logprob_start_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
            )
        ):
            raise ValueError(
                "decoder SWA bounded replay cannot return logprobs of prompt tokens; "
                "set logprob_start_len to the prompt length"
            )

    def _forward_layers_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids: torch.Tensor,
        input_ids_global: torch.Tensor,
        capture_dspark: bool,
        dspark_aux_hidden_states: AuxHiddenStateAccumulator,
        dspark_layers_to_capture: Optional[List[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[LateLayerTail]]:
        # 【块 1】约束：本路径不支持 PP。原因是 mHC 的 pre-mix 状态要在层间原样传递，
        #   跨 PP stage 的 IPC 目前没有把它序列化的协议。
        assert self.pp_group.world_size == 1, "pre-mix hand-off across PP is not wired"
        hash_ids = None
        # 【块 2】是否处于 prefill CP 的 extend。
        #   HCU 用 dsa_use_prefill_cp（legacy 元数据），其他平台用 is_cp_active（策略 CP）。
        #   该标志决定 engram 哈希要不要按"全序列算完再取本 rank 行"处理。
        cp_extend = (
        # 【块 3】Engram（n-gram 哈希记忆）的输入准备。
        #   n-gram 哈希需要每个 token 的"前驱"，所以 CP 下必须先用全序列算哈希、
        #   再按 (rank, cp_size) 步长取本 rank 的行——不能只拿本地 token 算，
        #   否则跨 rank 边界的那几个 n-gram 会算错。
        #   末尾按 hidden 行数补零（执行 padding 行）。
            dsa_use_prefill_cp(forward_batch)
            if _is_hcu
            else is_cp_active(forward_batch)
        ) and forward_batch.forward_mode.is_extend()
        if self.engram_hasher is not None:
            if cp_extend:
                # n-gram hashing needs each token's predecessors: hash the whole prompt
                # Legacy HCU round-robin metadata has total_seq_lens=0. Keep its
                # global execution padding, matching forward_batch.positions;
                # EngramHasher masks padding and commits only real requests.
                total = (
                    forward_batch.input_ids.shape[0]
                    if _is_hcu
                    else int(forward_batch.attn_cp_metadata.total_seq_lens)
                )
                # ★ 这里取的是 forward_batch.input_ids，不是上面被重绑的局部
                #   变量 input_ids —— 这一点最容易看混：
                #     · 局部 input_ids  ：已被 cp_round_robin_input_ids 切成
                #                        rank-local（或 rank-major 重排）
                #     · forward_batch.input_ids：整个 forward 都没被改过，
                #                        仍是【切分前的全序列】
                #   CP 只改"局部变量"，不改 batch 字段，所以全序列在这里还能拿到。
                #
                #   为什么必须用全序列：n-gram 哈希要看每个 token 的前 n-1 个前驱，
                #   而前驱可能落在别的 rank 上。若只拿本地 token 算，
                #   跨 rank 边界的那些 n-gram 全错（比例约 (n-1)/cp_size）。
                #   EngramHasher 内部也有断言把这条写明：
                #     "engram extend needs global token ids before CP sharding"
                global_ids = forward_batch.input_ids[:total]
                if self.engram_hasher.image_token_id is not None:
                    # forward_batch.input_ids misses the image-pad remap the
                    # caller applied to input_ids; redo it on the global ids.
                    global_ids = global_ids.masked_fill(
                        global_ids >= MM_PAD_SHIFT_VALUE,
                        self.engram_hasher.image_token_id,
                    )
                # ① 哈希是在【全局】行上算的：
                #      hash_ids 形状 [total, L, C]
                #        total = 全局行数（含执行 padding），例 136
                #        L     = engram 层数，C = n-gram 阶数
                #      第 i 行 = 全局第 i 个 token 的哈希（已用前驱算好）
                hash_ids = self.engram_hasher(global_ids, forward_batch)
                parallel = get_parallel()
                # ② 取本 rank 的行，规则与切 hidden 完全一致（i % cp_size）：
                #      [rank::cp] 的第 k 项 = 全局第 rank + k*cp 行
                #      正好等于 cp_split_and_rebuild_data 里本 rank 的第 k 行。
                #      例：cp=8、total=136 → 每个 rank 17 行。
                #    为什么可以直接切：哈希是【逐行独立】的（每行的前驱已在
                #    全局输入里算进去），所以切行不破坏结果。
                hash_ids = hash_ids[parallel.attn_cp_rank :: parallel.attn_cp_size]
                # ③ 本 rank 的 hidden 可能比切片多几行 —— 那是"每 rank 物理长度
                #    对齐"补出来的（cp_v2 的 pad_local_rows / per_rank_actual_token
                #    会把它对齐到 cp_size 的倍数；例如逻辑 17 行 → 物理 24 行）。
                #    这些行没有真实 token，补【全零哈希】占位即可，
                #    保证与 hidden 逐行对齐、后续按行索引不越界。
                pad_rows = hidden_states.shape[0] - hash_ids.shape[0]
                if pad_rows > 0:
                    hash_ids = torch.cat(
                        [hash_ids, hash_ids.new_zeros(pad_rows, *hash_ids.shape[1:])]
                    )
            elif (
                forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph()
            ):
                hash_ids = bcg_deepseek_v4_engram_hash_ids(
                    self.engram_hasher, input_ids
                )
            else:
                hash_ids = self.engram_hasher(input_ids, forward_batch)
        # 【块 4】decoder bounded replay 的分支：决定本次层循环跑到哪一层、
        #   以及是否要在中途把行数切换到"尾段"。
        #
        #   两种"早停"各不相同，别混：
        #     · end_layer < self.end_layer → 后面的层【根本不执行】（mid-chunk）
        #     · tail != None              → 层照跑，但在 late_layer_start 处
        #                                   【把行换成尾段】（最后一段 chunk）
        #
        #   三分支：
        #     ① 未开 replay（late_layer_start is None）
        #          end_layer = 全部层，tail = None —— 普通全量 prefill
        #     ② 开了 + 本批是中段 chunk（skip_late_layers 为真）
        #          end_layer = late_layer_start —— 晚层这些行没人读，直接不跑
        #          判据见 _skips_late_layers：每请求在本 chunk 之后还有
        #          ≥ SWA_WINDOW 个 prompt token
        #     ③ 开了 + 本批是最后一段
        #          tail = tail_forward_metadata.late_layer_tail，
        #          到 late_layer_start 时按 tail.rows 切行（见块 7）
        #
        #   进入前先 _check_late_layer_tail_readers 做护栏：要 prompt logprob /
        #   全量 prompt hidden 的请求直接拒绝（晚层没算那些行）。
        #
        #   ★ 一个容易困惑的点：SWA 是逐请求、逐位置不同的，为什么这里
        #     可以按【批】做决定？—— 两者不在同一层：
        #       · 窗口本身：逐【行】表达。swa_topk_lengths[i] = min(128, 该行位置+1)、
        #         窗口下界 floor 也是每行一个值、swa_page_indices[i] 每行一串页。
        #         所以一个 kernel 天然能处理"各请求窗口长度不同"。
        #       · "晚层要不要全量行"：只能批级，因为一次 forward 只有一个层循环、
        #         一套张量形状。所以用 all() 保守判定：
        #           _skips_late_layers 要求【每个】请求都还剩 ≥ SWA_WINDOW 个
        #           prompt token 才整批跳过；只要有一个请求已经到最后一段，
        #           就整批不跳（跑晚层）。
        #       · 尾段长度本身也是逐请求的：min(128, extend_len)，靠 ragged
        #         拼接 + extend_seq_lens 表达（例 extend=[200,37] → 尾长 [128,37]）。
        #     混合批（部分请求已到末尾、部分还在中段）时退化为"多算一点"：
        #     中段那些请求的尾行位置 > 128 之后才会被读到，写了也没人读，无害。
        #
        #   ★ ③ 里为什么可以假定 tail_forward_metadata 非 None：
        #     它由 init_forward_metadata 按三个条件建：
        #        enable_decoder_swa_bounded_replay（等价于 late_layer_start 非 None）
        #        and is_extend_without_speculative()
        #        and not skip_late_layers
        #     与这里进 ③ 的条件完全镜像，所以成立。
        #
        #   ★ is_extend_without_speculative()（forward_batch_info.py）：
        #        is_extend() and not is_target_verify()
        #     is_extend() 包含 {EXTEND, MIXED, TARGET_VERIFY, SPLIT_PREFILL,
        #     DLLM_EXTEND}（DRAFT_EXTEND_V2 默认不算），而 TARGET_VERIFY 是
        #     投机验证步 —— 它也叫"extend"，但不是新 prompt，没有"晚层只算
        #     尾行"的语义（_can_run_tbo 的注释也点了这条 "MTP target-verify
        #     also reports is_extend()"）。所以要减掉它。
        #     注意 MIXED（chunked prefill 里含 decode）仍在这个集合里，
        #     而 _skips_late_layers 内部只认 == EXTEND，所以 MIXED 会走 ③。
        tail = None
        end_layer = self.end_layer
        if (
            self.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            self._check_late_layer_tail_readers(forward_batch)
            attn_backend = get_attn_backend()
            # ── 【skip_late_layers 从哪来】backend 每次 forward 自己算的，不是模型判的 ──
            #   deepseek_v4_backend.py:4168  init_forward_metadata()
            #     :4169  self.skip_late_layers = False                                ← 先清零
            #     :4179  self.skip_late_layers = self._skips_late_layers(forward_batch) ← 真正赋值
            #   判据 _skips_late_layers()（:2572）三项全真才为 True：
            #     · self.skip_mid_chunk_decoder（:1887，进程级能力：
            #         enable_decoder_swa_bounded_replay and SGLANG_DSV41_SKIP_MID_CHUNK_DECODER）
            #     · forward_batch.forward_mode == ForwardMode.EXTEND      （MIXED 不算）
            #     · all(orig_seq_len - seq_len >= SWA_WINDOW)             （SWA_WINDOW = 128，:208）
            #   同一函数里 tail_forward_metadata 的条件是 `not skip_late_layers` →
            #   两者互为镜像：True 时 tail 必为 None；False 时 tail 才可能被建出来。
            if getattr(attn_backend, "skip_late_layers", False):
                # A mid-chunk prefill: nothing reads the later layers' rows.
                end_layer = self.late_layer_start
                _log_mid_chunk_decoder_skip_once(end_layer)
            else:
                # 注意这里只取【行清单】，不是整份元数据：
                #   attn_backend.tail_forward_metadata : DSV4Metadata  尾段的整份元数据
                #     └─ late_layer_tail : LateLayerTail               尾段的"行描述"
                # 块 4 只需要"哪些行"（token_indices / positions /
                # extend_seq_lens / real_rows），整份元数据要等走到
                # late_layer_start 时才由 enter_late_layer_tail 整体换上
                # （那时才切 self.forward_metadata 指针）。
                tail = attn_backend.tail_forward_metadata.late_layer_tail
        # 【块 5】mHC 状态初始化。
        #   HcState 携带 residual 与"上一层的 pre-mix"；本路径的层不返回元组，
        #   而是返回新的 HcState，从而把 pre 直接交给下一层。
        #   assert not sp_active：mHC 假设每 rank 持有完整 token 行。
        saved_full = None
        # A pending post never meets a residual reader: the HIP boundary's defer_post
        # gate excludes Engram/DSpark-capture layers and the model end.
        # mHC assumes full token rows per rank; LayerNorm SP needs its own path.
        assert not get_forward().sp_active
        state = mhc.HcState(hidden_states)
        # Batch-invariant by design (see fused_boundary_allowed): the layer loop below
        # must not re-evaluate it, and it must stay False whenever a tail is in play.
        fused_boundary = _is_hip and _hip.fused_boundary_allowed(forward_batch, tail)
        for i in range(self.start_layer, end_layer):
            # 【块 7】进入晚层的切换点：把整个批从"全序列行"收窄成"每请求尾段行"。
            #   state / input_ids / positions / hash_ids 全部按 tail.rows 取行；
            #   saved_full 保存原状，循环结束后由 exit_late_layer_tail 还原。
            #   ★ 这一步是 bounded replay 的实质：晚层只算这 128 行，
            #     因此晚层的 SWA KV 也只有这些行被写。
            if tail is not None and i == self.late_layer_start:
                # Decode reaches back at most SWA_WINDOW positions.
                saved_full = attn_backend.enter_late_layer_tail(forward_batch)
                state = state.take_rows(tail.rows)
                input_ids, input_ids_global = (
                    tail.rows(input_ids),
                    tail.rows(input_ids_global),
                )
                positions = tail.positions
                if hash_ids is not None:
                    hash_ids = tail.rows(hash_ids)
            # 【块 8】Engram 注入：把 n-gram 记忆加进残差（只在本层配置了 engram 时）。
            #   V4.1 的多模态特例：图像占位 token 保留 engram 之前的值。
            #   尾段模式下不需要额外取行——此处 state 已是尾段。
            #
            # ★ engram(...) 最终落到哪（三层，都是"查表 + 线性 + gated add"）：
            #     self.layers[i].engram(...)                layers/engram.py  Engram.forward
            #       ├─ ① self.embed(hash_ids, ...)          EngramEmbedding.forward
            #       │       └─ engram_gather(...)           kernels/ops/embeddings/engram_gather.py
            #       │          输入 fp8 e4m3 表 + e8m0 block scale，
            #       │          gather 时按块反量化成 bf16（零行 = id 不在本分片）
            #       │     shared 布局：整表一次 gather
            #       │     非 shared   ：每 TP rank 只查自己那段行 → 未拥有填 0
            #       │                   → all_reduce 合并（恰好一份非零）
            #       │     CP(=cp_all_tokens)：先在 CP 组 all_gather【索引】，
            #       │                  各 rank 用同一批索引查表，再取本 rank 切片
            #       │     DP-attention：先用 get_global_dp_buffer_len 把各 rank 索引拼起来
            #       ├─ ② self.wkv(emb.flatten(-2))          ReplicatedLinear（MXFP8 GEMM）
            #       │     [T, n_cols, dim] → [T, n_cols*dim] → [T, (hc_mult+1)*dim]
            #       └─ ③ engram_gate(x, kv, q_weight, k_weight, eps, clamp)
            #              └─ fused_engram_gate(...)        kernels/ops/embeddings/engram_gate.py
            #                  kv 的布局 = hc_mult 个 key + 1 个共享 value；
            #                  每个 hc 通道用各自的 key 与那个 value 算 gate，
            #                  于是【同一个 value 被加进所有通道副本】。
            #
            #   hash_ids 形状 [T, n_engram_layers, n_hash_cols]，
            #   这里 [:, engram.layer_hash_index] 取【本层这一列】→ [T, n_hash_cols]。
            engram = self.layers[i].engram
            if engram is not None:
                before_engram = state.residual
                hidden_states = engram(
                    state.residual,
                    hash_ids[:, engram.layer_hash_index],
                    forward_batch,
                    cp_all_tokens=cp_extend,
                )
                # Only multimodal placeholders become image_token_id, so a text-only
                # batch skips this full-residual where.
                if (
                    self.engram_skips_image_tokens
                    and forward_batch.contains_mm_inputs()
                ):
                    hidden_states = torch.where(
                        (input_ids == self.config.image_token_id)[:, None, None],
                        before_engram,
                        hidden_states,
                    )
                state = state.with_residual(hidden_states)
            # 【块 9】DSpark 捕获点（V4.1 的真实位置）。
            #   捕获的是"本层的注意力输入"——即 state.residual，在 combine/pre 之后、
            #   注意力之前，不是层输出。draft 模型据此在这些层上起草。
            #   若本层在尾段之前，捕获要先按 tail 取行，保证与后续读取的行序一致；
            #   这也解释了为什么 mid-chunk 跳过晚层时，捕获列表仍要在循环外补齐。
            if capture_dspark and i in dspark_layers_to_capture:
                # The draft head reads the attention input of its target layers.
                aux = state.residual
                if tail is not None and i < self.late_layer_start:
                    aux = tail.rows(aux)
                dspark_aux_hidden_states.append(aux.mean(dim=1))
            # 【块 10】层执行上下文：图路径下不加专家分布记录（捕获期不能插观测），
            #   否则记录当前层号。
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                # 【块 11】HIP 专用快路径：一层内的 mHC 边界被融进单个 kernel。
                #   与块 12 语义等价，只是省掉多次 kernel 启动。
                #
                # ★ HCU 会不会进这里？—— 不会，恒走块 12。两个条件逐个看：
                #   ① _is_hip            ：HCU 上是 True（is_hcu() 第一句就要求 is_hip()；
                #                           HCU 是 HIP 后端，gcn arch 为 gfx936/938/928）
                #   ② hc_boundary_fused  ：在 DecoderLayer.__init__ 里由
                #                           _hip.init_decoder_layer 设定为
                #                             _is_gfx95_supported
                #                             and hc_pre_from_prev_sublayer
                #                             and hc_mult == 4
                #                           而 is_gfx95_supported() 要求 gcnArchName 里
                #                           含 "gfx95" —— HCU 的 arch 是 gfx936/938/928，
                #                           所以这里恒为 False。
                #   ⇒ True and False → 跳过，走下面的 forward_hc_pre_from_prev。
                #
                #   块 11 到底省了什么：把本层 FFN 的 hc_post 推迟（HcPending），
                #   留到下一层的边界 kernel 里和它的 hc_pre 一起算 —— 一次启动代替
                #   两次；数值结果与块 12 完全一致（见 forward_layer_fused_boundary
                #   的 docstring，以及 defer_post 在 Engram / DSpark 捕获层上的例外）。
                #
                # ★ 但要说清"HCU 走块 12 没有损失"这句话不严谨：
                #   HCU 上【确实少了这次融合】，代价是每层多一次 kernel 启动。
                #   量级估计：40 层 × ~1 次 × 2~4 µs ≈ 80~160 µs / 次 forward；
                #   相对千 token 级 prefill（几十 ms）< 1%，decode 步里约 0.5~1%。
                #   所以准确说法是"没有相对回退"，而不是"没有优化空间"。
                #
                # ★ 为什么 V4.1 拿不到【TileLang 那套】跨层 post+pre 融合：
                #   ①【真约束，与平台无关】hc_pre_from_prev_sublayer=True
                #        → 构造时强制 use_fused_mhc_post_pre=False
                #        （deepseek_v4.py:3821-3827，源码注释原话：
                #         "The fused post+pre boundary bakes in the
                #          same-sublayer pre-mix." —— 而 V4.1 的 pre 已由
                #          上一层顺带算出，没有"同子层 pre"可烘进去）。
                #        这条只看配置，换什么平台都不成立。
                #   ②【平台约束，但只针对 TileLang 那一套】
                #        is_cross_layer_mhc_fusion_enabled() 里有 not is_hcu()，
                #        上游注释 "HCU has no TileLang mHC kernel"。
                #        ★ 这句只说明 HCU 没有 TileLang kernel，
                #          【不等于 HCU 没有 mHC 融合】—— HCU 另有两条路，见下。
                #
                # ★ HCU 实际可用的两套融合（都不是 TileLang）：
                #   A. hc_boundary_fused —— 控制流融合（post 推迟，下个边界一起算）
                #      实现：kernels/ops/layernorm/mhc_boundary_hip.py（Triton/HIP）
                #            的 hc_boundary_fused_deferred(...)
                #      开关：SGLANG_HCU_FUSED_MHC_BOUNDARY=1（默认 0），
                #            deepseek_v4_hip.py 的判据含 (_is_hcu and env) ⇒ HCU 可开
                #      范围：fused_boundary_allowed() —— HCU 只允许
                #            decode / target_verify 且 tail 为空；prefill 仍走 lightop
                #      ⇒ 它就是"post 推迟 + 下个边界一起算"，HcPending 协议现成
                #   B. mhc_mega_boundary —— 数据流融合
                #      （P + 下一子层 C + 下一子层 M 一个 kernel）
                #      实现：deepgemm 的 mega_mhc / mega_mhc_prepare_fn
                #            （需把 /alexjlzheng/deepgemm-mhc 前置到 PYTHONPATH；
                #              实测该前缀下 gcnArch=gfx938、签名含 fn_packed）
                #      开关：SGLANG_HCU_MEGA_MHC_OPT=1（默认 1）、
                #            SGLANG_HCU_MEGA_MHC_BACKEND=auto
                #      范围：prefill + decode 都行，但要求 next.hc.fn_packed 非空
                #            与 mode 透传（后者即 G3，见 run_moe_post 注释）
                #
                # ★ 结论（2026-11-13 修正）：缺的不是"kernel"，而是
                #   「V4.1 语义不允许 TileLang 那套 post+pre」这一点；
                #   HCU 的两条替代路径已分别覆盖 decode（A）与 prefill+decode（B）。
                #   原文写"HCU 上没有对应实现 → hc_boundary_fused 恒 False"是错的：
                #   hc_boundary_fused_deferred 就在 mhc_boundary_hip.py 里。
                if fused_boundary and self.layers[i].hc_boundary_fused:
                    state = _hip.forward_layer_fused_boundary(
                        self,
                        i,
                        state,
                        positions=positions,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                        capture_dspark=capture_dspark,
                    )
                    continue
                # 【块 12】常规路径：带"上一层的 pre-mix"跑本层（见 DecoderLayer.forward_hc_pre_from_prev）。
                #   seam_open 与尾段相关：尾段切换发生在下一层时，不预先算下一层的 pre。
                #   这里是注意力与 MoE 的真正入口，KV 读写全部发生在这一层调用内部。
                state = self.layers[i].forward_hc_pre_from_prev(
                    positions=positions,
                    state=state,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                    seam_open=tail is None,
                )
        # The last run layer may have deferred its post to the next one.
        # 【块 13】收尾物化：最后一层可能把 hc_post 延迟了，这里补完。
        #   若因 mid-chunk 只跑了前半段层，DSpark 仍需把列表补齐（用当前 residual），
        #   因为捕获列表必须完整，否则 draft 侧会缺层。
        state = state.materialized(self.layers[end_layer - 1].hc_cfg)
        if end_layer < self.end_layer and capture_dspark:
            # Keep the capture list whole; these rows precede every SWA window
            # that later reads them, the DSpark draft's included.
            for i in sorted(dspark_layers_to_capture):
                if i >= end_layer:
                    dspark_aux_hidden_states.append(state.residual.mean(dim=1))
        # 【块 14】退出尾段并返回：还原 forward_batch 的全序列视图，
        #   返回 (residual, pre, tail)。pre 供模型层用 hc_combine 算出最终 hidden。
        if saved_full is not None:
            attn_backend.exit_late_layer_tail(saved_full, forward_batch)
            return state.residual, state.pre, tail
        return state.residual, state.pre, None

    def _can_run_tbo(self, forward_batch: ForwardBatch) -> bool:
        """DSV4 prefill-only two-batch-overlap gate.

        TBO batch prep (tbo_split_seq_index / tbo_children) is populated
        model-agnostically when --enable-two-batch-overlap is set and the
        DP-attention preparer allows it (mori `normal` mode permits prefill
        TBO). We additionally restrict to prefill (EXTEND), single PP, and
        non-CP paths supported by the DSV4 op strategy.
        """
        from sglang.srt.layers.moe import is_tbo_enabled

        path_ok = not is_cp_active(forward_batch) and (
            not _is_hip
            or not get_moe_a2a_backend().is_none()
            or get_parallel().attn_dp_size > 1
        )
        return (
            is_tbo_enabled()
            and forward_batch.can_run_tbo
            and forward_batch.tbo_children is not None
            and forward_batch.global_forward_mode is not None
            # MTP target-verify also reports is_extend(); only real prefill
            # should enter the prefill TBO strategy.
            and forward_batch.global_forward_mode.is_extend_without_speculative()
            and path_ok
            and self.pp_group.world_size == 1
        )

    def _forward_layers_tbo(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.batch_overlap.operations import execute_overlapped_operations
        from sglang.srt.batch_overlap.operations_strategy import OperationsStrategy
        from sglang.srt.batch_overlap.two_batch_overlap import (
            _model_forward_filter_inputs,
            _model_forward_tbo_merge_outputs,
        )

        layers = [self.layers[i] for i in range(self.start_layer, self.end_layer)]
        operations_strategy = OperationsStrategy.init_new_tbo(
            layers, forward_batch.global_forward_mode
        )

        # Split the per-rank batch into the 2 ubatches (token-range slice + pad
        # to tbo_padded_len). residual is unused by the DSV4 non-fused layer ops.
        inputs_arr = [
            _model_forward_filter_inputs(
                hidden_states=hidden_states,
                residual=None,
                positions=positions,
                output_forward_batch=child,
                tbo_subbatch_index=idx,
            )
            for idx, child in enumerate(forward_batch.tbo_children)
        ]

        # Non-EP DP TP-MoE: the per-ubatch DP gather/combine (op_gather/op_combine)
        # needs each ubatch's per-rank token counts, but tbo_padded_len is computed
        # per-rank locally (not synced). All-gather both ubatches' padded lengths
        # once across DP ranks, then populate each child's global_num_tokens +
        # global_dp_buffer_len so the gatherv/reduce_scatterv buffers size correctly.
        if get_moe_a2a_backend().is_none() and get_parallel().attn_dp_size > 1:
            tp_group = get_parallel().tp_group
            world = tp_group.world_size
            children = forward_batch.tbo_children
            local_lens = torch.tensor(
                [int(c.tbo_padded_len) for c in children],
                dtype=torch.int64,
                device=hidden_states.device,
            )
            gathered = torch.empty(
                (world, local_lens.shape[0]),
                dtype=torch.int64,
                device=hidden_states.device,
            )
            tp_group.all_gather_into_tensor(gathered, local_lens)
            gathered_cpu = gathered.tolist()
            rank = tp_group.rank_in_group
            for idx, child in enumerate(children):
                sizes = [gathered_cpu[r][idx] for r in range(world)]
                child.global_num_tokens_cpu = sizes
                child.global_num_tokens_gpu = gathered[:, idx].contiguous()
                child.global_dp_buffer_len = sum(sizes)
                # Gather the ubatch's input_ids -> global ONCE here (cached on the
                # child) instead of per-layer in op_gather_a. The hash MoE reads
                # the SAME global ids every layer, so 61x2 per-layer all_gatherv of
                # VARYING size (-> RCCL registers a new internal buffer per size ->
                # HSA_STATUS_ERROR_OUT_OF_RESOURCES) collapses to 1 per ubatch.
                local_ids = child.input_ids
                rows = sizes[rank]
                if local_ids.shape[0] < rows:
                    padded_ids = local_ids.new_zeros((rows,))
                    padded_ids[: local_ids.shape[0]] = local_ids
                elif local_ids.shape[0] > rows:
                    padded_ids = local_ids[:rows]
                else:
                    padded_ids = local_ids
                gids = torch.empty(
                    (sum(sizes),), dtype=local_ids.dtype, device=local_ids.device
                )
                tp_group.all_gatherv(padded_ids, sizes=sizes, output=gids)
                child._tbo_global_input_ids = gids

        outputs_arr = execute_overlapped_operations(
            inputs_arr=inputs_arr,
            operations_arr=[operations_strategy.operations] * 2,
            delta_stages=[0, operations_strategy.tbo_delta_stages],
        )

        hidden_states, _ = _model_forward_tbo_merge_outputs(
            outputs_arr[0], outputs_arr[1], hidden_states.shape[0]
        )
        return hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        # ==================================================================
        # DeepseekV4Model.forward —— 整个 forward 的主干（骨架，按阶段读）
        #
        # ① 输入准备：embedding（首 rank）或 PP 接续；mHC 通道广播
        # ② Prefill CP 切分：把 [总 token] 切成 [本 rank 的 token]
        #      legacy 路径（HCU 在用）在这里切；策略路径（cp_v2）在 runner 里切
        # ③ 确定 DSpark aux 捕获集合（哪些层的 hidden 要留给 draft 模型）
        # ④ 判定是否走 TBO（two-batch-overlap）；捕获 DSpark 时不走
        # ⑤ 层循环：每层 = mHC 边界 → MQALayer（注意力 + KV 读写）→ MoE
        #      ★ LayerSplit / HiCache 的钩子都在 MQALayer 和 KV 池内部，
        #        本函数只负责把 forward_batch / positions 正确切好传下去
        # ⑥ 输出 CP all-gather：把各 rank 的 token 还原成完整序列
        # ⑦ DSpark aux 打包 + PP 转发
        # ⑧ 交给 ForCausalLM 出 logits（本函数只返回 hidden/aux）
        #
        # 读代码时的关键区分：
        #   - "计算怎么切" 由本函数决定（②⑥）
        #   - "KV 存在哪、从哪读" 由 KV 池决定（LayerSplit / HiCache）
        #   - "KV 传不传给 D" 由 disaggregation 决定
        #   三者互不耦合，出问题时先定位属于哪一类。
        # ==================================================================
        cp_v2_active = is_cp_v2_active(forward_batch)
        use_prefill_cp = (
            dsa_use_prefill_cp(forward_batch)
            if _is_hcu
            else is_cp_active(forward_batch)
        )
        incoming_pd_aux_hidden_states: List[torch.Tensor] = []
        local_dspark_aux_hidden_states: List[torch.Tensor] = []
        deferred_mhc_input = None
        mhc_cp_split_done = False
        # 【块 1】输入准备。
        #   首 rank：embedding + mHC 通道复制（hidden 变成 [tokens, hc_mult, hidden]）。
        #     例外：HCU legacy CP 下若马上要切 token，可推迟复制，避免"先复制再切"的浪费。
        #   非首 rank：从 PP 通道取 hidden（2D），这里 unflatten 回 3D mHC 形状。
        #
        # ==================================================================
        # 「推迟复制」这条捷径的七道门 + 两条下游出口
        # ==================================================================
        # 默认行为（else 分支）：
        #     hc_broadcast(x, hc_mult): [T, H] → [T, hc_mult, H]，每个通道都是 x 的副本
        #     （mHC 的初始 residual 需要 hc_mult 份相同的 hidden）
        #   然后【块 ②】再按 CP 把手行切掉 7/8。于是先 materialize T×hc_mult 行、
        #   再扔掉 7/8 —— hc_mult=4 时白写 3.5 份。
        #
        # 推迟路径（deferred_mhc_input）省掉的正是这部分：
        #   先不复制，带着 2D 的 x 继续往下走，等 run_tbo 判定完（第 4950 行）再：
        #     · not run_tbo → _repeat_mhc_input_on_cp_rank()
        #         直接产出 [T/cp, hc_mult, H]：取行 + 复制通道一步完成
        #         （LightOp 有融合 kernel mhc_repeat_cp_sglang，否则回退
        #           x[cp_rank::cp_size].unsqueeze(1).repeat(1, hc_mult, 1)）
        #         并置 mhc_cp_split_done=True，让块 ② 跳过 hidden 的切分
        #         （positions/input_ids 仍要切，见块 ②）
        #     · run_tbo → 退回朴素 repeat：TBO 先把【全行】分给孩子，
        #       每个孩子在各自流里再切，融合不成立
        #
        # ★ 七道门（任一不成立就走 hc_broadcast）：
        #     ① _FUSE_MHC_REPEAT_CP_SPLIT     环境变量开关，
        #        默认 False（environ.py: SGLANG_DSV4_FUSE_MHC_REPEAT_CP_SPLIT=EnvBool(False)）
        #        → 本部署未设置，所以【默认走 else，不推迟】
        #     ② _is_hcu                        只有 HCU 的 legacy CP 有这套融合
        #     ③ use_prefill_cp                 本批是 prefill 且开了 CP
        #     ④ not cp_v2_active               HCU 恒真（enable_cp_v2() 对 HCU 是 False）
        #     ⑤ is_dsa_prefill_cp_round_robin_split()  interleave 切法（隔 cp_size 取 1）
        #     ⑥ is_extend_without_speculative()       带投机的 extend 不算
        #     ⑦ _can_defer_mhc_repeat_cp_split  —— 关键：要求"能证明无需 pad"
        #          · hidden 是 2D、非空、hc_mult>0、cp_size>1、rank 合法
        #          · num_tokens % cp_size == 0（否则切不匀，得 pad，就不融合）
        #          · sum(extend_seq_lens_cpu) == num_tokens（CPU 元数据自洽，
        #            不需要读设备值）
        #          · _original_num_tokens 为空或等于 num_tokens（没被 pad 过）
        #          · input_ids / positions / out_cache_loc 的行数都 == num_tokens
        # ==================================================================
        if self.pp_group.is_first_rank:
            # 首 stage：把 token id 变成 hidden。
            #   两条输入路径：常规 embed_tokens；或调用方直接给 input_embeds
            #   （embedding 模型 / 多模态特征已算好，跳过词表）。
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            # 接下来把 2D hidden 变成 mHC 需要的 3D（hc_mult 条残差流）。
            #   默认 `hc_broadcast` 直接复制 hc_mult 份；
            #   但 HCU legacy CP 下可以【推迟复制】到切完 token 之后
            #   （省掉"先造 4 份再扔掉 7/8"的浪费）—— 七道门见上面那段长注释。
            if (
                _FUSE_MHC_REPEAT_CP_SPLIT
                and _is_hcu
                and use_prefill_cp
                and not cp_v2_active
                and is_dsa_prefill_cp_round_robin_split()
                and forward_batch.forward_mode.is_extend_without_speculative()
                and _can_defer_mhc_repeat_cp_split(
                    hidden_states,
                    forward_batch,
                    self.hc_mult,
                    get_parallel().attn_cp_size,
                    get_parallel().attn_cp_rank,
                )
            ):
                # The intervening DP gather consumes input_ids, not hidden
                # states. Defer until run_tbo decides whether full rows are needed.
                deferred_mhc_input = hidden_states
            else:
                from sglang.kernels.ops.layernorm.mhc import hc_broadcast

                hidden_states = hc_broadcast(hidden_states, self.hc_mult)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            incoming_pd_aux_hidden_states = [
                pp_proxy_tensors[key]
                for key in sorted(
                    key
                    for key in pp_proxy_tensors.tensors
                    if key.startswith("pd_aux_hidden_states_")
                )
            ]
            # Unflatten 2D PP IPC tensor back to 3D mHC shape.
            if hidden_states.ndim == 2:
                hidden_states = hidden_states.view(
                    hidden_states.shape[0], self.hc_mult, self.hidden_size
                )

        # 【块 2】构造 input_ids_global。
        #
        # ==================================================================
        # 前置背景：MoE 到底在算什么（不了解 MoEGate 时先读这段）
        # ==================================================================
        # ① 位置：mHC pre → attention → mHC post → 【MoE】→ mHC post
        #    MoE 就是替代 dense FFN 的那一层。
        #
        # ② 五步（每 token 独立）：
        #      gate 打分   logits = x @ W_gateᵀ                 → [T, 384]
        #      加偏置      logits += e_score_correction_bias     (384,)
        #      打分函数    sqrtsoftplus(logits)                 ← 逐专家独立变换
        #                  （不用 softmax：避免专家之间抢同一个归一化分母）
        #      top-k       每 token 选 6 个专家 → (expert_id[6], weight[6])
        #                  weight 再乘 routed_scaling_factor = 1.5
        #      分发+计算+合并
        #                  6 份输入分别送进对应专家的 MLP（mxfp4 / SwiGLU clamp 10），
        #                  输出按 weight 加权求和 → [T, 5120]
        #      共享专家    1 个，所有 token 都过，输出直接相加
        #
        # ③ MoEGate 只有两张表，没有别的：
        #      weight (384, 5120)          每个专家一个"打分向量"；
        #                                  ★【每个 rank 全量复制】——因为每个 rank
        #                                  都要给所有 token 打分，才知道哪些 token
        #                                  选了自己的专家（专家本身是按号分片的）
        #      e_score_correction_bias (384,)
        #                                  noaux_tc 的负载均衡补偿，推理时加到 logits
        #   参数极小（≈2M ≈ 4MB），所以复制它几乎不占显存。
        #
        # ④ 分发形态二选一（本文件下面两节有详细对照）：
        #      TP-MoE（无 a2a）：拼成全量行 → 每 rank 算全量 gate → 只算本地专家
        #                        → all_reduce 求和
        #      EP + a2a（deepep）：gate 只算本地行 → dispatch 搬 token → 算 → combine
        #
        # ==================================================================
        # 回到本块：为什么需要"全局 token id"
        # ==================================================================
        #   注意力-DP 且 MoE 不走 a2a 时，各 rank 只有局部 token，但 MoE 路由与 engram
        #   哈希需要全局 token id → 跨 DP 组做一次 replicate gather。
        #   用 replicate 而不是 sum：attn_tp>1 时同一 id 会被重复持有，求和会重复累加。
        #
        # ==================================================================
        # 逐层拆开看这一步
        # ==================================================================
        # 【为什么要"全局 id"】
        #   两个消费者都按【token id】做决策，而不是按 hidden 做决策：
        #     · hash 路由（engram）：gate 直接拿 token id 算专家集合
        #         （mega_moe: topk_kwargs = {"input_ids": input_ids_global}
        #           if moe.is_hash else {}）
        #     · 层内 MoE（仅当 attn_dp>1 且无 A2A，见 _run_moe_ffn_dp_sync 的
        #       _use_tp_moe_gather）
        #
        # ==============================================================
        # 无 A2A（TP-MoE）时 MoE 的四步
        # ==============================================================
        #   前提：attention 按 DP 切成 M_local 行/rank；
        #         专家按【专家号】分片（rank r 只有 1/tp 的专家）；
        #         gate 权重是【复制的】（MoEGate.weight 是 (E, H) 全量参数）。
        #
        #   ① dp_gather_replicate：把 hidden 拼成 M_global 行
        #        本 rank 的 local 行落在全局 buffer 的 [start_r, start_r+M_local)
        #   ② gate 在【全量】行上算 logits + top-k
        #        —— 这是唯一的真冗余：M_global × E，每 rank 一遍
        #   ③ fused_experts 只算"本地专家被选中"的 (token, expert) 对，
        #        非本地专家由 expert_map = -1 直接 skip
        #        ⇒ 专家 FLOPs ≈ M_global × k / tp，【不冗余】
        #   ④ post_experts_all_reduce：各 rank 的 partial 求和
        #        —— 一个 token 的 k 个专家分散在不同 rank，必须 SUM
        #
        #   ⇒ 所以 ② 的 topk 是"全量行"的，ids 也必须按同一套槽位拼成
        #     M_global：global_ids[i] 对应第 i 个槽位那个 token。
        #     本 rank 只有 M_local 个 id，不拼就会查到别的 token（或越界）。
        #     这就是"槽位 → id 一一对应"的含义，也是本块要 gather 的原因。
        #
        # ==============================================================
        # 对照：有 A2A（deepep）时把 token 搬到专家那里
        # ==============================================================
        #   ① gate 只在【本地】M_local 行上算（不冗余）
        #   ② dispatch 把 k×M_local 行发给对应专家所在的 rank
        #   ③ 专家 FLOPs 仍 ≈ M_global×k/tp（与上面第 ③ 步相同）
        #   ④ combine 把结果发回源 rank 累加
        #
        #   差别不在专家计算量，只在：
        #     · gate 范围：M_global 行（每 rank 全算一遍） vs M_local 行
        #     · 数据形态：全量 all-gather（M_global 行常驻） vs 按需 all-to-all
        #   ⇒ 路由只针对本地 token，所以【本地 input_ids 就够】，
        #     不需要全局 id 表 —— 这就是本块第二个条件的来源。
        #
        # 【为什么只在 attn_dp>1 且没有 A2A 时才做】
        #   · attn_dp_size == 1：本 rank 的 input_ids 就是它要路由的全部 token，
        #     不需要跨组拼（本部署 tp8cp8dp1 → attn_dp 为 1，不做）
        #   · 有 A2A（deepep）：token 在 dispatch 时按专家流动，路由用的是
        #     dispatch 之后的本地 id，同样不需要"全局 id 表"
        #   两个条件都成立时，才是"注意力按 DP 切、MoE 不搬 token"的组合，
        #   这时才必须显式 gather。
        #
        # 【为什么是 replicate 而不是 partial/sum】
        #   dp_gather 的 all-reduce 实现是"零填充 → 各 rank 写自己那段 → SUM"。
        #   is_partial=False（replicate）时只有 attn_tp_rank==0 且 attn_cp_rank==0
        #   的 rank 写，其余留 0 → SUM 出来就是原值；
        #   若用 partial（所有 rank 都写），attn_tp>1 时同一 id 被写 tp_size 份，
        #   SUM 后 id 被放大 tp_size 倍 —— 路由立刻错。
        #
        # 【为什么要 .clone()】
        #   all_gather 分支里有 `local_tokens.fill_(0)`（非 partial 且
        #   attn_tp_rank != 0 时把本地输入原地清零）。input_ids 是 forward_batch
        #   里共享的张量，被清零会污染后续所有使用者 → 先拷贝一份再传进去。
        #
        # 【形状为什么是 (global_dp_buffer_len, 1)】
        #   dp_gather 是面向二维 (rows, hidden) 的通用接口（也用于 hidden_states），
        #   所以把 id 当成 hidden=1 的二维张量；squeeze(-1) 再还原成一维。
        #
        # 【你们的实际路径】
        #   deepep 存在 → 第二条件不成立 → 走 else：
        #       input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)
        #   ForwardBatch 里并没有这个字段（只有 CP v2 的 cp_shard_model_inputs 会
        #   动态设置它），所以取到的就是 input_ids 本身 —— 零 gather、零拷贝。
        # ==================================================================
        if get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none():
            input_ids_global = torch.empty(
                (get_global_dp_buffer_len(), 1),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            # Token ids are replicated within an attention-TP group. Use replicate
            # gather here to avoid summing duplicated ids when attention_tp_size > 1.
            # Clone because the MAX_LEN gather may zero its local input in place.
            dp_gather_replicate(
                input_ids_global, input_ids[:, None].clone(), forward_batch
            )
            input_ids_global = input_ids_global.squeeze(-1)
        else:
            input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)

        # 【NPU 专属：把注意力元数据切成"本 rank 视角"】
        #   ★ HCU / CUDA 上整段跳过（_is_npu 为 False），只有 get_attn_backend() 一次取用。
        #
        #   为什么 NPU 需要单独一步：NPU 走 legacy prefill CP 时，attention 的
        #   Ascend 后端读的是【每 batch 一张表】（block_tables / swa_page_table /
        #   kernel_metadata），而 CP 切分后本 rank 只该看自己那部分行，
        #   所以要在进层循环之前把这些表按本 rank 的行集合重选一遍。
        #
        #   prepare_dsv4_cp_metadata 内部做的事（幂等，prepared 标志防重入）：
        #     ① local_idx = strategy.local_q_indices(...)  本 rank 的行号
        #        裁到 shard_bound（= attn_cp_metadata.total_seq_lens，
        #        与 runner 切模型输入用的是同一个上界）
        #     ② local_positions = global_positions[local_idx]
        #        再用 pad_local_rows 补到 per_rank_actual_token（pad 行位置填 0）
        #     ③ local_batch_ids = batch_ids[local_idx]（每行属于哪个请求，pad 填 0）
        #     ④ 按 local_batch_ids 重选 block_tables / swa_page_table / c4/c128 表
        #     ⑤ 重建 kernel 元数据：actual_seq_lengths_q / q_pa / kv、max_seqlen_q=1
        #        其中 seqused_kv = local_positions+1（有效行）、1（pad 行）
        #     ⑥ 把原来的整批字段存进 dsv4_cp_full_fields，
        #        供 use_dsv4_cp_full_metadata 临时切回（共享专家等需要全量表的地方）
        #     ⑦ 记下 dsv4_cp_global_positions / dsv4_cp_local_positions / prepared
        #
        #   下面这段 if 只做一件事：把 batch 级的 positions 同步成本 rank 的局部版本。
        #     守卫 conditions 是"长度必须相等"——只有调用方传进来的 positions
        #     已经是本 rank 的行集合时才覆盖；若 lengths 不同（legacy 路径下
        #     positions 此刻仍是整批），就不动它，交给块 ② 的
        #     cp_split_and_rebuild_position 统一切分。
        attn_backend = get_attn_backend()
        if _is_npu and forward_batch.attn_cp_metadata is not None:
            attn_backend.prepare_dsv4_cp_metadata(forward_batch)
            local_positions = getattr(forward_batch, "dsv4_cp_local_positions", None)
            if (
                local_positions is not None
                and positions.shape[0] == local_positions.shape[0]
            ):
                forward_batch.positions = positions

        # PD disaggregation drives the capture set per batch; fall back to the
        # model-level set for the non-disaggregated path.
        # 【块 3】确定 DSpark 捕获集合。
        #
        # ==================================================================
        # "捕获集合"= 哪几层 target 的中间表示要存下来，交给 draft 用
        # ==================================================================
        # 背景：DSpark 的 draft 不自带编码器，它是"寄生"在 target 上的 ——
        #   不重跑 target 层，而是直接拿 target 若干层的 hidden 当自己的上下文。
        #   所以必须先决定"借哪几层"，这就是捕获集合。
        #
        # 两个来源（batch 优先）：
        #   ① forward_batch.pd_hidden_capture_layer_ids
        #        PD 分离时由 D 侧决定（按请求存在 pd_hidden_state(req).capture_layer_ids，
        #        再由 get_pd_hidden_capture_layer_ids 汇总）。同一个 P 可能服务
        #        多个不同 draft 的 D，所以集合是【按批】的。
        #
        #      ★ "发给哪个 D、要哪几层"其实在【请求级】就定好了，不是组批时决定的：
        #        时序：
        #          a) router 选路 → D 侧发起 bootstrap，zmq 发 TransferInfo，
        #             其中 spec_metadata["pd_hidden"] 携带 dspark_meta
        #             （target_layer_ids / pp_slices / hidden_len /
        #               streaming_hidden ...）
        #          b) P 侧 mooncake 的 bootstrap_thread 收齐【全部 D rank】的
        #             TransferInfo 后，把它存进 req_to_pd_hidden_meta[bootstrap_room]
        #             （bootstrap_room 是请求级握手号）
        #          c) P 侧调度：_finalize_pd_hidden_bootstrap 按【本 PP rank】
        #             从 pp_slices 取出该 rank 负责的 local_layer_ids，
        #             写进 pd_hidden_state(req).capture_layer_ids
        #          d) 组批：get_pd_hidden_capture_layer_ids(batch.reqs) 把它
        #             提升成【批级】，供本函数使用
        #        注意 d) 只取"第一个非空"的值、不校验批内一致性 ——
        #        依赖"同一 P 上的 D 使用同一份 draft 配置"这个部署前提。
        #   ② self.dspark_layers_to_capture
        #        非 PD 路径的模型级配置：来自 spec_aux_config.dflash_target_layer_ids，
        #        经 set_dspark_layers_to_capture 过滤成
        #        "落在本 PP stage [start_layer, end_layer) 内的层号"。
        #
        # 捕获什么（见块 9）：每个命中层的【注意力输入】state.residual
        #   （combine/pre 之后、attention 之前），再按 hc_mult 通道取 mean。
        #   不是层输出 —— 这一点和 eager 路径（取 hc_post 之后）不同。
        #
        # 存到哪：dspark_aux_hidden_states（PP=1 时是 AuxHiddenStatePacker，
        #   按固定层数预分配；PP>1 时是 list，交给 PP 通道转发）；
        #   PD 分离时随 KV 一起发给 D 侧。
        #
        # 四个连带影响（都能在别处对上），逐条说清"为什么"：
        #
        #  ① 禁用 TBO：run_tbo = self._can_run_tbo(forward_batch) and not capture_dspark
        #     ★ 这一条是【upstream 原有】，不是 HCU 改的：
        #         · v0.5.18（/data1/code/github/sglang，无注释的干净上游）已有同一行
        #           而那个版本里连 _forward_layers_hc_pre_from_prev 都还不存在，
        #           说明"有捕获就不跑 TBO"早于 V4.1 层路径出现；
        #         · v0.5.18 / v0.5.22 的 _forward_layers_tbo 里 capture_dspark
        #           出现次数都是 0（TBO 路径从未实现捕获）。
        #     ★ 这是【实现层面】的互斥，不是语义上不可能：
        #       TBO 走的是另一条路径 _forward_layers_tbo（operations_strategy 的
        #       op 图），那里【完全没有捕获代码】—— 它不做 eager 的逐层循环，
        #       自然就没有"在本层注意力之前取 state.residual"这个钩子。
        #       若不禁用，TBO 会被选中、捕获代码不执行 ⇒ dspark_aux_hidden_states
        #       是空的/缺层，D 侧 draft 直接拿到错的东西。
        #     ★ 而且 DSPARK 部署下这个禁用是【恒生效】的：
        #       spec_aux_hidden_state 里 DSPARK 分支无条件设
        #       config.dflash_use_aux_hidden_state = True，
        #       于是 set_dspark_layers_to_capture 一定会被调用、dspark_layers_to_capture
        #       非空（空列表会直接 ValueError），所以每批 prefill 都 capture_dspark=True。
        #       ⇒ 即使加了 --enable-two-batch-overlap，DSpark 也永远不会真的跑 TBO。
        #
        #  ② 尾段要先取行：捕获层若在 late_layer_start 之前，那时还在跑全量行，
        #     而晚层/尾段只算每请求最后 128 行；捕获的 hidden 最终要与尾段的
        #     KV / 行序配套给 draft 用，所以先 tail.rows(aux) 对齐行集合，
        #     否则形状对不上（而且行序不同 = 对应到错的 token）。
        #
        #  ③ mid-chunk 要在循环外补齐（块 13）：层循环只跑 [start_layer, end_layer)，
        #     mid-chunk 时 end_layer 被截断到 late_layer_start；而捕获列表的长度
        #     由 AuxHiddenStatePacker(len(集合)) 在开头就固定了。若不补，
        #     draft 侧按"应有 N 层"去读就会缺层/错位，所以用当前 residual 补上
        #     （这些行在后续任何读它们的地方之前，语义上仍是合法的填充）。
        #
        #  ④ 与 bounded replay 的护栏：_check_late_layer_tail_readers 里，
        #     CaptureHiddenMode.FULL 且【不是】DSpark 捕获 → 直接拒绝。
        #     因为 FULL 要"所有 prompt 行"的 hidden，而晚层只算了尾行，
        #     那些行根本没被计算出来；DSpark 捕获被豁免，因为它只要集合内
        #     那几层、而且已经按 tail 取过行。
        dspark_layers_to_capture = getattr(
            forward_batch, "pd_hidden_capture_layer_ids", None
        )
        if dspark_layers_to_capture is None:
            dspark_layers_to_capture = self.dspark_layers_to_capture
        capture_dspark = (
            dspark_layers_to_capture is not None
            and not forward_batch.encoder_swa_replay
        )
        # Under CP-v2 the body returns rank-local hidden/aux rows; the CP runner
        # gathers them and finishes through DeepseekV4ForCausalLM.logits_from_body_output.
        #
        # ==================================================================
        # 「收集器」二选一：打包器（预分配） vs 普通 list
        # ==================================================================
        # 后面每命中一个捕获层就要 .append(一份 mean 后的 hidden)，共 K 份
        # （K = len(dspark_layers_to_capture)，已按 PP stage 过滤）。
        # 两种容器都能接 append，但内存行为不同：
        #
        #   ① AuxHiddenStatePacker(K)  ← capture_dspark 且 PP 单 stage 时
        #        首次 append 时按 [tokens, K*hidden] 一次性开好缓冲，
        #        之后每份直接写进 [..., idx*hidden : (idx+1)*hidden]，
        #        不产生中间 list，也不需要最后的 torch.cat。
        #        finalize() 直接返回这块缓冲（零拷贝），
        #        并断言 _idx == K —— "少捕获一层"会在这里当场报错。
        #
        #   ② list(incoming_pd_aux_hidden_states)  ← 其余情况
        #        PP > 1：前面 stage 已经把自己的特征经 IPC 传过来了，
        #                本 stage 只往后 append 自己那几层（见块 8 按
        #                pd_aux_hidden_states_{idx} 逐个转发）。
        #                此时 K 是"本 stage 的层数"，与全局 K 不同，
        #                所以不能用打包器（它的 num_captures 是固定语义）。
        #        未开捕获：空 list，后面根本不会 append，零开销。
        #
        # ★ 为什么不用打包器就不能省那次 cat：
        #     list 路径最终要在块 7 之后 torch.cat(K 份) → 瞬时有 2×K×hidden
        #     的 HBM 峰值；打包器把这一步摊到每次 append 上，峰值只有 1×。
        #
        # ★ 为什么条件里要 pp_world == 1：
        #     set_dspark_layers_to_capture 会把 layer_ids 过滤成"落在本 PP
        #     stage 内"的那些，所以 PP>1 时每个 stage 的 K 是本地的；
        #     打包器的 fixed num_captures 语义要求"一次 forward 收齐全部
        #     K 层"，只有单 stage 才成立。
        use_packed_pd_aux = capture_dspark and self.pp_group.world_size == 1
        pd_aux_hidden_states: AuxHiddenStateAccumulator = (
            AuxHiddenStatePacker(len(dspark_layers_to_capture))
            if use_packed_pd_aux
            else list(incoming_pd_aux_hidden_states)
        )
        # DSpark aux capture needs the per-layer eager loop (TBO's overlapped
        # execution cannot expose per-layer completed hidden states), so skip
        # TBO when capturing -- a perf-only downgrade, not a correctness one.
        # 【块 4】TBO 判定。TBO 会先按 batch 分区、再切 CP，因此与块 5 的分支顺序耦合：
        #   走 TBO 时 hidden / positions 的形状假设与 eager 路径不同。
        #
        # ── deferred_mhc_input 的两个出口（差别只有一处：切行在复制前还是后）──
        #   出口 A（not run_tbo）：
        #     x[cp_rank::cp_size].unsqueeze(1).repeat(1, hc_mult, 1)
        #       先切行 → 只复制 T/cp 行 → 产出 [T/cp, hc_mult, H]
        #       ★ 这就是"省 3.5 份复制"的优化：hc_mult=4、cp=8 时，
        #         原先是复制 4T 行再扔掉 7/8（白做 3.5T 行），现在是 0.5T 行。
        #       并置 mhc_cp_split_done=True，让下面的 CP 切分跳过 hidden
        #       （positions / input_ids 仍要切，它们没有 3D 展开的问题）。
        #   出口 B（run_tbo）：
        #       x.unsqueeze(1).repeat(1, hc_mult, 1)
        #       先复制全行 → 产出 [T, hc_mult, H]，切行留给 TBO 内部。
        #
        # ── 为什么 TBO 下不能融合 ─────────────────────────────────────
        #   TBO 按【完整 batch 的行】把批切成 children
        #   （依据 tbo_split_seq_index / tbo_children，索引按全 batch 算）；
        #   若父批先把 7/8 行切掉，children 的分区索引全部落空（形状与请求
        #   边界都会错）。所以必须先保留全行。
        #   也因此出口 B 【不置】 mhc_cp_split_done —— 因为下面整段 CP 切分
        #   被 `if use_prefill_cp and not run_tbo` 跳过，TBO 自己处理切分。
        #   两个分支是同一个判断的两面，不是重复逻辑。
        #
        # ── 可达性（V4.1）─────────────────────────────────────────────
        #   · is_tbo_enabled() 恒 False：V4.1 的 validation 明确禁止
        #     --enable-two-batch-overlap（配置了就启动失败）；
        #   · capture_dspark 时也强制关 TBO（重叠执行无法暴露 per-layer 的
        #     completed hidden，见上面英文注释）。
        #   ⇒ run_tbo 恒 False，出口 B 当前【不可达】，是为 TBO 预留的退路。
        #
        #   隐患：_can_run_tbo 里 `not is_cp_active(fb)` 在 HCU 上拦不住
        #   legacy CP（enable_cp_v2() 对 HCU 恒 False → is_cp_active 恒 False）。
        #   若将来放开 TBO，这条组合没被验证过：会走出口 B（全行）并跳过
        #   CP 切分，而 attention 仍按 t % cp_size 取行。
        run_tbo = self._can_run_tbo(forward_batch) and not capture_dspark
        if deferred_mhc_input is not None:
            if not run_tbo:
                # 出口 A：取行 + 复制通道一步完成（LightOp 有融合 kernel
                # mhc_repeat_cp_sglang，否则回退 torch 的切片 + repeat）。
                hidden_states = _repeat_mhc_input_on_cp_rank(
                    deferred_mhc_input,
                    self.hc_mult,
                    get_parallel().attn_cp_size,
                    get_parallel().attn_cp_rank,
                )
                mhc_cp_split_done = True
            else:
                # 出口 B：先展开成全行，切行交给 TBO 内部。
                # TBO partitions full rows into children before their CP split.
                hidden_states = deferred_mhc_input.unsqueeze(1).repeat(
                    1, self.hc_mult, 1
                )
            deferred_mhc_input = None
            # 用完即清：防止块 5 或后续分支把它当"还没处理"再处理一次，
            #   也顺带释放对那块 2D hidden 的引用。
        # ------------------------------------------------------------------
        # ② Prefill CP 切分（本函数只切"计算输入"，不切 KV 存储）
        #
        #   HCU 现状：cp_v2_active == False（enable_cp_v2() 对 HCU 恒 False），
        #   走下面的 legacy 分支 —— 在"数据准备层"按 round-robin 把 token
        #   分给各 CP rank，元数据写入 forward_batch.attn_cp_metadata。
        #
        #   为什么不能在策略层再切一次：is_cp_active() 对 HCU 返回 False，
        #   否则模型层会二次切分，而 attention backend 读的仍是 legacy 元数据，
        #   token↔rank 映射会错位（shards the model inputs a second time）。
        #
        #   注意：切 token ≠ 切 KV。非 LayerSplit 时每个 rank 仍持有整段序列
        #   的 KV 副本；省 KV 显存的是 LayerSplit，不是 CP。
        #
        # ── 这里到底切了什么（三个调用逐个看）────────────────────────────
        #   ① hidden_states = cp_split_and_rebuild_data(fb, hidden)
        #        按 token 行做 round-robin：第 i 行 → rank (i % cp_size)。
        #        内部 dsa_cp_round_robin_split_data 有两套实现：
        #          · 行数能被 cp_size 整除 → view(-1, cp, ...)[:, rank]
        #            这是一个【视图】（stride 非连续，必要时再 clone）
        #          · 除不尽               → arange(rank, n, cp) 做 gather
        #        只在 is_first_rank 时做（PP 场景下 hidden 由前一段 stage 负责）
        #
        #   ② positions = cp_split_and_rebuild_position(fb, positions)
        #        同一套规则，作用在 positions 上。★ 必须与 ① 用同一条规则，
        #        否则 RoPE 相位与 hidden 的行对不上（症状：结果全错但不报错）
        #
        #   ③ input_ids = cp_round_robin_input_ids(input_ids)
        #        ★ 这条规则和 ①② 不同，取决于 MoE 是否走 A2A：
        #          · 有 A2A（deepep）  → input_ids[rank::cp]   与 ① 同规则，
        #                                长度 N/cp（rank-local）
        #          · 无 A2A（TP-MoE）  → reshape(-1,cp).T.flatten()
        #                                长度仍是 N，但行序变成 rank-major
        #                                [0,8,16,…,1,9,17,…]
        #        为什么无 A2A 时要保留全量：因为 MoE 阶段 hidden 会被
        #        attn_cp_interleave_gather 拼回全量（rank 序拼接），
        #        input_ids 必须提前排成那个顺序，路由才对得上。
        #        这也解释了为什么"CP + bounded replay"要求 A2A：尾段按
        #        t % cp_size 选行，前提是"本 rank 只有自己那 1/cp 行"。
        #
        # ── 那"切 KV 存储"发生在哪 ────────────────────────────────────
        #   在 LayerSplit（cp_cache_layer_split 包），而且切的是【层】不是 token：
        #     · 每个 CP rank 只持久化连续一段层的 KV（约 1/8 显存）
        #     · 写：压缩器先把全序列 all-gather 回全局序
        #       （cp_materialize_global_token_order），所以本 rank 手里有
        #       完整行，能给自己 owned 的层写【全量行】；
        #       非 owned 层的 set_* 直接早退（set_swa_key_buffer 里
        #       `if not self._owns_swa_layer_id(layer_id): return`）
        #     · 读：非 owned 层由 owner 把并集页 compact 成 staging 再广播
        #     · 不开 LS：每个 rank 写一份全量副本（8 卡 = 8 份）
        #   ⇒ CP（token 维，省算力）与 LS（层维，省显存）是两个正交维度，
        #     本函数只碰前者，一行都不动 KV 池。
        # ------------------------------------------------------------------
        if use_prefill_cp and not run_tbo:
            if cp_v2_active:
                # Generic CP already shards model inputs in the runner.
                pass
            else:
                if self.pp_group.is_first_rank and not mhc_cp_split_done:
                    hidden_states = cp_split_and_rebuild_data(
                        forward_batch, hidden_states
                    )
                positions = cp_split_and_rebuild_position(forward_batch, positions)
                input_ids = cp_round_robin_input_ids(input_ids)
            # 切完行之后 ids 必须跟着换——它们和 hidden 是【成对】消费的。
            #   块 2 建 input_ids_global 时 input_ids 还是【切分前】的整批；
            #   这里它已被 cp_round_robin_input_ids 重绑成
            #   （有 a2a：rank-local 子集 / 无 a2a：全量 rank-major 重排），
            #   不跟着换就等于"旧行序的 id 配新行序的 hidden"，
            #   hash 路由按行查 id 时整体错位。
            #   无 a2a 时这一步尤其重要：重排后的顺序恰好等于
            #   attn_cp_interleave_gather 拼回全量后的行序，
            #   所以这里拿到的正是 MoE 需要的"全局 id"。
            input_ids_global = input_ids

        # Reset Compressor's per-step freqs_cis cache from any previous step.
        for _attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, _attr):
                delattr(forward_batch, _attr)

        if _is_npu and not run_tbo:
            # Rope cos/sin for the whole forward: one bf16 gather per rope
            # config on the current stream, before the layer loop forks the
            # KV/Q side streams. TBO children carry their own positions and
            # recompute per layer.
            prime_rope_cos_sin(
                (
                    self.layers[i].self_attn
                    for i in range(self.start_layer, self.end_layer)
                ),
                forward_batch,
                positions,
            )
        if _is_hcu and envs.SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE.get():
            forward_batch.prepare_hcu_moe_valid_token_mask(hidden_states.shape[0])

        last_pre = None
        tail = None
        # 【块 5】层循环三选一（由模型配置决定，不是运行时开关）：
        #   · hc_pre_from_prev_sublayer：跨子层复用的 mHC 方案（不支持 TBO）
        #       ★ V4.1 Flash 恒走这条：DeepseekV41Config 写死该字段为 True。
        #         实际执行体是 _forward_layers_hc_pre_from_prev →
        #         DecoderLayer.forward_hc_pre_from_prev。
        #   · run_tbo                  ：two-batch-overlap，逐层自包含、无跨层融合
        #       仅 V4 Pro 等 hc_pre_from_prev_sublayer=False 的配置可达。
        #   · 否则                      ：常规 eager 循环（含跨层 mHC 融合）
        #       调 DecoderLayer.forward，V4 Pro 走这条。
        #   注意三个分支并不都调用 DecoderLayer.forward：V4.1 走的是另一个方法，
        #   所以读 V4.1 代码时不要顺着 forward 往下追。
        if self.hc_pre_from_prev_sublayer:
            assert not run_tbo, "two-batch overlap is not wired for this hc scheme"
            hidden_states, last_pre, tail = self._forward_layers_hc_pre_from_prev(
                positions,
                hidden_states,
                forward_batch,
                input_ids,
                input_ids_global,
                capture_dspark,
                pd_aux_hidden_states,
                dspark_layers_to_capture,
            )
        # 【块 5'】TBO 路径：层内自包含，不做跨层 mHC 融合，所以没有尾部的 hc_post。
        #   对 V4.1 不可达：第一条分支已被配置选中，而它 assert not run_tbo，
        #   即"V4.1 + TBO"是一个未接线的组合（开了会直接断言失败）。
        elif run_tbo:
            # Two-batch-overlap prefill (EP / mori). Cross-layer mHC fusion is
            # disabled here (each layer self-contained), so no trailing hc_post.
            hidden_states = self._forward_layers_tbo(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        else:
            # ★ V4.1（hc_pre_from_prev_sublayer=True）走的是第一个 if 分支
            #   （_forward_layers_hc_pre_from_prev），永远到不了这里 ⇒
            #   use_fused_mhc_post_pre 对 V4.1 的融合语义【毫无影响】。
            #   V4.1 的融合在另一条路上：_post_fusion 的 Mega 分支，
            #   门槛是 next.hc.fn_packed / mode / dtype，与本变量无关。
            #   ⇒ 本节及以下所有 use_fused 分支，服务的是 V4 Pro / 其他 eager 路径。
            use_fused = self.use_fused_mhc_post_pre
            prev_residual, prev_post, prev_comb = None, None, None
            last_layer = None
            # ----------------------------------------------------------
            # ⑤ 正常层循环：每层进入 DeepseekV4DecoderLayer.forward
            #    → MQALayer.forward（注意力 + KV 读写）
            #    → MoE / dense MLP
            #
            #    这里看不到 LayerSplit 的判断，因为 LS 完全封装在 KV 池里：
            #    池子只给自己拥有的层分配 buffer，读非 owned 层时走
            #    staging + 广播（见 cp_cache_layer_split/deepseek_v4_pool.py）。
            #    本循环对 LS 是透明的。
            #
            #    DSpark 的捕获也在这里（仅 eager 路径）：命中的层把 hc_post
            #    之后的 hidden 取 mean 存进 pd_aux_hidden_states。
            #    ★ V4.1 不走这条循环，它的捕获点是"目标层的注意力输入"
            #      （见 _forward_layers_hc_pre_from_prev 的块 9）。
            # ----------------------------------------------------------
            # 【层循环】注意三件事：
            #   ① 范围是 [start_layer, end_layer) —— 这是 **PP stage** 的区间，
            #      与 LayerSplit 无关：LS 下每个 rank 仍然跑完整 40 层
            #      （LS 只决定 KV 存在谁的显存里，见 pool 的 owner 判定），
            #      所以"跑几层"由 PP 决定，"KV 谁写/从谁读"由 LS 决定。
            #   ② prev_residual / prev_post / prev_comb 是【上一层返回】的 mHC 系数，
            #      本层用它做"错位的 pre"（hc_pre_from_prev）——这是 V4.1 mHC 的关键改动。
            #   ③ 每层的 KV 写、LS prefetch、attention 读 staging 全在 layer() 内部，
            #      本函数只负责把 positions / forward_batch 正确传下去。
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                last_layer = layer
                # prefill 图（TC_PIECEWISE）里没有 per-layer 边界，不能按层切记录器；
                # 其它情况每层切换一次专家分布记录的作用域。
                ctx = (
                    nullcontext()
                    if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    hidden_states, prev_residual, prev_post, prev_comb = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        prev_residual=prev_residual,
                        prev_post=prev_post,
                        prev_comb=prev_comb,
                    )
                # DSpark aux 捕获：这些层的 hidden 要留给草稿模型做输入。
                #   取 mean(dim=1) 把 hc_mult 条残差流压成 1 条（2D），
                #   但必须取"完成态"——所以 use_fused 时当场补一次 hc_post，
                #   否则拿到的是残差合流前的中间值。
                if capture_dspark and i in dspark_layers_to_capture:
                    if use_fused:
                        completed = layer.hc_post(
                            hidden_states, prev_residual, prev_post, prev_comb
                        )
                    else:
                        completed = hidden_states
                    captured_hidden = completed.mean(dim=1)
                    pd_aux_hidden_states.append(captured_hidden)
                    local_dspark_aux_hidden_states.append(captured_hidden)
            # 融合模式下最后一层的 hc_post 留到循环外做（避免在循环里多一次分支）；
            # 非融合路径的每层 hc_post 已经在 layer() 内部完成。
            if use_fused and last_layer is not None:
                hidden_states = last_layer.hc_post(
                    hidden_states, prev_residual, prev_post, prev_comb
                )

        # CP all-gather only on the last PP rank; PP IPC carries CP-split tensors.
        # CP v2 partitions the output per rank, so it needs no output re-gather,
        # and TBO never applied the CP split in the first place.
        # 【块 6】输出是否需要 CP all-gather。
        #   只有"legacy CP + 非 TBO + 最后一个 PP stage"才需要：
        #   策略 CP（cp_v2）的输出本就按 rank 分区，TBO 则从未切分过。
        cp_gather_output = (
            use_prefill_cp
            and not cp_v2_active
            and not run_tbo
            and self.pp_group.is_last_rank
        )

        # With PP+D-Spark, each stage projects only its own capture features.
        # The final stage receives the prior projected accumulator separately,
        # so its logits output must contain local features rather than the old
        # concatenated raw-hidden relay.
        if (
            capture_dspark
            and self.pp_group.world_size > 1
            and self.pp_group.is_last_rank
        ):
            pd_aux_hidden_states = local_dspark_aux_hidden_states

        # 【块 7】DSpark aux 打包：把逐层捕获的 hidden 拼成 draft 可消费的形式。
        #   打包与转发是两件事——PP 多 stage 时每个 stage 只投影自己的捕获特征。
        if isinstance(pd_aux_hidden_states, AuxHiddenStatePacker):
            pd_aux_hidden = pd_aux_hidden_states.finalize()
        else:
            pd_aux_hidden = pd_aux_hidden_states

        # 【块 8】非最后 stage：把 hidden 与 aux 经 PP 通道转发出去。
        #   3D mHC 张量必须 flatten 成 2D 才能过 IPC，接收侧在块 1 再 unflatten。
        if not self.pp_group.is_last_rank:
            # Flatten 3D mHC tensor for PP IPC.
            # 【PP 转发】把本 stage 的输出塞进 PPProxyTensors 传给下游 stage。
            #   PP 只切层、不切 token：这里传的就是[本 rank 的 token 行]，
            #   CP 的切分在 ② 已经做完，下游 stage 收到的是同一批行。
            proxy_tensors = {"hidden_states": hidden_states.flatten(1)}
            # 3D mHC（[T, hc_mult, H]）在 IPC 上必须压成 2D（[T, hc_mult*H]）；
            # 下游 stage 再 view 回来（见块 1 的 unflatten）。
            if capture_dspark:
                for idx, aux_hidden in enumerate(pd_aux_hidden_states):
                    proxy_tensors[f"pd_aux_hidden_states_{idx}"] = (
                        aux_hidden.flatten(1) if aux_hidden.ndim == 3 else aux_hidden
                    )
                # 两层 aux 的语义不同：
                #   pd_aux_hidden_states_i —— DSpark 各 stage 要的输入（逐个 stage 一份）
                #   dspark_aux_hidden_states —— 本 stage 自己捕获的、按特征维拼起来的
                # 没有捕获到的时候要塞一个 [T, 0] 而不是省略 key，
                # 否则下游按固定 key 列表取会 KeyError。
                if local_dspark_aux_hidden_states:
                    proxy_tensors["dspark_aux_hidden_states"] = torch.cat(
                        local_dspark_aux_hidden_states, dim=-1
                    )
                else:
                    proxy_tensors["dspark_aux_hidden_states"] = hidden_states.new_empty(
                        hidden_states.shape[0], 0
                    )
            return PPProxyTensors(proxy_tensors)

        # 【块 9】最后一个 stage 的收尾：hc_head（把多通道合并）+ 最终归一化。
        #   之后交给 ForCausalLM 出 logits；bounded replay 下这里的行数只是每请求尾行。
        #
        # ==================================================================
        # 为什么要把 pre_hc_head 一起返回
        # ==================================================================
        # 它是什么：
        #   此刻 hidden_states 还是 mHC 的【多通道残差】[tokens, hc_mult, hidden]，
        #   flatten(1) 后是 [tokens, hc_mult*hidden] ——
        #   这是 hc_head 合并（hc_combine）之前、也是最终 RMSNorm 之前的状态。
        #
        # 谁需要它、为什么不能用后面的 hidden_states：
        #   output 侧有 CaptureHiddenMode（FULL / LAST，spec decode 与训练管线用）：
        #   要的是"最后归一化之前"的残差，因为 draft（EAGLE/DFlash/DSpark）与
        #   训练时见过的是这个分布；喂已 hc_combine + norm 的向量分布就不对了。
        #   logits_processor 里的规则很明确：
        #       若给了 hidden_states_before_norm，就【总是优先返回它】
        #   （logits_processor._maybe_store：\"when hidden_states_before_norm is
        #     provided, we always prefer to return it\"）。
        #
        # 三个连带处理（都在下面几十行里）：
        #   ① CP：它是按行的，必须和 hidden_states 一起 gather（否则行序错位）
        #   ② bounded replay：它是尾行子集，要用 _scatter_*_tail_rows 散回
        #      完整 extend 布局 —— 下游按"每请求最后一行"取数
        #   ③ DSpark 捕获开启时置 None：那时 aux hidden 取代它
        #      （见 5481 行注释 \"replaces pre-HC states in logits_from_body_output\"）
        #
        # 返回值形态：
        #   正常           → (hidden_states, pre_hc_head)
        #   有 aux 捕获时  → ((hidden_states, pre_hc_head), aux_hidden)
        # ==================================================================
        pre_hc_head = hidden_states.flatten(1)
        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import hc_combine

            hidden_states = hc_combine(
                pre_hc_head.float(), last_pre, self.hc_mult, hidden_states.dtype
            )
        else:
            hidden_states = self.hc_head(
                hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base
            )
        hidden_states = self.norm(hidden_states)
        # HCU prefill CP left the decoder tail rank-local: gather it under its own
        # layout, which yields the tail rows in global order.
        # 【块 10】legacy CP 的尾段 gather 特例。
        #   晚层只算了本 rank 的尾行，各 rank 的尾行数与 padding 都不相同，
        #   必须用"尾段自己的 cp_metadata"（而不是整批的）来 gather，
        #   才能还原成全局尾序；用错元数据会导致行顺序错位。
        hcu_cp_tail = (
            cp_gather_output and tail is not None and tail.cp_metadata is not None
        )
        if cp_gather_output:
            stream = torch.cuda.current_stream()
            gather_output = cp_all_gather_rerange_output
            if _is_hcu:
                gather_output = functools.partial(
                    gather_output, chunk_large_output=True
                )
            full_cp_metadata = forward_batch.attn_cp_metadata
            if hcu_cp_tail:
                forward_batch.attn_cp_metadata = tail.cp_metadata
            if _is_hcu and capture_dspark and self.dspark_layers_to_capture:
                # set_dspark_layers_to_capture also enables logits aux capture,
                # which replaces pre-HC states in logits_from_body_output.
                # ↑ 开启 DSpark 捕获时，logits 走 aux hidden 而不是 pre-HC 状态，
                #   所以这一份不用 gather（省一次 ~84MB 的全序列拷贝）。
                pre_hc_head = None
            else:
                # 非 DSpark：pre_hc_head 要参与 logits，必须 gather 成全序列
                #   （logits processor 按全局行索引取数）。
                #   HCU 上 gather_output 带 chunk_large_output=True，分块搬，
                #   避免一次性申请 T×5120 的连续缓冲。
                pre_hc_head = gather_output(
                    pre_hc_head, self.cp_size, forward_batch, stream
                )
            hidden_states = gather_output(
                hidden_states, self.cp_size, forward_batch, stream
            )
            if capture_dspark:
                pd_aux_hidden = (
                    [
                        gather_output(aux, self.cp_size, forward_batch, stream)
                        for aux in pd_aux_hidden
                    ]
                    if isinstance(pd_aux_hidden, list)
                    else gather_output(
                        pd_aux_hidden, self.cp_size, forward_batch, stream
                    )
                )
            forward_batch.attn_cp_metadata = full_cp_metadata

        if tail is not None and not capture_dspark:
            # The logits processor indexes rows by the full extend layout.
            if hcu_cp_tail:
                num_tokens = forward_batch.input_ids.shape[0]
                hidden_states = _scatter_global_tail_rows(
                    tail=tail, rows=hidden_states, num_tokens=num_tokens
                )
                pre_hc_head = _scatter_global_tail_rows(
                    tail=tail, rows=pre_hc_head, num_tokens=num_tokens
                )
            else:
                num_tokens = input_ids.shape[0]
                hidden_states = _scatter_tail_rows(
                    tail=tail, rows=hidden_states, num_tokens=num_tokens
                )
                pre_hc_head = _scatter_tail_rows(
                    tail=tail, rows=pre_hc_head, num_tokens=num_tokens
                )

        if capture_dspark:
            return (hidden_states, pre_hc_head), pd_aux_hidden

        return hidden_states, pre_hc_head


def _v41_vision_supports_moe_a2a() -> bool:
    # Images are embedded before the first MoE layer, so the A2A backend only
    # sees ordinary hidden states; listed backends are the validated ones.
    backend = get_moe_a2a_backend()
    return backend.is_none() or backend.is_deepep() or backend.is_megamoe()


def _should_disable_v41_vision_for_hcu(config: DeepSeekV4Config) -> bool:
    if not (
        _is_hcu and config.model_type == "deepseek_v41" and config.vision_n_layers > 0
    ):
        return False

    # HCU prefill CP keeps the tower: it embeds images on the full batch
    # before its split. The PD decode role never receives image inputs,
    # so drop its tower to avoid loading/holding unused vision weights.
    parallel = get_parallel()
    return (
        get_disagg().disaggregation_mode == "decode"
        or parallel.pp_group.world_size != 1
        or not _v41_vision_supports_moe_a2a()
    )


class DeepseekV4ForCausalLM(nn.Module):
    supports_cuda_vmm_feature_transport = True

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # DeepseekV4 enables, by default, the CK w8a8-block GEMM (MLA proj) and the
        # batched/contiguous-load rope kernels (faster on gfx95; .
        # Module-level toggles default OFF; flipped True here for DSV4
        if _is_hip:
            from sglang.kernels.ops.attention.deepseek_v4_rope import set_batched_rope
            from sglang.srt.layers.quantization.fp8_utils import set_force_ck_w8a8

            set_force_ck_w8a8(True)
            set_batched_rope(True)
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.tp_size = get_parallel().tp_size
        self.quant_config = quant_config
        channelwise_fp8.configure_checkpoint(quant_config, config)
        self.wo_a_fp8 = wo_a_fp8_gemm_enabled(quant_config)
        # EPD encoder disaggregation: --encoder-only builds the vision tower
        # alone (embeddings are shipped to language nodes); --language-only
        # builds the LM alone (image embeddings arrive precomputed from an
        # EPD encoder).
        self.encoder_only = bool(getattr(config, "encoder_only", False))
        self.language_only = bool(getattr(config, "language_only", False))
        self.supports_mm_embed = False
        self.num_fused_shared_experts = 0
        if self.language_only:
            # V4 shares this architecture name with V4.1 but has no image path.
            if config.model_type != "deepseek_v41":
                raise ValueError(
                    "DeepseekV4ForCausalLM --language-only requires the "
                    "DeepSeek-V4.1 config"
                )
            logger.info(
                "DeepSeek-V4.1 language-only (EPD) serving: the vision "
                "tower is not built; image embeddings arrive precomputed "
                "from an encoder node."
            )
            config.vision_n_layers = 0
            self.supports_mm_embed = True
        elif self.encoder_only:
            if config.model_type != "deepseek_v41" or config.vision_n_layers <= 0:
                raise ValueError(
                    "DeepseekV4ForCausalLM --encoder-only requires the "
                    "DeepSeek-V4.1 vision config (vision_n_layers > 0)"
                )
        else:
            if _should_disable_v41_vision_for_hcu(config):
                logger.info(
                    "Disabling the DeepSeek-V4.1 vision tower for this HCU text "
                    "serving topology; the V4.1 vision path does not support the "
                    "PD decode role, PP or MoE A2A backends other than "
                    "none/DeepEP/MegaMoE."
                )
                config.vision_n_layers = 0
        self.vision = None
        if config.model_type == "deepseek_v41" and config.vision_n_layers > 0:
            # HCU prefill CP embeds images on the full batch before its split;
            # the generic CP-v2 runners embed text ids only.
            if (
                (get_parallel().attn_cp_size != 1 and not _is_hcu)
                or get_parallel().pp_group.world_size != 1
                or not _v41_vision_supports_moe_a2a()
            ):
                raise ValueError(
                    "V4.1 vision supports TP/EP/DP with none, DeepEP or MegaMoE A2A, "
                    "without PP, and CP only on HCU"
                )

            args = SimpleNamespace(**vars(config), dim=config.hidden_size)
            self.vision = ViT(args)
            self.aligner = Aligner(args)
            self.image_start = nn.Parameter(torch.empty(config.hidden_size))
            self.image_end = nn.Parameter(torch.empty(config.hidden_size))
            self.image_newline = nn.Parameter(torch.empty(config.hidden_size))
        self.supports_mm_embed = self.supports_mm_embed or self.vision is not None
        self.model = None
        self.lm_head = None
        self.logits_processor = None
        if not self.encoder_only:
            self.determine_num_fused_shared_experts()
            self.model = DeepseekV4Model(
                config, quant_config, prefix=add_prefix("model", prefix)
            )
            if self.pp_group.is_last_rank:
                if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                    self.lm_head = self.model.embed_tokens
                else:
                    self.lm_head = ParallelLMHead(
                        config.vocab_size,
                        config.hidden_size,
                        quant_config=quant_config,
                        prefix=add_prefix("lm_head", prefix),
                        use_attn_tp_group=get_parallel().enable_dp_lm_head,
                    )
            else:
                self.lm_head = PPMissingLayer()
            if channelwise_fp8.enabled(quant_config) and self.pp_group.is_last_rank:
                if config.tie_word_embeddings:
                    raise ValueError(
                        "Channelwise FP8 LM head does not support tied embeddings"
                    )
                channelwise_fp8.install(self.lm_head)
            if (
                self.pp_group.is_last_rank
                and getattr(config, "model_type", None) == "deepseek_v41"
                and channelwise_int8.enabled(
                    self.lm_head, quant_config, add_prefix("lm_head", prefix)
                )
            ):
                if config.tie_word_embeddings:
                    raise ValueError("INT8 LM head does not support tied embeddings")
                channelwise_int8.install(self.lm_head)
            self.logits_processor = LogitsProcessor(config)

        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        if self.dsa_enable_prefill_cp:
            self.cp_rank = get_parallel().attn_cp_rank
            self.cp_size = get_parallel().attn_cp_size

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: (
                {
                    layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                    for layer_id in range(self.model.start_layer, self.model.end_layer)
                    if isinstance(
                        self.model.layers[layer_id].mlp, deepseek_v2.DeepseekV2MoE
                    )
                }
                if self.model is not None
                else {}
            )
        )
        self.capture_aux_hidden_states = False
        if not self.encoder_only:
            get_attn_tp_context().init_context(config.q_lora_rank, is_dsa=True)

        # update_weights_from_disk/_tensor/_distributed re-enter load_weights
        # mid-serving (RL refit sends many partial batches); the prewarm and
        # its barrier must only run on the first (startup) load.
        self._mhc_prewarmed_at_load = False

    @torch.inference_mode()
    def wants_prefill_autotune(self) -> bool:
        if self.encoder_only:
            return False
        return getattr(self.config, "model_type", None) == "deepseek_v41"

    def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> int:
        """Tune resident MXFP8 linears for every M bucket up to ``num_tokens``.
        The quant method is called directly, so no TP collectives run and no
        request/KV/draft state is touched; the runner owns the autotune context."""
        if (
            self.encoder_only
            or getattr(self.config, "model_type", None) != "deepseek_v41"
        ):
            return 0
        seen = set()
        # The backbone excludes vision and lm_head, whose prefill shapes differ.
        for layer in self.model.modules():
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, Fp8LinearMethod):
                continue
            if not (method.use_mxfp8 or method.block_fp8_as_mxfp8):
                continue
            if method.block_fp8_as_mxfp8 and not getattr(
                layer, "block_fp8_mxfp8_ready", False
            ):
                # No swizzled MXFP8 scale buffer: these kept the block-FP8 fallback.
                continue
            backend = method.mxfp8_dense_backend
            if backend is None or not backend.is_flashinfer_cutedsl():
                continue
            if method.block_fp8_as_mxfp8:
                # Small shapes and deterministic execution keep their pinned tactic.
                method.mxfp8_prefill_autotune_min_tokens = 4096
            weight = layer.weight
            scale = layer.weight_scale_inv_swizzled
            key = (
                weight.shape,
                weight.stride(),
                weight.dtype,
                scale.shape,
                scale.stride(),
                scale.dtype,
            )
            if key in seen:
                continue
            seen.add(key)
            x = torch.zeros(
                (num_tokens, weight.shape[1]),
                dtype=dtype,
                device=weight.device,
            )
            method.apply(layer, x)
            del x
        if seen:
            logger.info(
                "FlashInfer prefill autotune: %d MXFP8 weight layouts at M=%d.",
                len(seen),
                num_tokens,
            )
        return len(seen)

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    @property
    def start_layer(self):
        return getattr(self.model, "start_layer", 0)

    @property
    def end_layer(self):
        return getattr(self.model, "end_layer", 0)

    def pad_input_ids(self, input_ids: array, mm_inputs) -> array:
        return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
            input_ids, mm_inputs
        )

    def preprocess_mm_for_encoder(
        self,
        mm_data,
        modality,
        mm_process_config,
        *,
        image_processor=None,
        use_gpu_preprocessing=False,
    ):
        """Patchify every image and attach the ViT/aligner grid metadata."""
        from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
        from sglang.srt.multimodal.encoder_preprocessing import (
            EncoderPreprocessOutput,
            hash_raw_encoder_item,
        )

        if modality != Modality.IMAGE:
            raise ValueError("DeepSeek-V4.1 encoder mode supports image input only")
        preprocess_backend, cpu_patchify = resolve_patchify_backend(
            get_mm().image_processor_backend,
            get_mm().disable_fast_image_processor,
            use_gpu_preprocessing,
        )
        # Every encoder TP rank runs the vision tower on all items (no vision-DP
        # gather), so every item is patchified on every rank.
        items, grids, item_sizes = [], [], []
        for image in mm_data:
            feature, metadata, lh, lw = patchify_for_vit(
                image,
                self.config,
                backend=preprocess_backend,
                cpu_patchify=cpu_patchify,
            )
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=feature,
                model_specific_data=metadata,
            )
            item.set_hash(hash_raw_encoder_item(image))
            items.append(item)
            grids.append((int(lh), int(lw)))
            item_sizes.append(metadata["n_vit_h"] * metadata["n_vit_w"])

        grid_thws = torch.tensor(grids, dtype=torch.int64)
        return EncoderPreprocessOutput(
            # Conventional feature key for cache/accounting code; mm_items is
            # the authoritative per-item view (mirrors Kimi-K3).
            {"pixel_values": [item.feature for item in items], "grid_thws": grid_thws},
            mm_items=items,
            item_sizes=item_sizes,
        )

    def get_image_feature(self, items):
        """Return complete spans for the shared MM cache and chunk scheduler."""
        return [self._get_image_feature_span(item) for item in items]

    def _get_image_feature_span(self, item):
        precomputed = getattr(item, "precomputed_embeddings", None)
        if precomputed is not None:
            span = (
                precomputed
                if isinstance(precomputed, torch.Tensor)
                else torch.as_tensor(precomputed)
            )
            if span.ndim != 2:
                span = span.reshape(-1, span.shape[-1])
            return span

        if self.vision is None:
            raise ValueError(
                "DeepSeek-V4.1 received image items without precomputed "
                "embeddings while the vision tower is unavailable "
                "(--language-only EPD serving or a text-only topology); "
                "deploy an encoder node and retry."
            )

        device, dtype = self.image_start.device, self.image_start.dtype
        item.reconstruct(device.index, ipc_consumer_count=self.tp_size)
        h, w = int(item.n_vit_h), int(item.n_vit_w)
        pixels = torch.as_tensor(item.feature, device=device)
        plan = item.model_specific_data.get(GPU_PLAN_KEY)
        patches = (
            materialize_image_gpu(pixels, plan).to(dtype)
            if plan is not None
            else pixels.to(dtype)
        )
        features = self.aligner(self.vision(patches, h, w), h, w)
        r = self.config.vision_downsample_ratio
        types = image_token_types((h + r - 1) // r, (w + r - 1) // r).to(device)
        span = torch.empty(
            (len(types), self.config.hidden_size), device=device, dtype=dtype
        )
        span[types == 0] = self.image_start
        span[types == 1] = features.to(dtype)
        span[types == 2] = self.image_newline
        span[types == 3] = self.image_end
        return span

    def get_image_feature_for_encoder(self, items):
        """Return one contiguous tensor for the encoder service only.

        The regular ``get_image_feature`` path intentionally remains per-item so
        the multimodal embedding cache can own each image independently.

        Encoder-side contract: items are always materialized from the local
        vision tower and never carry precomputed_embeddings.
        """
        items = list(items)
        if not items:
            return torch.empty(
                (0, self.config.hidden_size),
                device=self.image_start.device,
                dtype=self.image_start.dtype,
            )

        if self.vision is None:
            raise ValueError(
                "get_image_feature_for_encoder requires a vision tower; "
                "the encoder-only node should never reach here without one"
            )

        device, dtype = self.image_start.device, self.image_start.dtype
        total_tokens = 0
        for item in items:
            h, w = int(item.n_vit_h), int(item.n_vit_w)
            r = self.config.vision_downsample_ratio
            total_tokens += num_image_tokens((h + r - 1) // r, (w + r - 1) // r)

        output = torch.empty((total_tokens, self.config.hidden_size), device=device, dtype=dtype)
        offset = 0
        for item in items:
            span = self._get_image_feature_span(item)
            end = offset + span.shape[0]
            output[offset:end].copy_(span)
            offset = end
        # The upfront size must match the spans, or the tail stays uninitialized.
        assert offset == total_tokens, (offset, total_tokens)
        return output

    def _prepare_mm_embeddings(self, input_ids, forward_batch):
        active = [
            index
            for index, item in enumerate(forward_batch.mm_inputs)
            if item is not None
        ]
        mm_inputs_list = [forward_batch.mm_inputs[index] for index in active]
        extend_prefix_lens = [
            forward_batch.extend_prefix_lens_cpu[index] for index in active
        ]
        extend_seq_lens = [forward_batch.extend_seq_lens_cpu[index] for index in active]
        # EPD batches can mix precomputed and local-ViT requests; the shared
        # helper splits them only when both kinds are present.
        input_embeds, _ = _embed_mm_inputs_with_split(
            mm_inputs_list=mm_inputs_list,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=extend_seq_lens,
            forward_batch=forward_batch,
            # Keep scheduler hash IDs intact: the shared embedder clamps its input in place.
            input_ids=input_ids.clone(),
            input_embedding=self.get_input_embeddings(),
            multimodal_model=self,
        )
        # Must follow the embed: the release event orders after this batch's reads.
        release_consumed_pool_slots(
            mm_inputs_list=mm_inputs_list,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=extend_seq_lens,
        )
        forward_batch.mm_input_embeds = input_embeds
        return input_embeds

    def prepare_cp_extend_global_inputs(self, input_ids, forward_batch):
        """Build the GLOBAL (pre-CP-shard) inputs for a context-parallel prefill.

        ``EagerRunner._execute_extend_cp`` calls ``self.model(...)`` directly,
        bypassing ``forward`` where the vision path normally runs; so the image
        embedding and prompt image-hash remap must happen here on the full
        sequence before ``cp_shard_model_inputs`` slices every CP rank's rows.
        Reuse the forward-batch embedding cache when the complete multimodal
        embedding has already been materialized; otherwise build it once here.

        Returns ``(input_ids, input_embeds)``; ``input_embeds`` is None for
        text-only batches and the runner falls back to the token embedding.
        """
        input_embeds = None
        # Pad ids only come with mm_inputs, which persist across a request's
        # chunks, so text-only batches skip the remap entirely.
        if (
            not self.supports_mm_embed
            or forward_batch.forward_mode.is_target_verify()
            or not forward_batch.contains_mm_inputs()
        ):
            return input_ids, input_embeds

        cached_embeds = getattr(forward_batch, "mm_input_embeds", None)
        if (
            cached_embeds is not None
            and cached_embeds.ndim == 2
            and cached_embeds.shape[0] == input_ids.shape[0]
            and cached_embeds.device == input_ids.device
        ):
            input_embeds = cached_embeds
        else:
            input_embeds = self._prepare_mm_embeddings(input_ids, forward_batch)
        # Remap prompt image hashes for Engram and VL routing on EVERY extend
        # batch (mirrors the non-CP forward path), even chunks whose image
        # spans were embedded in an earlier chunk.
        input_ids = input_ids.masked_fill(
            input_ids >= MM_PAD_SHIFT_VALUE, self.config.image_token_id
        )
        return input_ids, input_embeds

    def get_input_embeddings(self) -> nn.Module:
        if self.model is None:
            raise AttributeError(
                "get_input_embeddings() is not available in encoder-only mode"
            )
        return self.model.get_input_embeddings()

    def set_dspark_layers_to_capture(self, layer_ids: List[int]) -> None:
        if self.model is None:
            raise AttributeError(
                "DSPARK layer capture is not available in encoder-only mode"
            )
        if layer_ids is None:
            raise ValueError(
                "DSPARK requires explicit layer_ids for aux hidden capture."
            )
        local_layer_ids = [
            int(layer_id)
            for layer_id in layer_ids
            if self.model.start_layer <= int(layer_id) < self.model.end_layer
        ]
        self.capture_aux_hidden_states = bool(local_layer_ids)
        self.model.dspark_layers_to_capture = local_layer_ids or None

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        """V4 only fuses when explicitly asked to, and then the checkpoint must
        carry exactly one shared expert. Asked by the loader before any layer is
        built."""
        # Need to disable if quant precision mismatch, even if
        # --enforce-shared-experts-fusion is specified
        if quant_blocks_shared_experts_fusion(quant_config):
            return (
                "Quantization keeps shared experts at a higher precision than the "
                "routed experts, so they cannot be fused into the quantized "
                "routed-expert path."
            )
        if get_parallel().moe_ep_size > 1 and not uses_per_rank_fused_shared_slots():
            return (
                "Expert parallelism keeps only a slice of the routed experts on "
                "each rank, so the fused shared expert cannot be appended to the "
                "routed weight tensor (only DeepEP/MegaMOE per-rank shared slots "
                "support fusion under EP)."
            )
        if not get_exec().moe.enforce_shared_experts_fusion:
            return "Config does not support fused shared expert(s)."
        if hf_config.n_shared_experts != 1:
            raise ValueError(
                "DeepSeek V4 shared-experts fusion expects exactly one shared "
                f"expert, but got n_shared_experts={hf_config.n_shared_experts}."
            )
        return None

    def determine_num_fused_shared_experts(self):
        # The decision was installed by the loader; this only reads it.
        self.num_fused_shared_experts = (
            0 if is_shared_experts_fusion_disabled() else self.config.n_shared_experts
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        # 【块 A】多模态入口：有图像时把 image token 换成 embedding。
        #   之后本层以下的逻辑不区分文本/图像——图像行只是"特殊的 hidden"。
        #   注意它会影响 engram 哈希与 MoE 路由（下面的 mask_fill 把图像 pad id
        #   还原成 image_token_id）。
        if (
            self.supports_mm_embed
            and not forward_batch.forward_mode.is_decode()
            and not forward_batch.forward_mode.is_target_verify()
            and forward_batch.mm_inputs is not None
            and any(x is not None for x in forward_batch.mm_inputs)
        ):
            if input_embeds is not None:
                raise ValueError("Cannot combine input_embeds and image inputs")
            input_embeds = self._prepare_mm_embeddings(input_ids, forward_batch)
        if self.supports_mm_embed and not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            # Decode/verify IDs are already vocabulary IDs; remap prompt image
            # hashes for Engram and routing.
            input_ids = input_ids.masked_fill(
                input_ids >= MM_PAD_SHIFT_VALUE, self.config.image_token_id
            )

        # 【块 B】legacy CP 的元数据就在这里生成（模型层唯一一处）。
        #   为什么不在模型主干里做：prefill CP 的元数据要基于"整批 token"构造，
        #   而主干拿到的已经是本 rank 视角的 batch。
        #   三个要点：
        #     · can_dsa_cp_split 决定这一批能不能切（长度需可被 cp_size 整除）
        #     · round-robin 切法下要 apply_cp_reindex 重排 core 元数据，
        #       并重建 indexer 元数据（因为页表变了）
        #     · 若开了 decoder bounded replay，尾段元数据是在切分前构造的，
        #       必须用 convert_late_layer_tail_to_hcu_cp 转成 CP 布局；
        #       不支持转换的后端直接报错，而不是静默用错布局
        #
        # ★ V4.1 是否走到本块？在 HCU + CP8 下答案是"走"，条件链如下：
        #     1) not enable_cp_v2()
        #        enable_cp_v2() = not (is_hcu() or is_npu() or is_musa())
        #        → HCU 上返回 False → not False = True
        #     2) self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        #        → attn_cp_size > 1；且 is_hip() 为真时只看 is_deepseek_v4()
        #        → V4.1 的 config 在归一化时把 architectures 从
        #          "DeepseekV41ForCausalLM" 改写成 "DeepseekV4ForCausalLM"
        #          （configs/deepseek_v41.py: normalize_deepseek_v41_config）
        #        → 命中 is_deepseek_v4 的架构白名单 → True
        #     3) can_dsa_cp_split(len(input_ids), cp_size, True, forward_batch)
        #        → 要求是 CP extend、且 sum(extend_seq_lens) >= cp_size；
        #          round-robin 切法还要求 len(input_ids) % cp_size == 0（padding 保证）
        #   注意 3) 的小批回退：短批（例如 warmup）不满足时，本块不生成
        #   attn_cp_metadata，这一批就不切 token。但 LayerSplit 池仍然只持有
        #   自己的层，所以 cp_cache_layer_split 的 helpers 里专门注明
        #   "Even short extend/warmup batches without attn_cp_metadata still
        #   read the layer-sharded cache"。
        #
        #   容易误判的地方：本块在 ForCausalLM.forward（进模型之前），
        #   而"V4.1 走 _forward_layers_hc_pre_from_prev"指的是 Model.forward
        #   内部的层循环。两者是同一次 forward 的两段，不是二选一。
        if not enable_cp_v2() and self.dsa_enable_prefill_cp:
            if can_dsa_cp_split(len(input_ids), self.cp_size, True, forward_batch):
                # 【块 B-1】生成 CP 元数据对象。
                #   ★ 注意 round-robin 模式下它返回的是一个【空对象】
                #     （hcu_cp_utils.prepare_context_parallel_metadata 一进来就
                #      `if is_dsa_prefill_cp_round_robin_split(): return ContextParallelMetadata()`）。
                #   因为 round-robin 的归属规则自带：token t 归 rank t % cp_size，
                #   不需要 per-request 的切分表。只有 zigzag（in-seq-split）才需要填内容。
                #   这解释了为什么后面很多地方要判 `attn_cp_metadata.total_seq_lens` 为 0。
                #
                #   另一件关键事：
                #   attn_backend.forward_metadata 是【进模型之前】由 runner 的
                #   init_forward_metadata() 按【整批未切分】建好的。所以这一段不是
                #   "新建元数据"，而是【就地改造】成"本 rank 视角"。顺序不能颠倒。
                forward_batch.attn_cp_metadata = prepare_context_parallel_metadata(
                    len(input_ids),
                    self.cp_rank,
                    self.cp_size,
                    forward_batch.seq_lens_cpu.tolist(),
                    extend_seqs_len=forward_batch.extend_seq_lens_cpu,
                )
                # 【块 B-2】round-robin 专用改造（HCU 生产走这条）。
                #   下面四步有严格先后：
                #     ① apply_cp_reindex      按 rank 步长切 per-token 字段
                #     ② init_flashmla_related  按【切分后】的行数重建派生缓冲区
                #     ③ 重建 indexer 元数据     压缩域页表要重新推导
                #     ④ 转换尾段元数据         bounded replay 的 tail 也要按本 rank 行重算
                #   ①② 顺序反了会让派生缓冲区按整批行数分配、却只被写 1/cp_size 行。
                if is_dsa_prefill_cp_round_robin_split():
                    attn_backend = get_attn_backend()
                    metadata = attn_backend.forward_metadata
                    core_meta = metadata.core_attn_metadata
                    # ① 就地切片：per-token 字段按 slice(rank, None, cp_size) 取行
                    #     （seq_lens_casual / positions_casual / swa_page_indices /
                    #       swa_topk_lengths / page_table）。
                    #   而写 KV 的落点（*_out_loc）【故意不切】：压缩器要按全局 token 顺序
                    #   写整段压缩状态（每个 rank 各写一份），切了就会写错位置。
                    core_meta.apply_cp_reindex()
                    # ② 重建"稀疏 prefill"的工作区（派生缓冲区）。
                    #
                    #   【它解决什么问题】
                    #   V4.1 的 prefill 不走 dense attention：每层先用 indexer 给每个
                    #   query token 打 top-k（k = index_topk，512 或 1024），把选中的
                    #   压缩页 + 自己的 SWA 窗口一起反量化汇聚到一块紧凑 bf16 workspace
                    #   ((total_rows, 512))，再在这个 workspace 上跑 flash_mla_sparse_fwd。
                    #   "这一行到底看哪 512 个位置"必须显式写下来 —— 这些表就是那份清单。
                    #
                    #   【涉及的基础设施】
                    #   · sparse_page_indices (rows, index_topk) int32：每行一份合并索引
                    #       [压缩区 top-k 索引(已 rebase) | SWA 窗口索引(已 rebase) | -1 填充]
                    #     由 dsv4/sparse_prefill_utils.combine_topk_swa_indices 生成
                    #     （HCU 上有 LightOp 融合版 combine_topk_swa_indices_hcu）
                    #   · sparse_raw_indices：同形状的中转缓冲，只有 prefill 需要
                    #       topk kernel（dsv4/indexer.py:_topk_transform_vectorized）
                    #       一次算出【两份坐标】：
                    #         page_indices = (物理页 << page_bits) | 页内偏移 → 池里的 slot
                    #         raw_indices  = top-k 原始下标                → 请求内的"第几个位置"
                    #       稀疏 prefill 要先建一块按"每请求压缩区"连续排布的 flat
                    #       workspace，top-k 结果必须靠 flat = compressed_base[r] + pos
                    #       线性 rebase 才能落到 workspace 行号上（见
                    #       dsv4/sparse_prefill_utils.combine_topk_swa_indices 的
                    #       docstring："Top-k indices are int32 [num_tokens, K] in each
                    #       request's compressed region"）。
                    #       物理 slot 是散落的池地址，无法与 base 线性相加，所以 prefill
                    #       必须保留 raw；decode 不建 workspace、直接在原池上做 paged
                    #       attention，只需要 page。
                    #       c128 例外：它不是 top-k 选择，而是"位置之前的每个压缩块"，
                    #       直接 remap 页索引，所以 set_sparse_topk 里
                    #       assert raw_indices is None, "c128 has no raw top-k"。
                    #       无效项一律填 -1（combine 的契约要求 topk_len 内为 -1）。
                    #   · sparse_topk_lengths：每行实际有效长度（clamp 到 index_topk）
                    #   · *_flashmla_metadata：FlashMLA 的 SM 调度方案
                    #     （flash_mla.get_mla_metadata()），按长度与行数算出
                    #   · 末维按 64 补 -1：flash_mla_sparse_fwd 要求 topk % B_TOPK == 0
                    #     （h_q=64 用 64、h_q=128 用 128）→ PAGE_INDEX_ALIGNED_SIZE = 64
                    #
                    #   【为什么叫"派生"、为什么必须在 ① 之后】
                    #   它们的第 0 维就是行数、内容由 topk_lengths / page_table 推出，
                    #   不是独立数据。CP 切完行数变成 N/cp_size：
                    #     若按整批 N 分配 → 内存浪费 cp_size 倍，且 FlashMLA 的调度
                    #     是按行数算的，形状不对就会读到未初始化区域。
                    #   所以顺序必须是"先 ① 切片、再 ② 重建"。
                    core_meta.init_flashmla_related(is_prefill=True)
                    if metadata.indexer_metadata is not None:
                        # ③ 重建 indexer 元数据（不是切片）。
                        #
                        #   【它是什么】indexer 打分需要的"压缩域块表 + 压缩长度"：
                        #     page_table           按压缩比把 full-page 展开成 indexer-K 池
                        #                          的 64-slot 块（expand_index_page_table）
                        #     compressed_seq_lens  每请求"已完成压缩组的个数"
                        #   两者都由 core 的 per-token 字段推导，行集合一变就失效，
                        #   所以只能拿新的 core_meta 重新构造，不能切片。
                        #
                        #   ★ 【V4.1 上这一步是 no-op】
                        #   这里的 metadata.indexer_metadata 是 ratio-4 那一份，由
                        #   init_forward_metadata_prefill 里的 has_c4 决定，而 V4.1 的
                        #   present_ratios 是 {1,2} → has_c4 为 False → 恒为 None，
                        #   本分支根本不会进。
                        #   V4.1 的 prefill 走 dense candidate 路径
                        #   （_low_ratio_index_topk_dense）：直接用 core 的 page_table 与
                        #   sparse_page_indices / sparse_raw_indices，不需要这份块表。
                        #   V4.1 的 c1/c2_indexer_metadata 只存在于 decode 与 prefill
                        #   图捕获两个场景，且**不在这里重建**（LS 校验强制 prefill
                        #   graph 关闭，所以这个组合不会出现）。
                        metadata.indexer_metadata = (
                            attn_backend.init_forward_metadata_indexer(core_meta)
                        )
                    # ④ bounded replay 的尾段元数据也要"事后转换"。
                    #
                    #   【尾段是什么】
                    #   decoder bounded replay 下，L21..L39 只算每请求最后 128 个 token。
                    #   于是需要一份"尾段子批"的元数据：tail_forward_metadata，
                    #   其中的 LateLayerTail 记着
                    #     token_indices  尾行在原 extend 里的行号
                    #     positions      这些行的绝对位置
                    #     extend_seq_lens/… 每请求尾长
                    #     swa_out_cache_loc SWA 写落点
                    #     （CP 版还有 pad_rows / cp_metadata / local_lens /
                    #       global_token_indices）
                    #
                    #   【为什么此时必须转换】
                    #   这份元数据是在 runner 的 init_forward_metadata 里按【整批】建的，
                    #   而 CP 切分发生得更晚（就在本块）。切完之后本 rank 只剩
                    #   [r, r+cp_size, ...] 这些行，但 tail 里记的是"整批的第 100、101… 行"
                    #   —— 那些行可能根本不归本 rank，直接拿去用会算错请求/算错位置。
                    #
                    #   【转换做了什么】（convert_late_layer_tail_to_hcu_cp）
                    #   用 legacy_cp=True 重新调一次 _build_late_layer_tail_metadata：
                    #     · owner_rank = token_indices % cp_size，算出每个尾行归谁
                    #     · 取本 rank 的那部分（local_tail_rows）
                    #     · 各 rank 尾行数不同，pad 到 max_local 才能参与集合通信
                    #     · 生成 gather_index = owner_rank * max_local + slot，
                    #       供尾段的 all-gather 还原全局尾序
                    #     · 保留 global_token_indices（原始整批行号），
                    #       因为 DSpark 的注入按全局 extend 索引，不用 rank-local 行号
                    #
                    #   【为什么不在 init 时就按 CP 建】
                    #   因为那时还不知道这一批会不会切：attn_cp_metadata 在本块才创建，
                    #   can_dsa_cp_split 也可能因批太短（< cp_size）而整批不切。
                    #   不切时 tail 必须保持"整批"语义 → 只能事后按实际结果转换。
                    #
                    #   【两个硬前提】
                    #     · 必须是 round-robin：gather_index 的公式隐含"行按 rank 分组、
                    #       组内保持原顺序"的 interleave 布局；zigzag 不满足，
                    #       所以在 elif 里直接拒绝，而不是静默用错布局。
                    #     · 必须启用 MoE A2A 后端：见 hcu_cp_utils.cp_round_robin_input_ids
                    #       —— a2a=none 时本 rank 持有的是【全量 token 的重排】
                    #       （reshape(-1,cp).T.flatten()），不是 rank-local 子集；
                    #       此时"本 rank 的尾行"这个概念不成立，重建会取到错的 token，
                    #       所以实现里直接 NotImplementedError。
                    if getattr(attn_backend, "tail_forward_metadata", None) is not None:
                        # decoder SWA bounded replay: the tail was built before the split
                        convert = getattr(
                            attn_backend, "convert_late_layer_tail_to_hcu_cp", None
                        )
                        if convert is None:
                            raise NotImplementedError(
                                "decoder SWA bounded replay under HCU prefill CP is "
                                f"not wired for {type(attn_backend).__name__}"
                            )
                        convert(forward_batch)
                # ⑤ 非 round-robin 切法 + 开了 bounded replay → 明确拒绝。
                #   宁可启动期/首请求就炸，也不要静默用错误的尾段布局算出错误结果。
                elif (
                    getattr(get_attn_backend(), "tail_forward_metadata", None)
                    is not None
                ):
                    raise NotImplementedError(
                        "decoder SWA bounded replay supports only the round-robin "
                        "(interleave) HCU prefill CP split"
                    )

        # 【块 C】进入模型主干（DeepseekV4Model.forward）。
        #
        # ★ 这里用 `with` 不是为了"包一段代码好看"，而是为了【成对地改一个
        #   forward 级全局标志】+ 【退出时清缓存】。三件事：
        #
        #   ① with 在 Python 里的语义 = 上下文管理器协议：
        #        进入块前调 __enter__，离开块时【无论正常还是抛异常】都调
        #        __exit__。所以它适合做"进入时设状态、退出时一定还原"。
        #      这里的上下文管理器是 @contextmanager 的生成器写法：
        #        函数执行到 yield 之前 = __enter__；yield 之后 = __exit__。
        #
        #   ② 它设的标志是 forward.attn_input_scattered，取值来自
        #        AttnTpContext.use_input_scattered(forward_batch)
        #        = allow_input_scattered            （能力开关，见 init_context）
        #          and forward_mode.is_extend()     （只有 prefill 有这优化）
        #          and not is_target_verify()
        #          and input_ids is not None
        #          and not forward_batch.can_run_tbo （TBO 有自己的分区，冲突）
        #      语义：True = 本 rank 的 hidden 只含"自己那份 token"（TP 组内已打散），
        #            主干里不要再 scatter；False = 输入是完整的，按常规处理。
        #      内部实现用的是 forward.scoped(...)：保存旧值 → 设新值 → finally 还原
        #      （曾经的写法是直接赋值，抛异常就不还原 → 标志泄漏到下一个批，
        #        注释里留了这句："the old in-place swap leaked the flag on exceptions"）。
        #
        #   ③ 退出时还会 finally 清掉 forward.set("attn_inputs", None)：
        #      那是模型里暂存的"本次 attention 输入"，跨 forward 复用会读到上一批
        #      的张量，所以每批结束必须作废。
        #
        # ★ 谁在读这个标志：
        #     layer_boundary 的 fetch_qkv_latent / fetch_hidden_states
        #       → 决定要不要再调一次 tp_gather（已经打散了才需要 gather 回来）
        #     moe/topk.py
        #       → 影响 MoE 的 token 计数与路由（打散形态下每 rank token 数不同）
        #
        # ★ 在 HCU 上的实际情况：allow_input_scattered 的判据里含
        #   `(_is_cuda or _is_npu)`，HCU 两者皆 False → 恒为 False。
        #   所以这个 with 在 HCU 上标志恒为 False，实际作用退化为"清 attn_inputs"。
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            # ★ 这里的变量名 hidden_states 有误导：它【不一定是张量】。
            #   Model.forward 的返回有三种形态：
            #     ① 非最后 PP stage → PPProxyTensors（交给 PP 调度器转发）
            #     ② 最后 stage、无 aux 捕获 → (hidden, pre_hc_head)
            #     ③ 最后 stage、有 aux 捕获 → ((hidden, pre_hc_head), aux)
            #   ②③ 是"体输出元组"，故意整包往下传、不在这里拆，
            #   由 logits_from_body_output 统一拆（见那里的 6145/6149/6158），
            #   这样 PP 转发、CP-v2 runner、BCG 都能用同一个入口。
            hidden_states = self.model.forward(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        # 【块 D】非最后 PP stage 只返回 hidden；最后 stage 走 logits。
        #   logits_from_body_output 同时承担 DSpark aux 与 PD aux 的契约，
        #   所以任何自研 runner（含 CP-v2 / BCG）都必须走它，不能自己写一份。
        if not self.pp_group.is_last_rank:
            return hidden_states
        return self.logits_from_body_output(input_ids, hidden_states, forward_batch)

    def logits_from_body_output(
        self,
        input_ids: torch.Tensor,
        hidden_states,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        """Finish a forward from the (CP-gathered) body output.

        Shared by the eager forward and the CP-v2 eager / breakable-graph
        runners so all of them apply the same DSpark and PD aux contract.
        ``hidden_states`` is ``(hidden, pre_hc_head)`` or, when aux capture is
        on, ``((hidden, pre_hc_head), aux_hidden_states)``.
        """
        aux_hidden_states = None
        pd_aux_hidden_states = None
        capture_aux_hidden_states = (
            self.capture_aux_hidden_states and not forward_batch.encoder_swa_replay
        )
        has_pd_hidden_capture = (
            not forward_batch.encoder_swa_replay
            and getattr(forward_batch, "pd_hidden_capture_layer_ids", None) is not None
        )
        if has_pd_hidden_capture:
            hidden_states, pd_aux_hidden_states = hidden_states
            if capture_aux_hidden_states:
                aux_hidden_states = pack_aux_hidden_states(pd_aux_hidden_states)
        elif capture_aux_hidden_states:
            hidden_states, captured_aux_hidden_states = hidden_states
            aux_hidden_states = pack_aux_hidden_states(captured_aux_hidden_states)
            # Eager/static forward-batch wrappers can preserve the global
            # DSpark capture plan while omitting the per-request PD marker.
            # A PD prefill target still has to expose those captured layers to
            # the transfer path instead of relying on LogitsProcessor's request
            # capture mode to retain them.
            if self.model.dspark_layers_to_capture is not None:
                pd_aux_hidden_states = captured_aux_hidden_states
        hidden_states, pre_hc_head = hidden_states

        logits_metadata = forward_batch
        tail = None
        if (
            capture_aux_hidden_states
            and self.model.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
            # A mid-chunk prefill skipped the tail and returned full rows.
            and get_attn_backend().tail_forward_metadata is not None
        ):
            tail = get_attn_backend().tail_forward_metadata.late_layer_tail
            # an HCU CP tail was gathered to global tail order; index the global extend
            input_ids = (
                input_ids[tail.global_token_indices]
                if tail.global_token_indices is not None
                else tail.rows(input_ids)
            )
            logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
            logits_metadata.extend_seq_lens = tail.extend_seq_lens
            logits_metadata.extend_seq_lens_cpu = tail.extend_seq_lens_cpu
            logits_metadata.extend_logprob_start_lens_cpu = tail.extend_seq_lens_cpu

        # hidden_states_before_norm 只在 need_capture 时被用到：processor 会
        # 优先返回【未过最终 norm】的版本（draft/训练期望的分布）。
        # 有 aux（DSpark 捕获）时传 None，因为此时返回的是 aux 特征而不是 pre-HC。
        output = self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            logits_metadata,
            aux_hidden_states,
            hidden_states_before_norm=(
                None if aux_hidden_states is not None else pre_hc_head
            ),
        )
        if tail is not None:
            output.hidden_states_token_indices = (
                tail.global_token_indices
                if tail.global_token_indices is not None
                else tail.token_indices
            )
        if pd_aux_hidden_states is not None and (
            has_pd_hidden_capture or self.model.dspark_layers_to_capture is not None
        ):
            packed_pd_aux_hidden = pack_aux_hidden_states(pd_aux_hidden_states)
            output.hidden_states = (
                packed_pd_aux_hidden.flatten(1)
                if packed_pd_aux_hidden.ndim == 3
                else packed_pd_aux_hidden
            )
        return output

    def _setup_fp8_wo_a_scales(self, is_nextn: bool) -> None:
        if _FP8_WO_A_UE8M0:
            from deep_gemm import transform_sf_into_required_layout

        if is_nextn:
            layers = [self.model.decoder]
        else:
            layers = [
                self.model.layers[layer_id]
                for layer_id in range(self.model.start_layer, self.model.end_layer)
            ]
        for layer in layers:
            attn = layer.self_attn
            G = attn.n_local_groups
            R = attn.o_lora_rank
            D = attn.wo_a.weight.shape[1]

            if _wo_a_weight_scale_to_e8m0 is not None:
                # ROCm: aiter's mxscale GEMM reads uint8 e8m0 block scales, and
                # requantizes the weight when the checkpoint's scales are not
                # already powers of two. It also needs the weight row-major, so
                # check the linear method honoured keep_plain_weight_layout: a
                # preshuffled weight has the same shape, dtype and strides and
                # would only show up as garbage output.
                assert not getattr(attn.wo_a, "aiter_bpreshuffled", False), (
                    "DSV4 wo_a was B-preshuffled by the fp8 linear method; the "
                    "aiter mxscale absorb GEMM needs the row-major weight"
                )
                weight, scale = _wo_a_weight_scale_to_e8m0(
                    attn.wo_a.weight.data,
                    attn.wo_a.weight_scale_inv.data,
                    G,
                    R,
                )
                attn.wo_a.weight.data = weight.view(G * R, D)
                attn.wo_a.weight_scale_inv.data = scale
                attn.wo_a.weight_scale_inv.format_ue8m0 = True
                continue

            raw_scale = attn.wo_a.weight_scale_inv.data.view(G, R // 128, D // 128)
            if _FP8_WO_A_UE8M0:
                attn.wo_a.weight_scale_inv.data = transform_sf_into_required_layout(
                    raw_scale,
                    mn=R,
                    k=D,
                    recipe=(1, 128, 128),
                    num_groups=G,
                    is_sfa=False,
                )
                attn.wo_a.weight_scale_inv.format_ue8m0 = True
            else:
                attn.wo_a.weight_scale_inv.data = raw_scale.contiguous()
                attn.wo_a.weight_scale_inv.format_ue8m0 = False

    def post_load_weights(self, is_nextn=False, weight_names=None):
        if self.encoder_only:
            # Vision-only encoder node: no decoder layers to hot-fix.
            return
        if self.wo_a_fp8:
            self._setup_fp8_wo_a_scales(is_nextn)

        if is_nextn:
            return
        for layer_id in range(self.model.start_layer, self.model.end_layer):
            layer = self.model.layers[layer_id]
            self_attn = layer.self_attn
            if (
                self_attn.compress_ratio in (4, 128)
                and not self_attn.compressor.ape_converted
            ):
                self_attn.compressor.apply_ape_hotfix()
            if (
                self_attn.compress_ratio == 4
                and not self_attn.indexer.compressor.ape_converted
            ):
                self_attn.indexer.compressor.apply_ape_hotfix()
            layer.refresh_mhc_norm_weight_cache()
        layers = self.model.layers
        for i, layer in enumerate(layers):
            if isinstance(layer, DeepseekV4DecoderLayer):
                layer.bind_next(layers[i + 1] if i + 1 < len(layers) else None)

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.moe.mega_moe import (
            build_mega_moe_shared_weights,
            should_fuse_mega_moe_shared_experts,
        )

        # The only deployments whose fused-collective gates can fire; registration
        # must happen eagerly here, before graph capture.
        if get_platform().is_blackwell and get_parallel().tp_size == 4:
            from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                register_fused_all_reduce_comm,
            )

            register_fused_all_reduce_comm()

        for module in self.modules():
            if isinstance(
                module, deepseek_v2.DeepseekV2MoE
            ) and should_fuse_mega_moe_shared_experts(module):
                module.mega_shared_l1_weights, module.mega_shared_l2_weights = (
                    build_mega_moe_shared_weights(module.shared_experts)
                )

    @staticmethod
    def remap_weight_name_to_dpsk_hf_format(
        name: str,
        is_nextn: bool = False,
        num_hidden_layers: Optional[int] = None,
    ) -> str:
        if name.startswith("vision."):
            return name.replace(".attn.wqkv.", ".attn.qkv_proj.").replace(
                ".attn.wo.", ".attn.proj."
            )
        if name.startswith(("aligner.", "image_")):
            return name
        if name.startswith("embed."):
            return "model.embed_tokens." + name.removeprefix("embed.")
        if name.startswith("head."):
            return "lm_head." + name.removeprefix("head.")
        if name == "norm.weight":
            return "model.norm.weight"
        if name.startswith("hc_head_"):
            return "model." + name

        if is_nextn and name.startswith("mtp."):
            parts = name.split(".", 2)
            if len(parts) >= 3:
                rest = parts[2]
                nextn_spec_prefixes = [
                    "e_proj",
                    "h_proj",
                    "emb",
                    "enorm",
                    "hnorm",
                    "norm",
                    "head",
                    "hc_head",
                ]
                is_nextn_spec = any(rest.startswith(p) for p in nextn_spec_prefixes)
                if is_nextn_spec:
                    if rest.startswith("emb.tok_emb"):
                        rest = rest.replace("emb.tok_emb", "embed_tokens")
                    elif rest == "norm.weight":
                        rest = "shared_head.norm.weight"
                    elif rest.startswith("head."):
                        rest = "shared_head.head.weight"
                    elif rest == "e_proj.scale":
                        rest = "e_proj.weight_scale_inv"
                    elif rest == "h_proj.scale":
                        rest = "h_proj.weight_scale_inv"
                name = f"model.layers.{num_hidden_layers}." + rest

        if name.startswith("layers."):
            name = "model." + name
        name = name.replace(".attn.", ".self_attn.")
        name = name.replace(".ffn.", ".mlp.")
        name = name.replace(".attn_norm.", ".input_layernorm.")
        name = name.replace(".ffn_norm.", ".post_attention_layernorm.")

        if "self_attn" in name and name.endswith(".scale"):
            name = name.removesuffix(".scale") + ".weight_scale_inv"
        if ".engram.wkv." in name and name.endswith(".scale"):
            name = name.removesuffix(".scale") + ".weight_scale_inv"

        name = name.replace(".gate.tid2eid", ".topk.tid2eid")
        name = name.replace(".gate.bias", ".gate.e_score_correction_bias")
        name = name.replace(".w1.", ".gate_proj.")
        name = name.replace(".w2.", ".down_proj.")
        name = name.replace(".w3.", ".up_proj.")
        if "mlp" in name and name.endswith(".scale"):
            name = name.removesuffix(".scale") + ".weight_scale_inv"

        return name

    def _prewarm_mhc_kernels(self) -> None:
        """One-shot MHC JIT prewarm at load time, synced across ranks.

        Runs before any forward so the compile burst stays off the serving
        path; the barrier keeps ranks from proceeding while a peer is still
        compiling. The early returns below must stay rank-uniform.
        """
        if _is_hcu:
            # HCU AITER TileLang MHC kernels are specialized lazily from real
            # request shapes. The generic bucket prewarm reuses that kernel
            # across synthetic n_splits shapes and can violate its cached input
            # contract. Preserve the validated HCU behavior.
            return
        if self._mhc_prewarmed_at_load:
            return
        self._mhc_prewarmed_at_load = True
        if _is_npu or _is_xpu or not envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get():
            return
        layer = next(
            (m for m in self.model.layers if isinstance(m, DeepseekV4DecoderLayer)),
            None,
        )
        if layer is None:
            return

        from sglang.kernels.ops.layernorm.mhc import mhc_post, prewarm_mhc_pre

        tic = time.perf_counter()
        residual = torch.zeros(
            (1, layer.hc_mult, layer.hidden_size),
            dtype=torch.bfloat16,
            device=layer.hc_attn_fn.device,
        )
        prewarm_mhc_pre(
            # Template carrying dtype/device; buckets allocate their own sizes.
            residual=residual,
            fn=layer.hc_attn_fn,
            hc_scale=layer.hc_attn_scale,
            hc_base=layer.hc_attn_base,
            rms_eps=layer.rms_norm_eps,
            hc_pre_eps=layer.hc_eps,
            hc_sinkhorn_eps=layer.hc_eps,
            hc_post_mult_value=_MHC_POST_MULT_VALUE,
            sinkhorn_repeat=layer.hc_sinkhorn_iters,
            n_splits=1,
            n_splits_pre=32,
            norm_weight=layer.input_layernorm.weight.data,
            norm_eps=layer.input_layernorm.variance_epsilon,
        )
        mhc_post(
            x=residual.new_zeros((1, layer.hidden_size)),
            residual=residual,
            post_layer_mix=torch.zeros(
                (1, layer.hc_mult, 1),
                dtype=torch.float32,
                device=residual.device,
            ),
            comb_res_mix=torch.zeros(
                (1, layer.hc_mult, layer.hc_mult),
                dtype=torch.float32,
                device=residual.device,
            ),
        )
        torch.cuda.synchronize()
        compile_secs = time.perf_counter() - tic
        # Runs before init_memory_pool(); don't let transients skew pool sizing.
        torch.cuda.empty_cache()
        get_parallel().tp_group.barrier()
        logger.info(
            "DeepSeek V4 MHC prewarm at load: compile %.1fs, rank sync +%.1fs",
            compile_secs,
            time.perf_counter() - tic - compile_secs,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=False):
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()

        if is_nextn:
            if hasattr(self.config, "num_nextn_predict_layers"):
                num_nextn_layers = self.config.num_nextn_predict_layers
                assert num_nextn_layers == 1, "Only 1 nextn layer is supported"
                nextn_layer_id = (
                    0
                    if self.config.num_hidden_layers == 1
                    else self.config.num_hidden_layers
                )
            else:
                raise ValueError("num_nextn_predict_layers is not in the config")

        # An unquantized LM head has no scale parameter. Apply checkpoint scales
        # before its loader casts serialized channelwise FP8 weights to BF16.
        lm_head_weight = params_dict.get("lm_head.weight")
        if lm_head_weight is not None and lm_head_weight.dtype == torch.bfloat16:
            weights = _dequant_fp8_lm_head_streaming(weights)

        # Must mirror MQALayer.__init__'s `quantize_wo_a`: dequantizing wo_a here
        # while the layer allocated an FP8 parameter (or vice versa) fails the
        # weight loader's dtype check.
        if not (
            self.wo_a_fp8
            or channelwise_fp8.enabled(self.quant_config)
            or use_npu_arch35_mxfp8_wo_a(self.quant_config)
        ):
            weights = _prepare_deepseek_v4_weights(weights, self.quant_config)

        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )

        if is_wint4afp8_or_wint4a16_config(self.quant_config):
            expert_params_mapping += FusedMoE.make_expert_input_scale_params_mapping(
                num_experts=self.config.n_routed_experts
            )

        cache_compressor_weight = {}
        COMPRESSOR_PART = ".compressor.w"

        fuse_wqa_wkv = envs.SGLANG_OPT_FUSE_WQA_WKV.get()
        cache_wqkv_a_weight: dict[str, dict[str, torch.Tensor]] = {}
        skipped_by_group: dict[str, int] = {}
        # V4 checkpoints must load every compressor / indexer tensor.
        is_dsv41 = getattr(self.config, "model_type", None) == "deepseek_v41"

        def auto_weight_loader(module):
            return getattr(module, "weight_loader", default_weight_loader)

        def maybe_remap_compressed_tensors_scale_name(param_name: str) -> str:
            # Compressed-tensors checkpoints can expose *_scale_inv while the
            # materialized layer parameter is named *_scale. The generic
            # DeepSeek-V4 config alias does not expose this mapping itself.
            candidate_names = []
            if param_name.endswith(".weight_scale_inv"):
                candidate_names.append(
                    param_name.replace(".weight_scale_inv", ".weight_scale")
                )
            if param_name.endswith("_weight_scale_inv"):
                candidate_names.append(
                    param_name.replace("_weight_scale_inv", "_weight_scale")
                )
            if (
                _FP8_WO_A_GEMM
                and param_name.endswith(".scale")
                and not param_name.endswith(".weight_scale")
            ):
                base = param_name[: -len(".scale")]
                candidate_names.extend(
                    [base + ".weight_scale_inv", base + ".weight_scale"]
                )

            for candidate_name in candidate_names:
                if candidate_name in params_dict:
                    return candidate_name
            return param_name

        if is_nextn:
            nextn_layer_prefix = f"model.layers.{nextn_layer_id}"
            nextn_spec_weight_names_out_of_layer = [
                "shared_head.norm",
                "shared_head.head",
                "embed_tokens",
                ".e_proj",
                "h_proj",
                "enorm",
                "hnorm",
                "hc_head_base",
                "hc_head_fn",
                "hc_head_scale",
            ]

        if self.num_fused_shared_experts > 0:
            assert self.num_fused_shared_experts == 1
            log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            weight_names = []
            for name, loaded_weight in weights:
                if (
                    self.wo_a_fp8
                    and name.endswith(".wo_a.weight")
                    and loaded_weight.dtype != torch.float8_e4m3fn
                ):
                    raise ValueError(
                        f"SGLANG_OPT_FP8_WO_A_GEMM is enabled but {name} has "
                        f"dtype {loaded_weight.dtype}, expected "
                        "torch.float8_e4m3fn. This checkpoint does not provide "
                        "a supported fp8-quantized wo_a; rerun with "
                        "SGLANG_OPT_FP8_WO_A_GEMM=0."
                    )
                try:
                    use_async_loading = should_async_load(loaded_weight)
                    # EnGram tables are much larger than ordinary model weights.
                    # Loading them asynchronously keeps the full checkpoint tensors
                    # alive in pending futures and can exhaust host memory before
                    # their TP-local row shards are copied. Consume them inline so
                    # each full tensor can be released before reading the next one.
                    if (
                        _is_hcu
                        and envs.SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION.get()
                        and ".engram." in name
                    ):
                        use_async_loading = False

                    name = self.remap_weight_name_to_dpsk_hf_format(
                        name,
                        is_nextn=is_nextn,
                        num_hidden_layers=self.config.num_hidden_layers,
                    )

                    # V4.1 checkpoint tensors with no module in the text model yet.
                    skip_group = None
                    if self.encoder_only:
                        # The encoder node builds only the vision tower.
                        if not name.startswith(("vision.", "aligner.", "image_")):
                            skipped_by_group["lm"] = (
                                skipped_by_group.get("lm", 0) + 1
                            )
                            continue
                    elif not is_dsv41:
                        pass
                    elif self.vision is None and name.startswith(
                        ("vision.", "aligner.", "image_")
                    ):
                        skip_group = "vision"
                    elif self.vision is None and not self.language_only and name.endswith(
                        ".gate.e_score_correction_bias_vl"
                    ):
                        skip_group = "gate.bias_vl"
                    if skip_group is not None:
                        skipped_by_group[skip_group] = (
                            skipped_by_group.get(skip_group, 0) + 1
                        )
                        continue

                    layer_id = get_layer_id(name)
                    if (
                        layer_id is not None
                        and hasattr(self.model, "start_layer")
                        and (
                            layer_id < self.model.start_layer
                            or layer_id >= self.model.end_layer
                        )
                    ):
                        continue
                    if (
                        self.num_fused_shared_experts > 0
                        and "mlp.shared_experts" in name
                    ):
                        name = name.replace(
                            "mlp.shared_experts",
                            f"mlp.experts.{self.config.n_routed_experts}",
                        )

                    weight_names.append(name)

                    if not is_nextn:
                        if hasattr(self.config, "num_nextn_predict_layers"):
                            num_nextn_layers = self.config.num_nextn_predict_layers
                            if num_nextn_layers > 0 and name.startswith("model.layers"):
                                name_list = name.split(".")
                                if (
                                    len(name_list) >= 3
                                    and int(name_list[2])
                                    >= self.config.num_hidden_layers
                                ):
                                    continue

                            if name.startswith("mtp"):
                                continue
                    else:
                        if "shared_head.head" in name or "embed_tokens" in name:
                            continue

                        if not name.startswith(nextn_layer_prefix):
                            continue

                        in_decoder = True
                        for weight_name in nextn_spec_weight_names_out_of_layer:
                            if weight_name in name:
                                in_decoder = False
                                name = name.replace(nextn_layer_prefix, "model")
                                break

                        if in_decoder:
                            name = name.replace(nextn_layer_prefix, "model.decoder")

                    if "rotary_emb.inv_freq" in name:
                        continue
                    for param_name, weight_name, shard_id in stacked_params_mapping:
                        if weight_name not in name:
                            continue
                        if _is_npu:
                            name = name.replace("weight_packed", "weight")
                        if ("mlp.experts." in name) and name not in params_dict:
                            continue
                        name = name.replace(weight_name, param_name)
                        if name not in params_dict:
                            name = maybe_remap_compressed_tensors_scale_name(name)
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        if name not in params_dict and name.startswith("mtp"):
                            break
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(param, loaded_weight, shard_id),
                        )
                        loaded_params.add(name)
                        break
                    else:
                        skip_unmaterialized_expert_param = False
                        for mapping in expert_params_mapping:
                            param_name, weight_name, expert_id, shard_id = mapping
                            if weight_name not in name:
                                continue
                            if _is_npu:
                                name = name.replace("weight_packed", "weight")
                            resolved_name = name.replace(weight_name, param_name)
                            if resolved_name not in params_dict:
                                resolved_name = (
                                    maybe_remap_compressed_tensors_scale_name(
                                        resolved_name
                                    )
                                )
                            if resolved_name not in params_dict:
                                skip_unmaterialized_expert_param = True
                                continue
                            param = params_dict[resolved_name]
                            weight_loader = param.weight_loader
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(
                                    param,
                                    loaded_weight,
                                    resolved_name,
                                ),
                                func_kwargs={
                                    "shard_id": shard_id,
                                    "expert_id": expert_id,
                                },
                            )
                            loaded_params.add(resolved_name)
                            break
                        else:
                            if skip_unmaterialized_expert_param:
                                continue
                            if name.endswith(".bias") and name not in params_dict:
                                continue
                            if (
                                ".embed_tokens." in name
                                and not self.pp_group.is_first_rank
                            ):
                                continue
                            if (
                                name == "model.norm.weight"
                                and not self.pp_group.is_last_rank
                            ):
                                continue
                            if (
                                name.startswith("model.hc_head_")
                                or name == "lm_head.weight"
                            ) and not self.pp_group.is_last_rank:
                                continue
                            elif (
                                COMPRESSOR_PART in name
                                and ".wkv_gate." not in name
                                and (name.rsplit(".", 2)[0] + ".wkv_gate.weight")
                                in params_dict
                            ):
                                # Split-projection modules load per parameter instead.
                                is_kv = name.endswith(".wkv.weight")
                                is_wgate = name.endswith(".wgate.weight")
                                assert is_kv != is_wgate
                                key = name.rsplit(".", 2)[0]
                                assert key.endswith(".compressor")
                                if key not in cache_compressor_weight:
                                    cache_compressor_weight[key] = (
                                        is_kv,
                                        _clone_if_runai_streamed_tensor(loaded_weight),
                                    )
                                else:
                                    assert key in cache_compressor_weight
                                    cached_is_kv, cached_weight = (
                                        cache_compressor_weight[key]
                                    )
                                    assert cached_is_kv != is_kv
                                    kv = loaded_weight if is_kv else cached_weight
                                    wgate = loaded_weight if is_wgate else cached_weight
                                    fused_weight = torch.cat([kv, wgate], dim=0)
                                    param_name = key + ".wkv_gate.weight"
                                    param = params_dict[param_name]
                                    weight_loader = auto_weight_loader(param)
                                    maybe_executor_submit(
                                        executor=executor,
                                        futures=futures,
                                        use_async=use_async_loading,
                                        func=weight_loader,
                                        func_args=(param, fused_weight),
                                    )
                                    loaded_params.add(param_name)
                                    cache_compressor_weight.pop(key)
                            elif (
                                fuse_wqa_wkv
                                and ".compressor." not in name
                                and ".engram." not in name
                                and (
                                    name.endswith(".wq_a.weight")
                                    or name.endswith(".wq_a.weight_scale_inv")
                                    or name.endswith(".wq_a.weight_scale")
                                    or name.endswith(".wkv.weight")
                                    or name.endswith(".wkv.weight_scale_inv")
                                    or name.endswith(".wkv.weight_scale")
                                    or name.endswith(".wq_a.qweight")
                                    or name.endswith(".wkv.qweight")
                                    or name.endswith(".wq_a.qweight_type")
                                    or name.endswith(".wkv.qweight_type")
                                )
                            ):
                                is_q = ".wq_a." in name
                                param_name = name.replace(
                                    ".wq_a." if is_q else ".wkv.", ".wqkv_a."
                                )
                                cache_key = param_name
                                bucket = cache_wqkv_a_weight.setdefault(cache_key, {})
                                shard_key = "q" if is_q else "kv"
                                assert shard_key not in bucket, (
                                    f"duplicate shard {shard_key} for {param_name}"
                                )
                                bucket[shard_key] = _clone_if_runai_streamed_tensor(
                                    loaded_weight
                                )
                                if len(bucket) == 2:
                                    fused_weight = _fuse_deepseek_v4_wqkv_a_pair(
                                        param_name, bucket
                                    )
                                    param_name = (
                                        maybe_remap_compressed_tensors_scale_name(
                                            param_name
                                        )
                                    )
                                    param = params_dict[param_name]
                                    weight_loader = auto_weight_loader(param)
                                    maybe_executor_submit(
                                        executor=executor,
                                        futures=futures,
                                        use_async=use_async_loading,
                                        func=weight_loader,
                                        func_args=(param, fused_weight),
                                    )
                                    loaded_params.add(param_name)
                                    cache_wqkv_a_weight.pop(cache_key)
                            else:
                                if (
                                    "k_scale" in name or "v_scale" in name
                                ) and name not in params_dict:
                                    for scale in ["k_scale", "v_scale"]:
                                        if scale in name:
                                            name = name.replace(
                                                f"{scale[0]}_proj", "attn_mqa"
                                            )
                                            break
                                if name not in params_dict:
                                    name = maybe_remap_compressed_tensors_scale_name(
                                        name
                                    )
                                if name not in params_dict:
                                    if not name.startswith("mtp"):
                                        logger.warning(
                                            f"{name} not found in params_dict."
                                        )
                                    continue
                                param = params_dict[name]

                                weight_loader = auto_weight_loader(param)
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, loaded_weight),
                                )
                                loaded_params.add(name)
                except Exception as e:
                    context = f"name={name!r} loaded_weight.shape={loaded_weight.shape}"
                    if hasattr(e, "add_note"):
                        e.add_note(context)
                    raise

            for future in concurrent.futures.as_completed(futures):
                future.result()

        assert len(cache_compressor_weight) == 0
        assert len(cache_wqkv_a_weight) == 0, cache_wqkv_a_weight.keys()
        if skipped_by_group:
            log_info_on_rank0(
                logger,
                "Skipped checkpoint tensors not wired yet: "
                + ", ".join(f"{k}={v}" for k, v in sorted(skipped_by_group.items())),
            )
        unloaded_params = params_dict.keys() - loaded_params

        skipped_checking_patterns = [
            "attn_mqa.k_scale",
            "attn_mqa.v_scale",
            "blockscale_swizzled",
        ]
        if not self.pp_group.is_first_rank:
            skipped_checking_patterns.append("embed_tokens")
        if not self.pp_group.is_last_rank:
            skipped_checking_patterns.append("model.norm.")
            skipped_checking_patterns.extend(["lm_head", "hc_head_"])
        if is_nextn:
            skipped_checking_patterns.extend(["lm_head", "embed_tokens"])
        unloaded_params = {
            p
            for p in unloaded_params
            if all(
                skipped_checking_pattern not in p
                for skipped_checking_pattern in skipped_checking_patterns
            )
        }
        if unloaded_params:
            logger.warning(
                f"Some weights are not initialized from checkpoints: {unloaded_params}"
            )

        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)

        if self.encoder_only:
            return
        if not is_nextn:
            for i, layer in enumerate(self.model.layers):
                if getattr(layer, "engram", None) is not None:
                    layer.engram.embed.finish_load(label=f"layer {i}")
            from sglang.kernels.ops.gemm.bf16_fp32 import prewarm_auto_bf16_fp32

            prewarm_auto_bf16_fp32()
            self._prewarm_mhc_kernels()

    def get_embed_and_head(self):
        if self.model is None or self.lm_head is None:
            raise AttributeError(
                "get_embed_and_head() is not available in encoder-only mode"
            )
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        if self.model is None or self.lm_head is None:
            raise AttributeError(
                "set_embed_and_head() is not available in encoder-only mode"
            )
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        # Hot weight reload (RL workflows). Use the device-agnostic module
        # accessor so this works on both CUDA/HIP and NPU.
        torch.get_device_module().empty_cache()
        torch.get_device_module().synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
            num_groups=None,
        )


EntryClass = [DeepseekV4ForCausalLM]


def _dequant_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    from einops import rearrange

    assert weight.dtype == torch.float8_e4m3fn, (
        f"expected fp8_e4m3fn, got {weight.dtype}"
    )
    assert scale.dtype in (
        torch.float8_e8m0fnu,
        torch.float32,
    ), f"expected fp8_e8m0fnu or float32, got {scale.dtype}"

    # Block size is per-checkpoint: V4 128x128, V4.1 32x32.
    bn = weight.shape[0] // scale.shape[0]
    bk = weight.shape[1] // scale.shape[1]
    weight_f32 = rearrange(
        weight.float(), "(sn bn) (sk bk) -> sn bn sk bk", bn=bn, bk=bk
    )
    result = rearrange(
        weight_f32 * scale.float()[:, None, :, None], "sn bn sk bk -> (sn bn) (sk bk)"
    )

    return result.to(torch.bfloat16)


def _clone_if_runai_streamed_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if getattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, False):
        return tensor.clone().detach()
    return tensor


def _dequant_fp8_wo_a_streaming(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    pending: dict[str, dict[str, torch.Tensor]] = {}
    saw_wo_a_scale = False
    emitted = False

    for name, tensor in weights:
        if name.endswith(".wo_a.weight"):
            if tensor.dtype == torch.int8:
                yield name, tensor
                continue
            prefix = name[: -len(".weight")]
            bucket = pending.setdefault(prefix, {})
            scale = bucket.pop("scale", None)
            if scale is not None:
                pending.pop(prefix, None)
                emitted = True
                yield name, _dequant_fp8(tensor, scale)
            else:
                bucket["weight"] = _clone_if_runai_streamed_tensor(tensor)
            continue

        if name.endswith((".wo_a.scale", ".wo_a.weight_scale_inv")):
            saw_wo_a_scale = True
            prefix = name[: name.rindex(".wo_a.") + len(".wo_a")]
            bucket = pending.setdefault(prefix, {})
            weight = bucket.pop("weight", None)
            if weight is not None:
                pending.pop(prefix, None)
                emitted = True
                yield prefix + ".weight", _dequant_fp8(weight, tensor)
            else:
                bucket["scale"] = _clone_if_runai_streamed_tensor(tensor)
            continue

        yield name, tensor

    if emitted:
        logger.info("Finished streaming dequant fp8 wo_a")
    for prefix, bucket in pending.items():
        if "weight" in bucket:
            assert not saw_wo_a_scale, f"{prefix}.scale is missing"
            yield prefix + ".weight", bucket["weight"]
        if "scale" in bucket:
            yield prefix + ".scale", bucket["scale"]


def _dequant_fp8_lm_head_streaming(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Dequantize a serialized channelwise FP8 head for a BF16 destination.

    Only the top-level head is handled; draft heads and non-FP8 weights retain
    their existing loading path. Pending RunAI buffers must survive reuse.
    """
    weight_name, scale_name = "head.weight", "head.weight_scale_inv"
    pending: dict[str, torch.Tensor] = {}
    passthrough = False
    for name, tensor in weights:
        if name not in (weight_name, scale_name) or passthrough:
            yield name, tensor
            continue
        if name == weight_name and tensor.dtype != torch.float8_e4m3fn:
            passthrough = True
            if "scale" in pending:
                yield scale_name, pending.pop("scale")
            yield name, tensor
            continue
        key = "weight" if name == weight_name else "scale"
        pending[key] = _clone_if_runai_streamed_tensor(tensor)
        if len(pending) == 2:
            weight, scale = pending.pop("weight"), pending.pop("scale")
            if scale.ndim == 1:
                scale = scale.unsqueeze(-1)
            if scale.shape != (weight.shape[0], 1):
                raise ValueError(
                    f"{scale_name}: expected channelwise scale "
                    f"{(weight.shape[0], 1)}, got {tuple(scale.shape)}"
                )
            yield weight_name, (weight.float() * scale.float()).to(torch.bfloat16)
            logger.info("Finished streaming dequant fp8 lm_head")
    if pending:
        raise ValueError(
            "FP8 head.weight and head.weight_scale_inv must both be present; "
            f"got {sorted(pending)}"
        )


def _dequant_fp8_wo_a(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    weights_dict = dict(weights)

    for name in list(weights_dict.keys()):
        if name not in weights_dict:
            continue
        if not name.endswith(".wo_a.weight"):
            continue
        scale_name = name.replace(".wo_a.weight", ".wo_a.scale")
        assert scale_name in weights_dict
        weight = weights_dict.pop(name)
        scale = weights_dict.pop(scale_name)
        yield name, _dequant_fp8(weight, scale)

    yield from weights_dict.items()


def _prepare_deepseek_v4_weights(
    weights: Iterable[Tuple[str, torch.Tensor]],
    quant_config: Optional[QuantizationConfig],
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Keep Expert Pack GGUF weights on the streaming load path."""

    if quant_config is not None and quant_config.get_name() == "expert_pack":
        logger.info("Keep Expert Pack GGUF weights on the streaming load path")
        return weights
    return _dequant_fp8_wo_a_streaming(weights)


def _fuse_deepseek_v4_wqkv_a_pair(
    param_name: str, bucket: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Fuse Q/KV rows while preserving their common GGUF type scalar."""

    q = bucket["q"]
    kv = bucket["kv"]
    if param_name.endswith(".qweight_type"):
        if q.numel() != 1 or kv.numel() != 1 or q.item() != kv.item():
            raise ValueError(
                f"cannot fuse different GGUF qweight types for {param_name}: "
                f"q={q.tolist()} kv={kv.tolist()}"
            )
        return q
    return torch.cat([q, kv], dim=0)
