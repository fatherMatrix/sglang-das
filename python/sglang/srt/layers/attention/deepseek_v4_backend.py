# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import enum
import functools
import itertools
import logging
import os
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import (
    can_use_swapab_attention,
)
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    cast_q_fp8_for_q8kv8_prefill,
    dequantize_k_cache_paged,
    fp8_dtype,
    gather_dequant_requant_fp8_paged,
    gather_upconvert_k_cache_paged,
    q8kv8_padded_num_heads,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    dequant_fp4_index_k,
    fp4_index_logits_decode,
)
from sglang.kernels.ops.attention.dsv4.lightop_indexer import (
    lightop_paged_indexer_available,
    lightop_paired_rows_available,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
    fill_all_compressed_indices,
)
from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
    init_compression_metadata as _init_compression_metadata_triton,
)
from sglang.kernels.ops.attention.dsv4.online_c128_mtp import OnlineC128MTPController
from sglang.kernels.ops.attention.dsv4.quant_k_cache import (
    quant_to_nope_fp8_rope_bf16_pack_lightop,
    quant_to_nope_fp8_rope_bf16_pack_triton,
)
from sglang.kernels.ops.attention.dsv4_attn_metadata_kernels import (
    BuildCausalSwaPageIndices,
    BuildPageTablePositions,
    ExpandPrefillCausally,
    late_layer_tail_layout,
)
from sglang.kernels.ops.speculative.dspark.dspark_attn_metadata import (
    BuildBlockSeqLensCausal,
    BuildDsparkSwaPageIndices,
    ComputeDsparkWindowGather,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.debug_flash_mla_adapter import (
    flash_mla_with_kvcache_entrypoint,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp
from sglang.srt.layers.attention.dsv4.candidate_indexer import (
    CandidateMasks,
    IndexerInputs,
    init_candidate_stream,
    make_candidate_indexer as make_hcu_candidate_indexer,
    mask_topk_scores,
    published_masks,
    select_candidate_blocks,
)
from sglang.srt.layers.attention.dsv4.compressor_v2 import (
    CompressorBackendMixin,
    FusedCompressMetadata,
    create_paged_compressor_data,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
    _rope_fq4,
    token_req_indices,
)
from sglang.srt.layers.attention.dsv4.indexer import (
    C4IndexerBackendMixin, deep_gemm_fp4_paged_mqa_logits, topk_transform_paged_from_metadata,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
from sglang.srt.layers.attention.dsv4.metadata import (
    _LARGE_INDEXER_QUERY_THRESHOLD,
    PagedIndexerMetadata,
    copy_metadata,
    expand_index_page_table,
    maybe_copy_inplace,
)
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    SparsePrefillChunkCache,
    SparsePrefillWorkspace,
    build_cp_sparse_query_metadata,
    use_dsv4_q8kv8_sparse_prefill,
)
from sglang.srt.layers.attention.dsv4.v41_indexer import (
    CandidateMetadata,
    CapturedPrefillInputs,
    DecodeInputs,
    PrefillInputs,
    has_dense_fp4_indexer,
    is_sm100_or_newer,
    make_candidate_indexer,
    make_full_topk_indexer,
)
from sglang.srt.layers.attention.verify_mask import (
    VerifyMask,
    maybe_create_verify_mask,
)
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    interleave_rows_per_request,
)
from sglang.srt.layers.cp.utils import (
    cp_materialize_global_token_order,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    get_local_dp_buffer_len,
    set_local_dp_buffer_len,
)
from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore
from sglang.srt.mem_cache.cp_cache_layer_split.deepseek_v4_helpers import (
    is_cp_cache_layer_split_deepseek_v4_pool,
    maybe_prepare_cp_cache_layer_split_forward,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_platform,
    get_spec,
)
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    compute_target_verify_graph_key,
    compute_uniform_extend_lengths,
    read_ragged_verify_mode,
    resolve_ragged_verify_layout,
)
from sglang.srt.utils import (
    ceil_align,
    get_bool_env_var,
    is_cuda,
    is_hcu,
    is_xpu,
)
from sglang.srt.utils.common import is_sm120_supported

_is_hcu = is_hcu()
_hcu_selected_topk_supported = _is_hcu and getattr(
    torch.cuda.get_device_properties(0), "gcnArchName", ""
).startswith(("gfx936", "gfx938"))
_is_sm120 = is_sm120_supported()
_use_hcu_index_q_rope_pack = _is_hcu and get_bool_env_var(
    "SGLANG_HCU_INDEX_Q_ROPE_PACK", default="true"
)

_use_dpskv4_lightop_quant_k_cache = get_bool_env_var(
    "SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE"
)
from sglang.srt.utils.common import async_h2d

if TYPE_CHECKING:
    from sgl_kernel.flash_mla import FlashMLASchedMeta

    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

_is_cuda = is_cuda()
_is_xpu = is_xpu()

logger = logging.getLogger(__name__)

SWA_WINDOW = 128
DEFAULT_INDEX_TOPK = 512
PAGE_INDEX_ALIGNED_SIZE = 64


@functools.lru_cache(maxsize=None)
def _is_sm100_or_newer() -> bool:
    # DeepGEMM's fp8_fp4 mqa-logits kernels need SM100+; Hopper takes the torch indexer.
    return is_sm100_or_newer()


def _supports_index_k_rope_pack() -> bool:
    """Enable the HCU packer without broadening main's other-platform gate."""
    return torch.cuda.is_available() and (_is_hcu or is_sm100_or_newer())


@functools.lru_cache(maxsize=1)
def _get_cp_pool_pairs_norm():
    """Keep the unfused path usable with LightOp builds lacking this API."""
    import lightop

    return getattr(lightop, "dsv41_pool_pairs_norm", None)


def _supports_index_q_rope_pack() -> bool:
    """Whether the fused C++ index-Q packer can be JIT compiled safely.

    The index-K packer used above is a Triton kernel and supports both CUDA and
    HIP. ``index_q_rope_pack_weights`` is a separate C++ JIT module whose
    implementation currently includes CUDA FP4 intrinsics (``cuda_fp4.h`` and
    ``__nv_cvt_*``). PyTorch exposes ROCm through ``torch.cuda`` as well, so
    ``torch.cuda.is_available()`` alone would send HIP into that CUDA-only
    compiler path. Keep the query fusion on CUDA until the HIP implementation
    is ported; HIP uses the portable query + Triton quantization fallback.
    """
    return torch.cuda.is_available() and torch.version.hip is None


@functools.lru_cache(maxsize=1)
def _has_native_hcu_rope_fake_quant() -> bool:
    # This fusion matches the Torch fallback; preserve the native AOT path.
    try:
        from sgl_kernel import rope_fp4_fake_quant
    except (ImportError, OSError):
        return False
    return callable(rope_fp4_fake_quant)


def _get_logical_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    # IDLE is a real per-DP-rank mode. Do not let a stale _original_forward_mode
    # from a reused/padded ForwardBatch turn an empty rank into TARGET_VERIFY.
    if forward_batch.forward_mode.is_idle():
        return forward_batch.forward_mode
    if forward_batch.forward_mode == ForwardMode.EXTEND:
        return forward_batch.forward_mode
    return (
        getattr(forward_batch, "_original_forward_mode", None)
        or forward_batch.forward_mode
    )


def _get_target_verify_bs(forward_batch: ForwardBatch) -> int:
    actual_forward_mode = getattr(
        forward_batch, "actual_forward_mode", forward_batch.forward_mode
    )
    if actual_forward_mode.is_idle():
        return 0

    spec_info = getattr(forward_batch, "spec_info", None)
    draft_token_num = getattr(spec_info, "draft_token_num", 0)
    draft_token = getattr(spec_info, "draft_token", None)
    if draft_token is None:
        return forward_batch.batch_size
    if draft_token_num <= 0:
        return 0
    draft_count = len(draft_token)
    if draft_count % draft_token_num != 0:
        return 0
    return draft_count // draft_token_num


T = TypeVar("T", bound=Optional[torch.Tensor])


def _use_dsv41_compact_sparse_prefill_workspace(forward_batch: ForwardBatch) -> bool:
    """Only HCU eager P-worker C1/C2; keep Decode, Graph and TBO unchanged."""
    if not _is_hcu or forward_batch.forward_mode != ForwardMode.EXTEND:
        return False
    from sglang.srt.layers.attention.dsa.forward_batch_utils import (
        effective_forward_mode,
    )
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.runtime_context import get_disagg

    return (
        effective_forward_mode(forward_batch) == ForwardMode.EXTEND
        and get_disagg().disaggregation_mode != "decode"
        and not get_is_capture_mode()
        and not torch.cuda.is_current_stream_capturing()
        and getattr(forward_batch, "tbo_parent_token_range", None) is None
        and not getattr(forward_batch, "tbo_children", None)
    )


def _should_use_sparse_prefill(q: torch.Tensor, forward_batch: ForwardBatch, *, allow_cp: bool = False) -> bool:
    sparse_prefill_enabled = envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get()
    explicit_cp_override = (
        envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.is_set() and sparse_prefill_enabled
    )
    return (
        not _is_sm120
        and (allow_cp or not dsa_use_prefill_cp(forward_batch) or explicit_cp_override)
        and (q.shape[0] > _LARGE_INDEXER_QUERY_THRESHOLD or sparse_prefill_enabled)
    )


def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGNED_SIZE) -> T:
    if x is None:
        return None
    curr_size = x.shape[-1]
    target_size = ceil_align(curr_size, multiples_of)
    return F.pad(x, pad=(0, target_size - curr_size), mode="constant", value=-1)


def _create_flashmla_metadata():
    if get_platform().is_sm120 or _is_xpu:
        return None
    if _is_hcu:
        import flash_mla
    else:
        import sgl_kernel.flash_mla as flash_mla

    return flash_mla.get_mla_metadata()[0]


# FlashMLA's head64 sm100 decode scheduling constants; not exported, so they hold
# only for that shape and go stale silently if FlashMLA retunes it.
_FLASHMLA_SCHED_BLOCK_SIZE_N = 64
_FLASHMLA_SCHED_FIXED_OVERHEAD = 5


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _fast_flashmla_sched_shape(q: torch.Tensor) -> bool:
    return q.is_cuda and get_platform().is_blackwell and q.shape[-2] == 64


def _maybe_precompute_flashmla_sched_meta(
    flashmla_metadata,
    *,
    q: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
) -> None:
    """Fill the split-KV schedule buffers so `sparse_decode_fwd` skips its own
    `<<<1, 32>>>` scheduling kernel on the decode critical path;
    `flashmla_sched_meta` produces the same schedule bit for bit."""
    if flashmla_metadata is None:
        return
    if getattr(flashmla_metadata, "tile_scheduler_metadata", None) is not None:
        return
    if not _fast_flashmla_sched_shape(q):
        return
    from sglang.kernels.ops.attention.dsv4.flashmla_sched_meta import (
        META_INTS,
        flashmla_sched_meta,
    )

    b, s_q = q.shape[0], q.shape[1]
    num_sm_parts = max(_num_sms(q.device.index) // s_q, 1)
    if 4 * (5 * b + 1 + num_sm_parts * META_INTS) > 48 * 1024:
        return
    meta = torch.empty((num_sm_parts, META_INTS), dtype=torch.int32, device=q.device)
    num_splits = torch.empty((b + 1,), dtype=torch.int32, device=q.device)
    flashmla_sched_meta(
        meta,
        num_splits,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        block_size_n=_FLASHMLA_SCHED_BLOCK_SIZE_N,
        fixed_overhead_num_blocks=_FLASHMLA_SCHED_FIXED_OVERHEAD,
        topk=indices.shape[-1],
        extra_topk=0 if extra_indices is None else extra_indices.shape[-1],
    )
    flashmla_metadata.tile_scheduler_metadata = meta
    flashmla_metadata.num_splits = num_splits


# Arbitrary cap on one bf16 [rows, heads, lc] score chunk; transients run ~3x this.
_TORCH_INDEXER_SCORE_BUDGET_BYTES = 1 << 30


def _every_request_fits() -> bool:
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_capture_attention_variant,
    )

    # Captured only for batches where every request fits the candidate budget, so
    # the plain top-k is the whole selection.
    return get_capture_attention_variant() in (
        "candidate_all",
        "candidate_c2_all",
        "candidate_unfiltered",
    )


@functools.cache
def _has_dense_fp4_indexer() -> bool:
    if not torch.cuda.is_available():
        return False
    if _is_hcu:
        try:
            from lightop import op as lightop_op
            from lightop.attention import fp8_fp4_mqa_logits
        except (ImportError, AttributeError):
            return False
        return (
            callable(fp8_fp4_mqa_logits)
            and hasattr(lightop_op, "fp8_fp4_mqa_logits")
        )
    if torch.version.cuda is None:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    return hasattr(deep_gemm, "fp8_fp4_mqa_logits")


def _dense_fp4_mqa_logits(
    q_fp4: Tuple[torch.Tensor, torch.Tensor],
    kv_fp4: Tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    from deep_gemm import fp8_fp4_mqa_logits as fn

    # q (int8 [T, H, 64], int32 [T, H]) x kv (int8 [L, 64], int32 [L]) -> fp32
    # [T, max_seqlen_k]; row t column j is k[ks_t + j], garbage past ke_t - ks_t.
    return fn(q_fp4, kv_fp4, weights, ks, ke, False, max_seqlen_k)


def _hcu_dense_fp4_mqa_logits(
    q: Tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_fp4: Tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_seqlen_k: int,
    *,
    candidate_blocks: Optional[List[torch.Tensor]] = None,
    candidate_query_lens: Optional[List[int]] = None,
) -> torch.Tensor:
    from lightop.attention import fp8_fp4_mqa_logits as fn

    if candidate_blocks is not None:
        _log_lightop_candidate_fp4_indexer_once()
        return fn(
            q, kv_fp4, weights, ks, ke, False, max_seqlen_k,
            candidate_blocks=candidate_blocks,
            candidate_query_lens=candidate_query_lens,
        )
    _log_lightop_dense_fp4_indexer_once()
    return fn(q, kv_fp4, weights, ks, ke, False, max_seqlen_k)


def _hcu_candidate_logits_available() -> bool:
    try:
        from lightop.attention import fp8_fp4_mqa_logits
    except ImportError:
        return False
    return getattr(fp8_fp4_mqa_logits, "supports_candidate_blocks", False)


def _prefill_candidate_mask(candidate, request, rows, width, block_size):
    if candidate.request_masks is not None:
        return candidate.request_masks[request][rows, :width]
    # Chunked sources retain compact IDs, not a full [Q, history-K] bool mask.
    blocks = candidate.request_block_ids[request][rows].to(torch.int64)
    nblocks = (width + block_size - 1) // block_size
    keep = torch.zeros(
        (blocks.shape[0], nblocks + 1), dtype=torch.bool, device=blocks.device
    )
    keep.scatter_(
        1, torch.where((blocks >= 0) & (blocks < nblocks), blocks, nblocks), True
    )
    return keep[:, :nblocks].repeat_interleave(block_size, dim=1)[:, :width]


def _hcu_mqa_prep_available() -> bool:
    try:
        import lightop
    except ImportError:
        return False
    op = getattr(lightop, "op", None)
    return all(
        callable(getattr(lightop, name, None)) and hasattr(op, name)
        for name in (
            "dsv41_mqa_query_lens",
            "dsv41_mqa_prefill_metadata",
            "dsv41_gather_index_k_fp4",
        )
    )


@functools.cache
def _log_lightop_candidate_fp4_indexer_once() -> None:
    logger.info("Using LightOp candidate-only BF16-Q/FP4-K prefill indexer logits")


@functools.cache
def _log_lightop_dense_fp4_indexer_once() -> None:
    logger.info("Using LightOp BF16-Q/FP4-K dense prefill indexer logits")


def _low_ratio_source_projections(layer, x, q_lora, positions, bufs):
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        get_tc_piecewise_forward_context,
    )

    real = (
        get_tc_piecewise_forward_context().forward_batch.global_num_token_non_padded_cpu
    )
    if real is None:
        real = x.shape[0]

    # These GEMMs pick their algorithm by M, so at the bucket size the live rows
    # differ from eager; everything downstream is row-independent.
    def put(name, value):
        buf = bufs[name]
        buf[:real].copy_(value)
        buf[real:].zero_()

    if real == 0:
        # An idle DP-attention rank replays on fabricated rows with no live
        # token; a zero-row GEMM is a launch error, so only zero the buffers.
        for buf in bufs.values():
            buf.zero_()
        return

    if layer.compressor is not None:
        kv, score = layer.compressor.project(x[:real])
        put("kv", kv)
        if score is not None:
            put("score", score)
    if layer.indexer is not None:
        indexer = layer.indexer
        put("q", indexer.queries(q_lora[:real], layer.freqs_cis[positions[:real]]))
        put("w", indexer.head_weights(x[:real]))


def _bcg_low_ratio_source_projections(*args):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        eager_on_graph,
    )

    global _bcg_low_ratio_source_projections_fn
    if _bcg_low_ratio_source_projections_fn is None:
        _bcg_low_ratio_source_projections_fn = eager_on_graph(True)(
            _low_ratio_source_projections
        )
    return _bcg_low_ratio_source_projections_fn(*args)


_bcg_low_ratio_source_projections_fn = None


def _as_int_list(values) -> Optional[List[int]]:
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            return None
        values = values.tolist()
    return [int(v) for v in values]


def _extend_k_slots(req_to_token, *, ratio, lc_per_req, req_pool_indices, device):
    """Per request, the c1/c2 pool slots of its visible compressed positions, and
    each request's start offset in their concatenation."""
    starts = [0, *itertools.accumulate(lc_per_req)]
    total = starts.pop()
    counts = torch.tensor(lc_per_req, dtype=torch.int64, device=device)
    req_rows = torch.repeat_interleave(
        req_pool_indices.to(torch.int64), counts, output_size=total
    )
    j = torch.arange(total, device=device) - torch.repeat_interleave(
        torch.tensor(starts, dtype=torch.int64, device=device),
        counts,
        output_size=total,
    )
    slots = req_to_token[req_rows, j * ratio].to(torch.int64) // ratio
    return slots, starts


def _low_ratio_compression_metadata(
    compress_ratio: int, seq_lens_casual: torch.Tensor, raw_out_loc: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_write_tokens = raw_out_loc.shape[0]
    completes_group = seq_lens_casual[:num_write_tokens] % compress_ratio == 0
    out_loc = torch.where(
        completes_group, raw_out_loc.to(torch.int64) // compress_ratio, -1
    )
    topk_lengths_clamp1 = (seq_lens_casual // compress_ratio).clamp_min(1)
    return out_loc, topk_lengths_clamp1.to(torch.int32)


def _low_ratio_sparse_buffers(
    topk_lengths_clamp1: torch.Tensor, topk: int, is_prefill: bool
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    # Not the extra_topk_length the kernel reads: that one comes from positions.
    sparse_topk_lengths = torch.clamp(topk_lengths_clamp1, max=topk)
    page_indices = _pad_last_dim(
        torch.full(
            (topk_lengths_clamp1.size(0), topk),
            -1,
            dtype=torch.int32,
            device=topk_lengths_clamp1.device,
        )
    )
    raw_indices = torch.empty_like(page_indices) if is_prefill else None
    return sparse_topk_lengths, page_indices, raw_indices


def _create_dummy_paged_compress_data(compress_ratio: int):
    return None


def _copy_or_replace(dst, src):
    if dst is not None and src is not None:
        dst.copy_(src)
        return dst
    return src


@dataclass
class DSV4AttnMetadata:
    """一次 forward 的 core 元数据：回答"某一【行】token 该读哪些 KV"。

    ★ 先纠正一个最容易产生的误读：**这个类只有 1 个实例**，不是"每个 token
      一个对象"。所谓"每 token 一行"，说的是它里面每个张量字段的第 0 维长度
      = token 数；取值写法是 t[i]（张量第 i 行），不是 obj[i]。

        N = 3000 时：
          DSV4AttnMetadata          ← 1 个实例
            ├─ seq_lens_casual      torch.Size([3000])       3000 行
            ├─ positions_casual     torch.Size([3000])       3000 行
            ├─ page_table           torch.Size([3000, 12])   3000 行 × 12 列
            └─ swa_page_indices     torch.Size([3000, 64])   3000 行 × 64 列

      做成"一 token 一对象"既不可能也没必要：kernel 要连续张量、图捕获要固定
      形状，而对象列表两样都给不了。

    ★ 字段按"家族"分组（V4.1 只有 c1/c2，V4 Pro 只有 c4/c128）：
        基础       page_size / page_table / index_topk / present_ratios / low_ratios
        因果       seq_lens_casual / positions_casual
        SWA        swa_page_indices / swa_topk_lengths / swa_out_cache_loc
        写落点     raw_out_loc / c1_out_loc / c2_out_loc / c4_out_loc / c128_out_loc
        长度       c1..c128_topk_lengths_clamp1 / c128_page_indices
        稀疏工作区 c{1,2,4}_sparse_{page_indices, raw_indices, topk_lengths}
        调度       c{0,1,2,4,128}_flashmla_metadata
        合并表     trtllm_*（decode / prefill 各一套，给 TRT-LLM 后端用）
        窗口       request_window_layout（encoder replay）

    ★ 两组字段在 CP 重排时待遇不同（见 apply_cp_reindex）：
        读侧（page_table / seq_lens_casual / positions_casual / swa_*）
            → 按行切片，变成 N/cp_size 行
        写侧（*_out_loc）
            → 不切，保持全局 N 行（压缩器要按全局顺序写整段状态）

    本类挂在 DSV4Metadata.core_attn_metadata 下；一份 forward 有"整批"和
    "尾段"两个 DSV4Metadata，所以最多同时存在 2 个本类实例。
    """

    page_size: int
    # page_table: (行数, 最多页数) int32 —— "逻辑页序号 → 物理页号"的查找表。
    #
    #   ★ 一行【不是】"这个 token 在哪一页"，而是【该行所属请求】的页号序列：
    #       第 j 列 = 这个请求第 j 页在池里的页号
    #     （"token 自己在一个 slot / 一页里"由 positions_casual 与 *_out_loc 表达）
    #
    #   ★ 怎么来的（build_page_table_positions）：
    #       req_to_token[req, ::page_size]     每页取一个代表（页内 slot 连续）
    #       ... // page_size                   slot → 页号
    #     列数 = max_seq_len // page_size；同请求的所有 token 行内容相同，
    #     做成"每 token 行"只是让 kernel 用 row=program_id 直接取。
    #     实际只用到前 ceil(seq_lens_casual[i] / page_size) 列。
    #
    #   ★ 谁在读它（V4.1 prefill）：只被 indexer 侧使用 ——
    #       · dsv4/indexer.py 的 topk_transform_paged：把"第几个压缩块"
    #         换算成物理 slot（写进 c1/c2_sparse_page_indices）
    #       · init_forward_metadata_indexer：expand 成 64-slot 粒度索引页表
    #     主稀疏注意力 kernel 不读它（它读 indexer 产出的 sparse_page_indices）。
    page_table: torch.Tensor
    raw_out_loc: torch.Tensor
    cuda_int32_kwargs: dict

    # seq_lens_casual / positions_casual: (行数,) —— 每元素 = 一个 token
    #   seq_lens_casual[i] : 第 i 行的因果长度（可读多远）
    #   positions_casual[i]: 第 i 行的绝对位置（= seq_lens_casual[i] - 1）
    seq_lens_casual: torch.Tensor
    positions_casual: torch.Tensor

    swa_page_indices: torch.Tensor
    swa_topk_lengths: torch.Tensor

    index_topk: int
    # Sorted compress ratios present in this stage; absent ratios keep no
    # buffers or schedules.
    present_ratios: Tuple[int, ...]
    request_window_layout: Optional[object] = None
    # Shared by all layer stores; locations are in SWA space.
    swa_out_cache_loc: Optional[torch.Tensor] = None
    c4_out_loc: Optional[torch.Tensor] = None
    c4_topk_lengths_raw: Optional[torch.Tensor] = None
    c4_topk_lengths_clamp1: Optional[torch.Tensor] = None
    c4_sparse_topk_lengths: torch.Tensor = field(init=False)
    c4_sparse_page_indices: torch.Tensor = field(init=False)
    c4_sparse_raw_indices: Optional[torch.Tensor] = field(init=False, default=None)

    c128_out_loc: Optional[torch.Tensor] = None
    c128_page_indices: Optional[torch.Tensor] = None
    c128_topk_lengths_clamp1: Optional[torch.Tensor] = None

    # The (1, 2) subset of present_ratios: one latent per ratio tokens, at slot
    # raw_out_loc // ratio of the c1 / c2 pool, attended through the extra cache.
    low_ratios: Tuple[int, ...] = ()
    c1_out_loc: Optional[torch.Tensor] = None
    c1_topk_lengths_clamp1: Optional[torch.Tensor] = None
    c1_sparse_topk_lengths: Optional[torch.Tensor] = field(init=False, default=None)
    c1_sparse_page_indices: Optional[torch.Tensor] = field(init=False, default=None)
    c1_sparse_raw_indices: Optional[torch.Tensor] = field(init=False, default=None)
    c2_out_loc: Optional[torch.Tensor] = None
    c2_topk_lengths_clamp1: Optional[torch.Tensor] = None
    c2_sparse_topk_lengths: Optional[torch.Tensor] = field(init=False, default=None)
    c2_sparse_page_indices: Optional[torch.Tensor] = field(init=False, default=None)
    c2_sparse_raw_indices: Optional[torch.Tensor] = field(init=False, default=None)

    # Combined decode tables. Only the c4 tail and lens vary by layer.
    trtllm_swa_lens: Optional[torch.Tensor] = None
    trtllm_c4_indices: Optional[torch.Tensor] = None
    trtllm_c4_lens: Optional[torch.Tensor] = None
    trtllm_c128_indices: Optional[torch.Tensor] = None
    trtllm_c128_lens: Optional[torch.Tensor] = None
    # Lazy eager-prefill caches: qmeta and per-ratio combined tables.
    trtllm_prefill_qmeta: Optional[tuple] = None
    trtllm_prefill_swa_lens: Optional[torch.Tensor] = None
    trtllm_prefill_c4_indices: Optional[torch.Tensor] = None
    trtllm_prefill_c128: Optional[tuple] = None

    c0_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
    c1_flashmla_metadata: Optional[FlashMLASchedMeta] = field(
        init=False, default=None, repr=False
    )
    c2_flashmla_metadata: Optional[FlashMLASchedMeta] = field(
        init=False, default=None, repr=False
    )
    c4_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
    c128_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)

    @property
    def positions(self) -> torch.Tensor:
        return self.positions_casual

    @property
    def has_c4(self) -> bool:
        return 4 in self.present_ratios

    @property
    def has_c128(self) -> bool:
        return 128 in self.present_ratios

    def get_flashmla_metadata(self, compress_ratio: Literal[0, 1, 2, 4, 128]):
        if compress_ratio == 0:
            return self.c0_flashmla_metadata
        elif compress_ratio == 1:
            return self.c1_flashmla_metadata
        elif compress_ratio == 2:
            return self.c2_flashmla_metadata
        elif compress_ratio == 4:
            return self.c4_flashmla_metadata
        elif compress_ratio == 128:
            return self.c128_flashmla_metadata
        else:
            raise ValueError(f"invalid {compress_ratio=}")

    # Per-ratio extra-cache metadata is stored as flat fields; these accessors
    # unify the read and write paths over the ratio.

    def sparse_page_indices(self, compress_ratio: int) -> torch.Tensor:
        """Slots into the ratio's extra cache, -1 padded: the indexer's top-k for
        c1 / c2 / c4, every compressed block up to the position for c128."""
        if compress_ratio == 1:
            return self.c1_sparse_page_indices
        elif compress_ratio == 2:
            return self.c2_sparse_page_indices
        elif compress_ratio == 4:
            return self.c4_sparse_page_indices
        elif compress_ratio == 128:
            return self.c128_page_indices
        raise ValueError(f"invalid {compress_ratio=}")

    def sparse_topk_lengths(self, compress_ratio: int) -> torch.Tensor:
        if compress_ratio == 1:
            return self.c1_sparse_topk_lengths
        elif compress_ratio == 2:
            return self.c2_sparse_topk_lengths
        elif compress_ratio == 4:
            return self.c4_sparse_topk_lengths
        elif compress_ratio == 128:
            return self.c128_topk_lengths_clamp1
        raise ValueError(f"invalid {compress_ratio=}")

    def sparse_raw_indices(self, compress_ratio: int) -> Optional[torch.Tensor]:
        """The top-k as request-local compressed positions, for the sparse
        prefill workspace; allocated for prefill metadata only. Only the indexer
        ratios have one (c128 remaps its page indices instead)."""
        if compress_ratio == 1:
            return self.c1_sparse_raw_indices
        elif compress_ratio == 2:
            return self.c2_sparse_raw_indices
        elif compress_ratio == 4:
            return self.c4_sparse_raw_indices
        raise ValueError(f"invalid {compress_ratio=}")

    def set_sparse_topk(
        self,
        compress_ratio: int,
        *,
        page_indices: torch.Tensor,
        topk_lengths: torch.Tensor,
        raw_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Writer counterpart of the accessors above."""
        if compress_ratio == 1:
            self.c1_sparse_page_indices = page_indices
            self.c1_sparse_topk_lengths = topk_lengths
            if raw_indices is not None:
                self.c1_sparse_raw_indices = raw_indices
        elif compress_ratio == 2:
            self.c2_sparse_page_indices = page_indices
            self.c2_sparse_topk_lengths = topk_lengths
            if raw_indices is not None:
                self.c2_sparse_raw_indices = raw_indices
        elif compress_ratio == 4:
            self.c4_sparse_page_indices = page_indices
            self.c4_sparse_topk_lengths = topk_lengths
            if raw_indices is not None:
                self.c4_sparse_raw_indices = raw_indices
        elif compress_ratio == 128:
            assert raw_indices is None, "c128 has no raw top-k"
            self.c128_page_indices = page_indices
            self.c128_topk_lengths_clamp1 = topk_lengths
        else:
            raise ValueError(f"invalid {compress_ratio=}")

    def init_trtllm_sparse_buffers(self) -> None:
        """Build tile-padded TRT-LLM tables and lengths for indexed attention
        or SWA-only DSpark blocks; indexed tails are refreshed per layer."""

        num_tokens = self.seq_lens_casual.shape[0]
        swa_width = self.swa_page_indices.shape[1]
        assert self.swa_page_indices.shape[0] == num_tokens
        assert swa_width >= SWA_WINDOW

        # VarSeq reads rows to the 64-token tile boundary. Back every live view
        # with an aligned parent whose extra rows contain inert values.
        n_pad = (num_tokens + 63) // 64 * 64

        def _tile_padded(fill, src=None, width=None):
            shape = (n_pad,) if width is None else (n_pad, width)
            buf = torch.full(shape, fill, **self.cuda_int32_kwargs)
            if src is not None:
                buf[:num_tokens].copy_(src)
            return buf[:num_tokens]

        if n_pad != num_tokens:
            self.seq_lens_casual = _tile_padded(1, self.seq_lens_casual)
            self.swa_page_indices = _tile_padded(
                -1, self.swa_page_indices, width=swa_width
            )
        self.trtllm_swa_lens = _tile_padded(
            SWA_WINDOW,
            self.swa_topk_lengths.clamp_min(SWA_WINDOW)
            if swa_width > SWA_WINDOW
            else None,
        )
        for ratio in self.low_ratios:
            lengths = self.sparse_topk_lengths(ratio)
            if lengths is not None:
                # The FlashMLA metadata clamps empty compressed histories to
                # one. TRT-LLM needs the true zero length: -1 loads zero KV,
                # but does not by itself remove its softmax contribution.
                torch.minimum(lengths, self.seq_lens_casual // ratio, out=lengths)
        indexed_tables = [
            table
            for ratio in (1, 2, 4)
            if ratio in self.present_ratios
            if (table := self.sparse_page_indices(ratio)) is not None
        ]
        if indexed_tables:
            assert swa_width == SWA_WINDOW
            # Ratio 1/2/4 all select index_topk entries. Reuse the per-layer
            # table; its contents are overwritten before every attention call.
            w4 = indexed_tables[0].shape[-1]
            assert all(table.shape[-1] == w4 for table in indexed_tables)
            assert w4 % 4 == 0, f"{w4=}"
            # Unwritten indexed rows remain inert until the per-layer fill.
            self.trtllm_c4_indices = _tile_padded(-1, width=SWA_WINDOW + w4)
            self.trtllm_c4_indices[:, :SWA_WINDOW].copy_(self.swa_page_indices)
            self.trtllm_c4_lens = _tile_padded(SWA_WINDOW)
        if self.c128_page_indices is not None:
            assert swa_width == SWA_WINDOW
            w128 = self.c128_page_indices.shape[-1]
            assert w128 % 4 == 0, f"{w128=}"
            self.trtllm_c128_indices = _tile_padded(-1, width=SWA_WINDOW + w128)
            self.trtllm_c128_indices[:, :SWA_WINDOW].copy_(self.swa_page_indices)
            self.trtllm_c128_indices[:, SWA_WINDOW:].copy_(self.c128_page_indices)
            self.trtllm_c128_lens = _tile_padded(
                SWA_WINDOW,
                (self.c128_topk_lengths_clamp1 + SWA_WINDOW).to(torch.int32),
            )

    def copy_(self, other: DSV4AttnMetadata) -> None:
        copy_metadata(
            src=other,
            dst=self,
            check_eq_fields=[
                "index_topk",
                "page_size",
                "cuda_int32_kwargs",
                "present_ratios",
                "low_ratios",
            ],
            copy_fields=[
                "raw_out_loc",
                "seq_lens_casual",
                "positions_casual",
                "c4_out_loc",
                "c128_out_loc",
                "page_table",
                "swa_page_indices",
                "swa_topk_lengths",
                "c128_page_indices",
                "c128_topk_lengths_clamp1",
                "c4_topk_lengths_raw",
                "c4_topk_lengths_clamp1",
                "c4_sparse_topk_lengths",
                "c4_sparse_page_indices",
                "c4_sparse_raw_indices",
                "c1_out_loc",
                "c1_topk_lengths_clamp1",
                "c1_sparse_topk_lengths",
                "c1_sparse_page_indices",
                "c1_sparse_raw_indices",
                "c2_out_loc",
                "c2_topk_lengths_clamp1",
                "c2_sparse_topk_lengths",
                "c2_sparse_page_indices",
                "c2_sparse_raw_indices",
                "request_window_layout",
                "trtllm_swa_lens",
                "trtllm_c4_indices",
                "trtllm_c4_lens",
                "trtllm_c128_indices",
                "trtllm_c128_lens",
            ],
            assign_fields=[
                # Recomputed by the recorded init_forward_metadata_in_graph op
                # each forward; not copied across replays.
                "swa_out_cache_loc",
                "c0_flashmla_metadata",
                "c1_flashmla_metadata",
                "c2_flashmla_metadata",
                "c4_flashmla_metadata",
                "c128_flashmla_metadata",
                # Eager-only lazy caches are assigned, not content-copied.
                "trtllm_prefill_qmeta",
                "trtllm_prefill_swa_lens",
                "trtllm_prefill_c4_indices",
                "trtllm_prefill_c128",
            ],
        )

    def refresh_for_breakable_cuda_graph_replay_(self, other: DSV4AttnMetadata) -> None:
        assert self.index_topk == other.index_topk
        assert self.page_size == other.page_size
        assert self.cuda_int32_kwargs == other.cuda_int32_kwargs
        assert self.present_ratios == other.present_ratios
        assert self.low_ratios == other.low_ratios

        tensor_copy_fields = [
            "raw_out_loc",
            "seq_lens_casual",
            "positions_casual",
            "c4_out_loc",
            "c128_out_loc",
            "c4_topk_lengths_raw",
            "c4_topk_lengths_clamp1",
            "c4_sparse_topk_lengths",
            "c1_out_loc",
            "c1_topk_lengths_clamp1",
            "c1_sparse_topk_lengths",
            "c2_out_loc",
            "c2_topk_lengths_clamp1",
            "c2_sparse_topk_lengths",
            # Preserve graph-captured table addresses; refill c4 per layer.
            "trtllm_swa_lens",
            "trtllm_c4_indices",
            "trtllm_c4_lens",
            "trtllm_c128_indices",
            "trtllm_c128_lens",
        ]
        reference_assign_fields = [
            "page_table",
            "swa_page_indices",
            "swa_topk_lengths",
            "c128_page_indices",
            "c128_topk_lengths_clamp1",
            "c0_flashmla_metadata",
            "c1_flashmla_metadata",
            "c2_flashmla_metadata",
            "c4_flashmla_metadata",
            "c128_flashmla_metadata",
            # Reset eager-only caches so a replay cannot reuse another shape.
            "trtllm_prefill_qmeta",
            "trtllm_prefill_swa_lens",
            "trtllm_prefill_c4_indices",
            "trtllm_prefill_c128",
        ]
        # Keep graph-captured tensor objects alive for fields that captured
        # kernels read by address; overwrite only their contents.
        for field_name in tensor_copy_fields:
            src_val = getattr(other, field_name)
            dst_val = getattr(self, field_name)
            if src_val is None and dst_val is None:
                continue
            assert dst_val is not None, f"{field_name=} {src_val=} {dst_val=}"
            dst_val.copy_(src_val)

        # Safe to replace: captured kernels read only the per-replay objects, or
        # the field is produced in-graph before the attention graph break reads it.
        for field_name in reference_assign_fields:
            setattr(self, field_name, getattr(other, field_name))

    def init_compression_metadata(
        self, num_tokens: Optional[int] = None, low_ratio_buffers=None
    ) -> None:
        assert self.page_table.dim() == 2
        # CP pads causal metadata per rank, but cache-write locations stay one per
        # logical token; num_tokens is that unpadded length.
        if num_tokens is None:
            num_tokens = self.seq_lens_casual.shape[0]
        assert self.raw_out_loc.shape[0] == num_tokens, (
            f"{self.raw_out_loc.shape=}, {num_tokens=}"
        )

        if self.has_c4 or self.has_c128:
            # One kernel produces both ratios; compute_page_indices=False only
            # drops the [T, max_c128_len] table, which is c128-only.
            (
                c4_out_loc,
                _,
                c4_topk_lengths_raw,
                c4_topk_lengths_clamp1,
                c128_out_loc,
                _,
                _,
                c128_topk_lengths_clamp1,
                c128_page_indices,
            ) = _init_compression_metadata_triton(
                self.seq_lens_casual,
                self.positions_casual,
                self.raw_out_loc,
                self.page_table,
                self.page_size,
                compute_page_indices=self.has_c128,
            )
            if self.has_c4:
                self.c4_out_loc = c4_out_loc
                self.c4_topk_lengths_raw = c4_topk_lengths_raw
                self.c4_topk_lengths_clamp1 = c4_topk_lengths_clamp1
            if self.has_c128:
                self.c128_out_loc = c128_out_loc
                self.c128_topk_lengths_clamp1 = c128_topk_lengths_clamp1
                self.c128_page_indices = _pad_last_dim(c128_page_indices)

        self.swa_page_indices = _pad_last_dim(self.swa_page_indices)

        if low_ratio_buffers is not None:
            self.c1_out_loc, self.c1_topk_lengths_clamp1 = low_ratio_buffers[:2]
            self.c2_out_loc, self.c2_topk_lengths_clamp1 = low_ratio_buffers[4:6]
            return
        if 1 in self.low_ratios:
            self.c1_out_loc, self.c1_topk_lengths_clamp1 = (
                _low_ratio_compression_metadata(
                    1, self.seq_lens_casual, self.raw_out_loc
                )
            )
        if 2 in self.low_ratios:
            self.c2_out_loc, self.c2_topk_lengths_clamp1 = (
                _low_ratio_compression_metadata(
                    2, self.seq_lens_casual, self.raw_out_loc
                )
            )

    # ------------------------------------------------------------------
    # CP 重排的三张字段表（apply_cp_reindex 的唯一依据）
    #
    # 判定标准只有一条：这个字段是"按 token 行"还是"按全局地址"？
    #   按 token 行 → 必须跟着行集合切片
    #   按全局地址 → 一行都不能动
    # ------------------------------------------------------------------
    # Cache-write locations stay in global logical order and are intentionally
    # excluded from CP reindexing.
    # 【必切·读侧】每 token 一行，全部是"这一行该读什么、从哪读"：
    #   seq_lens_casual   该 token 的因果长度（决定能看多远）
    #   positions_casual  该 token 的绝对位置（RoPE / 窗口计算用）
    #   swa_page_indices  SWA 窗口的起始位置索引
    #   swa_topk_lengths  SWA 窗口实际长度（≤ SWA_WINDOW）
    #   page_table        该 token 所属请求的 KV 页号列表（paged attention 的寻址表）
    # 这些字段若不同步切，kernel 会拿别的 rank 的行去读 KV → 读到错请求的页。
    _CP_REINDEX_FIELDS = [
        "seq_lens_casual",
        "positions_casual",
        "swa_page_indices",
        "swa_topk_lengths",
        "page_table",
    ]
    # 【可切·读侧】同样是 per-token，但只在模型存在对应压缩比时才有值：
    #   c4_*    → V4 Pro 的 C4 家族（V4.1 没有，恒为 None）
    #   c128_*  → V4 Pro 的 C128 家族（V4.1 没有，恒为 None）
    #   c1_* / c2_* → V4.1 Flash 的低压缩比家族（ratio 1 / 2）
    # 因为 None 是合法的，apply_cp_reindex 允许这些字段缺失并跳过。
    # Same treatment, None for models without that compress ratio.
    _CP_REINDEX_OPTIONAL_FIELDS = [
        "c4_topk_lengths_raw",
        "c4_topk_lengths_clamp1",
        "c128_page_indices",
        "c128_topk_lengths_clamp1",
        "c1_topk_lengths_clamp1",
        "c2_topk_lengths_clamp1",
    ]
    # 【不切·写侧】这些不是"读哪里"，而是"写到哪里"——池里的全局 slot 地址：
    #   raw_out_loc        本批 token 的原始写入位置
    #   swa_out_cache_loc  SWA 空间的写入位置
    #   c4/c128/c1/c2_out_loc  各压缩家族的写入位置
    #
    # 为什么不能切：压缩器要按【全局 token 顺序】把整段压缩状态写出来，
    # 每个 CP rank 各写一份完整副本（所以 CP 本身并不省 KV）。
    # 一旦按 rank 切了这些落点，写入位置就与 token 的真实顺序脱钩。
    # apply_cp_reindex 对它们只做一件事：断言行数仍等于全局 token 数。
    _CP_GLOBAL_FIELDS = [
        "raw_out_loc",
        "swa_out_cache_loc",
        "c4_out_loc",
        "c128_out_loc",
        "c1_out_loc",
        "c2_out_loc",
    ]

    def apply_cp_reindex(
        self,
        num_tokens: Optional[int] = None,
        local_index: Optional[torch.Tensor] = None,
    ) -> None:
        # ==================================================================
        # apply_cp_reindex —— 把"整批视角"的注意力元数据就地改造成"本 rank 视角"
        #
        # 【为什么需要】
        #   这份元数据是进模型之前由 runner 的 init_forward_metadata() 按【整批未切分】
        #   的 token 行构造的（page_table / seq_lens_casual / swa_* 都是每 token 一行）。
        #   prefill CP 按 t % cp_size 把 token 分给各 rank 之后，本 rank 只处理 1/cp_size
        #   的行，这些 per-token 字段必须同步切掉；否则 kernel 仍按 N 行去读，读到的
        #   是别的 rank 该负责的行 —— 页表是"该 token 所属请求"的属性，行错=请求错。
        #
        # 【两组字段、两种待遇】
        #   读侧（per-token）：_CP_REINDEX_FIELDS + _CP_REINDEX_OPTIONAL_FIELDS
        #       按 idx 切片，切完必须恰好 N/cp_size 行。
        #   写侧（全局落点）：_CP_GLOBAL_FIELDS
        #       不切，只断言仍是 N 行 —— 压缩器要按全局 token 顺序写整段压缩状态
        #       （每个 rank 各写一份完整副本，这是"CP 不省 KV"在元数据层面的体现）。
        #
        # 【两个调用点，对应两种 CP 实现】
        #   ① init_forward_metadata_prefill 的 cp_active 分支：策略 CP 或显式传入
        #      cp_metadata（含尾段布局）时用，行集合由 local_index 精确给出。
        #   ② ForCausalLM.forward 的块 B：legacy HCU round-robin。元数据晚于
        #      init_forward_metadata 生成（attn_cp_metadata 在块 B 才创建），
        #      所以在这里事后重排，行集合用等步长 slice 推导。
        #
        # 【不变量】
        #   · 调用后：每个读侧字段恰好 N/cp_size 行；每个写侧字段仍是 N 行
        #   · 不做设备同步、不发起集合通信；只有 .contiguous() 可能触发一次拷贝
        # ==================================================================
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size
        # 【1】切之前的全局行数。
        #   用 seq_lens_casual 的行数而不是 forward_batch 的 token 数：它是 per-token
        #   字段，行数就代表这份元数据"认"的行数（含执行 padding）。
        #   后面的整除断言、期望行数都以它为准。
        #
        #   ★ shape[0] 是什么：张量的 .shape 是一个元组，shape[0] 就是【第 0 维】
        #     （行数）：
        #         t = torch.zeros(3000)          → t.shape == (3000,)
        #                                          t.shape[0] == 3000   ← 行数
        #         p = torch.zeros(3000, 12)      → p.shape == (3000, 12)
        #                                          p.shape[0] == 3000   ← 行数
        #                                          p.shape[1] == 12     ← 每行 12 个元素
        #     本例 seq_lens_casual 是一维、每 token 一个数，所以 shape[0] 就是 token 行数。
        #     不要和 numel() 混：numel() 是所有元素总数（3000×12 = 36000）。
        pre_global_len = self.seq_lens_casual.shape[0]
        # 【2a】显式行号分支：调用方给一个 Tensor，里面是本 rank 要保留的行下标。
        #   用于"行集合不是等步长"的场景，例如尾段 CP 布局（每请求尾行数不同、
        #   还带各自的 padding），此时无法用 t % cp_size 推导。
        if local_index is not None:
            # 显式行号（非等步长的行集合，例如尾段 CP 布局由调用方算好）
            idx = local_index
            expected_local_len = local_index.shape[0]
        else:
            # 等步长 round-robin：slice(start, stop, step) 等价于 [start:stop:step]，
            # 这里即 [cp_rank::cp_size]，取第 cp_rank, cp_rank+cp_size, ... 行。
            # 与归属规则一致：token t 归 rank t % cp_size。
            # 用 slice 而不是直接写 val[cp_rank::cp_size]，是为了让两个分支共用
            # 同一个 idx 变量（slice 和 Tensor 都能用于 val[idx]）。
            idx = slice(cp_rank, None, cp_size)
            assert pre_global_len % cp_size == 0, (
                f"apply_cp_reindex: global token count {pre_global_len} is not divisible by cp_size={cp_size}. "
                "CP round-robin requires padding to ensure divisibility."
            )
            expected_local_len = pre_global_len // cp_size
        # 【3】num_tokens 是"全局 token 数"，只服务于下面的写侧校验。
        #   默认取 pre_global_len；上层可显式传（例如 BCG 回放时传 num_write_tokens，
        #   用的是 captured out_loc 的长度而不是实时行数）。
        if num_tokens is None:
            num_tokens = pre_global_len
        # 【4】读侧字段：逐个切片（就地 setattr，函数返回后元数据已变成本 rank 视角）。
        #   · None 只允许出现在 optional 字段 —— V4.1 没有 c4/c128，那些字段本就是 None
        #   · .contiguous() 让切完的结果是连续张量，kernel 可直接按行寻址
        #   · 切完断言行数 == N/cp_size，能抓出"把非 per-token 字段误列进本表"这类错误
        for field_name in self._CP_REINDEX_FIELDS + self._CP_REINDEX_OPTIONAL_FIELDS:
            val = getattr(self, field_name, None)
            if val is None:
                assert field_name in self._CP_REINDEX_OPTIONAL_FIELDS, (
                    f"CP reindex: {field_name} is None"
                )
                continue
            assert isinstance(val, torch.Tensor), (
                f"CP reindex: {field_name} is {type(val)}, expected Tensor"
            )
            val = val[idx].contiguous()
            setattr(self, field_name, val)
            assert val.shape[0] == expected_local_len, (
                f"apply_cp_reindex post-condition: {field_name}.shape[0]={val.shape[0]} "
                f"!= expected_local_len={expected_local_len} (cp_size={cp_size})"
            )
        # 【5】写侧字段：不切，只校验行数仍是全局值。
        #   如果这里被切片了（行数 != num_tokens），说明该字段被误放进
        #   _CP_REINDEX_FIELDS；后果是压缩器写入位置错乱、C1/C2 整段状态错位。
        #   这些字段是"写到池里的哪个 slot"，天然属于全局地址空间，不属于某个 rank。
        for field_name in self._CP_GLOBAL_FIELDS:
            val = getattr(self, field_name, None)
            if val is None:
                continue
            assert val.shape[0] == num_tokens, (
                f"apply_cp_reindex post-condition: global field {field_name}.shape[0]={val.shape[0]} "
                f"!= num_tokens={num_tokens} (must remain global for compressor write path)"
            )

    def init_flashmla_related(self, is_prefill: bool = False, low_ratio_buffers=None):
        """重建"稀疏 prefill"的工作区与调度元数据（派生缓冲区）。

        【解决的问题】
        V4.1 prefill 不做 dense attention。每层先由 indexer 给每个 query token 选
        top-k（k = index_topk，512 或 1024），把选中的压缩页与该请求自己的 SWA
        窗口反量化汇聚到一块紧凑 bf16 workspace ((total_rows, 512))，再在这块
        workspace 上跑 flash_mla_sparse_fwd。所以要有一份"每行看哪 512 个位置"
        的清单，以及 FlashMLA 的 SM 调度方案 —— 本函数负责把它们建出来/重建出来。

        【建的是什么】
          sparse_topk_lengths   每行有效长度（clamp 到 index_topk）
          sparse_page_indices   (rows, index_topk) int32，合并索引：
                                [压缩区 top-k | SWA 窗口 | -1 填充]，
                                末维按 PAGE_INDEX_ALIGNED_SIZE(64) 对齐，
                                因为 flash_mla_sparse_fwd 要求 topk % B_TOPK == 0
          sparse_raw_indices    同形状中转缓冲，仅 prefill 需要
                                （decode 的索引可由 page table 直接算，无需 combine）
          *_flashmla_metadata   flash_mla.get_mla_metadata()，按长度/行数算出的调度

        【为什么叫派生 / 为什么必须在 apply_cp_reindex 之后】
          这些张量的第 0 维 = 行数，内容由 topk_lengths / page_table / seq_lens
          推导而来，不是独立数据。CP 切片后行数变成 N/cp_size，若在切片前调用，
          就会按整批 N 行分配：内存浪费 cp_size 倍，且 FlashMLA 调度按错的行数算。
        """
        assert self.index_topk in (512, 1024), (
            f"unexpected index_topk={self.index_topk}; "
            "supported: 512 (small) or 1024 (large)"
        )
        if self.has_c4:
            assert self.c4_topk_lengths_clamp1 is not None
            self.c4_sparse_topk_lengths = torch.clamp(
                self.c4_topk_lengths_clamp1, max=self.index_topk
            )
            self.c4_sparse_page_indices = torch.full(
                (self.c4_topk_lengths_clamp1.size(0), self.index_topk),
                -1,
                dtype=torch.int32,
                device=self.c4_topk_lengths_clamp1.device,
            )
            self.c4_sparse_page_indices = _pad_last_dim(self.c4_sparse_page_indices)
            if is_prefill:
                self.c4_sparse_raw_indices = torch.empty_like(
                    self.c4_sparse_page_indices
                )
        else:
            self.c4_sparse_topk_lengths = None
            self.c4_sparse_page_indices = None
            self.c4_sparse_raw_indices = None
        self.c0_flashmla_metadata = _create_flashmla_metadata()
        self.c4_flashmla_metadata = _create_flashmla_metadata() if self.has_c4 else None
        self.c128_flashmla_metadata = (
            _create_flashmla_metadata() if self.has_c128 else None
        )
        if low_ratio_buffers is not None:
            assert not is_prefill and self.low_ratios == (1, 2)
            self.c1_sparse_topk_lengths, self.c1_sparse_page_indices = (
                low_ratio_buffers[2:4]
            )
            self.c2_sparse_topk_lengths, self.c2_sparse_page_indices = (
                low_ratio_buffers[6:8]
            )
            self.c1_flashmla_metadata = _create_flashmla_metadata()
            self.c2_flashmla_metadata = _create_flashmla_metadata()
            return
        if 1 in self.low_ratios:
            (
                self.c1_sparse_topk_lengths,
                self.c1_sparse_page_indices,
                self.c1_sparse_raw_indices,
            ) = _low_ratio_sparse_buffers(
                self.c1_topk_lengths_clamp1, self.index_topk, is_prefill
            )
            self.c1_flashmla_metadata = _create_flashmla_metadata()
        if 2 in self.low_ratios:
            (
                self.c2_sparse_topk_lengths,
                self.c2_sparse_page_indices,
                self.c2_sparse_raw_indices,
            ) = _low_ratio_sparse_buffers(
                self.c2_topk_lengths_clamp1, self.index_topk, is_prefill
            )
            self.c2_flashmla_metadata = _create_flashmla_metadata()


class LateLayerTail(msgspec.Struct, frozen=True):
    """晚层行描述：decoder SWA bounded replay 下，最后 kv_source 层之后的层只跑这些行。

    每个请求贡献【本 chunk】最后 min(SWA_WINDOW, extend_len) 行；extend_len 是本
    chunk 的长度，**不是**"剩余未算长度"。所以：
      · 已到序列尾的请求：这段就是 decode 第一步要读的窗口（必要）；
      · 本 chunk 之后仍有 ≥128 token 的请求：这段是"chunk 尾"，会被下一个 chunk
        覆盖（白算但无害——见 §12.10 / 候选 4）。

    ★ 一个对象 = 一个批（不是一请求一份，也不是一 token 一个）
      (1) 批级          pad_rows / cp_metadata / contiguous_start
      (2) 每请求        extend_seq_lens(_cpu)     长度 = num_reqs
      (3) 每行          token_indices / positions / swa_out_cache_loc / req_global /
                        pos_global / global_token_indices

    ★★ 行维字段有【两套坐标系】，这是本类最容易读错的地方
      非 CP：token_indices / positions / swa_out_cache_loc 长度都是 Σ尾长，一致。
      CP  ：token_indices / positions 变成 rank-local（max_local，positions 补 0）；
            swa_out_cache_loc 仍是 Σ尾长，不缩短。
      ⇒ rows()/real_rows() 只适用于 token_indices 那一套；
        swa_out_cache_loc 由尾段自己的 core_attn_metadata 直接消费，别用 rows() 索引。
      （每个字段的完整语义见下面的"字段逐个说明"。）

    ★ 字段逐个说明（按长度分组）
      —— 每请求（长度 = num_reqs）——
      extend_seq_lens(_cpu)  该请求的尾长 = min(SWA_WINDOW, extend_len)。
                             全局语义，CP 下不变。
      local_lens(_cpu)       【本 rank】在该请求的尾段里分到几行：
                             尾行号 % cp_size == 本 rank 的那些行。
                             Σ_r local_lens_cpu == counts[cp_rank]。
                             用途：尾段 CP 的 all_gather split 尺寸 + 行序还原。

      —— 每行 · 整批坐标（长度 = Σ尾长）——
      swa_out_cache_loc      SWA 池的写入 slot（full→swa 翻译后；request_window
                             模式下是请求私有环形缓冲的行号）。
                             ★ 始终整批长度、CP 不缩短 → 不要用 rows() 索引它。
      global_token_indices   每行在【原 extend】里的批内行号。
                             用途：DSpark 注入按全局 extend 索引取行；传
                             rank-local 行号会取到别的请求的行。
      req_global             每行属于哪个请求（req_pool_indices 按尾长展开）。
      pos_global             每行的绝对位置（压缩器施加 RoPE 用）。

      —— 每行 · rank-local 坐标 ——
      token_indices          非 CP：批内行号（Σ尾长）；CP：本 rank 局部行号
                             （counts[cp_rank]，不补零）。
      positions              非 CP：绝对位置（Σ尾长）；CP：本 rank 行位置
                             （max_local，尾部补 0；pad 行不会被任何 query 读到）。

      —— 批级 ——
      pad_rows               本 rank 还缺几行 = max_local - counts[cp_rank]；
                             rows() 据此在末尾补 0 行。非 CP 恒 0。
      cp_metadata            尾段自己的 InterleaveContextParallelMetadata：
                               per_rank_actual_token   [max_local]*cp_size（通信块大小）
                               per_rank_logical_token  counts（真实行数，MoE 计数用）
                               gather_index            第 i 行 → 收工后第 r 块第 k 格
                             enter_late_layer_tail 会把它换进
                             forward_batch.attn_cp_metadata，使晚段 all-gather 用尾段布局。
      contiguous_start       仅"单请求且非 CP"非 None：尾行就是 extend 最后 n 行，
                             _tail_rows 直接切片（view）。

      ★ 一个完整例子（把上面所有字段都摆出来）
        批里 2 个请求：extend = [1000, 50]，SWA_WINDOW = 128，cp_size = 8
        尾长 = [128, 50]，Σ尾长 = 178

        【非 CP】
          extend_seq_lens      [128, 50]
          token_indices        [872..999, 1000..1049]      ← 批内 extend 行号
          positions            [872..999, 0..49]           ← 各自序列内的绝对位置
          swa_out_cache_loc    [s0 .. s177]                ← 178 个 SWA slot
          global_token_indices 同 token_indices（此模式两者相同）
          req_global           [0]*128 + [1]*50
          pos_global           [872..999, 0..49]
          pad_rows = 0      contiguous_start = None（不是单请求）

        【CP，以 rank2 为例】
          counts               = bincount(尾行号 % 8)
                               = [23,23,22,22,22,22,22,22]
          max_local            = 23
          local_lens_cpu       = [16, 6]
                                 · 请求0 的 128 行里，v%8==2 的有 16 行
                                 · 请求1 的 50 行（v=128..177）里有 6 行
          counts[rank2]        = 22 → pad_rows = 23 - 22 = 1
          token_indices        = 本 rank 的局部 extend 行号（22 个，【不补零】）
          positions            = 对应绝对位置，22 个，尾部补 1 个 0 → 长 23
          swa_out_cache_loc    = 178 个（★ 整批长度，CP 不缩短）
          global_token_indices = [872..999, 1000..1049]（★ 也是整批）
          req_global / pos_global = 178 个（★ 整批）
          cp_metadata.per_rank_actual_token  = [23]*8            （通信块大小）
          cp_metadata.per_rank_logical_token = [23,23,22,22,22,22,22,22]（真实行数）

      ★ 四个"每请求 / 每 rank"量的关系（最容易混）
        extend_seq_lens_cpu[r]  该请求的尾长（128 或更小的 extend_len）
        local_lens_cpu[r]       本 rank 在该请求里的尾行数
        counts[rank]            = Σ_r local_lens_cpu[r]（本 rank 真实行数）
        pad_rows                = max(counts) - counts[rank]
        例：尾长 [128, 50]、cp=8
            rank2.local_lens_cpu = [16, 6]   （Σ=22=counts[2]）
            extend_seq_lens_cpu  = [128, 50] （全局语义，不随 rank 变）

    ★ rows() vs real_rows()
        real_rows(t) = 按 token_indices gather，或 contiguous_start 时切片 → 真实尾行
        rows(t)      = real_rows + 追加 pad_rows 行 0（CP 集合通信要求各 rank 等长）
      要"真实行"用 real_rows；要为集合通信准备等长张量用 rows。

    ★ 长度关系（三组，不能互相索引）
        len(extend_seq_lens) = num_reqs
        len(token_indices)   = Σ尾长（非 CP）/ max_local（CP）
        两者只能通过 cumsum / repeat_interleave 互相推导。

    例（非 CP）：extend = [1000, 200, 50]，SWA_WINDOW = 128
        extend_seq_lens = [128, 128, 50]                        长度 3
        token_indices   = [872..999, 1072..1199, 1200..1249]     长度 306
        注意第二个请求的 72..199 要加上"前一个请求的 200 行"才是批内行号。

    ★ contiguous_start
      仅"单请求且非 CP"时非 None：此时尾行就是 extend 的最后 n 行，_tail_rows 可以
      直接切片（view）；CP 下恒 None（行号形如 [r, r+cp, ...]，不连续）。
    """

    token_indices: torch.Tensor
    positions: torch.Tensor
    extend_seq_lens: torch.Tensor
    extend_seq_lens_cpu: List[int]
    swa_out_cache_loc: torch.Tensor
    # Set when the tail is the extend's last rows (one request): a view, not a gather.
    contiguous_start: Optional[int] = None
    # prefill CP: this rank's tail rows padded to the largest share; cp_metadata is that layout
    pad_rows: int = 0
    cp_metadata: Optional[InterleaveContextParallelMetadata] = None
    local_lens_cpu: Optional[List[int]] = None
    local_lens: Optional[torch.Tensor] = None
    req_global: Optional[torch.Tensor] = None
    pos_global: Optional[torch.Tensor] = None
    # DSpark injection indexes the original global extend, not rank-local rows.
    global_token_indices: Optional[torch.Tensor] = None

    def rows(self, t: torch.Tensor) -> torch.Tensor:
        rows = self.real_rows(t)
        if self.pad_rows:
            rows = torch.cat([rows, rows.new_zeros((self.pad_rows, *rows.shape[1:]))])
        return rows

    def real_rows(self, t: torch.Tensor) -> torch.Tensor:
        return _tail_rows(
            t, token_indices=self.token_indices, contiguous_start=self.contiguous_start
        )


def _tail_rows(
    t: torch.Tensor, *, token_indices: torch.Tensor, contiguous_start: Optional[int]
) -> torch.Tensor:
    if contiguous_start is not None:
        # Bounded: a CP-padded extend (HCU) carries padding rows past the tail.
        return t[contiguous_start : contiguous_start + token_indices.shape[0]]
    return t[token_indices]


# Rows per logits chunk for the ratio-1/2 indexer inside the prefill CUDA graph;
# its width is the graph's max_seq_len, and longer contexts replay eagerly.
_PREFILL_GRAPH_INDEXER_ROW_CHUNK = 2048


def _prefill_graph_max_seq_len() -> Optional[int]:
    from sglang.srt.runtime_context import get_exec

    return get_exec().graph.cuda_graph_config.prefill.max_seq_len


@dataclass(frozen=True)
class _LowRatioDenseMetadata:
    ks: torch.Tensor
    ke: torch.Tensor
    compress_lens: torch.Tensor
    k_slots: torch.Tensor


@dataclass
class DSV4Metadata:
    # ==================================================================
    # 一次 forward 的"注意力契约总包"。先说层次，再说各部分分工。
    #
    # 【对象树】AttnBackend 每个 worker 一个实例，上挂两份本类对象：
    #
    #   AttnBackend
    #    ├─ forward_metadata : DSV4Metadata            ← 整批（runner 里 ① 建）
    #    │    ├─ core_attn_metadata : DSV4AttnMetadata   1 个对象（无 per-token 实例）
    #    │    │     page_table             (N, 页数)  每行 = 该 token "要读的全部页"
    #    │    │                                         （= 所属请求的序列页号表，
    #    │    │                                          同请求的 token 行内容相同）
    #    │    │     seq_lens_casual        (N,)       每元素 = 一个 token
    #    │    │     positions_casual       (N,)
    #    │    │     swa_page_indices       (N, 64)    每行 = 一个 token
    #    │    │     swa_topk_lengths       (N,)
    #    │    │     *_out_loc              (N,)       每元素 = 一个 token
    #    │    │     c{1,2}_sparse_*        行 = 本批 token
    #    │    │     c{*}_flashmla_metadata / request_window_layout   不是 per-token
    #    │    ├─ indexer_metadata : PagedIndexerMetadata  1 个对象
    #    │    │     page_table             (R, …)     每行 = 一个【压缩块】
    #    │    │     compressed_seq_lens    (bs,)      每元素 = 一个【请求】
    #    │    ├─ c1_indexer_metadata / c2_indexer_metadata    同上（V4.1）
    #    │    ├─ c4_compress_metadata / c128_compress_metadata  V4 Pro 压缩器状态
    #    │    ├─ low_ratio_req_indices / low_ratio_pos_i64 / low_ratio_query_lens  (N,)
    #    │    ├─ low_ratio_dense_metadata : Dict[ratio, _LowRatioDenseMetadata]
    #    │    ├─ q_pad_buffer / candidate_metadata / sparse_prefill_cache
    #    │    └─ late_layer_tail : LateLayerTail              通常为 None
    #    └─ tail_forward_metadata : DSV4Metadata       ← 尾段（② 建，③ 可能覆盖）
    #         └─ late_layer_tail 非 None；其余同构，只是 N 换成尾行数
    #
    #   另一棵独立的树（不在本类里）：
    #     ForwardBatch.attn_cp_metadata : ContextParallelMetadata
    #                                    | InterleaveContextParallelMetadata
    #     它描述"token 怎么分给各 rank"，与"怎么读 KV"是两件事，所以分开挂。
    #
    # 【两个正交维度】定位任何字段都靠这两维：
    #     维度 A 用哪一份对象：整批 / 尾段             → forward_metadata vs tail_forward_metadata
    #     维度 B 字段按什么数：每 token / 每压缩块 / 每请求 → 决定张量第 0 维是什么
    #   例：A=整批 + B=每压缩块 → indexer_metadata.page_table，CP 之后只能"重建"不能切片。
    #
    # 【内部两类元数据的分工】
    # ① core_attn_metadata（DSV4AttnMetadata）—— "每个 token 行怎么读 KV"
    #      按【本 rank 的 token 行】组织（1 个实例 + 每字段一张表，非每 token 一对象）：
    #        page_table        每行 = 该 token 所属请求的 KV 页号列表
    #                          （= req_to_token[req, ::page_size] // page_size）
    #        seq_lens_casual   每行的因果长度（该 token 在序列里的位置+1）
    #        positions_casual  每行的绝对位置
    #        swa_page_indices / swa_topk_lengths
    #                          SWA 窗口要读哪些位置、窗口多长
    #        *_out_loc         写 KV 的落点（★ 保持全局顺序，供压缩器整段写）
    #        c1/c2/c4_sparse_* 稀疏 prefill 的 top-k 页索引缓存
    #      → 注意力主 kernel 只读这一份。
    #
    # ② indexer_metadata（PagedIndexerMetadata）—— "打分要看哪些页"
    #      描述 indexer（top-k 检索）的输入，粒度是【压缩域】：
    #        page_table        压缩后的页表；ratio 1/2 时由 core.page_table
    #                          经 expand_index_page_table 按 64-slot 粒度重排
    #        compressed_seq_lens  压缩域长度（≈ceil(seq/ratio)，按请求算）
    #        compress_ratio / rows_per_chunk / topk_metadata  打分与调度计划
    #      → 只被 indexer 打分与 top-k 选块使用。
    #
    # 两者的关系：indexer 元数据是从 core 元数据【推导】出来的，不是切出来的。
    # 所以 CP 重排时，core 的 per-token 字段可以直接按行切片（apply_cp_reindex），
    # 而 indexer 元数据必须用 init_forward_metadata_indexer 重新构造
    # （展开后的页号、按请求的压缩长度都随行集合变化）。
    #
    # 注：V4.1 的 present_ratios=(1,2) → has_c4=False → 本类里的
    # indexer_metadata / c4_compress_metadata / c128_compress_metadata 全为
    # None；V4.1 的低压缩比 indexer 元数据走 c1/c2_indexer_metadata
    # （且只在 decode 与 prefill 图捕获时存在）。
    # ==================================================================
    core_attn_metadata: DSV4AttnMetadata
    indexer_metadata: Optional[PagedIndexerMetadata]

    # Low-ratio paged indexer metadata; ratio 4 uses indexer_metadata above.
    c1_indexer_metadata: Optional[PagedIndexerMetadata] = None
    c2_indexer_metadata: Optional[PagedIndexerMetadata] = None

    c4_compress_metadata: Optional[FusedCompressMetadata] = None
    c128_compress_metadata: Optional[FusedCompressMetadata] = None

    # Shared by all low-ratio source layers; graph replay refreshes them live.
    low_ratio_req_indices: Optional[torch.Tensor] = None
    low_ratio_pos_i64: Optional[torch.Tensor] = None
    # Eager CP indexer scratch, owned by this forward's full or tail metadata.
    low_ratio_query_lens: Optional[torch.Tensor] = None
    low_ratio_dense_metadata: Dict[int, _LowRatioDenseMetadata] = field(
        default_factory=dict
    )

    # Per-step scratch for TP-padded query heads, zeroed by the first user.
    # Later layers overwrite real heads and preserve the zero padding.
    q_pad_buffer: Optional[torch.Tensor] = None

    # What the candidate-source layer published for the index-source layers after
    # it, in the implementation's own type; never copied from the host.
    candidate_metadata: Optional[CandidateMetadata] = None

    # Built at the runner's prefill WAR boundary when the fast path is on,
    # otherwise lazily by ``_forward_prefill_sparse``.
    sparse_prefill_cache: Optional[SparsePrefillChunkCache] = None
    prefill_shared_reads_snapshotted: bool = False

    # Set only on the metadata built for the late layers under bounded SWA replay.
    late_layer_tail: Optional[LateLayerTail] = None

    @property
    def core_metadata(self) -> DSV4AttnMetadata:
        return self.core_attn_metadata

    def copy_(self, other: DSV4Metadata):
        self.core_attn_metadata.copy_(other.core_attn_metadata)
        maybe_copy_inplace(self.indexer_metadata, src=other.indexer_metadata)
        maybe_copy_inplace(self.c1_indexer_metadata, src=other.c1_indexer_metadata)
        maybe_copy_inplace(self.c2_indexer_metadata, src=other.c2_indexer_metadata)
        maybe_copy_inplace(self.c4_compress_metadata, src=other.c4_compress_metadata)
        maybe_copy_inplace(
            self.c128_compress_metadata, src=other.c128_compress_metadata
        )
        self.sparse_prefill_cache = None
        self.prefill_shared_reads_snapshotted = False
        self.low_ratio_query_lens = None
        self.low_ratio_dense_metadata.clear()

    def refresh_for_breakable_cuda_graph_replay_(self, static_metadata: DSV4Metadata):
        self.core_attn_metadata.refresh_for_breakable_cuda_graph_replay_(
            static_metadata.core_attn_metadata
        )
        maybe_copy_inplace(self.indexer_metadata, src=static_metadata.indexer_metadata)
        maybe_copy_inplace(
            self.c1_indexer_metadata, src=static_metadata.c1_indexer_metadata
        )
        maybe_copy_inplace(
            self.c2_indexer_metadata, src=static_metadata.c2_indexer_metadata
        )
        maybe_copy_inplace(
            self.low_ratio_req_indices, src=static_metadata.low_ratio_req_indices
        )
        maybe_copy_inplace(
            self.low_ratio_pos_i64, src=static_metadata.low_ratio_pos_i64
        )
        maybe_copy_inplace(
            self.c4_compress_metadata, src=static_metadata.c4_compress_metadata
        )
        if envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get():
            # Online c128 prefill metadata may carry Python-side planner state,
            # so assign the freshly built per-replay object.
            self.c128_compress_metadata = static_metadata.c128_compress_metadata
        else:
            maybe_copy_inplace(
                self.c128_compress_metadata,
                src=static_metadata.c128_compress_metadata,
            )
        self.sparse_prefill_cache = None
        self.prefill_shared_reads_snapshotted = False
        self.low_ratio_query_lens = None
        self.low_ratio_dense_metadata.clear()


@dataclass
class DSV4RawVerifyMetadata:
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    out_cache_loc: torch.Tensor

    extend_seq_lens: Optional[torch.Tensor] = None
    seq_lens_cpu: Optional[List[int]] = None
    c128_compress_metadata: Optional[FusedCompressMetadata] = None

    extend_start_loc: Optional[torch.Tensor] = None
    verify_lens: Optional[torch.Tensor] = None
    total_verify_tokens: int = 0

    def copy_(self, other: DSV4RawVerifyMetadata):
        self.req_pool_indices.copy_(other.req_pool_indices)
        self.seq_lens.copy_(other.seq_lens)
        self.out_cache_loc.copy_(other.out_cache_loc)

        self.extend_seq_lens = other.extend_seq_lens
        self.seq_lens_cpu = other.seq_lens_cpu
        self.c128_compress_metadata = _copy_or_replace(
            self.c128_compress_metadata, other.c128_compress_metadata
        )

        self.extend_start_loc = other.extend_start_loc
        self.verify_lens = other.verify_lens
        self.total_verify_tokens = other.total_verify_tokens


@dataclass
class DSV4RawDecodeMetadata:
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    out_cache_loc: torch.Tensor

    def copy_(self, other: DSV4RawDecodeMetadata):
        self.req_pool_indices.copy_(other.req_pool_indices)
        self.seq_lens.copy_(other.seq_lens)
        self.out_cache_loc.copy_(other.out_cache_loc)


class _GraphBucket(enum.Enum):
    DECODE_OR_IDLE = "decode_or_idle"
    TARGET_VERIFY = "target_verify"
    DRAFT_EXTEND = "draft_extend"

    @classmethod
    def of(cls, forward_mode: ForwardMode) -> _GraphBucket:
        if forward_mode.is_decode_or_idle():
            return cls.DECODE_OR_IDLE
        if forward_mode.is_target_verify():
            return cls.TARGET_VERIFY
        if forward_mode.is_draft_extend_v2():
            return cls.DRAFT_EXTEND
        raise NotImplementedError(f"unsupported {forward_mode=}")


class DeepseekV4AttnBackend(
    AttentionBackend, C4IndexerBackendMixin, CompressorBackendMixin
):
    use_captured_forward_metadata_for_breakable_cuda_graph: bool = True
    supports_prefill_cuda_graph_max_context_size: bool = True
    supports_ragged_verify_graph: bool = True
    needs_cpu_seq_lens: bool = False
    trtllm_attn: bool = False

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        # Breakable-graph verify rereads shared state across segments.
        # DSPARK verify replays one full (non-breakable) graph that honors the
        # out-graph/in-graph init contract, so the base IN_REPLAY bound holds.
        if fm.is_target_verify():
            if self.model_runner.spec_algorithm.is_dspark():
                return SharedReadEnds.IN_REPLAY
            return SharedReadEnds.POST_REPLAY
        metadata = self.forward_metadata
        if (
            fm == ForwardMode.EXTEND
            and isinstance(metadata, DSV4Metadata)
            and metadata.prefill_shared_reads_snapshotted
        ):
            return SharedReadEnds.PRE_REPLAY
        return super().shared_read_ends(fm)

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
    ):
        super().__init__()
        self.model_runner = model_runner
        self.encoder_replay = False
        self.device = torch.device(model_runner.device)
        self.max_context_len = model_runner.model_config.context_len
        head_dim = model_runner.model_config.head_dim
        assert head_dim == 512, (
            "DSV4 MQA head_dim = qk_nope_head_dim(448) + qk_rope_head_dim(64) = 512"
        )
        self.softmax_scale: float = head_dim**-0.5
        self.head_dim_v: int = model_runner.model_config.v_head_dim
        self.cuda_int32_kwargs = {"device": self.device, "dtype": torch.int32}
        assert model_runner.page_size is not None
        assert model_runner.req_to_token_pool is not None
        self.page_size = model_runner.page_size
        assert self.page_size == 256, "the system hardcodes page_size=256"

        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool: DeepSeekV4TokenToKVPool = model_runner.token_to_kv_pool
        # The C4 state ring is addressed per SWA page, so a page holds whole windows.
        assert self.token_to_kv_pool.swa_page_size % SWA_WINDOW == 0
        self.hisparse_coordinator = model_runner.hisparse_coordinator
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        # Nothing is built for a compress ratio outside the pool's set.
        self.present_ratios: Tuple[int, ...] = self.token_to_kv_pool.present_ratios
        self.low_ratios: Tuple[int, ...] = tuple(
            ratio for ratio in (1, 2) if ratio in self.present_ratios
        )
        self.has_c4: bool = 4 in self.present_ratios
        self.has_c128: bool = 128 in self.present_ratios
        cfg = model_runner.model_config.hf_text_config
        self.is_dsv41: bool = getattr(cfg, "model_type", None) == "deepseek_v41"
        # V4.1 on HCU gathers low-ratio indexer slots with dedicated kernels
        # instead of HCU's generic index kernel; V4 keeps the upstream path.
        self.dsv41_hcu_indexer_kernels: bool = _is_hcu and self.is_dsv41
        self.prefill_candidates, self.decode_candidates = make_candidate_indexer(
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            page_size=self.page_size,
            candidate_topk_blocks=getattr(cfg, "candidate_topk_blocks", 0),
            candidate_block_size=getattr(cfg, "candidate_block_size", 0),
        )
        self.full_topk_indexer = make_full_topk_indexer(
            token_to_kv_pool=self.token_to_kv_pool, req_to_token=self.req_to_token
        )
        candidate_topk_blocks = getattr(cfg, "candidate_topk_blocks", 0)
        if _is_hcu and candidate_topk_blocks > 0:
            init_candidate_stream()
        self.candidate_indexer = (
            make_hcu_candidate_indexer(
                candidate_topk_blocks, getattr(cfg, "candidate_block_size", 0)
            )
            if _is_hcu
            else None
        )
        # HCU runs the paged (page_table + context_lens + schedule) decode indexer
        # on LightOp when it provides every kernel the model needs; otherwise it
        # keeps the slot-based path.
        self.use_lightop_paged_indexer: bool = (
            _is_hcu
            and lightop_paged_indexer_available()
            and (candidate_topk_blocks <= 0 or self.candidate_indexer is not None)
        )
        self.MAX_SEQ_LEN_FOR_CAPTURE = self.req_to_token.shape[1]

        assert isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool)
        self.index_topk = getattr(
            model_runner.model_config.hf_text_config, "index_topk", DEFAULT_INDEX_TOPK
        )

        kernel = get_exec().kernel
        self.enable_deepseek_v4_fp4_indexer = kernel.enable_deepseek_v4_fp4_indexer
        self.enable_decoder_swa_bounded_replay: bool = (
            get_exec().features.enable_decoder_swa_bounded_replay
        )
        # The model switches onto this metadata in enter_late_layer_tail.
        #
        # 【tail_forward_metadata 的生命周期】三个赋值点，别只看到 None 就以为它一直是空：
        #   ① 这里：初始化为 None（进程级默认"没有尾段"）
        #   ② init_forward_metadata()：每个 forward 前重建一次，三条件不满足则置 None
        #        enable_decoder_swa_bounded_replay
        #        and forward_mode.is_extend_without_speculative()
        #        and not skip_late_layers
        #   ③ convert_late_layer_tail_to_hcu_cp()：CP 切分之后用 legacy_cp=True
        #        重建一次并【整体替换】（块 B ④ 调用）
        # 运行期 enter_late_layer_tail() 只是把 self.forward_metadata 切成它
        # （exit 时还原 forward_metadata），不会把它置空；下一次 forward 由 ② 覆盖。
        self.tail_forward_metadata: Optional[DSV4Metadata] = None
        # Per forward: the model stops at the last kv_source layer (see
        # _skips_late_layers), and no tail metadata is built.
        self.skip_mid_chunk_decoder: bool = (
            self.enable_decoder_swa_bounded_replay
            and envs.SGLANG_DSV41_SKIP_MID_CHUNK_DECODER.get()
        )
        self.skip_late_layers: bool = False
        self.dsa_topk_backend: DSATopKBackend = DSATopKBackend.resolve(model_runner)
        self.dsv4_prefill_backend = getattr(kernel, "dsv4_prefill_backend", "auto")
        if use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend):
            if not get_platform().is_sm90:
                raise ValueError(
                    "DeepSeek-V4 flashmla_sparse_q8 prefill requires SM90 CUDA GPUs."
                )
            if self.head_dim_v != 512:
                raise ValueError(
                    "DeepSeek-V4 flashmla_sparse_q8 prefill requires d_v=512, "
                    f"got {self.head_dim_v}."
                )
        self._q8kv8_qpad_buf = None
        self._q8kv8_attn_sink_pad = None
        self._q8kv8_identity_scale = None
        self.topk = get_spec().speculative_eagle_topk or 0
        assert self.topk in [0, 1], "MTP Topk > 1 not supported for DeepSeek V4"
        self.mtp_enabled = self.topk > 0
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens: int = get_spec().speculative_num_draft_tokens
        # Rows per request of a non-ragged verify, told to the LightOp low-ratio
        # indexer so it reads each request's KV once per pair of rows. LightOp
        # pairs only H <= 32 (two rows' Q in VGPRs) and skips pairing itself for
        # batches with too few requests to fill the CUs.
        self.lightop_verify_rows_per_request: int = (
            self.speculative_num_draft_tokens
            if self.use_lightop_paged_indexer
            and self.speculative_num_draft_tokens is not None
            and int(getattr(cfg, "index_n_heads", 64)) <= 32
            and lightop_paired_rows_available()
            else 1
        )
        if self.speculative_num_draft_tokens is not None:
            # Allocated eagerly: a lazy buffer first created inside inference_mode
            # would forbid the in-place updates graph capture performs outside it.
            num_reqs = self.req_to_token.shape[0]
            self.extend_seq_lens_buffer = torch.full(
                (num_reqs,),
                self.speculative_num_draft_tokens,
                **self.cuda_int32_kwargs,
            )
            self.extend_start_loc_buffer = torch.zeros(
                num_reqs, **self.cuda_int32_kwargs
            )
        self.speculative_step_id = speculative_step_id
        self.forward_metadata: Union[
            DSV4Metadata,
            DSV4RawVerifyMetadata,
            DSV4RawDecodeMetadata,
        ] = None
        self.online_c128_mtp = OnlineC128MTPController(self)
        self.sparse_prefill_workspace = SparsePrefillWorkspace(self.device)
        spec_alg = model_runner.spec_algorithm
        self.needs_cpu_seq_lens = not spec_alg.is_dspark() and (
            not _is_cuda or self.online_c128_mtp.enabled()
        )

        self.is_dspark_draft = model_runner.is_draft_worker and spec_alg.is_dspark()
        self.is_draft_runner = model_runner.is_draft_worker
        self._verify_mask = None
        self.cuda_graph_swa_out_cache_loc: Optional[torch.Tensor] = None
        self._dsv4_bf16_flashmla_decode = envs.SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA.get()
        self._dsv4_lightop_bf16_gather = (
            envs.SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER.get()
        )
        self._dsv4_lightop_kvcache_op = None
        self._dsv4_bf16_flashmla_workspaces: Dict[
            str, Tuple[torch.Tensor, torch.Tensor]
        ] = {}
        if self._dsv4_lightop_bf16_gather and not self._dsv4_bf16_flashmla_decode:
            raise RuntimeError(
                "SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER requires "
                "SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA=1"
            )
        if self._dsv4_bf16_flashmla_decode:
            if not _is_hcu:
                raise RuntimeError(
                    "SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA is only supported on HCU"
                )
            if self.token_to_kv_pool.is_bf16_attention_kv_cache:
                logger.warning(
                    "SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA is redundant because "
                    "the DSV4 attention KV cache is already BF16"
                )
            gather_backend = "Triton"
            if self._dsv4_lightop_bf16_gather:
                try:
                    from lightop import op as lightop_kvcache
                except ImportError as exc:
                    raise RuntimeError(
                        "SGLANG_DSV4_HCU_USE_LIGHTOP_BF16_GATHER=1 requires "
                        "a LightOp package with the DPSKV4 gather/upconvert ops"
                    ) from exc
                required_ops = (
                    "dsv4_gather_upconvert_k_cache_paged",
                    "dsv4_gather_upconvert_dual_k_cache_paged",
                )
                missing_ops = [
                    name for name in required_ops if not hasattr(lightop_kvcache, name)
                ]
                if missing_ops:
                    raise RuntimeError(
                        "The installed LightOp package is missing required DPSKV4 "
                        f"gather/upconvert ops: {', '.join(missing_ops)}"
                    )
                self._dsv4_lightop_kvcache_op = lightop_kvcache
                gather_backend = "LightOp"
            logger.info(
                "Enabled DSV4 %s FP8 KV gather/upconvert for BF16 FlashMLA "
                "prefill/decode forwards",
                gather_backend,
            )

    def _move_to_device(self, x: List[int]) -> torch.Tensor:
        pin_tensor = torch.tensor(x, dtype=torch.int32, pin_memory=True)
        return pin_tensor.to(self.device, non_blocking=True)

    def _resolve_verify_layout(
        self,
        forward_batch: ForwardBatch,
        bs: int,
    ) -> Optional[RaggedVerifyLayout]:
        layout = resolve_ragged_verify_layout(forward_batch)
        if layout is None:
            return None
        if read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT:
            return None
        if get_parallel().attn_cp_size > 1:
            raise NotImplementedError(
                "DSV4 ragged verify does not support context parallel (CP); "
                "set SGLANG_RAGGED_VERIFY_MODE off for CP runs."
            )
        if self.online_c128_mtp.enabled():
            raise NotImplementedError(
                "DSV4 ragged verify does not support online c128 MTP; "
                "set SGLANG_RAGGED_VERIFY_MODE off or disable online compress."
            )
        # Invariants are checked in RaggedVerifyLayout.__post_init__; a device-side
        # check here would D2H-sync the host-free verify prep path.
        layout = layout.padded_to_bucket(padded_bs=bs)
        return layout

    def _target_verify_graph_key(
        self,
        bs: int,
        ragged_layout: Optional[RaggedVerifyLayout],
    ) -> Tuple[int, int]:
        return compute_target_verify_graph_key(
            bs=bs,
            num_draft_tokens=self.speculative_num_draft_tokens,
            ragged_layout=ragged_layout,
        )

    def _make_target_verify_c128_metadata(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[List[int]],
        extend_seq_lens: torch.Tensor,
        use_prefill_cuda_graph: bool,
        online_c128_state_slot_offset: int,
    ) -> Optional[FusedCompressMetadata]:
        if not self.has_c128 or not self.online_c128_mtp.enabled():
            return None

        assert seq_lens_cpu is not None
        num_draft_tokens = self.speculative_num_draft_tokens
        seq_lens_cpu = [int(x) + num_draft_tokens for x in seq_lens_cpu]
        extend_lens_cpu = [num_draft_tokens] * len(seq_lens_cpu)
        return create_paged_compressor_data(
            compress_ratio=128,
            is_prefill=True,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens + self.speculative_num_draft_tokens,
            seq_lens_cpu=seq_lens_cpu,
            extend_lens=extend_seq_lens,
            extend_lens_cpu=extend_lens_cpu,
            use_prefill_cuda_graph=use_prefill_cuda_graph,
            online_state_slot_offset=online_c128_state_slot_offset,
        )

    # ==================================================================
    # init_forward_metadata_indexer —— 把 core 元数据翻译成"indexer 打分视角"
    #
    # 【解决的问题】
    #   core 元数据是"每 token 行 + 全精度页号"，而 indexer 打分要的是
    #   "压缩域的块表 + 压缩长度"：它按压缩比 r 把 r 个 token 当一个条目，
    #   indexer-K 池还可能按更小的粒度分页。两者粒度不同，不能直接复用，
    #   这里做一次转换，产出 PagedIndexerMetadata。
    #
    # 【三种 ratio 的差异】
    #   · ratio 4（V4 Pro / DeepSeek V4）：压缩长度直接取 c4_topk_lengths_raw，
    #     压缩页大小 = page_size // 4。
    #   · ratio 1 / 2（V4.1 Flash）：压缩长度取 c1/c2_topk_lengths_clamp1；
    #     ★ indexer-K 池按 64 slot 分页（get_index_k_page_size），比
    #     page_size // ratio 更碎，所以页表必须经 expand_index_page_table
    #     把"一个 full page"展开成"若干个 64-slot 块"。
    #   · 其它比例直接报错（当前没有实现）。
    #
    # 【三个使用场景 —— 决定了它什么时候被调用】
    #   ① decode：init_forward_metadata 里对 c1 / c2 各建一次（每个 step 一次）。
    #   ② prefill + 图捕获：走 _low_ratio_prefill_indexer_metadata，额外截断
    #      num_pages（_prefill_graph_max_seq_len）并带 row_chunk 保证图形状稳定。
    #   ③ prefill 非图捕获：★ 不构造。V4.1 走 dense candidate 路径
    #      （_low_ratio_index_topk_dense），直接用 core 的 page_table 与
    #      sparse_page_indices / sparse_raw_indices，不需要这份压缩域块表。
    #   这也是为什么 V4.1 在 prefill 上看到 indexer_metadata 恒为 None：
    #   init_forward_metadata_prefill 里那份 ratio-4 的 indexer_metadata 由
    #   has_c4 决定，而 V4.1 的 present_ratios 是 {1,2}，has_c4 为 False。
    # ==================================================================
    def init_forward_metadata_indexer(
        self,
        core_attn_metadata: DSV4AttnMetadata,
        *,
        compress_ratio: int = 4,
        use_prefill_cuda_graph: bool = False,
        rows_per_request: int = 1,
    ):
        # 起点是 core 的页表（每行=该 token 所属请求的 full-page 列表）。
        # ratio 4 时它就是最终块表；ratio 1/2 时下面要按 indexer-K 的页大小重排。
        page_table = core_attn_metadata.page_table
        index_page_size = 0
        if compress_ratio == 4:
            c_seq_lens = core_attn_metadata.c4_topk_lengths_raw
        # 【V4.1 走这里】ratio 1/2 分支。
        #   c_seq_lens 用 clamp1 版本：每请求"已完成压缩组的个数"（clamp 到下限 1），
        #   这是 indexer 能打分的压缩位置上限。
        #   紧接着的 expand_index_page_table 把 full-page 页号乘上 blocks_per_page 再
        #   补偏移，等价于：kernel 读第 j 个压缩 slot 时，用
        #   page_table[b, j // index_page_size] * index_page_size + j % index_page_size
        #   去寻址 —— 展开后这个式子的结果正好是该位置在 c1/c2 index-K 池里的 slot。
        elif compress_ratio in (1, 2):
            c_seq_lens = (
                core_attn_metadata.c1_topk_lengths_clamp1
                if compress_ratio == 1
                else core_attn_metadata.c2_topk_lengths_clamp1
            )
            # The low-ratio indexer-K pool pages at 64 slots, not page_size //
            # ratio, so the kernel needs a block table at that granularity.
            index_page_size = self.token_to_kv_pool.get_index_k_page_size(
                compress_ratio
            )
            page_table = expand_index_page_table(
                page_table,
                full_page_size=self.page_size,
                compress_ratio=compress_ratio,
                index_page_size=index_page_size,
            )
        else:
            raise ValueError(f"Unsupported indexer {compress_ratio = }")
        # 打包成 PagedIndexerMetadata。三个字段值得注意：
        #   · compressed_page_size：ratio 4 是 page_size//4；V4.1 是 indexer-K 的 64
        #   · use_topk_v2：HCU 恒 False（dsa_topk_backend 写明 "topk_v2 has no HCU
        #     kernel"），所以 HCU 永远走 paged transform，不会走 v2 的按行路由计划
        #   · force_deep_gemm_metadata：SM120 的 FP4 kernel 用 split_kv=128，
        #     而通用 JIT 规划器按 256 编码，需要强制改规划
        return PagedIndexerMetadata(
            page_size=self.page_size,
            compressed_page_size=index_page_size or self.page_size // compress_ratio,
            page_table=page_table,
            compressed_seq_lens=c_seq_lens,
            use_topk_v2=self.dsa_topk_backend.should_use_topk_v2() and not _is_xpu,
            # The SM120 FP4 kernel schedules split_kv=128, while the generic
            # JIT metadata planner encodes split_kv=256.
            force_deep_gemm_metadata=(
                self.enable_deepseek_v4_fp4_indexer and get_platform().is_sm120
            ),
            use_prefill_cuda_graph=use_prefill_cuda_graph,
            compress_ratio=compress_ratio,
            rows_per_request=rows_per_request,
        )

    def init_forward_metadata_decode(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
    ) -> Union[DSV4Metadata, DSV4RawDecodeMetadata]:
        assert (
            req_pool_indices.shape[0] == seq_lens.shape[0] == out_cache_loc.shape[0]
        ), f"{req_pool_indices.shape=} {seq_lens.shape=} {out_cache_loc.shape=}"

        return DSV4RawDecodeMetadata(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
        )

    def init_forward_metadata_prefill(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: List[int],
        out_cache_loc: torch.Tensor,
        num_tokens: int,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: List[int],
        extend_start_loc: Optional[torch.Tensor] = None,
        need_compress: bool = True,
        use_prefill_cuda_graph: bool = False,
        online_c128_state_slot_offset: int = 0,
        dspark_block_size: Optional[int] = None,
        forward_batch: Optional[ForwardBatch] = None,
        swa_replay_start: Optional[torch.Tensor] = None,
        cp_metadata: Optional[InterleaveContextParallelMetadata] = None,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> DSV4Metadata:
        # ==================================================================
        # init_forward_metadata_prefill —— 一次 prefill 的"注意力契约"
        #
        # 产出 DSV4Metadata，之后整个层循环都读它。要点：
        #   ① padded_num_tokens：含 CP / 执行 padding 的物理行数
        #        → 决定后续所有 buffer 的形状，KV 写入按它算
        #   ② num_write_tokens：压缩器"写全局状态"的行数
        #        → BCG 回放时用 captured out_cache_loc 长度，而不是实时行数
        #   ③ expand_prefill_casually：把每请求长度展开成
        #        "每个 token 的 seq_len / req_idx"（causal 展开）
        #   ④ make_core_attn_metadata：page table、SWA 窗口元数据、indexer 需求
        #   ⑤ 若开了 decoder bounded replay：额外产 late_layer_tail
        #        （只含每请求最后 SWA_WINDOW 行的子批，见 _build_late_layer_tail_metadata）
        #
        # 与三个机制的接口：
        #   · CP     ：cp_active / cp_metadata 决定 padding 与行归属
        #   · LayerSplit：不在这里，LS 只改 KV 池的 buffer 布局；
        #                 但 LS 要求 forward_batch 传进来以构造 CP 尾段布局
        #   · DSpark ：dspark_block_size / dspark_swa_buffers 参与元数据
        # ==================================================================
        # 【块 1】padded_num_tokens = 这份元数据缓冲要建多少行。
        #   它决定了后面 expand_prefill_casually / make_core_attn_metadata
        #   建出来的表的长度，也就是 apply_cp_reindex 切片【之前】的长度。
        #
        #   三种情形，取法不同：
        #
        #   ① 非 CP（HCU 的 legacy round-robin 在这里也走这条：init 阶段
        #      is_cp_active() 恒为 False）
        #         = out_cache_loc.shape[0] = 本批【全部】query 行（未切分）
        #         之后在 ForCausalLM 块 B 里用 apply_cp_reindex() 按步长切 1/8
        #
        #   ② 策略 CP（CUDA，is_cp_active 为真）
        #         = sum(per_rank_actual_token) = 各 rank 真实 token 数之和
        #           = 全局 token 数（各 rank 正好把 token 分完，不重复不遗漏）
        #
        #   ③ 尾段路径（显式传 cp_metadata，见 _build_late_layer_tail_metadata）
        #         = sum(per_rank_actual_token) = cp_size × max_local
        #           注意这里每 rank 报的是【补齐后】的行数（含私有空白行），
        #           所以比真实行数多 Σpad。例：total=165、max_local=21、cp=8
        #           → 8×21 = 168（165 真 + 3 空）
        #
        #   为什么 CP 下不能直接用本 rank 的 out_cache_loc 长度？
        #     因为这时表是先按"全局/打包空间"建好、再切给本 rank 的：
        #     尾段的 local_index 会引用到 [0, cp_size*max_local) 里的编号，
        #     缓冲若按本 rank 的行数（21）建，索引立刻越界。
        #
        # ★ HCU 上到底会不会进下面那个 if？—— 只有一处会进。
        #   判据是 cp_active = (cp_metadata 显式传入) or is_cp_active(forward_batch)，
        #   而 is_cp_active() 在 HCU 上恒为 False（enable_cp_v2() 对 HCU 返回 False），
        #   所以 HCU 只能靠"显式传 cp_metadata"进入。逐个调用点看：
        #
        #     调用点                                    传 cp_metadata  HCU 上 cp_active
        #     ─────────────────────────────────────────────────────────────────────
        #     _build_forward_metadata（主 prefill）        否            False
        #        → padded = out_cache_loc 长度（整批行）
        #        → 切分在稍后的 ForCausalLM 块 B 里由 apply_cp_reindex 完成
        #     _build_late_layer_tail_metadata 第 1 次      否            False
        #        （runner 阶段，legacy_cp=False → cp_tail=None）
        #        → padded = 尾行数（本例 165）
        #     _build_late_layer_tail_metadata 第 2 次      是            True ★
        #        （convert_late_layer_tail_to_hcu_cp，legacy_cp=True）
        #        → padded = cp_size × max_local（本例 168 = 165 + 3 空）
        #     DSpark draft block 元数据                    否            False
        #
        #   也就是说：HCU 的**主 prefill 不走这里**，但**尾段转换那一次会走**，
        #   这正是下面这句英文注释的意思。
        padded_num_tokens = out_cache_loc.shape[0]
        # An explicit layout (decoder SWA tail) is CP too: HCU's legacy prefill CP
        # never reports is_cp_active.
        cp_active = cp_metadata is not None or (
            forward_batch is not None and is_cp_active(forward_batch)
        )
        if cp_active:
            # 只有"策略 CP"这条会用到 forward_batch 兜底（cp_metadata 为 None
            # 但 is_cp_active 为真）；HCU 永远从上面显式拿到 cp_metadata。
            if cp_metadata is None:
                cp_metadata = forward_batch.attn_cp_metadata
            assert cp_metadata is not None
            padded_num_tokens = sum(cp_metadata.per_rank_actual_token)
        # Execution padding also applies when a short HCU batch cannot use CP.
        # 【块 2】把尾段的窗口下界（swa_replay_start）补齐到 padded 长度。
        #   bounded replay 只给"尾行"算下界，物理 padding 行没有值；
        #   补齐后 kernel 才能按统一形状索引。
        if (
            swa_replay_start is not None
            and swa_replay_start.shape[0] < padded_num_tokens
        ):
            swa_replay_start = torch.nn.functional.pad(
                swa_replay_start,
                (0, padded_num_tokens - swa_replay_start.shape[0]),
            )

        # BCG replay restores the captured out_cache_loc length, so the global
        # (compressor write) fields must be sized by it rather than the live rows.
        # 【块 3】压缩器"写全局状态"的行数。
        #   图捕获时用 captured out_cache_loc 的长度而不是实时行数，
        #   否则回放时写入范围会与捕获时不一致。
        num_write_tokens = (
            out_cache_loc.shape[0] if use_prefill_cuda_graph else num_tokens
        )

        seq_lens_casual, req_pool_indices_repeated = self.expand_prefill_casually(
            num_tokens=num_tokens,
            seq_lens=seq_lens_cpu,
            extend_seq_lens=extend_seq_lens_cpu,
            req_pool_indices=req_pool_indices,
            padded_num_tokens=padded_num_tokens,
            seq_lens_tensor=seq_lens,
            extend_seq_lens_tensor=extend_seq_lens,
            extend_start_loc=extend_start_loc,
        )
        # 【块 4】核心注意力元数据：page table、每 token 的 seq_len / req 索引、
        #   SWA 窗口元数据。★ 这是"每个 token 该读哪些 KV"的唯一来源，
        #   后续所有读路径（含 LayerSplit 的选页）都以它为输入。
        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            out_loc=out_cache_loc,
            need_compress=need_compress,
            is_prefill=True,
            dspark_block_size=dspark_block_size,
            dspark_swa_buffers=dspark_swa_buffers,
            num_tokens=num_write_tokens if cp_active else None,
            window_num_tokens=num_tokens,
            swa_replay_start=swa_replay_start,
            num_groups=len(extend_seq_lens_cpu),
        )
        # 【块 5】CP 专属修正：把元数据改成"本 rank 视角"（行数、窗口、
        #   收集/重排索引）。legacy CP 与策略 CP 的元数据结构不同，这里只做公共部分。
        if cp_active:
            core_attn_metadata.apply_cp_reindex(
                num_tokens=num_write_tokens, local_index=cp_metadata.local_index
            )
            core_attn_metadata.init_flashmla_related(is_prefill=True)
        # 【块 6】indexer 元数据：只在需要压缩（need_compress）时构造，
        #   描述本 chunk 的 indexer 查询行与候选块。V4.1 的 top-k 选页依赖它。
        indexer_metadata = (
            self.init_forward_metadata_indexer(
                core_attn_metadata,
                use_prefill_cuda_graph=use_prefill_cuda_graph,
            )
            if need_compress and self.has_c4
            else None
        )
        if not need_compress:
            create = _create_dummy_paged_compress_data
        else:

            def create(compress_ratio: Literal[4, 128]):
                # Online c128's planner cannot be created in prefill cuda-graph
                # mode, so it keeps the online path.
                use_graph_plan = use_prefill_cuda_graph and not (
                    compress_ratio == 128 and envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
                )
                if use_graph_plan:
                    return create_paged_compressor_data(
                        compress_ratio=compress_ratio,
                        is_prefill=True,
                        token_to_kv_pool=self.token_to_kv_pool,
                        req_to_token=self.req_to_token,
                        req_pool_indices=req_pool_indices,
                        seq_lens=seq_lens,
                        seq_lens_cpu=None,
                        extend_lens=extend_seq_lens,
                        extend_lens_cpu=None,
                        use_prefill_cuda_graph=True,
                        num_q_tokens=out_cache_loc.shape[0],
                        online_state_slot_offset=online_c128_state_slot_offset,
                    )
                return create_paged_compressor_data(
                    compress_ratio=compress_ratio,
                    is_prefill=True,
                    token_to_kv_pool=self.token_to_kv_pool,
                    req_to_token=self.req_to_token,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_lens=extend_seq_lens,
                    extend_lens_cpu=extend_seq_lens_cpu,
                    use_prefill_cuda_graph=use_graph_plan,
                    online_state_slot_offset=online_c128_state_slot_offset,
                )

        # 【块 7】打包成 DSV4Metadata，交给整个层循环复用。
        #   之后每层只读这份元数据，不再重算 page table。
        metadata = DSV4Metadata(
            core_attn_metadata,
            indexer_metadata,
            c4_compress_metadata=create(compress_ratio=4) if self.has_c4 else None,
            c128_compress_metadata=(
                create(compress_ratio=128) if self.has_c128 else None
            ),
        )
        # 【块 8】图捕获路径的额外准备：把 indexer 的 page table 按压缩比展开、
        #   按固定 chunk 切行，保证图形状在整个捕获期内不变。
        if use_prefill_cuda_graph and self.low_ratio_prefill_graph:
            low = core_attn_metadata.low_ratios
            metadata.c1_indexer_metadata = (
                self._low_ratio_prefill_indexer_metadata(core_attn_metadata, 1)
                if 1 in low
                else None
            )
            metadata.c2_indexer_metadata = (
                self._low_ratio_prefill_indexer_metadata(core_attn_metadata, 2)
                if 2 in low
                else None
            )
            metadata.low_ratio_req_indices = req_pool_indices_repeated.to(torch.int64)
            metadata.low_ratio_pos_i64 = core_attn_metadata.positions_casual.to(
                torch.int64
            )
        return metadata

    def _low_ratio_prefill_indexer_metadata(
        self, core: DSV4AttnMetadata, compress_ratio: int
    ) -> PagedIndexerMetadata:
        num_pages = core.page_table.shape[1]
        max_seq_len = _prefill_graph_max_seq_len()
        if max_seq_len is not None:
            num_pages = min(max_seq_len // self.page_size, num_pages)
        index_page_size = self.token_to_kv_pool.get_index_k_page_size(compress_ratio)
        page_table = expand_index_page_table(
            core.page_table[:, :num_pages],
            full_page_size=self.page_size,
            compress_ratio=compress_ratio,
            index_page_size=index_page_size,
        )
        # Unclamped: a token with no completed group scores nothing, as in eager.
        c_seq_lens = (core.seq_lens_casual // compress_ratio).to(torch.int32)
        row_chunk = _PREFILL_GRAPH_INDEXER_ROW_CHUNK
        return PagedIndexerMetadata(
            page_size=self.page_size,
            compressed_page_size=index_page_size,
            page_table=page_table,
            compressed_seq_lens=c_seq_lens,
            use_topk_v2=False,
            use_prefill_cuda_graph=True,
            compress_ratio=compress_ratio,
            row_chunk=row_chunk if row_chunk < c_seq_lens.shape[0] else 0,
        )

    @property
    def low_ratio_prefill_graph(self) -> bool:
        return bool(self.low_ratios) and has_dense_fp4_indexer() and is_sm100_or_newer()

    def can_run_prefill_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        max_seq_len = _prefill_graph_max_seq_len()
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if max_seq_len is None or seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            return True
        return int(seq_lens_cpu.max().item()) <= max_seq_len

    def convert_late_layer_tail_to_hcu_cp(self, forward_batch: ForwardBatch) -> None:
        """Rebuild the tail over this rank's rows under HCU's legacy prefill CP.

        That CP splits the extend round-robin inside the model forward, after
        init_forward_metadata built the tail over the whole extend. Its split is the
        interleave layout (token t on rank t % cp_size at local row t // cp_size), so
        the tail takes the CP-v2 layout; the HCU all-gather reads its gather_index.

        ==================================================================
        ★ 为什么"有没有 MoE A2A 后端"决定了这里能不能做（不是保守判断）
        ==================================================================

        同一个 CP 切分，两种 MoE 形态下"本 rank 手里到底有哪些 token"完全不同，
        而尾段重建的全部推导都建立在"本 rank 只持有 t % cp_size == rank 的那些行"
        这个前提上。

        【a2a 存在（DeepEP / EP）】
          hcu_cp_utils.cp_round_robin_input_ids → input_ids[cp_rank::cp_size]
          → 本 rank 的 input_ids 与 hidden 等长（都是 N/cp），且行序就是
            "组内保持原序"。
          于是尾段可以按 owner_rank = token_indices % cp_size 选行、
          按 max_local 补 pad，再用 gather_index = owner*max_local + slot
          把 rank-major 的行映射回全局尾序。
          （hcu_cp_utils.py 里 all-gather 的注释也写明：
            "ranks hold uneven, padded shares, so map the rank-major rows
             straight to global tail order" —— 与这里的 gather_index 配套。）

        【a2a 不存在（TP MoE）】
          cp_round_robin_input_ids → input_ids.reshape(-1, cp_size).T.flatten()
          → 拿回来的是【全量 token 的重排】（docstring 写的是
            "rank0~7: 0,8,16,...,1,9,17,...,2,10,18,..."），不是 rank-local 子集。
          原因：TP MoE 每个 rank 要算所有 token 的专家分片，注意力段之后要把
          hidden all-gather 成全量，MoE 才能工作；input_ids 必须按 all-gather
          后的行序重排才能与之对齐。
          此时"本 rank 的尾行"不再是一个可独立寻址的集合：
            · token_indices 里的整批行号无法直接索引这份重排后的数组；
            · 各 rank 尾行数不等、需要 pad 的前提也不成立。
          所以正确做法是拒绝，而不是算出一个看似合理但错位的结果。

        【一句补充】
          在 a2a=none 下，hidden 仍被 cp_split_and_rebuild_data 切成 N/cp，
          而 input_ids 保持全量 —— 两者长度本身就不一致，说明这条组合不是
          一条自洽的路径。本函数的 NotImplementedError 拦的正是它。

        ==================================================================
        【在整个生命周期里的位置】—— 把 tail_forward_metadata 的三处赋值串起来
        ==================================================================

            __init__
                tail_forward_metadata = None            （进程级默认：没有尾段）
                        ↓
            runner: init_forward_metadata(forward_batch)   ← 每 forward 一次
                三条件同时成立才建【整批】尾段：
                  enable_decoder_swa_bounded_replay
                  and is_extend_without_speculative()
                  and not skip_late_layers
                ★ 此刻 CP 还没切分 → 行号是【整批 extend】的行号
                        ↓
            模型层 ForCausalLM.forward 的块 B（CP 切分已经判定完）
                ④ 本函数：用 legacy_cp=True 重建 → 替换成【rank-local】尾段
                ★ 只有 CP round-robin + 这批真的切了，才有必要走到这里；
                  非 CP 时 tail 保持 ② 建的那份，本函数不会被调用
                        ↓
            层循环（_forward_layers_hc_pre_from_prev）
                走到 late_layer_start 时 enter_late_layer_tail：
                    self.forward_metadata      = tail_forward_metadata
                    forward_batch.attn_cp_metadata = tail.cp_metadata
                    LayerSplit 池 reset_batch_active_pages()（尾段读的是别的行）
                        ↓
                尾段跑完 exit_late_layer_tail：还原 forward_metadata
                （tail_forward_metadata 本身保留，不清空）
                        ↓
            下一次 forward 的 init_forward_metadata → 覆盖重建，回到顶部
        ==================================================================
        """
        # 没开 bounded replay（或这一批没建尾段）→ 没有东西要转换。
        # tail_forward_metadata 是批级的：一个 forward 一份，None 表示这一批
        # 晚层不走 tail 路径（例如 decode、或 skip_late_layers 的 mid-chunk）。
        if self.tail_forward_metadata is None:
            return
        from sglang.srt.layers.moe import get_moe_a2a_backend

        # 前提校验，理由见上面 docstring 的两形态对比：
        #   a2a 存在 → input_ids 是 rank-local 子集，尾段可寻址
        #   a2a 缺失 → input_ids 是全量重排，"本 rank 的尾行"不成立
        if get_moe_a2a_backend().is_none():
            raise NotImplementedError(
                "decoder SWA bounded replay under HCU prefill CP needs an MoE A2A "
                "backend: without one the round-robin input ids are not rank-local"
            )
        # 重建并【整体替换】旧的整批版本（旧对象直接丢弃，不做原地改）。
        #
        # legacy_cp=True 是这里的要害：
        #   _build_late_layer_tail_metadata 内部只在
        #       `legacy_cp or is_cp_active(forward_batch)`
        #   成立时才走 _late_layer_tail_cp_layout（即 CP 布局）。
        #   而 HCU 的策略 CP 未启用，is_cp_active() 恒为 False；不显式传
        #   legacy_cp=True 的话，尾段会被当成"非 CP"重新建一遍，
        #   仍然按整批行号，等于白做。
        #
        # 重建后的结构（见 _late_layer_tail_cp_layout）：
        #   cp_metadata        InterleaveContextParallelMetadata
        #                      （per_rank_actual_token / max_rank_len /
        #                        per_rank_logical_token / gather_index / local_index）
        #   token_indices      (token_indices[local] - cp_rank) // cp_size
        #                      → 全局 extend 行号换算成本 rank 的局部行号
        #   positions          本 rank 尾行的位置（不足处补 0）
        #   pad_rows           max_local - 本 rank 尾行数（集合通信需等长）
        #   local_lens(_cpu)   本 rank 每请求的尾行数
        #   global_token_indices / req_global / pos_global
        #                      保留全局行号，供 DSpark 注入与压缩器使用
        self.tail_forward_metadata = self._build_late_layer_tail_metadata(
            forward_batch, legacy_cp=True
        )

    def _skips_late_layers(self, forward_batch: ForwardBatch) -> bool:
        """Whether this extend stops at the last kv_source layer.

        True when every request still has at least SWA_WINDOW prompt tokens after
        this chunk. The layers past the last kv_source layer then produce nothing a
        later step reads: their only state is SWA rows, the final chunk's tail floors
        its window at its own start, decode and the DSpark draft (pure SWA of the
        same width) reach back SWA_WINDOW positions, and the token sampled for an
        unfinished chunk is dropped. Results match running the tail. The prefill
        graph and DP attention, which would need every rank to run the same layers,
        are already rejected with bounded replay (deepseek_v4_hook).
        """
        if not self.skip_mid_chunk_decoder:
            return False
        if forward_batch.forward_mode != ForwardMode.EXTEND:
            return False
        orig_lens = forward_batch.orig_seq_lens_cpu
        extend_lens = forward_batch.extend_seq_lens_cpu
        seq_lens = forward_batch.seq_lens_cpu
        if not orig_lens or extend_lens is None or seq_lens is None:
            return False
        if not len(orig_lens) == len(extend_lens) == seq_lens.shape[0]:
            return False
        return all(
            orig - seq >= SWA_WINDOW for orig, seq in zip(orig_lens, seq_lens.tolist())
        )

    def _build_late_layer_tail_metadata(
        self, forward_batch: ForwardBatch, legacy_cp: bool = False
    ) -> DSV4Metadata:
        """构造 decoder bounded replay 的"尾段子批"元数据。

        正常 prefill 的批 = 所有 token；晚层（late_layer_start 之后）只需要每请求
        最后 SWA_WINDOW(128) 个 token，于是这里为晚层单独造一份完整的前置元数据。

        ==================================================================
        ★ 每个 forward 最多被调用【两次】，第二次是覆盖第一次
        ==================================================================
          ① init_forward_metadata（runner，进模型之前）
               条件：开了 bounded replay
                     and forward_mode.is_extend_without_speculative()
                     and not skip_late_layers
               参数：legacy_cp 缺省 False（cp_tail=None）
               产物：【整批】尾段——此刻 CP 还没切分，行号是整批 extend 的行号

          ② convert_late_layer_tail_to_hcu_cp（模型层 ForCausalLM 块 B）
               条件：① 已产出 tail_forward_metadata
                     and 是 round-robin 切法
                     and can_dsa_cp_split(...) 判定这批真的切了
               参数：legacy_cp=True
               产物：【rank-local】尾段，直接替换 ① 的对象（旧对象丢弃）

          所以同一次 forward 里：
            · 没开 replay / 不是 prefill / mid-chunk → 0 次，tail_forward_metadata 为 None
            · 开了 replay 但 CP 没切（短批回退）  → 1 次，保持整批语义（本 rank 拥有全部行）
            · 开了 replay 且 CP 真的切了           → 2 次，第二次覆盖第一次
          这也是为什么本函数要有 legacy_cp 参数：① 时 is_cp_active() 为 False，
          必须由 ② 显式告诉它"这批已经是 rank-local 了"。
        ==================================================================

        ------------------------------------------------------------------
        Q1. 产物是"针对 batch"还是"针对 request"？
        ------------------------------------------------------------------
        两种粒度都有，且分工明确——这正是容易被误读的地方：

          批级唯一：对象本身（一个 DSV4Metadata），每次 forward 建一份；
                    对象里的 core_attn_metadata / indexer 元数据也都是批级容器。

          每请求（长度 = batch_size）：
            extend_seq_lens / extend_seq_lens_cpu   本批每请求的【尾长】
                                                    = min(SWA_WINDOW, extend_len)
            local_lens / local_lens_cpu             CP 时：本 rank 每请求的尾行数
            （输入侧的 seq_lens / extend_seq_lens_cpu 同样是每请求一个数）

          每行（长度 = Σ尾长，按请求分组、组内保原序）：
            token_indices       尾行在【原 extend】里的行号
            positions           这些行的【绝对位置】—— 0-based，含历史 prefix，
                                即"该 token 在整个序列里排第几"，不是 0..尾长-1
            swa_replay_start    每行 SWA 窗口下界（floor）
            out_cache_loc       尾行的 KV 写入位置
            low_ratio_req_indices / low_ratio_pos_i64
                                每行的请求号与位置（压缩器/indexer 用）
            req_global / pos_global / global_token_indices（CP 时）

          ★ 先明确「一行」是什么：**一行 = 一个 token**。
            hidden 是 [tokens, hc_mult, hidden]，positions 是 [tokens]，
            KV 池里每个 token 占一个 slot —— 所以"对 token 做选择"这件事，
            在所有张量上都是"取哪些行"。这组数组就是"被选中的那些行"的清单。

          ★ "按请求分组、组内保原序"说的是这个一维数组的排布：

              [ 请求0 的尾行 | 请求1 的尾行 | 请求2 的尾行 | ... ]
                每组内按 token 位置递增

            例：extend = [1000, 200, 50]，SWA_WINDOW = 128
                tail_lens = [128, 128, 50]           Σ = 306
                行号      0..127   128..255   256..305
                内容（token_indices，即原 extend 里的行号）：
                  请求0 → 872..999     （1000-128 起的 128 行）
                  请求1 → 1072..1199   （1200-128 起的 128 行）
                  请求2 → 1200..1249   （1250-50  起的 50 行）

            之所以是"拼接"而不是"二维 [bs, 128] 矩阵"：
              · 各请求尾长不等（50 vs 128），补成矩形会产生无效行，
                kernel 还得为它们额外做掩码；
              · 拼接后的总行数正好是真正要算的行数，不浪费；
              · 这正是 attention 输入的形态：一个 packed 的 token 序列，
                请求边界由"每请求长度"（extend_seq_lens）表达，
                与 cu_seqlens / seq_lens_casual 是同一套做法。

          ★ 组内保原序的作用（不是随意约定）：
            · 单请求时整段是连续的 → 可以用切片（view）代替 gather
              （contiguous_start 快路径）；
            · CP 下局部行号 (t - cp_rank) // cp_size 才成立；
            · 尾段 all-gather 的 gather_index 才等于
              owner_rank * max_local + 组内槽位。

        为什么必须"批级对象 + ragged 行"而不能"每请求一个对象"？
          attention kernel / 集合通信 / 图捕获都按【一个批一次调用】设计，
          批级对象是它们唯一的输入；per-request 的信息用"长度数组 + 拼接行"
          表达，跟 seq_lens vs seq_lens_casual 是同一套约定。

        ------------------------------------------------------------------
        Q2. 怎么算出来的？
        ------------------------------------------------------------------
          ① late_layer_tail_layout(extend_lens_cpu, seq_lens_cpu, SWA_WINDOW)
               每请求尾长 = min(128, extend_len)
               行分组：repeat_interleave(arange(bs), tail_lens) → 每行属于哪个请求
               行内偏移：arange(total) - (cumsum(tail_lens) - tail_lens)[req]
               尾行行号：(cumsum(extend_lens) - tail_lens)[req] + 行内偏移
               floor   ：(seq_lens - tail_lens)[req]   ← 窗口下界锁在尾段起点
          ② 用 tail_lens 当 extend 长度，递归调用 init_forward_metadata_prefill
             → 得到一份"整批都是尾行"的完整 prefill 元数据（page_table、SWA
               窗口、indexer 等全部按尾行重建）
          ③ 把 tail 专属的字段挂回去：swa_out_cache_loc、low_ratio_*、
             LateLayerTail（含 CP 布局）

        ------------------------------------------------------------------
        Q3. 前缀匹配是 page 粒度，向前扣 128 个 token 会破坏这一点吗？
        ------------------------------------------------------------------
        不会。关键是**顺序**：先减 128、再页对齐，两步都作用在 key 上，
        不会互相破坏：

          ① _req_radix_key 先设上限（只改 limit 字段，不复制 token）
                 limit = len(token_ids) - reprefill_tail
             RadixKey.__len__ = min(limit, len(token_ids)) → 有效长度变短。
          ② match_prefix 再做页对齐（radix_cache.py）
                 key = key.page_aligned(self.page_size)
                 aligned_len = len(self) // page_size * page_size
             对齐作用在【已经减过的】长度上 → 结果仍是 page_size 的整数倍。
          ③ match_at 的返回值同样向下取整到 page_size；
             trie 的 child_key 也是按 page_size 个 token 建键，
             所以树里节点的边界天生就是页对齐的。

        于是（记 r = L mod page_size）：
             命中长度   = floor((L - 128) / page_size) * page_size
             重算 token = L - 命中长度
                        = 128 + ((L - 128) mod page_size)
                        = r        (r >= 128)
                          r + page_size   (r < 128)
             取值范围 [128, 128 + page_size)

        ★ 所以扣 128 之后重算量是 128..383（page_size=256），
          比 128 最多多出 page_size-1 = 255 个 token —— 用户的直觉是对的。

        ★ 换个基准看更清楚：**不开这个 hold-back 时，页对齐本身就已经让
          L mod page_size 个 token 无法命中**（key 是对齐过的）。所以 hold-back
          相对无 hold-back 的额外代价只有两种情形：
             r >= 128 → 完全没多算（重算仍是 r）
             r <  128 → 恰好多算一整页（page_size）
          也就是说它不会"多算一点点"，要么 0、要么一整页。

        ★ 这个顺序（先减 128、再对齐）是**最优**的：约束是"命中长度必须是
          page_size 的倍数、且 <= L-128"，满足它的最大值正是
          floor((L-128)/page_size)*page_size。任何别的顺序都更差，例如：
            · 先对齐再减 128 → (floor(L/ps)-1)*ps → 重算 256..511
            · 把 hold-back 设成一整页（ps）→ 重算 256..511

        补充：radix 的 page_size 就是 KV 池的 page_size（CacheInitParams.page_size），
        所以命中长度天然是整页的，分配时不需要处理"半页共享前缀"。
        例外是 chunked prefill 的续块：那时 prefix_len 来自 seq_len - extend_len，
        不经过 radix 匹配，可以非对齐 —— 所以 alloc_extend 仍需支持半页续写。

        正确性后果（upstream #41303 的由来）：
          晚层的 SWA KV 只有尾行被写。若前缀被别的请求复用、且复用边界不在
          某次 extend 的尾段上，那些位置的行就从未写过 —— 于是
          swa_reprefill_tail_tokens() 要把匹配末尾 128 token 退回重算。

        CP 交互：cp_tail 是"按本 rank 切分"后的尾段布局，供尾段自己的
          all-gather 使用（legacy CP 由 convert_late_layer_tail_to_hcu_cp 触发）。
        """
        # Each request contributes only its last SWA_WINDOW extend tokens, with the
        # window floored at the tail start: window KV before it is never written here.
        # 【输入】两个每请求的 CPU 长度表：本批每请求 extend 了多少 token、
        #   以及它的历史总长（seq_len）。尾长与 floor 都由这两者推出。
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        seq_lens_cpu = forward_batch.seq_lens_cpu
        assert extend_lens_cpu is not None and seq_lens_cpu is not None
        device = forward_batch.out_cache_loc.device
        # 【Q2 ①】纯 CPU 长度表 → 三个每行/每请求量（不碰 GPU 数据）：
        #   tail_lens_cpu      list[int]  len = bs      每请求：min(SWA_WINDOW, extend_len)
        #   token_indices      int64      (Σ尾长,)      每行：尾行在【原 extend】里的行号
        #                                               （按请求分组、组内保原序）
        #   swa_replay_start   int32      (Σ尾长,)      每行：窗口下界 floor = seq_len - tail_len
        #                      ★ floor 锁在尾段起点，保证晚层不会去读尾段之前、
        #                        本次没写过的 SWA 行（这是正确性的关键）
        #
        #   形状要点：两个张量的第 0 维都是 Σ尾长 —— 不是 bs，也不是 bs×128。
        #   例：extend_lens=[200, 50]，SWA_WINDOW=128
        #         tail_lens_cpu   = [128, 50]              （len=2）
        #         token_indices   = (178,) int64  [72..199, 200..249]
        #         swa_replay_start= (178,) int32  [5072]*128 + [0]*50
        #   其中请求1 的 token_indices 从 200 起（批内行号，紧跟请求0 的 200 行），
        #   而 floor=0 是它自己的绝对位置 —— 两者不在同一坐标系，不能互相索引。
        token_indices, tail_lens_cpu, swa_replay_start = late_layer_tail_layout(
            extend_lens_cpu=extend_lens_cpu,
            seq_lens_cpu=seq_lens_cpu.tolist(),
            tail_len=SWA_WINDOW,
            device=device,
        )
        # 单请求快路径：批里只有一个请求时，尾行就是 extend 的最后 n 行，可以直接
        # 切片（view）；多请求时必须按 token_indices gather。
        # 这个值会一路传到 _tail_rows，决定走哪条路。
        contiguous_start = (
            extend_lens_cpu[0] - tail_lens_cpu[0] if len(extend_lens_cpu) == 1 else None
        )
        # 取尾行的 KV 写入位置 —— 只写这些行。
        # 这正是晚层 SWA 只有尾行被写的来源，也是 swa_reprefill_tail_tokens()
        # 必须把匹配末尾退回重算的原因。
        out_cache_loc = _tail_rows(
            forward_batch.out_cache_loc,
            token_indices=token_indices,
            contiguous_start=contiguous_start,
        )
        # 每请求尾长搬到设备端：既当 extend_seq_lens 传给元数据构造，
        # 也要用于 repeat_interleave 展开成每行。
        tail_lens = torch.tensor(tail_lens_cpu, dtype=torch.int32, device=device)
        # CP 布局（可选）。cp active 有两种判据：
        #   legacy_cp=True  → HCU：本函数在 CP 切分之后被显式调用
        #   is_cp_active()  → 策略 CP：runner 已经切过
        # 返回 None 表示走非 CP 分支（整批行号语义）。
        cp_tail = (
            self._late_layer_tail_cp_layout(forward_batch, token_indices, tail_lens)
            if legacy_cp or is_cp_active(forward_batch)
            else None
        )

        # 【Q2 ②】关键一步：给尾段【重新造一份完整元数据】。
        #
        # ── 先说要解决什么问题 ─────────────────────────────────────
        #   attention kernel 不认识"请求"，它只认识"一批行"，每行都要问：
        #       · 我该读哪些 KV 页？      → page_table（每行一行）
        #       · 我的因果长度/位置多少？  → seq_lens_casual / positions
        #       · 我的 SWA 窗口从哪开始？  → 窗口元数据（带 floor）
        #       · 我写 KV 写到哪？        → *_out_loc
        #   这套东西每个 forward 由 runner 的 init_forward_metadata 按【整批】
        #   造一次。但晚层要跑的行只是"每请求最后 128 行"，行集合变小了：
        #   整批元数据的行数是几千，晚层的 x 只有 165 行 —— 直接拿来用会
        #   行数不匹配、读到非尾行的页、KV 写到错误槽位。
        #
        # ── 再讲这一步的"技巧" ───────────────────────────────────
        #   这个构造函数本质是纯函数：
        #       (seq_lens, extend_lens, out_cache_loc, ...) → 元数据
        #   所以不需要为尾段另写一套逻辑，只要【换一套长度参数】再调一次：
        #
        #       extend_seq_lens   = tail_lens          改成尾长
        #       extend_start_loc  = cumsum(tail)-tail  尾段自己的前缀和
        #       num_tokens        = Σ tail_lens        行数变小
        #       out_cache_loc     已经是尾行子集（上层用 _tail_rows 取好）
        #       seq_lens          仍然传【完整】seq_len ← 这点最容易疑惑
        #
        #   为什么 seq_lens 要传完整的？因为因果长度是"从 seq_len 往回数 tail 个"：
        #       尾段第 k 行的因果长度 = seq_len - tail_len + k + 1
        #   于是这一批的"前缀长度"自然等于 seq_len - tail_len，
        #   正好等于窗口下界 floor —— 晚层就只会在尾段内部做注意力，
        #   不会去读尾段之前那些本次没写过的 SWA 行。
        #
        # ── 产出 ──────────────────────────────────────────────────
        #   尾段自己的 page_table / 因果长度与位置 / SWA 窗口（带 floor）/
        #   只覆盖尾行的写入落点 / （适用时）indexer 元数据。
        #   晚层拿着这份元数据跑 165 行，就和"单独 prefill 这 165 行"等价。
        metadata = self.init_forward_metadata_prefill(
            max_seq_len=int(seq_lens_cpu.max().item()),
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens.to(torch.int32),
            seq_lens_cpu=seq_lens_cpu.tolist(),
            out_cache_loc=out_cache_loc,
            num_tokens=sum(tail_lens_cpu),
            extend_seq_lens=tail_lens,
            extend_seq_lens_cpu=tail_lens_cpu,
            extend_start_loc=torch.cumsum(tail_lens, dim=0) - tail_lens,
            swa_replay_start=swa_replay_start,
            forward_batch=forward_batch if cp_tail is not None else None,
            cp_metadata=cp_tail["cp_metadata"] if cp_tail is not None else None,
        )
        # 尾段的 SWA 写落点。三种形态，按"池的地址空间"区分：
        #
        #   ① request_window 模式（encoder SWA replay）
        #        layout.write_loc —— 已经是"请求私有环形缓冲"的行号，
        #        不在 full 池的 slot 空间里，所以不用翻译。
        #
        #   ② 常规（本函数绝大多数情况）
        #        translate_loc_from_full_to_swa(out_cache_loc)
        #        = 查表 full_to_swa_index_mapping[full_slot]
        #        （表由 SWA 分配器在分配/释放时维护，末尾有 -1 哨兵）
        #
        #   ③ 注意这里传的 out_cache_loc 是【尾行子集】（上面刚用 _tail_rows 取过），
        #      不是整批的 forward_batch.out_cache_loc —— 晚层只写这些行。
        swa_out_cache_loc = (
            metadata.core_attn_metadata.request_window_layout.write_loc
            if self.token_to_kv_pool.request_window is not None
            else self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
                torch.int32
            )
        )
        metadata.core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
        # 把每请求的 req_pool_indices 展开成每行（长度 = Σ尾长）。
        # 压缩器与 indexer 都按行访问请求级状态，所以要这份行级展开。
        metadata.low_ratio_req_indices = torch.repeat_interleave(
            forward_batch.req_pool_indices.to(torch.int64), tail_lens.to(torch.int64)
        )
        positions = _tail_rows(
            forward_batch.positions,
            token_indices=token_indices,
            contiguous_start=contiguous_start,
        )
        metadata.low_ratio_pos_i64 = positions.to(torch.int64)
        # 两种尾段形态。**核心只差一件事：token_indices 用哪套坐标系**，
        # 其余差异都是这件事的连带结果（下表 A = 非 CP，B = CP）。
        #
        #   字段                  A 非 CP                      B CP
        #   ─────────────────────────────────────────────────────────────────────
        #   token_indices        整批 extend 行号             本 rank 的【局部】行号
        #                        (Σ尾长,) 例 72..236         (counts[cp_rank],) 例 9..29
        #                        用来切本 rank 的 hidden      同为切 hidden，但行集已变
        #   positions            绝对位置                    本 rank 行位置，
        #                        (Σ尾长,)                    (max_local,) 【补 0 到 max_local】
        #   contiguous_start     bs==1 时有值（切片快路径）  恒 None（行 [r,r+8,…] 不连续）
        #   pad_rows             0                           max_local - counts[cp_rank]
        #   cp_metadata          None                        InterleaveContextParallelMetadata
        #   local_lens(_cpu)     None                        本 rank 每请求尾行数
        #   req_global/pos_global None                       全局行级请求号/位置（压缩器用）
        #   global_token_indices None                        整批 extend 行号（DSpark 注入用）
        #   ─────────────────────────────────────────────────────────────────────
        #   两边相同的：extend_seq_lens(_cpu)（每请求尾长，全局语义不变）。
        #
        # ★ 为什么 B 要保留 global_*：晚层真正"算"用局部行号，但两处下游需要全局视角：
        #     · 压缩器按【全局 token 顺序】写压缩状态 → req_global / pos_global
        #     · DSpark 注入按【全局 extend 索引】取行 → global_token_indices
        #   用局部行号会写到别的请求的位置上。
        #
        # ★ 为什么 A 的 positions 不补零而 B 要补：A 的行数就是真实行数（Σ尾长），
        #   没有 pad；B 的行数被补齐到 max_local（集合通信要等长），
        #   pad 行的位置只能填 0（不会被任何 query 读到）。
        if cp_tail is None:
            # Without CP, tail rows index the full extend on this rank.
            metadata.late_layer_tail = LateLayerTail(
                token_indices=token_indices,
                positions=positions,
                extend_seq_lens=tail_lens,
                extend_seq_lens_cpu=tail_lens_cpu,
                swa_out_cache_loc=swa_out_cache_loc,
                contiguous_start=contiguous_start,
            )
        else:
            # With CP, select from this rank's extend and pad for collectives.
            metadata.late_layer_tail = LateLayerTail(
                token_indices=cp_tail["local_token_indices"],
                positions=cp_tail["local_positions"],
                extend_seq_lens=tail_lens,
                extend_seq_lens_cpu=tail_lens_cpu,
                swa_out_cache_loc=swa_out_cache_loc,
                pad_rows=cp_tail["pad_rows"],
                cp_metadata=cp_tail["cp_metadata"],
                local_lens_cpu=cp_tail["local_lens_cpu"],
                local_lens=cp_tail["local_lens"],
                req_global=metadata.low_ratio_req_indices,
                pos_global=metadata.low_ratio_pos_i64,
                global_token_indices=token_indices,
            )
        return metadata

    def _late_layer_tail_cp_layout(
        self,
        forward_batch: ForwardBatch,
        token_indices: torch.Tensor,
        tail_lens: torch.Tensor,
    ) -> dict:
        """解决什么问题：**分活分不匀，但收工时要交出同样多**。

        用发牌来想这件事。

        【背景】晚层要算的是一批"尾行"（每请求最后 128 个 token），
        一共 total 行，排成一张清单：

            清单:  [行0][行1][行2] ... [行 total-1]

        【矛盾】CP 的 8 个 rank 要按 i % 8 把这张清单分掉，各算各的，
        算完再用 all-gather 收回来。而 all-gather 有个硬要求：
        **8 个人必须交出同样张数**，否则集合通信对不齐。

        可是 50 行分给 8 个人，不可能人人一样：

            0号 7 行、1号 7 行、2~7号 各 6 行      ← 有人少一行

        于是本函数就干三件事：

        ┌─ ① 分活 ─────────────────────────────────────────────┐
        │ 行的 extend 行号 v 归 v % 8 号。本 rank 只拿自己那几行。│
        └──────────────────────────────────────────────────────┘
        ┌─ ② 补齐 ─────────────────────────────────────────────┐
        │ 只有 6 行的人补 1 行【空白行】，凑到 7 行。          │
        │ 空白行没有任何 query 会读到，纯粹为了形状一样。      │
        └──────────────────────────────────────────────────────┘
        ┌─ ③ 还原 ─────────────────────────────────────────────┐
        │ 收回来的结果按"人"排：                               │
        │     [0号的7行][1号的7行][2号的7行]...[7号的7行]      │
        │ 但我们要的是原来的顺序 行0 行1 行2 ...               │
        │ 所以要一张对照表：第 i 行收回来后站在第几个位置。    │
        └──────────────────────────────────────────────────────┘

        对应三个产物：
            local_index    "本 rank 拿走哪几行"（含空白行的占位号）
            pad_rows       "补几行"
            gather_index   "第 i 行 → 收回来后的第几个位置"

        ==================================================================
        两个缓冲区（别混！长度都是 cp_size*max_local，但排法完全不同）
        ==================================================================

        ▌缓冲区 A：元数据缓冲（local_index 指这里）
        它是 init_forward_metadata_prefill 按 padded_num_tokens 建的，
        长度 = cp_size*max_local = 56。前 total 行是真实数据，后面是执行 padding：

            下标   0    1    2   ...  49   │  50   51   52   53   54   55
                  ┌────── 真实尾行 ───────┐ ┌────── 执行 padding ──────┐
            内容  行0  行1  行2  ...  行49 │ 空   空   空   空   空   空

          这 6 个空格子正好分给 rank2..rank7 各一个（它们各缺 1 行），
          所以 rank2 的 local_index 最后一个数是 50：

            rank2.local_index = [2, 10, 18, 26, 34, 42, 50]
                                 └── 6 个真实行号 ──┘  └ 它专用的空格 ┘

          ▶ 一句话：local_index 回答"我从缓冲区 A 取哪 7 行来算"。

        ▌缓冲区 B：收工缓冲（gather_index 指这里）
        它是 all-gather 的输出，按"人"分块，每块 max_local 行：

            块0(rank0)        块1(rank1)        块2(rank2)          块7(rank7)
            位置 0..6         位置 7..13        位置 14..20         位置 49..55
            ┌──────────────┐ ┌──────────────┐ ┌──────────────┐   ┌──────────────┐
            │行0 行8 行16  │ │行1 行9 行17  │ │行2 行10 行18 │   │行7 行15 行23 │
            │行24 行32 行40│ │行25 行33 行41│ │行26 行34 行42│   │行31 行39 行47│
            │行48          │ │行49          │ │(空)          │   │(空)          │
            └──────────────┘ └──────────────┘ └──────────────┘   └──────────────┘

          块内顺序 = 该 rank 在原始清单里出现的前后顺序；
          块尾那个"(空)"是它补的空白行（只有行数不足 max_local 的 rank 才有）。

          ▶ 一句话：gather_index 回答"第 i 行在缓冲区 B 的第几格"。
            第 i 行属于 rank r、是组内第 k 个 → 第 r 块的第 k 格
            = r * max_local + k

        收工后要做的只有一件事：

            output[gather_index]  →  [行0, 行1, 行2, ..., 行49]   ← 原始顺序回来了

        ── gather_index 到底是什么：一张"转置地址表" ─────────────────
        把原始清单按 8 个一组摆成格子（round-robin 分活就是竖着切给 8 个人）：

                  列0   列1   列2  ... 列7        ← 列 = rank
            组0   行0   行1   行2  ... 行7
            组1   行8   行9   行10 ... 行15
            组2   行16  行17  行18 ... 行23
            ...

        收工缓冲 B 是"按列读出来"的（列0 的全部、再列1 的全部…，每列 7 格）；
        而我们要的原始顺序是"按行读"。两者之间正好差一个转置，
        gather_index 就是这个转置的地址表：

        通用定义（代码就是这么算的，不要只记下面的特例）：

            gather_index[i] = owner(token_indices[i]) * max_local
                              + /* 该 owner 在清单里第几次出现 */

          其中 owner(v) = v % cp_size（v 是 extend 行号的值，不是 i）。

        ★ 特例：当清单里的值恰好从 0 开始、且连续无缺口时（本节的单请求例子
          就是这样，值是 0..49），owner 就等于 i % 8，于是可以写成

              gather_index[i] = (i % 8) * 7 + (i // 8)      ← 仅此情形成立

          代入前 16 行看得出"转置"的样子：

              i     0   1   2    3    4    5    6    7 │ 8   9   10  11  12  13  14  15
              gi    0   7   14   21   28   35   42   49│ 1   8   15  22  29  36  43  50
                    └──── 各 rank 的第 1 格 ──────────┘└──── 各 rank 的第 2 格 ──────┘

          但多请求时清单里会有缺口（请求之间的非尾行），这个简式就不再成立，
          必须回到通用定义（下一节的多请求算例就是这种情况）。

        按 i 递增去取，等于"先取每块第 0 格、再取每块第 1 格…"，
        取出来的自然是 行0 行1 行2 …

        ★ 它永远不指"(空)"格子：只用到第 0..counts[r]-1 格。
        ★ 两个缓冲区长度都等于 cp_size*max_local
          （A: total + Σpad = 56；B: Σ_r max_local = 8×7 = 56），
          但排法完全不同 —— 别把 local_index 拿去索引 B，或反之。

        ==================================================================
        返回值：先看一个【两请求】的例子，再把每个字段逐个说清
        ==================================================================
            bs = 2，tail_len = 128
            extend_lens   = [200, 37]        ← 请求1 是短 extend
            tail_lens     = [128, 37]        total = 165
            token_indices = [72..199] ∪ [200..236]
                            （两个请求的尾段，请求之间可有缺口）

        ── 先把这笔账算清楚：165 行分给 8 个 rank ────────────────────
            165 ÷ 8 = 20 余 5
              → 前 5 个 rank 各得 21 行，后 3 个各得 20 行
                  counts[r]      = [21,21,21,21,21,20,20,20]   各人实得
                  max_local      = 21                          统一标准（人人按 21 算）
                  pads[r]        = max_local - counts[r]
                                 = [0,0,0,0,0,1,1,1]           各人缺几行
                  Σpad           = 3                           共补 3 行空白
                  padded 空间    = 8×21 = 168 = 165 + 3        等长缓冲的总格数

        ★ 这四个数都是【整批聚合】的结果，不是"每请求"的量。
          整批里只有 local_lens 是每请求一个数（见下）。

        【形状记法】括号里带逗号 = 一维张量：
            (21,)    → 1-D，21 个元素        （torch 里显示 torch.Size([21])）
            (21, 1)  → 2-D，21 行 1 列       ← 注意与上者的区别
        写成 (counts[cp_rank],) 是"长度随本 rank 实得行数变化"的意思：
            rank0..4 的 counts[cp_rank] = 21 → 形状 (21,)
            rank5..7 的 counts[cp_rank] = 20 → 形状 (20,)
        所以同一个字段在不同 rank 上形状可能差 1，这正是 pad_rows 存在的原因。

        ▸ cp_metadata —— 一个对象，把两张表 + 三个尺寸参数打包给下游。
          逐项看"谁读它、读了干什么"：

            字段                      本例取值                  谁读              用途
            ─────────────────────────────────────────────────────────────────────
            .local_index              (21,) int64               apply_cp_reindex  我取 A 的哪 21 行
            .gather_index             (165,) int64              尾段 all-gather   第 i 行在 B 的第几格
                                      ★ 为什么是 165 而不是 21：
                                        它按【全部尾行】生成（每行一个地址），
                                        因为 all-gather 的目标是还原【整段尾序】，
                                        供压缩器按全局顺序写压缩状态。
                                        "只看本 rank 的 21 行"是 local_index 的活，
                                        两者长度天然不同：165 vs 21。
                                        （168 个格里只有 165 格被指向，
                                          另外 3 格是空白行，永远不被取。）
            .per_rank_actual_token    [21]*8                    集合通信          每块统一 21 行
            .per_rank_logical_token   [21,21,21,21,21,20,20,20] MoE token 计数    真实行数
            .total_seq_lens           165                       日志/元数据       真实行总数

          ★ actual 与 logical 必须分开，别混用：
                actual  = 21       补齐后的统一尺寸（集合通信按它对齐）
                logical = 20 或 21 真实行数（MoE dispatch 只该看到这些）
             把 actual 当 logical 用 → 3 个空白行会被当真实 token 送进专家。

          ★ 三个"行数"各不相同，不能互相替代：
                165 = total_seq_lens            真实尾行数（Σ min(128, extend)）
                168 = Σ per_rank_actual_token   补齐后行数（含 3 个空白）
                256 = bs × tail_len             若每请求都满 128 的理论上限
             本例请求1 只有 37 行尾段（短 extend），所以真实只有 165 行。

        ▸ local_token_indices —— "这些行在【我自己的 extend】里排第几"
             形状 (counts[cp_rank],) int64：rank0 是 (21,)、rank7 是 (20,)
             ★ 不补零，长度 = max_local - pad_rows
             公式 (global_row - cp_rank) // cp_size
             例 rank0 → [9,10,...,29]
                  其中 9..24 来自请求0（16 行），25..29 来自请求1（5 行）
                rank7 → [9,10,...,28]（16 + 4 = 20 行）
             ★ 它是【跨请求连续编号】的：请求1 的行紧接在请求0 之后，
               不是每个请求都从 0 开始
             用途 切 hidden_states / positions（t[idx]），所以必须是索引

        ▸ local_positions —— "这些行在整个序列里的绝对位置"
             形状 (max_local,) = (21,)
             ★ 已补零：空白行的位置填 0
             ★ 与上一项的区别：索引不补零、数据补零，长度相差 pad_rows，
               两者不能互相顶替
             用途 晚层 RoPE 与窗口计算 —— 它是要被读的【数据】

        ▸ local_lens / local_lens_cpu —— 唯一的"每请求"字段
             形状 (bs,) = (2,)
             例 rank0 → [16, 5]   （请求0 分到 16 行、请求1 分到 5 行）
                rank7 → [16, 4]   （它整批只有 20 行）
             Σ local_lens = counts[cp_rank]
             用途 按请求切分注意力、算每请求的局部长度

        ▸ pad_rows —— 整批聚合后本 rank 还缺几行（int）
             例 rank0..4 为 0，rank5..7 为 1

        小抄（粒度 + 形状）：
            字段                   形状                 粒度
            local_lens             (bs,)                每请求
            local_token_indices    (counts[cp_rank],)   每行（不补零）
            local_positions        (max_local,)         每行（补零）
            gather_index           (total,)             每行（全批）
            per_rank_actual_token  [max_local]*cp_size  每 rank
        """
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size
        device = token_indices.device
        total = token_indices.shape[0]
        # ---- ① 归属：round-robin 的规则就是 t % cp_size ----
        # token_indices 是【extend 行号】，而 CP 切分也是按 extend 行号做的，
        # 所以取模即得 owner，不需要额外映射。
        owner_rank = token_indices % cp_size
        counts = torch.bincount(owner_rank, minlength=cp_size).tolist()
        max_local = max(counts)
        # ---- ② 算 gather_index：全局行号 → rank-major 打包槽位 ----
        # order 是按 owner 稳定排序后的行下标（同 rank 内保持原顺序）。
        order = torch.argsort(owner_rank, stable=True)
        # rank_starts[r] = rank r 的组在排序后数组里的起始位置。
        rank_starts = torch.tensor(
            [sum(counts[:r]) for r in range(cp_size)],
            dtype=torch.int64,
            device=device,
        )
        # slot：每个行在【自己 rank 组内】的偏移（0..counts[r]-1）。
        #   排序后的位置 arange(total) 减去本组起点，再 scatter 回原行序。
        slot = torch.empty_like(owner_rank)
        slot[order] = (
            torch.arange(total, device=device) - rank_starts[owner_rank[order]]
        )
        # 打包槽位 = 块起点(rank*max_local) + 组内偏移。
        # all-gather 的输出就是 rank-major 等长块，所以
        # output_tensor[gather_index] 正好还原成全局尾序。
        gather_index = owner_rank * max_local + slot

        # ---- ③ 本 rank 的行选择器 local_index ----
        local_tail_rows = (owner_rank == cp_rank).nonzero().squeeze(1)
        pad_rows = max_local - counts[cp_rank]
        # Give each rank distinct padding rows in the compact tail metadata.
        # 填充行号从 total 之后开始，并按前面各 rank 的 pad 总量错开，
        # 保证每个 rank 的填充区互不重叠（总和恰好填满 cp_size*max_local）。
        # 这些行在 padded 空间里是"执行 padding"，内容为零、不会被任何 query 读到，
        # 它们存在的唯一目的是让每个 rank 的形状都等于 max_local。
        pad_start = total + sum(max_local - c for c in counts[:cp_rank])
        local_metadata_rows = torch.cat(
            [
                local_tail_rows,
                torch.arange(pad_start, pad_start + pad_rows, device=device),
            ]
        )
        # ---- ④ 每行属于哪个请求（用于算 local_lens）----
        # 展开成每行一个 request id，行序与 token_indices 一致。
        tail_request_ids = torch.repeat_interleave(
            torch.arange(forward_batch.batch_size, device=device),
            tail_lens.to(torch.int64),
            output_size=total,
        )
        # ---- ⑤ 本 rank 的行位置（真实行 + 补零到 max_local）----
        local_positions = torch.cat(
            [
                forward_batch.positions[token_indices[local_tail_rows]],
                forward_batch.positions.new_zeros(pad_rows),
            ]
        )
        # ---- ⑥ 供 all-gather / reindex 消费的元数据 ----
        # per_rank_actual_token 取统一值 max_local（形状对齐用），
        # 真实行数放在 per_rank_logical_token（MoE 的 non-padded 计数要用它）。
        cp_metadata = InterleaveContextParallelMetadata(
            per_rank_actual_token=[max_local] * cp_size,
            max_rank_len=[max_local] * cp_size,
            total_seq_lens=total,
            bs=forward_batch.batch_size,
            per_rank_logical_token=counts,
            gather_index=gather_index,
            local_index=local_metadata_rows,
        )
        # 本 rank 每请求有几行：对真实行的 request id 做直方图。
        # Σ local_lens = counts[cp_rank]（填充行不参与统计）。
        local_lens = torch.bincount(
            tail_request_ids[local_tail_rows], minlength=forward_batch.batch_size
        )
        return dict(
            cp_metadata=cp_metadata,
            # 全局 extend 行号 → 本 rank 的局部行号：
            #   t ≡ cp_rank (mod cp_size)，本 rank 的第 k 行就是 t = cp_rank + k*cp_size
            #   所以 k = (t - cp_rank) / cp_size
            local_token_indices=(token_indices[local_tail_rows] - cp_rank) // cp_size,
            local_positions=local_positions,
            local_lens_cpu=local_lens.tolist(),
            local_lens=local_lens,
            pad_rows=pad_rows,
        )

    def enter_late_layer_tail(self, forward_batch: ForwardBatch) -> tuple:
        """Switch the late layers onto the tail; the return value goes back to
        exit_late_layer_tail.

        ==================================================================
        ★ 执行顺序（六步，缺一步就会读到错的行/错的元数据）
        ==================================================================
          ① 存现场：saved = (forward_metadata, attn_cp_metadata,
                            local_dp_buffer_len)
             这三个都在后面被改掉，必须原样存下来给 exit 还原。
          ② 桥接 candidate_metadata：整批的 request_masks / request_block_ids
             按每请求末尾 t 行裁成尾段版本（t = local_lens_cpu 或 extend_seq_lens_cpu）。
          ③ 桥接 sparse top-k 三件套：早层（L0..L20）已把 top-k 结果写进
             【整批】元数据的 buffer；晚层要用同一批结果，所以按
             tail.real_rows(...) 把尾行拷进【尾段】元数据的 buffer，
             其余位置保持 -1（padding）。
             ★ 晚层为什么要用：V4.1 prefill 的注意力 = 本行 SWA 窗口
               + "选中的 top-k 个压缩块"。选块结果就存在这三件套里
               （page_indices 给稀疏 kernel 用、raw_indices 给 workspace
               做 rebase），晚层读压缩 KV 时必须沿用它。
             ★ 为什么不重算：这些索引是【按 ratio 跨层共享】的
               （fill_all_compressed_indices 的注释："Share the full-position
               indices across layers of this ratio"）。重算会选出不同的块，
               早层已建好的 workspace 就会错位。
          ④ 换指针：self.forward_metadata = tail_metadata
          ⑤ 三处"不还原、而是重设"的全局状态：
               · request_window.activate(尾段 layout)   ← encoder replay 的环形缓冲
               · CP：forward_batch.attn_cp_metadata = tail.cp_metadata
                     + set_local_dp_buffer_len(Σ per_rank_actual_token)
               · LayerSplit：reset_batch_active_pages()  ← 整批选页缓存作废
          ⑥ 返回 saved（exit_late_layer_tail 用它还原 ①）

          为什么要⑤：元数据换了但全局状态没换，后端仍按整批视图取页/取缓冲，
          行数与页表立刻对不上（症状是读到别的请求的行，或越界）。

        ==================================================================
        ★ 尾段元数据是【另一个对象】，不是"覆盖"也不是"在原对象上加字段"
        ==================================================================
        一次 forward 里同时存在两份 DSV4Metadata：

            self.forward_metadata       ← 整批版（L0..L20 期间用）
            self.tail_forward_metadata  ← 尾段版（L21..L39 期间用）

        本函数做的是"换指针"：把 self.forward_metadata 指向尾段对象，
        exit_late_layer_tail 再还原。所以：

          · 整批对象不会被改写，退出后原样可用
          · 尾段对象在一次 forward 内只构造一次（共 1~2 次调用，见
            _build_late_layer_tail_metadata 的 docstring），之后反复切换

        ── 尾段对象里有什么 ───────────────────────────────────────
        【A】全新构造（独立显存，与整批版互不影响）
             core_attn_metadata.page_table / seq_lens_casual / positions_casual
             core_attn_metadata.req_pool_indices_repeated
             core_attn_metadata.swa_page_indices / swa_topk_lengths
             core_attn_metadata.raw_out_loc / swa_out_cache_loc / c1_out_loc / …
                 （都只覆盖尾行）
             core_attn_metadata.c1/c2_sparse_page_indices / _topk_lengths /
                 _raw_indices、*_flashmla_metadata      （按尾段行数重新分配）
             core_attn_metadata.request_window_layout  （若有 request_window）
             low_ratio_req_indices / low_ratio_pos_i64 （每行的请求号与位置）
             late_layer_tail（LateLayerTail：token_indices / positions /
                 swa_out_cache_loc / pad_rows / cp_metadata / local_lens / …）
             indexer_metadata / c1,c2_indexer_metadata / c4,c128_compress_metadata
                 → V4.1 非图 prefill 全为 None

        【B】从整批对象"拷过来"的两处桥接（下面代码里能看到）
             ① sparse top-k 三件套（page_indices / topk_lengths / raw_indices）：
                L0..L20 已经算好 top-k，晚层直接用，按 tail.real_rows() 取行
             ② candidate_metadata（request_masks / request_block_ids）：
                按 tail_lens 取每请求末尾 t 行

        【C】不复制、共享同一份（只读源或全局单例）
             token_to_kv_pool（KV 池本身）、req_to_token、page_table 的源表、
             forward_batch.positions / seq_lens
             —— 它们只是"数据来源"，不属于任何一份元数据

        ── 切换时改动的全局状态（必须在 exit 里还原）────────────
             self.forward_metadata          ← 存进 saved[0]
             forward_batch.attn_cp_metadata ← 存进 saved[1]
             get_local_dp_buffer_len()      ← 存进 saved[2]
          另外两处"不还原、而是重新选"：
             request_window.activate(尾段的 request_window_layout)
             LayerSplit 池 reset_batch_active_pages()
                （整批的选页缓存是按整批行算的，尾段读别的行，必须作废）
        =================================================================="""
        # ── ① 拿到"要切过去的那一份元数据" ─────────────────────────────
        #   AttnBackend 上挂着两个 DSV4Metadata 实例：
        #     self.forward_metadata      ← 整批（本函数要把它换掉）
        #     self.tail_forward_metadata ← 尾段（就是这一个）
        #   尾段版由 init_forward_metadata 建；CP 真切时块 B 的
        #   convert_late_layer_tail_to_hcu_cp 又用 rank-local 行重建过一次。
        tail_metadata = self.tail_forward_metadata
        # 能走到这里它必然存在（块 4 进 else 的条件与"造它"的条件镜像），
        # 这行断言只是防止以后有人改了条件却忘了这里。
        assert tail_metadata is not None, "no tail metadata for this forward"

        # ── ② 存现场：下面有三处全局状态会被改，原样留下给 exit 还原 ───────
        #     [0] self.forward_metadata  ← 第 ④ 步会换成 tail_metadata
        #     [1] attn_cp_metadata       ← CP 分支会换成尾段那套
        #     [2] local_dp_buffer_len    ← 同上（DP gather 缓冲的行数）
        #   三者分属不同对象（后端属性 / batch 字段 / 模块级单例），
        #   所以才需要一个元组把它们一起带出来。
        saved = (
            self.forward_metadata,
            forward_batch.attn_cp_metadata,
            get_local_dp_buffer_len(),
        )

        # ── ③ 取出"行描述"（LateLayerTail），后面两步都要用它 ─────────────
        #   注意：这里只是取它的一个字段，整份元数据要到第 ④ 步才换上。
        tail = tail_metadata.late_layer_tail
        # 每请求的行数（下面裁 candidate 时"每请求末尾取 t 行"要用）：
        #   CP  ：local_lens_cpu     本 rank 在每个请求上分到几行
        #                            Σ = counts[cp_rank]（不含空白行）
        #   非CP：extend_seq_lens_cpu 该请求的尾长 min(128, extend_len)
        # 判据用 cp_metadata 是否为 None —— 它只在 CP 布局里才被填。
        tail_lens_cpu = (
            tail.local_lens_cpu
            if tail.cp_metadata is not None
            else tail.extend_seq_lens_cpu
        )
        # ── ④ 桥接 candidate_metadata（候选块）────────────────────────────
        # TODO(candidate): goes away once the source publishes its tail rows straight
        # onto the tail metadata (publish_prefill); until then cut the full masks.
        #
        # 它是什么：L20 那个"候选源层"发布的【候选块集合】。两个字段是同一份
        #   候选集的两种表示（稠密掩码 / 稀疏块号），形状要分开记：
        #
        #     request_masks      List[Tensor]  长度 = bs
        #                        第 b 项 → [rows_b, lc_b]   bool  稠密掩码
        #                                     ↑ query 行   ↑ 该请求的压缩位置数
        #     request_block_ids  List[Tensor]  长度 = bs
        #                        第 b 项 → [rows_b, K_b]    int32 稀疏块号（-1 填充）
        #
        #   三个量的来历（ratio = 1/2，block_size = candidate_block_size = 8）：
        #     rows_b = 该请求在本批的 query 行数
        #              prefill 时 = extend_len（每个 token 都是一个 query）
        #              尾段版 = min(128, extend_len)
        #     lc_b   = 该请求的压缩域长度 = seq_b // ratio
        #     K_b    = min(candidate_topk_blocks=2048, ceil(lc_b / 8))
        #              每块 = 8 个压缩位置，所以块数上限是 ceil(lc_b/8)
        #
        #   举例（ratio=1）：
        #     请求0：seq=8192 → lc=8192、块数=1024 → K=1024
        #            request_block_ids[0] = [extend0, 1024] int32
        #            request_masks[0]     = [extend0, 8192] bool   ← 稠密，非常贵
        #     请求1：seq=64   → lc=64、块数=8      → K=8
        #            request_block_ids[1] = [extend1, 8] int32
        #     1M 上下文：lc=1M、块数=131072 > 2048 → K 顶到 2048
        #
        #   ★ 为什么实际常常只有 block_ids 有值：稠密掩码是 O(rows × seq)，
        #     长上下文下不可接受。HCU 路径只发布紧凑的块号，掩码在消费端
        #     `_prefill_candidate_mask` 里由块号重建（scatter → repeat_interleave(8)）。
        #
        #   ★ 每行的块号是【各自选出来的】（select_candidate_block_ids 逐行 top-k），
        #     不是"每请求一份"——所以列宽 K_b 是该请求所有行里保留数最多的那个。
        # 谁写的：候选源层（candidate_source_layer_id=20）在 publish_prefill 里发布。
        # 谁读的：后面那些 uses_candidates 的索引层（24/28/32/36），只在池子里搜。
        #
        # 为什么这里要"裁"：早层按【整批行】发布（rows_b 是该请求的完整 extend），
        # 而晚层只有最后 t 行 —— 所以每个请求取【末尾 t 行】。
        #   mask[mask.shape[0] - t :] 就是"从倒数第 t 行取到结尾"。
        # 裁出来的是【新 list + 新张量视图】，尾段元数据不共享早层的对象。
        full_masks = self.forward_metadata.candidate_metadata
        if isinstance(full_masks, CandidateMasks) and (
            full_masks.request_masks is not None
            or full_masks.request_block_ids is not None
        ):
            tail_metadata.candidate_metadata = CandidateMasks(
                # 只有真的提供了 masks 才处理，否则保持 None（两端都判 None）
                request_masks=(
                    [
                        mask[mask.shape[0] - t :]
                        for mask, t in zip(full_masks.request_masks, tail_lens_cpu)
                    ]
                    if full_masks.request_masks is not None
                    else None
                ),
                request_block_ids=(
                    [
                        blocks[blocks.shape[0] - t :]
                        for blocks, t in zip(
                            full_masks.request_block_ids, tail_lens_cpu
                        )
                    ]
                    if full_masks.request_block_ids is not None
                    else None
                ),
            )
        # ── ⑤ 桥接 sparse top-k 三件套（逐行搬运）─────────────────────────
        # The layers before the switch published top-k into the full metadata's
        # buffers; carry the tail rows into the tail metadata's (padding stays -1).
        #
        # 为什么必须搬：晚层里 21/22/23、25/26/27… 这些 Reuse 层【没有 indexer】
        #   （连模块都没建），它们只能读"最近一个索引层算好的" top-k；
        #   而那份结果此刻躺在【整批】元数据的 buffer 里（行数 = Σ尾长 之外的全量）。
        #   不搬的话晚层会按"别的行"的选择去读压缩 KV，页号全错。
        #
        # 两个 core 的区别就是"行集合"：
        #   full_core ← saved[0]，整批（N 行）      ┐ 同一个 ratio 一份 buffer，
        #   tail_core ← tail_metadata，尾段（t 行）  ┘ 只有行数不同
        full_core = saved[0].core_attn_metadata
        tail_core = tail_metadata.core_attn_metadata
        # 按压缩比家族遍历（V4.1 是 {1,2}；V4 Pro 是 {4,128}）
        for ratio in tail_core.low_ratios:
            # 三件套逐个搬，语义见下：page_indices / topk_lengths / raw_indices
            for full_buf, tail_buf in (
                (
                    # 选中的物理页号：(行, index_topk) int32
                    full_core.sparse_page_indices(ratio),
                    tail_core.sparse_page_indices(ratio),
                ),
                (
                    # 每行实际有效长度（不足处为 -1）：(行,) int32
                    full_core.sparse_topk_lengths(ratio),
                    tail_core.sparse_topk_lengths(ratio),
                ),
                (
                    # 选中的逻辑下标（请求内压缩位置），workspace 重建用：
                    # (行, index_topk) int32；仅 prefill 有
                    full_core.sparse_raw_indices(ratio),
                    tail_core.sparse_raw_indices(ratio),
                ),
            ):
                # 任一端为 None 就跳过：某家族可能只有其中几种（例如 decode 没有 raw）
                if full_buf is None or tail_buf is None:
                    continue
                # real_rows 就是一次【按行 gather】：
                #     tail.real_rows(full_buf) == full_buf[tail.token_indices]
                #   （单请求且尾行连续时走切片快路径，见 _tail_rows：
                #     full_buf[start : start+t]，零拷贝）
                #   注意拷的是【索引表】，不是 KV 数据本身：
                #     源 = 整批元数据里早层算好的 top-k 结果（N 行）
                #     目标 = 尾段元数据里的同类表（t 行）
                #   值（物理 slot / 逻辑下标）在两个对象里通用，因为它们指向
                #   同一个 KV 池 —— 所以只需要换行，不需要重新映射值。
                rows = tail.real_rows(full_buf)
                # 等价于：tail_buf[:t] = full_buf[token_indices]
                #   只写前 t 行；后面的位置【保持初始 -1】
                #   -1 = 无效哨兵，kernel 遇到就跳过，所以不需要清零
                #   量级（t=165, index_topk=512）：
                #     page_indices / raw_indices : 165×512×4B ≈ 338 KB
                #     topk_lengths               : 165×4B     ≈ 0.7 KB
                tail_buf[: rows.shape[0]].copy_(rows)
        # ── ⑥ 换指针：从这一刻起，所有 self.forward_metadata 的读者看到的
        #        都是尾段那份（行数 = 尾行数）。这是"切换"的实质动作。
        self.forward_metadata = tail_metadata
        # ── ⑦ encoder SWA replay 的环形缓冲：换布局（不是还原型状态）──────
        #   request_window 模式把每请求的 SWA 做成固定 ring，
        #   write_loc 的有效性依赖"当前生效的是哪个 layout"，所以必须 activate。
        #   非 encoder replay 时它是 None，跳过。
        if self.token_to_kv_pool.request_window is not None:
            self.token_to_kv_pool.request_window.activate(
                tail_core.request_window_layout
            )
        # ── ⑧ CP：换成本 rank 尾段的切分信息 ─────────────────────────────
        #   attn_cp_metadata 决定 all-gather 的形状与 gather_index，
        #   尾段各 rank 行数不同（还有私有空白行），必须用自己那份。
        #   local_dp_buffer_len 跟着换成"Σ per_rank_actual_token"（= cp_size×max_local），
        #   因为 dp_gather / _mask_dp_pad_topk_ids 都按它算缓冲尺寸。
        if tail.cp_metadata is not None:
            forward_batch.attn_cp_metadata = tail.cp_metadata
            set_local_dp_buffer_len(sum(tail.cp_metadata.per_rank_actual_token))
        # ── ⑨ LayerSplit：作废本批选页缓存 ──────────────────────────────
        # The LayerSplit read pages are cached per batch from the full extend's
        # indices; the tail reads other rows, so pick them again.
        #   第 1 轮选页（active_pages_for_indices）的结果按【整批行】缓存，
        #   尾段读的是另外的行 → 缓存直接失效，下次 prefetch 会重算。
        if is_cp_cache_layer_split_deepseek_v4_pool(self.token_to_kv_pool):
            self.token_to_kv_pool.reset_batch_active_pages()
        # ── ⑩ 把现场交给调用方，退出时由 exit_late_layer_tail 还原 ①②────
        return saved

    def exit_late_layer_tail(self, saved: tuple, forward_batch: ForwardBatch) -> None:
        """把 enter_late_layer_tail 改掉的三样状态换回去（尾段算完之后）。

        注意"只还原三样"不是漏了：
          · forward_metadata / attn_cp_metadata / local_dp_buffer_len
              → 必须还原（整批视图要继续用于 logits 与后续批）
          · request_window 的 layout、LayerSplit 的选页缓存
              → 【不需要还原】：它们不是"上次的值更好"，而是每次进入时重新
                activate / reset 一次即可，还原反而会有陈旧值风险。
        """
        # 解包顺序必须与 enter 里组包顺序一致：
        #   [0] self.forward_metadata  ← 换回整批那份
        #   [1] forward_batch.attn_cp_metadata ← 换回整批的 CP 布局
        #   [2] local_dp_buffer_len    ← 换回整批的行数上界
        (
            self.forward_metadata,
            forward_batch.attn_cp_metadata,
            local_dp_buffer_len,
        ) = saved
        # 标量是模块级单例，不在 batch / 后端对象里，所以要单独 set 一次
        set_local_dp_buffer_len(local_dp_buffer_len)

    def init_forward_metadata_target_verify(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor] = None,
        out_cache_loc: Optional[torch.Tensor] = None,
        use_prefill_cuda_graph: bool = False,
        online_c128_state_slot_offset: int = 0,
        ragged_layout: Optional[RaggedVerifyLayout] = None,
    ) -> Union[DSV4Metadata, DSV4RawVerifyMetadata]:
        assert out_cache_loc is not None
        bs = len(seq_lens)
        if self.needs_cpu_seq_lens:
            assert seq_lens_cpu is not None
            seq_lens_cpu_list = seq_lens_cpu.tolist()
        else:
            seq_lens_cpu_list = None
        if ragged_layout is None:
            self.extend_seq_lens_buffer[:bs].fill_(self.speculative_num_draft_tokens)
            extend_seq_lens = self.extend_seq_lens_buffer[:bs]
            extend_start_loc = None
            verify_lens = None
            total_verify_tokens = self.speculative_num_draft_tokens * bs
        else:
            self.extend_seq_lens_buffer[:bs].copy_(ragged_layout.verify_lens)
            self.extend_start_loc_buffer[:bs].copy_(ragged_layout.extend_start_loc)
            extend_seq_lens = self.extend_seq_lens_buffer[:bs]
            extend_start_loc = self.extend_start_loc_buffer[:bs]
            verify_lens = self.extend_seq_lens_buffer[:bs]
            total_verify_tokens = ragged_layout.graph_num_tokens

        return DSV4RawVerifyMetadata(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            extend_seq_lens=extend_seq_lens,
            seq_lens_cpu=seq_lens_cpu_list,
            c128_compress_metadata=self._make_target_verify_c128_metadata(
                req_pool_indices,
                seq_lens,
                seq_lens_cpu_list,
                extend_seq_lens,
                use_prefill_cuda_graph,
                online_c128_state_slot_offset,
            ),
            extend_start_loc=extend_start_loc,
            verify_lens=verify_lens,
            total_verify_tokens=total_verify_tokens,
        )

    def init_forward_metadata_dspark_draft_block(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        out_cache_loc: torch.Tensor,
        block_size: int,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> DSV4Metadata:
        if seq_lens_cpu is None:
            seq_lens_cpu_list = seq_lens.tolist()
        else:
            seq_lens_cpu_list = [int(x) for x in seq_lens_cpu.tolist()]
        lengths = compute_uniform_extend_lengths(
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu_list,
            extend_len=block_size,
        )
        extend_seq_lens = self._move_to_device(lengths.extend_seq_lens_cpu)
        return self.init_forward_metadata_prefill(
            # DSpark draft blocks are SWA-only, like draft extend. Their full
            # context page table is unused; retain only its 2-D placeholder.
            max_seq_len=self.page_size,
            req_pool_indices=req_pool_indices,
            seq_lens=lengths.seq_lens_extended,
            seq_lens_cpu=lengths.seq_lens_cpu_extended,
            out_cache_loc=out_cache_loc,
            num_tokens=lengths.num_tokens,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=lengths.extend_seq_lens_cpu,
            extend_start_loc=lengths.extend_start_loc,
            need_compress=False,
            use_prefill_cuda_graph=False,
            dspark_block_size=block_size,
            dspark_swa_buffers=dspark_swa_buffers,
        )

    def make_forward_metadata_from_raw_verify(
        self,
        raw_metadata: DSV4RawVerifyMetadata,
        online_c128_state_slot_offset: int = 0,
    ) -> DSV4Metadata:
        req_pool_indices = raw_metadata.req_pool_indices
        seq_lens = raw_metadata.seq_lens
        out_cache_loc = raw_metadata.out_cache_loc

        bs, num_draft_tokens = len(seq_lens), self.speculative_num_draft_tokens
        extend_seq_lens = raw_metadata.extend_seq_lens
        assert extend_seq_lens is not None

        is_ragged = raw_metadata.verify_lens is not None
        if is_ragged:
            seq_lens = seq_lens + extend_seq_lens
            num_q_tokens = raw_metadata.total_verify_tokens
            assert num_q_tokens > 0, "ragged verify raw metadata is stale/empty"
            seq_lens_casual, req_pool_indices_repeated = (
                self._expand_prefill_casually_vectorized(
                    num_tokens=num_q_tokens,
                    seq_lens=seq_lens,
                    extend_seq_lens=extend_seq_lens,
                    extend_start_loc=raw_metadata.extend_start_loc,
                    req_pool_indices=req_pool_indices,
                    padded_num_tokens=out_cache_loc.shape[0],
                )
            )
        else:
            seq_lens = seq_lens + self.speculative_num_draft_tokens
            num_q_tokens = num_draft_tokens * bs
            seq_lens_casual, req_pool_indices_repeated = (
                self.expand_extend_with_same_length(
                    bs=bs,
                    qo_len=num_draft_tokens,
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                )
            )
        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=self.MAX_SEQ_LEN_FOR_CAPTURE,
            out_loc=out_cache_loc,
            need_compress=True,
            num_groups=bs,
        )
        indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata)
            if self.has_c4
            else None
        )
        create = functools.partial(
            create_paged_compressor_data,
            is_prefill=True,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_lens=extend_seq_lens,
            seq_lens_cpu=None,
            extend_lens_cpu=None,
            use_prefill_cuda_graph=True,
            num_q_tokens=num_q_tokens,
            online_state_slot_offset=online_c128_state_slot_offset,
        )
        c128_compress_metadata = raw_metadata.c128_compress_metadata
        if c128_compress_metadata is None and self.has_c128:
            c128_compress_metadata = create(compress_ratio=128)
        low = core_attn_metadata.low_ratios
        # Ragged verify rows vary per request, so only uniform rows are paired.
        low_ratio_indexer = functools.partial(
            self.init_forward_metadata_indexer,
            core_attn_metadata,
            rows_per_request=1 if is_ragged else self.lightop_verify_rows_per_request,
        )
        return DSV4Metadata(
            core_attn_metadata,
            indexer_metadata,
            c1_indexer_metadata=(
                low_ratio_indexer(compress_ratio=1) if 1 in low else None
            ),
            c2_indexer_metadata=(
                low_ratio_indexer(compress_ratio=2) if 2 in low else None
            ),
            c4_compress_metadata=create(compress_ratio=4) if self.has_c4 else None,
            c128_compress_metadata=c128_compress_metadata,
        )

    def make_forward_metadata_from_raw_decode(
        self,
        raw_metadata: DSV4RawDecodeMetadata,
    ) -> DSV4Metadata:
        req_pool_indices = raw_metadata.req_pool_indices
        seq_lens = raw_metadata.seq_lens
        out_cache_loc = raw_metadata.out_cache_loc

        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices,
            seq_lens_casual=seq_lens,
            max_seq_len=self.MAX_SEQ_LEN_FOR_CAPTURE,
            out_loc=out_cache_loc,
            need_compress=True,
        )
        indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata)
            if self.has_c4
            else None
        )

        low = core_attn_metadata.low_ratios
        c1_indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata, compress_ratio=1)
            if 1 in low
            else None
        )
        c2_indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata, compress_ratio=2)
            if 2 in low
            else None
        )

        create = functools.partial(
            create_paged_compressor_data,
            is_prefill=False,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
        )

        return DSV4Metadata(
            core_attn_metadata,
            indexer_metadata,
            c1_indexer_metadata=c1_indexer_metadata,
            c2_indexer_metadata=c2_indexer_metadata,
            c4_compress_metadata=create(compress_ratio=4) if self.has_c4 else None,
            c128_compress_metadata=(
                create(compress_ratio=128) if self.has_c128 else None
            ),
        )

    def init_forward_metadata_draft_extend(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        num_tokens_per_req: int,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> DSV4Metadata:
        batch_size = len(seq_lens)
        num_tokens = num_tokens_per_req * batch_size
        swa_out_cache_loc = self._fill_cuda_graph_swa_out_cache_loc(out_cache_loc)
        if swa_out_cache_loc is None and out_cache_loc is not None:
            # Eager-only miss (no graph state / oversized batch): translate once
            # per step instead of per layer at store time.
            if self.token_to_kv_pool.request_window is None:
                swa_out_cache_loc = (
                    self.token_to_kv_pool.translate_loc_from_full_to_swa(
                        out_cache_loc
                    ).to(torch.int32)
                )
        if out_cache_loc is None:
            out_cache_loc = seq_lens.new_zeros(num_tokens)

        seq_lens_casual, req_pool_indices_repeated = (
            self.expand_extend_with_same_length(
                bs=batch_size,
                qo_len=num_tokens_per_req,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
            )
        )
        if self.trtllm_attn:
            # DP padding can expand a length-one request into nonpositive
            # per-token lens; trtllm-gen requires them to remain at least one.
            seq_lens_casual = seq_lens_casual.clamp(min=1)
        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            # Draft extend is SWA-only. Keep the required 2-D page-table
            # placeholder narrow instead of materializing the full context.
            max_seq_len=self.page_size,
            out_loc=out_cache_loc,
            need_compress=False,
            is_prefill=True,
            num_groups=batch_size,
        )
        if swa_out_cache_loc is not None:
            # Captures store_cache's cached path instead of a per-layer
            # in-graph mapping translate.
            core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
        return DSV4Metadata(
            core_attn_metadata=core_attn_metadata,
            indexer_metadata=None,
        )

    def _fill_cuda_graph_swa_out_cache_loc(
        self, out_cache_loc: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        # None (buffer absent / too small) is an eager-only miss: capture and
        # replay always fit the pre-sized buffer.
        buf = self.cuda_graph_swa_out_cache_loc
        if (
            buf is None
            or out_cache_loc is None
            or out_cache_loc.shape[0] > buf.shape[0]
        ):
            return None
        n = out_cache_loc.shape[0]
        buf[n:].zero_()
        buf[:n].copy_(
            self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
                torch.int32
            )
        )
        return buf[:n]

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            skip_low_ratio_indexer,
        )

        # Upgrade Raw->Full so compress + core_attn + indexer materialization is
        # recorded inside the cuda graph.
        if isinstance(self.forward_metadata, DSV4RawVerifyMetadata):
            self.forward_metadata = self.make_forward_metadata_from_raw_verify(
                raw_metadata=self.forward_metadata,
                online_c128_state_slot_offset=self.online_c128_mtp.state_slot_offset(),
            )
        elif isinstance(self.forward_metadata, DSV4RawDecodeMetadata):
            self.forward_metadata = self.make_forward_metadata_from_raw_decode(
                raw_metadata=self.forward_metadata,
            )

        metadata = self.forward_metadata
        if isinstance(metadata, DSV4Metadata):
            core = metadata.core_metadata
            for ratio in core.low_ratios:
                if skip_low_ratio_indexer(ratio):
                    # Share the full-position indices across layers of this ratio.
                    fill_all_compressed_indices(
                        core.page_table,
                        core.sparse_topk_lengths(ratio),
                        core.sparse_page_indices(ratio),
                        compress_ratio=ratio,
                        page_size=core.page_size,
                        raw_indices=core.sparse_raw_indices(ratio),
                    )

        # Recorded inside the cuda graph, so replay re-reads the live out_cache_loc
        # buffer (spec-v2 and DP padding rebind it). flash_mla needs int32 indices.
        if (
            isinstance(metadata, DSV4Metadata)
            and forward_batch.out_cache_loc is not None
        ):
            out_cache_loc = forward_batch.out_cache_loc
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                and self.topk > 0
                and self.speculative_num_steps > 1
            ):
                # Multi-step draft decode shares one out_cache_loc buffer across
                # steps; mirror the eager init's per-step slice.
                out_cache_loc = per_step_draft_out_cache_loc(
                    out_cache_loc,
                    forward_batch.batch_size,
                    self.topk,
                    self.speculative_num_steps,
                )[self.speculative_step_id]
            if self.token_to_kv_pool.request_window is None:
                metadata.core_attn_metadata.swa_out_cache_loc = (
                    self.token_to_kv_pool.translate_loc_from_full_to_swa(
                        out_cache_loc
                    ).to(torch.int32)
                )

            # Refresh low-ratio source metadata from the live decode inputs.
            if (
                metadata.core_metadata.low_ratios
                and forward_batch.forward_mode.is_decode()
            ):
                metadata.low_ratio_req_indices = token_req_indices(forward_batch)
                metadata.low_ratio_pos_i64 = forward_batch.positions.to(torch.int64)

            if (
                self.is_dspark_draft
                and forward_batch.forward_mode.is_target_verify()
                and self.token_to_kv_pool.request_window is None
            ):
                block_size = int(forward_batch.spec_info.draft_token_num)
                seq_lens_casual = self._dspark_seq_lens_casual(
                    seq_lens=forward_batch.seq_lens, block_size=block_size
                )
                req_pool_indices_repeated = (
                    forward_batch.req_pool_indices.repeat_interleave(block_size)
                )
                (
                    swa_page_indices,
                    swa_topk_lengths,
                ) = self.get_dspark_swa_page_indices(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                    out_loc=out_cache_loc,
                    block_size=block_size,
                )
                metadata.core_attn_metadata.swa_page_indices = swa_page_indices
                metadata.core_attn_metadata.swa_topk_lengths = swa_topk_lengths
                if self.trtllm_attn:
                    metadata.core_attn_metadata.init_trtllm_sparse_buffers()

    def _dspark_seq_lens_casual(
        self, *, seq_lens: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        return BuildBlockSeqLensCausal.execute(
            seq_lens=seq_lens,
            block_size=block_size,
            device=self.cuda_int32_kwargs["device"],
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ) -> None:
        bucket = _GraphBucket.of(forward_batch.forward_mode)
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        uses_cpu_seq_lens = self.needs_cpu_seq_lens or self.is_dspark_draft

        if in_capture:
            # Captured graph does no real cache writes, so synthesize a dummy
            # out_cache_loc per bucket (replay supplies the real value).
            assert req_pool_indices.size(0) == bs
            assert seq_lens.size(0) == bs
            num_tokens = forward_batch.positions.numel()
            if bucket == _GraphBucket.DECODE_OR_IDLE:
                out_cache_loc = torch.zeros_like(seq_lens)
            elif bucket == _GraphBucket.TARGET_VERIFY:
                out_cache_loc = torch.zeros(num_tokens, **self.cuda_int32_kwargs)
            else:
                out_cache_loc = None
            actual_forward_mode = forward_batch.forward_mode
            seq_lens_sum = int(seq_lens.sum().item())
            seq_lens_cpu = seq_lens.cpu() if uses_cpu_seq_lens else None
        else:
            out_cache_loc = forward_batch.out_cache_loc
            actual_forward_mode = getattr(
                forward_batch, "actual_forward_mode", forward_batch.forward_mode
            )
            seq_lens_sum = forward_batch.seq_lens_sum
            seq_lens_cpu = forward_batch.seq_lens_cpu if uses_cpu_seq_lens else None

        if actual_forward_mode == ForwardMode.IDLE:
            logger.debug(
                f"[IDLE replay] bs={bs}, "
                f"local_seq_lens_len={len(seq_lens)}, "
                f"has_graph={bs in self.cuda_graph_metadata_of_bucket_and_bs[_GraphBucket.DECODE_OR_IDLE]}"
            )
            device = seq_lens.device
            seq_lens = torch.ones(bs, dtype=seq_lens.dtype, device=device)
            if uses_cpu_seq_lens:
                seq_lens_cpu = torch.ones(bs, dtype=torch.int64)
            seq_lens_sum = bs
            req_pool_indices = torch.zeros(
                bs, dtype=req_pool_indices.dtype, device=device
            )
            out_cache_loc = torch.zeros(bs, dtype=torch.int64, device=device)

        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]
        chosen_max_seq_len = self.MAX_SEQ_LEN_FOR_CAPTURE
        if seq_lens_cpu is not None:
            seq_lens_cpu = seq_lens_cpu[:bs]
            actual_max_seq_len = seq_lens_cpu.max().item()
            assert actual_max_seq_len <= chosen_max_seq_len

        graph_key = bs
        if bucket == _GraphBucket.DECODE_OR_IDLE:
            assert out_cache_loc is not None
            assert len(out_cache_loc.shape) == 1, f"{out_cache_loc.shape=}"
            self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
            )
            out_cache_loc_padded = torch.nn.functional.pad(
                out_cache_loc,
                pad=(0, bs - len(out_cache_loc)),
                mode="constant",
                value=0,
            )
            temp_metadata = self.init_forward_metadata_decode(
                max_seq_len=chosen_max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                out_cache_loc=out_cache_loc_padded,
            )
        elif bucket == _GraphBucket.TARGET_VERIFY and self.is_dspark_draft:
            block_size = self.speculative_num_draft_tokens - 1
            num_tokens_block = block_size * bs
            assert out_cache_loc is not None
            out_cache_loc_padded = torch.nn.functional.pad(
                out_cache_loc,
                pad=(0, num_tokens_block - len(out_cache_loc)),
                mode="constant",
                value=0,
            )
            self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
            )
            dspark_swa_buffers = None
            captured_metadata = self.cuda_graph_metadata_of_bucket_and_bs[bucket].get(
                bs
            )
            if not in_capture and captured_metadata is not None:
                # Reuse only storage: the draft graph rebuilds both tensors from
                # live inputs before attention. copy_ onto itself is a no-op.
                core = captured_metadata.core_attn_metadata
                dspark_swa_buffers = (core.swa_page_indices, core.swa_topk_lengths)
            temp_metadata = self.init_forward_metadata_dspark_draft_block(
                max_seq_len=chosen_max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=out_cache_loc_padded,
                block_size=block_size,
                dspark_swa_buffers=dspark_swa_buffers,
            )
        elif bucket == _GraphBucket.TARGET_VERIFY:
            verify_bs = _get_target_verify_bs(forward_batch)
            ragged_layout = self._resolve_verify_layout(forward_batch, bs=bs)
            graph_key, num_tokens_v = self._target_verify_graph_key(
                bs=bs, ragged_layout=ragged_layout
            )
            if self.online_c128_mtp.enabled() and verify_bs == 0:
                self.online_c128_mtp.clear()
                self.forward_metadata = self.cuda_graph_metadata_of_bucket_and_bs[
                    bucket
                ][graph_key]
                return
            assert out_cache_loc is not None
            assert num_tokens_v >= len(out_cache_loc), (
                f"ragged verify token-keyed graph requires the decode cuda-graph "
                f"runner to supply out_cache_loc sized to graph_num_tokens "
                f"({num_tokens_v}), got {len(out_cache_loc)}; the decode graph "
                "runner does not yet route token-keyed ragged captures."
            )
            out_cache_loc_padded = torch.nn.functional.pad(
                out_cache_loc,
                pad=(0, num_tokens_v - len(out_cache_loc)),
                mode="constant",
                value=0,
            )
            online_c128_state_slot_offset = self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
                verify_bs=verify_bs,
            )
            temp_metadata = self.init_forward_metadata_target_verify(
                max_seq_len=chosen_max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=out_cache_loc_padded,
                use_prefill_cuda_graph=True,
                online_c128_state_slot_offset=online_c128_state_slot_offset,
                ragged_layout=ragged_layout,
            )
        elif bucket == _GraphBucket.DRAFT_EXTEND:
            self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
            )
            num_tokens_per_req = self.draft_extend_num_tokens_per_req
            if out_cache_loc is not None:
                # Pad the real write locations to the captured token count so
                # raw_out_loc reflects the actual replay out_cache_loc.
                out_cache_loc = torch.nn.functional.pad(
                    out_cache_loc,
                    pad=(0, num_tokens_per_req * bs - len(out_cache_loc)),
                    mode="constant",
                    value=0,
                )
            temp_metadata = self.init_forward_metadata_draft_extend(
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                num_tokens_per_req=num_tokens_per_req,
                out_cache_loc=out_cache_loc,
            )
        else:
            self.online_c128_mtp.clear()
            raise NotImplementedError

        self.replay_cuda_graph_metadata_from(
            bs=graph_key, temp_metadata=temp_metadata, bucket=bucket
        )

        if in_capture:
            # Preserve _current_capture_raw for on_after_cuda_graph_warmup
            metadata = self.forward_metadata
            self._current_capture_raw = (
                metadata
                if isinstance(
                    metadata,
                    (DSV4RawDecodeMetadata, DSV4RawVerifyMetadata),
                )
                else None
            )

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        self.skip_late_layers = False
        logical_forward_mode = _get_logical_forward_mode(forward_batch)
        if self.mtp_enabled and logical_forward_mode.is_idle():
            self.online_c128_mtp.clear()
            return

        self.encoder_replay = forward_batch.encoder_swa_replay
        maybe_prepare_cp_cache_layer_split_forward(self.token_to_kv_pool, forward_batch)
        self.forward_metadata = self._build_forward_metadata(forward_batch)
        self.init_forward_metadata_in_graph(forward_batch)
        self.skip_late_layers = self._skips_late_layers(forward_batch)
        # ★ tail_forward_metadata 的【主来源】：每个 forward 在这里重建一次。
        #   三个条件必须同时成立，否则置 None（下游就知道这一批没有尾段）：
        #     · enable_decoder_swa_bounded_replay
        #         功能开关（来自 exec features），关掉时整条尾段路径不存在
        #     · forward_mode.is_extend_without_speculative()
        #         只有真正的 prefill extend 才有"晚层只算尾行"的优化；
        #         decode / target_verify / draft_extend 都不适用
        #     · not skip_late_layers
        #         mid-chunk（每个请求在这个 chunk 之后仍有 ≥ SWA_WINDOW 个
        #         prompt token）时，晚层算出来的行没人读，直接不跑晚层，
        #         自然也不需要尾段元数据
        #   注意 ② 阶段 CP 还没切分，所以这里建的是【整批】版本；
        #   CP 生效时下游会用 convert_late_layer_tail_to_hcu_cp 再转一次。
        self.tail_forward_metadata = (
            self._build_late_layer_tail_metadata(forward_batch)
            if self.enable_decoder_swa_bounded_replay
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not self.skip_late_layers
            else None
        )

        if self.token_to_kv_pool.request_window is not None:
            self.token_to_kv_pool.request_window.activate(
                self.forward_metadata.core_attn_metadata.request_window_layout
            )

    def prepare_prefill_shared_read_snapshot(
        self, forward_batch: ForwardBatch, *, num_qo_tokens: int
    ) -> None:
        # Sparse prefill otherwise reads req_to_token/full_to_swa lazily in its
        # first layer. DFLASH/DSPARK have no later prefill draft-extend reader;
        # CP shards the query layout that this global snapshot assumes.
        metadata = self.forward_metadata
        if self.token_to_kv_pool.request_window is not None:
            return
        if isinstance(metadata, DSV4Metadata):
            metadata.prefill_shared_reads_snapshotted = False
        snapshot_shared_prefill_reads = (
            envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.get()
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and self.model_runner.spec_algorithm.is_dflash_family()
            and not is_cp_active(forward_batch)
        )
        if not snapshot_shared_prefill_reads:
            return

        assert isinstance(metadata, DSV4Metadata)
        # The tail never takes the sparse path, so it carries no chunk cache.
        use_sparse_prefill = (
            not get_platform().is_sm120
            and metadata.late_layer_tail is None
            and (
                num_qo_tokens > _LARGE_INDEXER_QUERY_THRESHOLD
                or envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get()
            )
        )
        if use_sparse_prefill:
            metadata.sparse_prefill_cache = self._build_sparse_prefill_chunk_cache(
                forward_batch, metadata.core_attn_metadata, num_qo_tokens=num_qo_tokens
            )
        # Marked for dense prefill too: that path reads only core_attn_metadata,
        # which init_forward_metadata already snapshotted.
        metadata.prefill_shared_reads_snapshotted = True

    def _build_sparse_prefill_chunk_cache(
        self,
        forward_batch: ForwardBatch,
        core_attn_metadata: DSV4AttnMetadata,
        *,
        num_qo_tokens: int,
    ) -> SparsePrefillChunkCache:
        """建"本 chunk 的读地址表"——不算 top-k、不搬 KV、不反量化。

        骨架（详细版见 docs/dsv41_forward_skeleton.html 五·5）：
          ⓪ 取几何量：seq_lens / extend_seq_lens（尾段用 tail 那套）
                       query_pos = seq_lens_casual[:num_qo] − 1
                         · CP(HCU) → build_cp_sparse_query_metadata 重算 + real_query_lens
                         · request_window → 用 layout.pos
                       query_lens = 每请求的 query 行数（CP 下是本 rank 交错份额）
          ① query_start_loc = cumsum(query_lens)              每请求的行区间
          ② build_swa_token_ids → swa_token_ids / first_pos / gather_lens / offsets
               swa_token_ids: [total_swa] 每行【整段窗口】的 SWA 池行号（非 top-k）
               total_swa = Σ min(seq, extend + SWA_WINDOW − 1)
          ③ 组装 SparsePrefillChunkCache（纯几何，无 KV 值）
          ④ 预算 c0：combine_topk_swa_indices(topk=0) → ratio 0 层的最终读集合
                     （输入 chunk-invariant，算一次 40 层复用）
        懒算（第一次 ensure_compressed(ratio)）：
          ⑤ c_max = max(max_seq_len // ratio, 1)；查页表把压缩域【全集】的
             逻辑位置翻成物理 slot → flat_token_ids，并给出 workspace 的
             compressed_base / swa_base

        ★ 为什么必须给"全集"而不是 top-k：挑选要求先给全部候选打分，打分要求
          先反量化全部，反量化要求先搬全部页 —— 只搬选中页会构成循环依赖。
        ★ HCU 上【会】走到这里（此前注释写反了，已更正）：
          _should_use_sparse_prefill 的门槛只有
            not _is_sm120
            and (allow_cp or not dsa_use_prefill_cp(...) or explicit_cp_override)
            and (q.shape[0] > _LARGE_INDEXER_QUERY_THRESHOLD
                 or SGLANG_OPT_FLASHMLA_SPARSE_PREFILL)
          —— 没有 not _is_hcu()。本仓显式开 FLASHMLA_SPARSE_PREFILL=1
          ⇒ 走 _forward_prefill_sparse ⇒ 走本函数。
          而 a6e47b07fe 给 build_swa_token_ids 加的 `if is_hcu(): return
          dsv41_build_swa_token_ids(...)` 正好证明 HCU 上确实会调用它。
        """
        seq_lens_cpu = forward_batch.seq_lens_cpu
        assert seq_lens_cpu is not None
        # Decoder tails require explicit SWA indices to exclude unwritten history.
        tail = self.forward_metadata.late_layer_tail
        request_layout = core_attn_metadata.request_window_layout
        assert tail is None or request_layout is not None
        extend_seq_lens = forward_batch.extend_seq_lens
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        if tail is not None:
            extend_seq_lens = tail.extend_seq_lens
            extend_seq_lens_cpu = tail.extend_seq_lens_cpu
        assert extend_seq_lens_cpu is not None
        seq_lens_cpu_list = seq_lens_cpu.tolist()
        total_swa = sum(
            min(int(seq_len), int(extend_len) + SWA_WINDOW - 1)
            for seq_len, extend_len in zip(
                seq_lens_cpu_list, extend_seq_lens_cpu, strict=True
            )
        )
        # The current sparse-prefill API uses a required, rank-local query_pos.
        # HCU CP needs physical/real lengths split so dummy rows cannot alias a
        # request's C4/C128 workspace. Keep the device-side metadata path HCU-only.
        query_pos = core_attn_metadata.seq_lens_casual[:num_qo_tokens] - 1
        cp_active = (
            dsa_use_prefill_cp(forward_batch)
            if _is_hcu
            else is_cp_active(forward_batch)
        )
        if request_layout is not None:
            assert not cp_active
            query_pos = request_layout.pos.to(torch.int32)
        if query_pos.shape[0] < num_qo_tokens:
            query_pos = _pad_tensor_to_size(query_pos, num_qo_tokens, value=0)
        real_query_lens = None
        if cp_active:
            if _is_hcu:
                assert forward_batch.extend_start_loc is not None
                query_lens, real_query_lens, query_pos = build_cp_sparse_query_metadata(
                    extend_seq_lens=extend_seq_lens.to(torch.int32),
                    extend_start_loc=forward_batch.extend_start_loc.to(torch.int32),
                    query_positions=query_pos.to(torch.int32).contiguous(),
                    cp_size=get_parallel().attn_cp_size,
                    cp_rank=get_parallel().attn_cp_rank,
                )
            else:
                query_lens = torch.tensor(
                    interleave_rows_per_request(
                        _as_int_list(extend_seq_lens_cpu),
                        get_parallel().attn_cp_rank,
                        get_parallel().attn_cp_size,
                    ),
                    dtype=torch.int32,
                    device=extend_seq_lens.device,
                )
        else:
            query_lens = extend_seq_lens.to(torch.int32)
        return SparsePrefillChunkCache.build(
            seq_lens=forward_batch.seq_lens.to(torch.int32),
            extend_seq_lens=extend_seq_lens.to(torch.int32),
            query_lens=query_lens,
            query_pos=query_pos,
            real_query_seq_lens=real_query_lens,
            req_pool_indices=forward_batch.req_pool_indices.to(torch.int32),
            req_to_token=self.req_to_token,
            full_to_swa=self.token_to_kv_pool.full_to_swa_index_mapping,
            swa_window_size=SWA_WINDOW,
            swa_page_size=self.token_to_kv_pool.get_swa_key_page_size(),
            num_qo_tokens=num_qo_tokens,
            max_seq_len=max(seq_lens_cpu_list),
            total_swa=total_swa,
            request_window_layout=request_layout,
            compact_seq_lens_cpu=(
                tuple(seq_lens_cpu_list)
                if self.is_dsv41
                and request_layout is None
                and _use_dsv41_compact_sparse_prefill_workspace(forward_batch)
                else None
            ),
        )

    def _build_forward_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        max_seq_len_override: Optional[int] = None,
        use_prefill_cuda_graph: bool = False,
    ):
        logical_forward_mode = _get_logical_forward_mode(forward_batch)
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        # Prefill batches carry scheduler-maintained CPU lengths; needs_cpu_seq_lens
        # only controls whether spec overlap publishes a GPU-to-CPU mirror each step.
        seq_lens_cpu = forward_batch.seq_lens_cpu
        assert self.req_to_token_pool.req_to_token is self.req_to_token

        assert self.page_size % 128 == 0
        if max_seq_len_override is None:
            max_seq_len_override = forward_batch.max_seq_len_override
        if max_seq_len_override is not None:
            max_seq_len = max_seq_len_override
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                actual_max_seq_len = int(seq_lens_cpu.max().item())
                if actual_max_seq_len > max_seq_len:
                    raise ValueError(
                        "Prefill CUDA graph max context size is smaller than the "
                        f"live context: {max_seq_len=} < {actual_max_seq_len=}"
                    )
        elif seq_lens_cpu is not None:
            max_seq_len = int(seq_lens_cpu.max().item())
        else:
            max_seq_len = self.MAX_SEQ_LEN_FOR_CAPTURE
        verify_bs = _get_target_verify_bs(forward_batch)
        online_c128_state_slot_offset = self.online_c128_mtp.prepare_forward(
            logical_forward_mode,
            req_pool_indices,
            seq_lens,
            verify_bs=verify_bs,
        )

        if logical_forward_mode.is_decode_or_idle():
            # DSv4 bakes this step's KV write target (c4/c128) into metadata,
            # so slice the shared multi-step out_cache_loc now, not at forward time.
            out_cache_loc = forward_batch.out_cache_loc
            if self.topk > 0 and self.speculative_num_steps > 1:
                out_cache_loc = per_step_draft_out_cache_loc(
                    out_cache_loc,
                    forward_batch.batch_size,
                    self.topk,
                    self.speculative_num_steps,
                )[self.speculative_step_id]
            metadata = self.init_forward_metadata_decode(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                out_cache_loc=out_cache_loc,
            )
        elif self.is_dspark_draft and logical_forward_mode.is_target_verify():
            block_size = int(forward_batch.spec_info.draft_token_num)
            metadata = self.init_forward_metadata_dspark_draft_block(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=forward_batch.out_cache_loc,
                block_size=block_size,
            )
        elif logical_forward_mode.is_target_verify():
            ragged_layout = self._resolve_verify_layout(forward_batch, bs=len(seq_lens))
            metadata = self.init_forward_metadata_target_verify(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=forward_batch.out_cache_loc,
                online_c128_state_slot_offset=online_c128_state_slot_offset,
                ragged_layout=ragged_layout,
            )
        elif logical_forward_mode.is_draft_extend_v2():
            num_tokens_per_req = self.speculative_num_draft_tokens
            assert num_tokens_per_req > 0
            metadata = self.init_forward_metadata_draft_extend(
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                num_tokens_per_req=num_tokens_per_req,
                out_cache_loc=forward_batch.out_cache_loc,
            )
        elif logical_forward_mode.is_prefill():
            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            extend_seq_lens = forward_batch.extend_seq_lens
            assert (
                seq_lens is not None
                and seq_lens_cpu is not None
                and extend_seq_lens is not None
                and extend_seq_lens_cpu is not None
            )
            metadata = self.init_forward_metadata_prefill(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu.tolist(),
                out_cache_loc=forward_batch.out_cache_loc,
                num_tokens=sum(extend_seq_lens_cpu),
                extend_seq_lens=extend_seq_lens,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                extend_start_loc=forward_batch.extend_start_loc,
                need_compress=True,
                use_prefill_cuda_graph=use_prefill_cuda_graph,
                forward_batch=forward_batch,
            )
        else:
            raise NotImplementedError(f"unsupported mode {forward_batch.forward_mode=}")

        return metadata

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: ForwardBatch
    ):
        max_seq_len = forward_batch.max_seq_len_override or self.MAX_SEQ_LEN_FOR_CAPTURE
        self.forward_metadata = self._build_forward_metadata(
            forward_batch,
            max_seq_len_override=max_seq_len,
            use_prefill_cuda_graph=True,
        )
        if self.low_ratio_prefill_graph and forward_batch.forward_mode.is_extend():
            for ratio in self.low_ratios:
                self._source_projection_buffers(
                    forward_batch.out_cache_loc.shape[0], ratio
                )
        return self.forward_metadata

    def _source_projection_buffers(self, num_tokens: int, ratio: int) -> dict:
        cfg = self.model_runner.model_config.hf_text_config
        heads, dim = int(cfg.index_n_heads), int(cfg.index_head_dim)
        sets = getattr(self, "_source_proj_bufs", None) or {}
        have = sets.get(ratio)
        if have is None or have[0]["q"].shape[0] < num_tokens:
            latent = self.model_runner.model_config.head_dim
            zeros = lambda *shape, dtype: torch.zeros(
                *shape, dtype=dtype, device=self.device
            )
            bufs = {
                "q": zeros(num_tokens, heads, dim, dtype=torch.bfloat16),
                "w": zeros(num_tokens, heads, dtype=torch.bfloat16),
                "kv": zeros(
                    num_tokens,
                    latent,
                    dtype=torch.bfloat16 if ratio == 1 else torch.float32,
                ),
            }
            if ratio == 2:
                bufs["score"] = zeros(num_tokens, latent, dtype=torch.float32)
            # Keep the previous allocations alive: captured graphs still hold them.
            sets[ratio] = [bufs] + (have or [])
            self._source_proj_bufs = sets
        bufs = sets[ratio][0]
        return {name: buf[:num_tokens] for name, buf in bufs.items()}

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch: Optional[ForwardBatch] = None,
    ) -> None:
        # The padded static batch still carries live seq/extend lens, so the
        # online c128 prefill plan stays batch-specific.
        metadata_batch = (
            static_forward_batch if static_forward_batch is not None else forward_batch
        )
        max_seq_len = (
            metadata_batch.max_seq_len_override or self.MAX_SEQ_LEN_FOR_CAPTURE
        )
        static_metadata = self._build_forward_metadata(
            metadata_batch,
            max_seq_len_override=max_seq_len,
            use_prefill_cuda_graph=True,
        )
        assert isinstance(capture_metadata, DSV4Metadata)
        capture_metadata.refresh_for_breakable_cuda_graph_replay_(static_metadata)
        self.forward_metadata = capture_metadata

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if self._dsv4_bf16_flashmla_decode:
            self._allocate_dsv4_bf16_flashmla_workspace(
                "combined",
                max_num_tokens,
                ceil_align(SWA_WINDOW, PAGE_INDEX_ALIGNED_SIZE),
            )
            self._allocate_dsv4_bf16_flashmla_workspace(
                "combined",
                max_num_tokens,
                ceil_align(SWA_WINDOW, PAGE_INDEX_ALIGNED_SIZE)
                + ceil_align(self.c4_topk, PAGE_INDEX_ALIGNED_SIZE),
            )
            self._allocate_dsv4_bf16_flashmla_workspace(
                "combined",
                max_num_tokens,
                ceil_align(SWA_WINDOW, PAGE_INDEX_ALIGNED_SIZE)
                + ceil_align(
                    max(self.max_context_len // 128, 1), PAGE_INDEX_ALIGNED_SIZE
                ),
            )
        self.cuda_graph_metadata_of_bucket_and_bs: Dict[
            _GraphBucket,
            Dict[
                int,
                Union[
                    DSV4Metadata,
                    DSV4RawDecodeMetadata,
                    DSV4RawVerifyMetadata,
                ],
            ],
        ] = {bucket: {} for bucket in _GraphBucket}
        self.draft_extend_num_tokens_per_req = (
            max_num_tokens // max_bs if max_bs > 0 else 1
        )
        if self.is_draft_runner:
            # Draft-extend SWA write-target buffer; bound as a [:num_tokens]
            # view and refilled outside the graph each step.
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                max_num_tokens, dtype=torch.int32, device=self.device
            )
        # Verify metadata never extracts the mask. No skip_prefill notion here.
        self._verify_mask = maybe_create_verify_mask(
            is_draft_runner=self.is_draft_runner,
            skip_prefill=False,
            max_bs=max_bs,
            max_context_len=self.max_context_len,
            num_draft_tokens=self.speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
        )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def replay_cuda_graph_metadata_from(
        self,
        bs: int,
        temp_metadata: Union[
            DSV4Metadata,
            DSV4RawVerifyMetadata,
            DSV4RawDecodeMetadata,
        ],
        bucket: _GraphBucket,
    ) -> None:
        bucket_metadata = self.cuda_graph_metadata_of_bucket_and_bs[bucket]
        chosen_metadata = bucket_metadata.get(bs)
        if chosen_metadata is None:
            bucket_metadata[bs] = temp_metadata
            self.forward_metadata = temp_metadata
            return
        chosen_metadata.copy_(temp_metadata)
        self.forward_metadata = chosen_metadata

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def on_after_cuda_graph_warmup(self):
        metadata = self.forward_metadata
        if isinstance(metadata, DSV4Metadata) and isinstance(
            metadata.core_attn_metadata, DSV4AttnMetadata
        ):
            core = metadata.core_attn_metadata
            core.c0_flashmla_metadata = _create_flashmla_metadata()
            if core.has_c4:
                core.c4_flashmla_metadata = _create_flashmla_metadata()
            if core.has_c128:
                core.c128_flashmla_metadata = _create_flashmla_metadata()
            if 1 in core.low_ratios:
                core.c1_flashmla_metadata = _create_flashmla_metadata()
            if 2 in core.low_ratios:
                core.c2_flashmla_metadata = _create_flashmla_metadata()

        # Warmup upgraded raw->full on the host; restore raw so capture
        # re-runs the upgrade inside the graph.
        current_raw = getattr(self, "_current_capture_raw", None)
        if current_raw is not None:
            self.forward_metadata = current_raw

    # ---- DeepSeek V4.1 ratio 1/2 compressor and indexer, torch bring-up path ----

    def forward_low_ratio_sources(
        self,
        *,
        layer,
        x,
        q_lora,
        positions,
        forward_batch: ForwardBatch,
        run_compressor: bool = True,
        run_indexer: bool = True,
    ) -> None:
        """Runs on every ratio 1/2 layer before its attention."""
        # ==================================================================
        # V4.1 ratio 1/2（C1/C2）source 层的统一入口：attention 之前跑两件事
        #
        #   ① compressor：x → 投影 → (ratio=2 时成对池化) → 写 C1/C2 KV 池
        #   ② indexer   ：x / q_lora → 打分 → top-k 选块 → 写 sparse page/raw 索引
        #   两者都只是"生产者"：产物由随后的 attention 读，本函数不返回任何东西。
        #
        # ── 谁调本函数（自顶向下；行号在 models/deepseek_v4.py）────────────
        #   MqaAttentionBase.forward()                                    :2849
        #   ├─ 块 6 prepare 三分支（互斥，见 :2849 的块 2 说明）
        #   │   ├─ enable_multi_stream :2923 → _forward_prepare_multi_stream :1725
        #   │   │                             ratio 0/4/128 专用，不碰本函数
        #   │   ├─ low_ratio_multi_stream :2962
        #   │   │      → _forward_prepare_low_ratio_multi_stream :1789
        #   │   │        ├─ :1815  run_indexer=False     只跑 compressor（旁路流）
        #   │   │        └─ :1834  run_compressor=False  只跑 indexer（旁路流）
        #   │   └─ else → _forward_prepare :2105
        #   │             ★ HCU 上 V4.1 Flash 的所有层都落这一支（见块 2 的逐条分析）
        #   └─ 块 3 C1/C2 source 层 :2699（compress_ratio in (1,2) 且本层有模块）
        #       ├─ BCG 分支 :2709 → bcg_deepseek_v4_low_ratio_sources
        #       │                   → deepseek_v4_low_ratio_sources :910
        #       │                   → get_attn_backend().forward_low_ratio_sources :942
        #       └─ 其余     :2715 → attn_backend.forward_low_ratio_sources（eager）
        #
        #   ★ 为什么"一路到 CP 版本"只可能来自块 3：
        #     另外两条多流路径与 CP extend 互斥 ——
        #       · low_ratio_multi_stream 只在 decode / target_verify 成立（:2962），
        #         而 CP 分支要求 extend（见下 ③）；
        #       · enable_multi_stream 显式排除 compress_ratio in (1,2)（:2933），
        #         并且要求 not is_cp_active()。
        #     ⇒ prefill CP 下的 C1/C2 层，必然从块 3 进本函数 → 命中 ③。
        #
        # ── 内部分流（按顺序判断，命中即结束）─────────────────────────────
        #   ① is_idle()                          → 空闲批，直接返回
        #   ② encoder_swa_replay                 → 强制 run_compressor=False
        #        重放只补 SWA KV，压缩状态上一轮已写过；indexer 视开关照跑
        #   ③ dsa_use_prefill_cp(fb) and is_extend()
        #        → _forward_low_ratio_sources_cp :4601          【CP 路径】
        #        ★ 位置在 ④ 之前：只要本批真的在 prefill CP 中，就优先走 CP 版，
        #          不会被 prefill graph 分支截走。
        #        dsa_use_prefill_cp 的三个条件（dsa/utils.py:443）：
        #          attn_cp_metadata 非空 + is_dsa_enable_prefill_cp() +
        #          effective_forward_mode 是 context_parallel_extend
        #   ④ is_extend() and _low_ratio_in_prefill_graph()
        #        → 图内 BCG 路径：
        #          _bcg_low_ratio_source_projections 先把 q/w/kv(可能 score) 投影
        #          写进常驻 buffer（_source_projection_buffers），再调
        #          _low_ratio_compress_torch / _low_ratio_index_topk_captured。
        #          成立条件 = low_ratio_prefill_graph（dense fp4 indexer + sm100+）
        #                    且当前真在 breakable cuda graph 内。
        #   ⑤ 其余（decode / target_verify / eager prefill）
        #        → _low_ratio_compress :4916（内部再分 decode/verify/fused/torch）
        #          _low_ratio_index_topk :5315（内部再分 HCU / decode / prefill）
        #
        # ── 入参 ─────────────────────────────────────────────────────────
        #   run_compressor / run_indexer：两个独立开关，供多流路径把两件事拆到
        #   不同 stream 且不重复执行。块 3 调本函数时不传 kwargs → 两者都是 True。
        #   x 的"行"语义由调用方决定：块 3 传整批本地行；CP 下 all-gather 在被调
        #   方内部完成（x 仍是本地行）。
        # ==================================================================
        # ① 空闲批（PD 分离下 P 侧没有活时也会被调一次）：什么都不做，别写任何池
        if forward_batch.forward_mode.is_idle():
            return
        # ② encoder 的 SWA replay：只补 SWA KV，压缩状态上一轮已写过 → 关掉 compressor
        #    （indexer 不受影响，照常由下面的 run_indexer 决定跑不跑）
        if forward_batch.encoder_swa_replay:
            run_compressor = False
        # ③ 【CP 路径】prefill + CP 同时成立 → 交给 CP 版，且打完就返回
        #    · dsa_use_prefill_cp 的三个条件：attn_cp_metadata 非空、
        #      is_dsa_enable_prefill_cp()、effective_forward_mode 是 context_parallel_extend
        #    · x 进来时是【本 rank 的本地行】，all-gather 在 CP 版内部完成
        #    · 放在 ④ 之前，避免被 prefill graph 分支截走
        if dsa_use_prefill_cp(forward_batch) and forward_batch.forward_mode.is_extend():
            self._forward_low_ratio_sources_cp(
                layer=layer,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                run_compressor=run_compressor,
                run_indexer=run_indexer,
            )
            return
        # ④ 准备两行的"归属"：req[k] = 第 k 行属于哪个请求；pos[k] = 该行的位置
        #    C2 的配对靠 req/pos 判"伙伴是否在批内"，所以这两个量必须与 x 逐行对齐
        meta = self.forward_metadata
        hoisted_req = getattr(meta, "low_ratio_req_indices", None)
        hoisted_pos = getattr(meta, "low_ratio_pos_i64", None)
        if (
            hoisted_req is not None
            and hoisted_pos is not None
            and hoisted_pos.shape[0] == positions.shape[0]
        ):
            # 图捕获场景：metadata 里已 hoist（按 bucket 长度），长度与 positions 对齐才可用；
            # eager break 时拿到的是 live 行，长度对不上 → 落到 else 现算
            # Bucket-sized under the prefill graph; an eager break sees the
            # live rows only and falls through.
            req, pos = hoisted_req, hoisted_pos
        else:
            # eager：现算 token→请求 的展开映射（repeat_interleave(req_pool_indices, extend_lens)）
            req = token_req_indices(forward_batch, num_tokens=positions.shape[0])
            pos = positions          # eager 下入参 positions 就是未切分的批级位置
        # ⑤ 【prefill graph 路径】投影先写进常驻 buffer，再交给 compress —— 注意这里
        #    projected= 的用法与 CP 优化完全同构（先投影、后压缩），只是没有 gather
        if (
            forward_batch.forward_mode.is_extend()
            and self._low_ratio_in_prefill_graph()
        ):
            # 取本层形状对应的常驻 buffer（kv / score / q / w），避免图内再分配
            bufs = self._source_projection_buffers(x.shape[0], layer.compress_ratio)
            # 图内一次性把 compressor 与 indexer 需要的投影全算完（写进 bufs）
            _bcg_low_ratio_source_projections(layer, x, q_lora, pos, bufs)
            if run_compressor and layer.compressor is not None:
                # 压缩：projected 传进去后，_low_ratio_compress_torch 不再碰 x
                #   （C2 的配对/池化仍然在它内部、用 req/pos 在【全序列】上做）
                self._low_ratio_compress_torch(
                    layer,
                    x,
                    req,
                    pos,
                    projected=(bufs["kv"], bufs.get("score")),
                    fuse_index_store=(x.is_cuda and _supports_index_k_rope_pack()),
                    fuse_rope_fq_store=True,
                )
            if run_indexer and layer.indexer is not None:
                # indexer：直接用 bufs 里已算好的 q / w 打分，不重复投影
                self._low_ratio_index_topk_captured(layer, bufs["q"], bufs["w"])
            return
        # ⑥ 【兜底路径】decode / target_verify / eager prefill（HCU 上 V4.1 的正常层不走这里）
        #    _low_ratio_compress 内部再按 decode/verify/fused/torch 分流，
        #    投影由它自己做（x 就是全序列，没有 CP 切分）
        if run_compressor and layer.compressor is not None:
            self._low_ratio_compress(layer, x, req, pos, forward_batch)
        if run_indexer and layer.indexer is not None:
            self._low_ratio_index_topk(layer, x, q_lora, req, pos, forward_batch)

    def _forward_low_ratio_sources_cp(
        self, *, layer, x, q_lora, positions, forward_batch, run_compressor, run_indexer
    ) -> None:
        # 调用者唯一：forward_low_ratio_sources 的 ③ 分支（prefill CP + extend）。
        #   · 块 3 → 入口 → 这里，调用方不传 kwargs，两个开关都是默认 True；
        #   · 两条多流入口到不了这里（模式门与 CP extend 互斥，见入口注释）；
        #   · 单测会直接调本函数，从而绕过入口的 idle / replay / CP 三道门。
        #
        # ==================================================================
        # 一句话职责（原注释：Every rank writes the whole prompt's compressed
        # state, scoring its own rows.）
        #   · compressor：把 hidden all-gather 成全序列，再压缩 → 每个 rank 都写
        #     一份完整的 C1/C2（所以开 CP 不省压缩 KV 显存，省显存靠 LayerSplit）
        #   · indexer：只对本地那 1/8 query 行打分（x[:num_local]），K 仍是全局的
        #
        # 下面把每个量的"公式 + 行序语义"写死。任何 CP gather 优化只要动到其中
        # 一条，正确性就不成立 —— 汇总见本段末尾的【正确性不变量】。
        # ==================================================================
        #
        # 【量 1】total —— 全局 extend token 数（不含执行 padding）
        #   HCU  : sum(extend_seq_lens_cpu)
        #          原因：legacy round-robin 的 attn_cp_metadata 不填 total_seq_lens
        #   非HCU: int(cp_meta.total_seq_lens)
        #   ★ 不能写成 x.shape[0] * cp_size：本地行按 max_rank_len 补齐，乘出来会
        #     把各 rank 的 padding 也算进全局 token 数。
        #
        # 【量 2】q_lens_cpu[r] —— 本 rank 在请求 r 上持有多少行
        #   非 tail:
        #     q_lens_cpu = interleave_rows_per_request(extend_lens, rank, cp_size)
        #     对请求 r 的全局区间 [start, end)（start = 前面各请求长度之和）：
        #       count_r = floor((end-1-rank)/cp_size) - floor((start-1-rank)/cp_size)
        #     含义：区间内满足 "全局 token index % cp_size == rank" 的行数，
        #     与模型入口的 cp_round_robin_input_ids（= input_ids[rank::cp_size]）同源。
        #   tail:
        #     q_lens_cpu = tail.local_lens_cpu
        #     尾段是"每请求最后 min(128, extend) 行"，本 rank 占其中 1/cp；
        #     行号不是简单取模，由 _late_layer_tail_cp_layout 用
        #     local_index / pad_rows / gather_index 三件套算好。
        #
        # 【量 3】num_local = sum(q_lens_cpu)
        #   = 本 rank 真正持有的行数；x[:num_local] 即本地行，顺序与切分前一致。
        #
        # 【量 4】req_global[k] / pos_global[k] —— 全局第 k 行的归属与绝对位置
        #   非 tail:
        #     req_global = token_req_indices(fb, num_tokens=total)
        #                = repeat_interleave(req_pool_indices, extend_seq_lens)
        #                  （HCU 下 total 恰等于 sum(extend_lens)，不产生补行）
        #     pos_global = fb.positions[:total]   ← 批级 positions 是【未切分】的
        #   tail:
        #     tail.req_global / tail.pos_global，长度 = Σ尾长，行序 = 尾段全局序
        #   两者长度都必须是 total（tail 下为 Σ尾长），且与 x_global 逐行对应。
        #
        # 【量 5】x_global —— gather 后按全局序截断
        #     x_global = cp_materialize_global_token_order(x)[:total]
        #   gather 原始输出长度 = cp_size × max_rank_len（rank-major，各 rank 尾部
        #   带 padding），重排成全局序有两条实现：
        #     · 常规：view(cp, max_len).transpose(0, 1).reshape  → 交错序
        #     · tail：output[gather_index]                      → 直接映射到全局尾序
        #   末尾 [:total] 砍掉 padding。
        #   ★ 不变量：x_global[k] 就是全局第 k 个 token（请求拼接序、请求内 0..n-1）。
        #
        # 【量 6】indexer 侧（全部本地）
        #     x_local   = x[:num_local]
        #     pos_local = positions[:num_local]  ← 入参 positions 是【已切分】的本地行
        #     q_lens    = _low_ratio_hcu_query_lens(...) 或 tensor(q_lens_cpu)
        #                 （前者是 MQA prep 的 device 版，语义与 q_lens_cpu 相同）
        #     req_local = repeat_interleave(req_pool_indices, q_lens, num_local)
        #   req_global 与 req_local 的差别只在行集合（全局 vs 本地），不是两套 id 语义。
        #
        # ==================================================================
        # 【正确性不变量】—— CP gather 优化的红线
        #   I1 行序：x_global 必须是全局 token 序，不能是 rank-major，也不能是本地序
        #   I2 对齐：(x_global[k], req_global[k], pos_global[k], c1/c2_out_loc[k],
        #            raw_out_loc[k]) 五项必须指同一个 token
        #   I3 邻接：ratio=2 的 _low_ratio_pair_partners 用
        #              (req[k] == req[k-1]) and (pos[k] == pos[k-1] + 1)
        #            判断"伙伴在批内"；只有全局序成立。本地 round-robin 下 pos 步长
        #            = cp_size，判定全假 → 伙伴只能从 ring state 读，而它本轮尚未
        #            写过 → 成对池化取到旧值/空值。
        #            ★ I3 约束的是【配对发生的位置】（gather 之后、池化之前），
        #              与【投影发生的位置】无关：project 是逐 token 的线性变换，
        #              gather(project(x_local)) == project(gather(x_local))。
        #              所以"先本地投影、再 gather、再配对"结构上完全等价，安全。
        #   I4 槽位域：c1_out_loc / c2_out_loc / raw_out_loc 都按【全局 pos】索引，
        #            长度 = 全局 token 数；raw_out_loc == 0 表示该行是执行 padding。
        #   I5 本地前缀：x[:num_local] / positions[:num_local] 必须是本 rank 的行，
        #            且组内顺序与切分前一致（indexer 依赖它 + 全局 K 才能算对 top-k）。
        #
        #   因此以下几类"优化"会直接破坏正确性：
        #     · 只 gather 尾段 / 只 gather 命中页   → 破坏 I1、I2、I4
        #     · 先本地【池化】再 gather latent      → 破坏 I3：配对跨 rank 边界，
        #       两半各自在本 rank 上找不到对方，只能回落到 ring state（本轮未写）
        #       → 静默算错。红线是"配对前必须已 gather"，不是"投影前必须已 gather"。
        #     · 每个 rank 只提交部分行              → 破坏 I1（行序错位）
        #     · 用本地 positions 冒充全局 positions → 破坏 I2、I4（RoPE 相位与槽位双错）
        #     · 把 indexer 的 K 也本地化            → top-k 只在 1/8 KV 上选，漏 key
        #   以下优化不触碰上述不变量，是安全的：
        #     · 先本地投影、再 gather 未池化的 (kv, score)（gather 512 维而非 hidden，
        #       通信量约降 8 倍）；只要配对仍发生在 gather 之后的全序列上，结果与
        #       现状严格等价。唯一风险是 GEMM 形状变化（M=T vs M=T/8）可能走不同
        #       kernel 带来舍入差异 → 需用容差对拍，而不是逐位相等。
        #     · 分块 gather（chunk，只改峰值显存）
        #     · gather 前做量化传输（精度问题需数值验证，不是结构问题）
        #     · 把 launch / finish 拆到 comm stream（只改时序，不改行序与对齐）
        # ==================================================================
        #
        # q_lens_cpu 在 bounded replay 下取的是尾段长度（tail.local_lens_cpu），
        # 因为晚层只处理尾行。
        cp_meta = forward_batch.attn_cp_metadata
        # Legacy HCU round-robin metadata does not populate total_seq_lens.
        # Exclude execution padding from the compressor's request-indexed state.
        # 【量 1】total = 全局 extend token 数 = sum(extend_seq_lens_cpu)
        #   · HCU 的 legacy metadata 没有 total_seq_lens，只能自己求和；
        #   · 非 HCU 用 cp_meta.total_seq_lens（语义相同）。
        #   这个数同时是 pos_global 的截断长度、c*_out_loc/raw_out_loc 的有效长度；
        #   ★ 不能用 cp_size * x.shape[0]，那会把 max_rank_len 的补齐行算进来。
        total = (
            sum(_as_int_list(forward_batch.extend_seq_lens_cpu))
            if _is_hcu
            else int(cp_meta.total_seq_lens)
        )
        tail = self.forward_metadata.late_layer_tail
        # 【量 2 + 量 4】两条分支产出同一组语义，只是行集合不同：
        #   常规 = 整批全局行序；tail = 尾段全局行序（Σ尾长，按请求分组、组内原序）
        if tail is not None:
            # tail：行集合是"每请求最后 min(128, extend) 行"的并集。
            #   local_lens_cpu[r]  = 本 rank 在该请求尾段里的行数
            #   req_global[k]      = 全局尾段第 k 行的请求号
            #   pos_global[k]      = 该行的绝对位置
            #   三者由 _late_layer_tail_cp_layout 依据
            #   local_index / pad_rows / gather_index 生成，长度 = Σ尾长。
            q_lens_cpu = tail.local_lens_cpu
            req_global, pos_global = tail.req_global, tail.pos_global
        else:
            # 非 tail：count_r = floor((end-1-rank)/cp) - floor((start-1-rank)/cp)，
            #   即请求 r 的全局区间 [start, end) 内 index % cp == rank 的行数。
            q_lens_cpu = interleave_rows_per_request(
                _as_int_list(forward_batch.extend_seq_lens_cpu),
                get_parallel().attn_cp_rank,
                get_parallel().attn_cp_size,
            )
            # req_global = repeat_interleave(req_pool_indices, extend_seq_lens)
            #   HCU 下 total 恰为 sum(extend_lens)，因此不会给 padding 行补请求号；
            # pos_global 取【未切分】的批级 positions，长度截到 total。
            req_global = token_req_indices(forward_batch, num_tokens=total)
            pos_global = forward_batch.positions[:total].to(torch.int64)
        # 【量 3】num_local = Σ 本 rank 每请求行数 = 本 rank 实际持有的行数
        num_local = sum(q_lens_cpu)
        if run_compressor and layer.compressor is not None:
            # ── 【CP gather 优化落点】（2026-11，已实测）──────────────────────
            #   现状：先 gather hidden（5120 维 bf16 = 10240 B/token）→ compress
            #         内部再对全序列 project（每个 rank 各算一遍）。
            #   可改为（与现状严格等价，因为 project 是逐 token 线性）：
            #     projected = project(x[:num_local])                   # 只算本地 1/8 行
            #     kv, score = cp_materialize_global_token_order(projected)[:total]
            #     self._low_ratio_compress_torch(..., projected=(kv, score))
            #   ★ 只把【投影】提前；【配对】仍必须发生在 gather 之后（见上文 I3）。
            #   实测收益：单次 CP 源层代价 3.78 → 2.10 ms（−44.5%）；
            #             端到端 +1.0~1.4%（trace 与 prefill-only 两条独立测量）。
            #   开关：SGLANG_DSV41_CP_SRC_GATHER_PROJECTED（1=新路径，0=现状）
            #
            # 【量 5】gather 出行序，再按全局 token 数截断：
            #   原始输出 = cp_size × max_rank_len（rank-major，各 rank 尾部有 padding）
            #   → 重排成全局序（常规=transpose 交错；tail=output[gather_index]）
            #   → [:total] 砍掉 padding
            # ★ I1/I2：此后 x_global[k] 必须与 req_global[k] / pos_global[k] /
            #   c1|c2_out_loc[k] / raw_out_loc[k] 指同一个 token。
            x_global = cp_materialize_global_token_order(
                x.contiguous(), forward_batch, torch.cuda.current_stream()
            )[:total]
            self._low_ratio_compress_torch(
                layer,
                x_global,
                req_global,
                pos_global,
                fuse_index_store=(
                    x_global.is_cuda and _supports_index_k_rope_pack()
                ),
                fuse_rope_fq_store=True,
            )
        # ── ③ indexer 侧：只处理【本 rank 的行】，不做集合通信 ──────────────
        #   与压缩器的根本区别：
        #     · 压缩器要【写】全序列的 KV → 必须先 gather 出 x_global；
        #     · indexer 只【读】自己这些 query 行的 top-k → 本地行就够。
        #   它读的 index-K 是每 rank 全量副本（ratio 1/2 不走 LS 分片），
        #   所以整条路径没有跨 rank 依赖。
        if run_indexer and layer.indexer is not None:
            # 非 HCU（NVIDIA 等）：走通用实现。
            #   它的寻址基于 page_table（按页读 index-K），所以不需要
            #   HCU 那套 dense-fp4 / torch 的分支；传完本地行直接 return。
            if not _is_hcu:
                self._low_ratio_index_topk(
                    layer,
                    x[:num_local],                        # hidden 的本地真实行（砍掉 pad）
                    q_lora[:num_local],                   # q_lora 的本地真实行：query 链的低秩中间量
                    None,                                 # page_table 由实现内部自建，这里不预传
                    positions[:num_local].to(torch.int64),  # 本地行的【绝对位置】：给 RoPE 用
                    forward_batch,
                    rows_per_request=q_lens_cpu,          # 每请求行数：用来切"请求边界"
                )
                return                                    # 通用实现已处理完，不走下面的 HCU 分支

            # 【量 6】indexer 只吃本地前缀（I5）：
            #   x / positions 进来时已经是切分后的本地行，顺序与切分前一致，
            #   所以 [:num_local] 就是"本 rank 的行集合"，不需要任何重排。
            #   注意 pos_local 是【本地】位置，绝不能拿去当 pos_global 用（I2/I4）。
            x_local = x[:num_local]                       # 本 rank 的真实 hidden 行
            q_lora_local = q_lora[:num_local]             # 对应的 q_lora 行（indexer 的 query 输入）
            pos_local = positions[:num_local].to(torch.int64)  # 对应的绝对位置（RoPE 相位）

            # 每请求行数的设备端版本：优先用 HCU 的 MQA-prep kernel 直接产出
            #   （省一次 CPU→GPU 拷贝 + 一次 tensor 构造）；拿不到就回退。
            q_lens = self._low_ratio_hcu_query_lens(
                forward_batch, pos_local, q_lens_cpu
            )
            if q_lens is None:
                # 回退：把 CPU 侧的 list 搬上设备。int32 与 kernel 的入参类型一致。
                q_lens = torch.tensor(q_lens_cpu, dtype=torch.int32, device=x.device)

            # 两条实现，按"是否有 dense fp4 indexer kernel"选：
            #   有 → extend 专用 kernel（一次算完多个请求的 top-k）
            #   无 → torch 回退（逐请求循环/向量化实现）
            if self._use_dense_fp4_prefill_indexer(forward_batch):
                # 专用实现：q_lens 用来在 kernel 内恢复请求边界，
                #   q_lens_cpu 供 kernel 启动前在 CPU 侧算 grid/offset。
                self._low_ratio_index_topk_extend(
                    layer,
                    x_local,                              # 本地 hidden 行
                    q_lora_local,                         # 本地 q_lora 行
                    pos_local,                            # 本地绝对位置
                    forward_batch,
                    q_lens=q_lens,                        # 设备端每请求行数
                    q_lens_cpu=q_lens_cpu,                # CPU 端每请求行数（用于 launch 参数）
                )
            else:
                # torch 回退：要先把"每请求一个槽位号"展开成"每行一个槽位号"。
                req_order = forward_batch.req_pool_indices.to(torch.int64)
                #   repeat_interleave(每请求号, 每请求行数)：
                #     请求 A 3 行、B 1 行 → [A,A,A,B]
                #   output_size=num_local 是硬约束：输出长度必须等于真实行数，
                #     否则会把 pad 行也算进来（q_lens 之和本来就等于 num_local，
                #     显式给定只是防止异常输入静默扩容）。
                req_local = torch.repeat_interleave(
                    req_order,
                    q_lens.to(torch.int64),
                    output_size=num_local,
                )
                # 逐行实现：req_local 用于按请求取各自的压缩状态/页表，
                #   req_order 另传一份（请求级），供内部做每请求的循环边界。
                self._low_ratio_index_topk_torch(
                    layer,
                    x_local,                              # 本地 hidden 行
                    q_lora_local,                         # 本地 q_lora 行
                    req_local,                            # 每行的请求槽位号（长度 = num_local）
                    pos_local,                            # 每行的绝对位置
                    req_order=req_order,                  # 每请求槽位号（长度 = bs）
                )

    def _low_ratio_hcu_query_lens(self, forward_batch, pos, q_lens_cpu):
        if (
            not _is_hcu
            or os.environ.get("SGLANG_HCU_OPT_DSV41_MQA_PREP", "1") != "1"
            or forward_batch.forward_mode != ForwardMode.EXTEND
            or getattr(forward_batch, "_original_forward_mode", None)
            not in (None, ForwardMode.EXTEND)
            or getattr(forward_batch, "actual_forward_mode", ForwardMode.EXTEND)
            != ForwardMode.EXTEND
            or not isinstance(self.forward_metadata, DSV4Metadata)
            or not self._use_dense_fp4_prefill_indexer(forward_batch)
            or not _hcu_mqa_prep_available()
        ):
            return None
        cp_metadata = forward_batch.attn_cp_metadata
        if not isinstance(cp_metadata, InterleaveContextParallelMetadata):
            from sglang.srt.layers.attention.dsa.utils import (
                is_dsa_prefill_cp_round_robin_split,
            )
            from sglang.srt.layers.utils.hcu_cp_utils import ContextParallelMetadata

            # Legacy HCU CP uses the same original-row round-robin ownership.
            if not isinstance(
                cp_metadata, ContextParallelMetadata
            ) or not is_dsa_prefill_cp_round_robin_split():
                return None
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            is_in_breakable_cuda_graph,
        )

        if is_in_breakable_cuda_graph() or torch.cuda.is_current_stream_capturing():
            return None
        bs = len(q_lens_cpu)
        if pos.ndim != 1 or pos.dtype != torch.int64 or not pos.is_contiguous():
            return None
        if sum(q_lens_cpu) != pos.shape[0]:
            return None
        inputs = (
            (forward_batch.seq_lens, (torch.int32, torch.int64)),
            (forward_batch.req_pool_indices, (torch.int64,)),
        )
        if any(
            value is None
            or value.ndim != 1
            or value.shape[0] != bs
            or value.dtype not in dtypes
            or value.device != pos.device
            or not value.is_contiguous()
            for value, dtypes in inputs
        ):
            return None
        if (
            self.req_to_token.ndim != 2
            or self.req_to_token.dtype != torch.int32
            or self.req_to_token.device != pos.device
            or not self.req_to_token.is_contiguous()
        ):
            return None
        metadata = self.forward_metadata
        tail = metadata.late_layer_tail
        if tail is not None:
            query_lens = tail.local_lens
            if (
                query_lens is None
                or query_lens.shape != (bs,)
                or query_lens.dtype not in (torch.int32, torch.int64)
                or query_lens.device != pos.device
                or not query_lens.is_contiguous()
            ):
                return None
        else:
            if getattr(cp_metadata, "local_index", None) is not None:
                return None
            for value in (
                forward_batch.extend_start_loc,
                forward_batch.extend_seq_lens,
            ):
                if (
                    value is None
                    or value.shape != (bs,)
                    or value.dtype != torch.int32
                    or value.device != pos.device
                    or not value.is_contiguous()
                ):
                    return None
        if metadata.low_ratio_query_lens is None:
            if tail is None:
                from lightop import dsv41_mqa_query_lens

                parallel = get_parallel()
                query_lens = dsv41_mqa_query_lens(
                    forward_batch.extend_start_loc,
                    forward_batch.extend_seq_lens,
                    parallel.attn_cp_size,
                    parallel.attn_cp_rank,
                )
            else:
                query_lens = query_lens.to(torch.int32)
            metadata.low_ratio_query_lens = query_lens
        return metadata.low_ratio_query_lens

    def _low_ratio_compress(self, layer, x, req, pos, forward_batch) -> None:
        if forward_batch.forward_mode.is_decode():
            self._low_ratio_compress_decode(layer, x, req, pos)
        elif (
            forward_batch.forward_mode.is_target_verify()
            and not self.is_dspark_draft
            and layer.compress_ratio in (1, 2)
            and layer.compressor.use_fused_compress
            and read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT
            and self.speculative_num_draft_tokens is not None
            and self.speculative_num_draft_tokens > 1
            and x.shape[0]
            == forward_batch.batch_size * self.speculative_num_draft_tokens
        ):
            # Static verify is request-major with consecutive positions; compact
            # verify has variable block lengths and keeps the general path.
            self._low_ratio_compress_fused(
                layer, x, req, pos, draft_len=self.speculative_num_draft_tokens
            )
        elif (
            layer.compressor.use_fused_compress
            and forward_batch.forward_mode.is_extend_without_speculative()
            and forward_batch.extend_start_loc is not None
        ):
            # DP padding extends extend_seq_lens but not extend_start_loc, whose
            # length is the request count; padded rows belong to no request.
            start_loc = forward_batch.extend_start_loc
            seq_lens = forward_batch.extend_seq_lens[: start_loc.shape[0]]
            self._low_ratio_compress_fused(
                layer,
                x,
                req,
                pos,
                extend_offsets=(start_loc.to(torch.int32), seq_lens.to(torch.int32)),
            )
        else:
            self._low_ratio_compress_torch(
                layer,
                x,
                req,
                pos,
                fuse_index_store=(
                    x.is_cuda
                    and _supports_index_k_rope_pack()
                    and (
                        forward_batch.forward_mode.is_extend()
                        or (
                            forward_batch.forward_mode.is_target_verify()
                            and layer.compressor.use_fused_compress
                        )
                    )
                ),
                fuse_rope_fq_store=forward_batch.forward_mode.is_extend(),
            )

    def _low_ratio_in_prefill_graph(self) -> bool:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )

        return self.low_ratio_prefill_graph and is_in_breakable_cuda_graph()

    def _low_ratio_compress_decode(self, layer, x, req, pos) -> None:
        # Projection layout and fused-write support are fixed together at load time.
        if layer.compressor.use_fused_compress:
            self._low_ratio_compress_fused(layer, x, req, pos)
            return
        if layer.compress_ratio == 1:
            core = self.forward_metadata.core_metadata
            kv, _ = layer.compressor.project(x)
            slots = torch.where(
                core.c1_out_loc >= 0, core.c1_out_loc, torch.zeros_like(core.c1_out_loc)
            )
            self._low_ratio_write_group(
                layer,
                kv,
                slots,
                pos,
                fuse_index_store=(
                    x.is_cuda
                    and _supports_index_k_rope_pack()
                ),
            )
            return
        if not x.is_cuda:
            self._low_ratio_compress_torch(layer, x, req, pos)
            return

        from sglang.kernels.ops.attention.dsv4.c2_decode_pool import c2_decode_pool

        core = self.forward_metadata.core_metadata
        state = self.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
        kv, score = layer.compressor.project(x)
        pooled, group_pos, slots = c2_decode_pool(
            kv,
            score,
            pos,
            core.raw_out_loc,
            core.c2_out_loc,
            req,
            state.kv_score_buffer.kv,
            state.kv_score_buffer.score,
            state.kv_score_buffer.shape[0] - 1,
            ring_size=state.ring_size,
        )
        self._low_ratio_write_group(
            layer,
            pooled,
            slots,
            group_pos,
            fuse_index_store=_supports_index_k_rope_pack(),
        )

    def _low_ratio_compress_fused(
        self, layer, x, req, pos, *, draft_len=1, extend_offsets=None
    ) -> None:
        """Decode or target-verify; an extend batch passes ``extend_offsets``, the int32
        (first row, row count) of each request."""
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            c1_decode_norm_rope_store,
            c2_decode_norm_rope_store,
            c2_prefill_norm_rope_store,
        )
        # The JIT writer has a portable HIP FP4 encoder as well as the CUDA
        # intrinsic path. Keep norm, RoPE, both quantization stages and the
        # paged cache store in one launch on both backends.
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
            index_k_norm_rope_pack_store,
        )
        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        compressor = layer.compressor
        layer_id = layer.layer_id
        # Contiguous complex64 freqs_cis gives a real/imag-interleaved view without copying.
        freqs_cis = torch.view_as_real(layer.freqs_cis).flatten(-2)
        kv_cache = pool.get_extra_key_buffer_for_write(layer_id)
        page_size = pool.get_extra_key_page_size(layer_id)
        # The pool's page format: V4, or the V4.1 fp8 / fp4 layouts.
        kv_layout = (
            KVLayout.UNIFORM_FP8
            if pool.uniform_fp8
            else pool.get_extra_key_layout(layer_id)
        )
        if layer.compress_ratio == 1:
            # At ratio 1, c1_out_loc equals the int64 raw_out_loc supplied by the scheduler.
            latent = c1_decode_norm_rope_store(
                compressor.wkv(x),
                compressor.norm.weight.data,
                pos,
                core.raw_out_loc,
                compressor.norm.eps,
                freqs_cis,
                kv_cache,
                page_size=page_size,
                layout=kv_layout,
            )
            out_loc = core.c1_out_loc
        else:
            # CompressStatePool stores each request's pending pairs in a position ring.
            # KVAndScore rows use | kv | score |, addressed as req * ring_size + pos % ring_size.
            state = pool.get_attention_compress_states(layer_id)
            args = (
                compressor.project_fused(x),
                state.kv_score_buffer.kv_score,
                compressor.norm.weight.data,
                pos,
                req,
                core.raw_out_loc,
                compressor.norm.eps,
                freqs_cis,
                kv_cache,
            )
            if extend_offsets is None:
                latent = c2_decode_norm_rope_store(
                    *args,
                    page_size=page_size,
                    ring_size=state.ring_size,
                    draft_len=draft_len,
                    layout=kv_layout,
                )
            else:
                latent = c2_prefill_norm_rope_store(
                    *args,
                    *extend_offsets,
                    page_size=page_size,
                    ring_size=state.ring_size,
                    layout=kv_layout,
                )
            out_loc = core.c2_out_loc

        indexer = layer.indexer
        if indexer is not None and indexer.owns_k:
            # out_loc is -1 for an incomplete group and 0 for padding;
            # the kernel suppresses both stores.
            assert out_loc is not None
            if pool.low_ratio_index_k_is_split(layer_id):
                # ROCm keeps the index-K payload and scales in two buffers
                from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
                    store_index_k_split,
                )

                return store_index_k_split(
                    pool, layer, indexer, latent, freqs_cis, pos, out_loc, layer_id
                )
            index_k_norm_rope_pack_store(
                indexer.forward_wk(latent),
                indexer.k_norm.weight.data,
                indexer.k_norm.eps,
                freqs_cis,
                pos,
                out_loc,
                pool.get_index_k_with_scale_buffer(layer_id),
                ratio=layer.compress_ratio,
            )

    def _low_ratio_compress_torch(
        self, layer, x, req, pos, projected=None, *, fuse_index_store=False,
        fuse_rope_fq_store=False,
    ) -> None:
        """C1/C2 的「投影 → 配对 → 池化 → 归一化 → 写入」总入口。

        ==================================================================
        入参：三个维度的语义，别混
        ==================================================================
            x         hidden，【仅当 projected is None 时才被读】。可以是 None。
            projected 预先算好的 (kv, score)——CP 优化路径在 gather 后传进来：
                        · C2：kv/score 各 [T, 512]，fp32（fused 时是 [T,1024] 已切开）
                        · C1：kv=[T, 512]，score=None
                      传了它就等于告诉本函数"投影已完成，别再碰 x"。
            req       每行的请求槽位号（长度 = 行数）；C2 配对用它判"同一请求"。
            pos       每行的位置。★ 它同时决定行数：num_tokens = pos.shape[0]。
                        · CP 下传 pos_global（gather 后的全序列位置）
                        · decode 传本地位置（decode 不切 CP）
            fuse_index_store    写 KV 时顺带写 index-K（只在 owns_k 的层生效）
            fuse_rope_fq_store  融合 RoPE + fp4 伪量化；也是下面融合池化的前提条件之一

        ==================================================================
        三条出口
        ==================================================================
            ① num_tokens == 0  → 空批，直接返回
            ② ratio == 1 (C1)  → 无配对、无池化，kv 直接写（组 = 单个 token）
            ③ ratio == 2 (C2)  → 找配对伙伴 → 池化(+norm) → 按组起点写
        """
        # 本层 attention 的元数据：提供 c1_out_loc / c2_out_loc / raw_out_loc
        #   （写入目标槽位、以及"哪些行是执行 padding"）
        core = self.forward_metadata.core_metadata
        # 行数只认 pos 的长度：它在 CP 下是全局序、decode 下是本地序，
        #   两种调用方各自保证长度正确；不能改用 x.shape[0]（可能被 pad 过）。
        num_tokens = pos.shape[0]
        # 投影只在没预计算时执行。projected 非 None 时 x 完全不被读（可为 None）。
        #   注意这里先投影再判空：空批时投影是 [0, 5120] 的 GEMM，无副作用。
        kv, score = projected if projected is not None else layer.compressor.project(x)
        if not num_tokens:
            # 空批（例如某个源层没有分到任何行）：不碰 out_loc，直接返回。
            return
        if layer.compress_ratio == 1:
            # ── C1（ratio 1）：每 token 一个 latent，没有配对/池化 ──
            #   kv 就是 [T, 512] 的投影结果（bf16），
            #   写入时由 _low_ratio_write_group 内部做 finish()（转 bf16 + RMSNorm）。
            self._low_ratio_write_group(
                layer,
                kv,                                    # 未归一化的 latent
                core.c1_out_loc[:num_tokens],          # 每行的目标槽位（C1 一 token 一槽）
                pos,                                   # 每行自己的位置（group_pos = pos）
                fuse_index_store=fuse_index_store,     # 顺带写 index-K（owns_k 层）
                fuse_rope_fq_store=fuse_rope_fq_store, # RoPE + fp4 融合写入
            )
            return

        # ── C2（ratio 2）：每 2 个 token 池化成 1 个 latent ──
        # 第一步：找配对伙伴。返回两个与 kv/score 同形状的张量：
        #   · 伙伴在本批内（相邻行且 req/pos 连续）→ 取上一行（roll）
        #   · 否则（段首、或跨 chunk）→ 从 ring state（compress_state）取
        # pad 掩码 = "该行是执行 padding"：pad 行不参与配对判断，
        #   用 raw_out_loc == 0 来识别（0 号槽是专门的 dummy 槽）。
        partner_kv, partner_score = self._low_ratio_pair_partners(
            layer_id=layer.layer_id,
            kv=kv,
            score=score,
            req=req,
            pos=pos,
            pad=core.raw_out_loc[:num_tokens] == 0,
        )
        # 融合池化的产物（已做 RMSNorm）；None 表示走了下面的 torch 回退。
        normalized_latent = None
        # ── 融合池化 vs torch 池化：10 个前置条件，全满足才融合 ──
        #   ① fuse_rope_fq_store：调用方已声明要融合写入（与下面写入侧配套）
        #   ② _is_hcu：lightop 的 dsv41_pool_pairs_norm 只有 HCU 有
        #   ③ attn_cp_size > 1：这是 CP 路径的优化，单卡不走
        #   ④ SGLANG_HCU_OPT_DSV41_CP_POOL_NORM：开关（默认开）
        #   ⑤ kv.is_cuda：kernel 只吃设备张量
        #   ⑥ kv.dtype == fp32：融合 kernel 在 fp32 上做 softmax/加权
        #   ⑦ kv.shape[-1] == 512：kernel 写死了 head_dim=512
        #   ⑧ kv.stride(-1) == 1：要求最后一维连续（gather 后切片仍满足）
        #   ⑨ norm.weight 是 fp32/bf16：kernel 的模板只实例化了这两种
        #   ⑩ norm.weight 连续：kernel 按连续读
        if (
            fuse_rope_fq_store
            and _is_hcu
            and get_parallel().attn_cp_size > 1
            and os.environ.get("SGLANG_HCU_OPT_DSV41_CP_POOL_NORM", "1") == "1"
            and kv.is_cuda
            and kv.dtype == torch.float32
            and kv.shape[-1] == 512
            and kv.stride(-1) == 1
            and layer.compressor.norm.weight.dtype in (torch.float32, torch.bfloat16)
            and layer.compressor.norm.weight.is_contiguous()
            and _get_cp_pool_pairs_norm() is not None
        ):
            # 一个 kernel 完成：逐通道 softmax 加权池化 + RMSNorm
            #   α[t][d] = softmax_t(score)，out[d] = norm(Σ α·kv)
            #   省掉池化与 norm 之间的中间张量（[T, 512] 的 fp32 往返）
            normalized_latent = _get_cp_pool_pairs_norm()(
                partner_kv, kv, partner_score, score,
                layer.compressor.norm.weight, layer.compressor.norm.eps,
            )
            # 融合路径下 pooled 不再使用（结果在 normalized_latent 里）
            pooled = None
        else:
            # torch 回退：先 stack 成 [n, 2, D]（2 = 伙伴/自己），
            #   再由 pool_pairs 在 dim=1 上 softmax + 加权求和 → [n, D]
            #   注意这里【只池化、不 norm】，norm 由写入侧的 finish() 完成。
            pooled = layer.compressor.pool_pairs(
                torch.stack([partner_kv, kv], dim=1),
                torch.stack([partner_score, score], dim=1),
            )
        # 组位置：同一对的 2 个 token 要用【组起点】的位置，
        #   因为池化后只落一个槽、只加一次 RoPE。
        #   pos 奇数 → pos-1；偶数 → pos 自己。
        group_pos = torch.where(pos % 2 == 1, pos - 1, pos)
        # C2 的写入槽位：同一对的 2 行会拿到【同一个】槽位；
        #   负值表示该行没有有效槽（未配对 / 被丢弃）。
        out_loc = core.c2_out_loc[:num_tokens]
        # 负数槽位统一改成 0（dummy 槽）：这些行仍会写进去，但不会被任何 query 读到，
        #   这样 kernel 不需要处理"无效索引"的边界分支。
        slots = torch.where(out_loc >= 0, out_loc, torch.zeros_like(out_loc))
        # 写入：pooled 与 normalized_latent 二选一（另一个是 None）：
        #   · pooled 非 None      → 内部 compressor.finish(pooled) 做 bf16 + RMSNorm
        #   · normalized_latent   → 已归一化，直接进 RoPE + 量化
        # 组位置 group_pos 决定 RoPE 相位与写入槽（同一对共用一个）。
        self._low_ratio_write_group(
            layer, pooled, slots, group_pos, fuse_index_store=fuse_index_store,
            fuse_rope_fq_store=fuse_rope_fq_store,
            normalized_latent=normalized_latent,
        )

    def _low_ratio_pair_partners(
        self, *, layer_id, kv, score, req, pos, pad
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """为 ratio=2（C2）找「每行的前一个 token」的 (kv, score)。

        ==================================================================
        为什么 C2 需要"前一个 token"
        ==================================================================
        C2 是 2:1 压缩：把同一请求里位置 (2m, 2m+1) 两个 token 的【本层投影】
        合并成一个 C2 条目（池化 + RMSNorm，槽位 = pos >> 1）。
        所以每一行 k 都要拿到 pos-1 那一行的 (kv, score)。

        ★ 两份输入都是【同一层、同一份投影】的相邻行，
          与 C1（ratio=1 层）写进 KV 池的内容没有关系：
          C1/C2 是不同层、不同权重，C2 不从 C1 派生。

        ==================================================================
        partner 的两个来源（由 in_batch 二选一）
        ==================================================================
          ① 批内（in_batch[k] = True）
             req 相同 且 pos[k] == pos[k-1] + 1 → torch.roll(kv/score, 1)
             ★ 只有【全局 token 序】下这个判定才成立。CP round-robin 的本地序里
               相邻行相差 cp_size，判定全假 → 本函数必须在 gather 之后调用
               （见 _forward_low_ratio_sources_cp 的 I3）。

          ② 跨批 / 跨 chunk（in_batch[k] = False）
             → 从本层 ring state 读 carried（上一次 forward 写进去的 kv/score）
             ★ 时间上依赖"上一轮已经写过"，所以本轮必须先读后写。

        ==================================================================
        本函数同时负责「写回 ring」
        ==================================================================
        · 所有读（carried）发生在写（set_state_by_state_loc）之前：
          同一地址既读又写，顺序错就会把本轮的值当成"前一个 token"。
        · 只保留每个请求最后 ring_size 行 → 每行写入落在互不相同的活槽位，
          即使 prefill chunk 比 ring 还长也不会互相覆盖。
        · CP 下每个 rank 都持有相同的全序列投影 → 各 rank 写进去的内容一致，
          与旧路径（gather hidden 后各 rank 自己 project）等价。
        """
        # 本层私有的压缩状态（按 layer_id 取，不是全局共享）
        state = self.token_to_kv_pool.get_attention_compress_states(layer_id)
        ring = state.ring_size           # 能回看多少个 token（跨 chunk 配对的窗口）
        num_tokens = pos.shape[0]        # CP 下 = 全局行数；decode 下 = 本地行数
        if not num_tokens:
            return kv, score             # 空批：没有行要配对，也不要写 ring

        if _is_hcu and os.environ.get("SGLANG_HCU_OPT_DSV41_PAIR_PARTNERS", "1") == "1":
            # HCU 快路径：读 partner + 写回 ring 全在 lightop 一个 kernel 里完成，
            #   语义与下面 torch 版逐行等价；kv_score_buffer.kv_score 就是 ring 本体。
            from lightop.attention import dsv41_pair_partners

            return dsv41_pair_partners(
                kv, score, req, pos, pad, state.kv_score_buffer.kv_score, ring
            )

        # ① 先读：取 pos-1 对应的 ring 槽位（pad 行置 -1 → 读不到，交给 in_batch 兜底）
        read_pos = (pos - 1).masked_fill(pad, -1)
        carried = state.get_state_by_state_loc(
            state.translate_from_req_position_to_state_loc(req, read_pos)
        )
        # ② 判定"伙伴是否在本批内"：同请求 + 位置连续 + 两行都不是 padding
        in_batch = torch.zeros_like(pad)
        in_batch[1:] = (
            (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & ~pad[1:] & ~pad[:-1]
        )
        # ③ 批内用 roll，批外（跨 chunk）用 carried；两路都是"本层自己的投影"
        partner_kv = torch.where(in_batch[:, None], torch.roll(kv, 1, 0), carried.kv)
        partner_score = torch.where(
            in_batch[:, None], torch.roll(score, 1, 0), carried.score
        )

        # ④ 再写：把本轮 kv/score 落回 ring，供下一次 forward 当 partner 用
        # All reads above precede every write, and keeping only a request's last
        # ring_size rows leaves each write a distinct live slot, even when a
        # prefill chunk is longer than the ring.
        keep = ~pad
        if num_tokens > ring:
            keep[:-ring] &= (req[:-ring] != req[ring:]) | pad[ring:]
        write_pos = pos.masked_fill(~keep, -1)
        state.set_state_by_state_loc(
            state.translate_from_req_position_to_state_loc(req, write_pos),
            KVAndScore.from_kv_score(kv=kv, score=score),
        )
        return partner_kv, partner_score

    def _low_ratio_write_group(
        self,
        layer,
        pooled,
        slots,
        group_pos,
        *,
        fuse_index_store=False,
        fuse_rope_fq_store=False,
        normalized_latent=None,
    ) -> None:
        pool = self.token_to_kv_pool
        latent = (
            layer.compressor.finish(pooled)
            if normalized_latent is None
            else normalized_latent
        )
        freqs = layer.freqs_cis[group_pos]
        # Index keys come from the pre-RoPE latent, so publish them first. Stored
        # as fp4 (per-32 ue8m0, no hadamard), matching the reference indexer.
        if layer.indexer is not None and layer.indexer.owns_k:
            if (
                fuse_index_store
                and latent.is_cuda
                and _supports_index_k_rope_pack()
                and latent.dtype == torch.bfloat16
                and layer.indexer.index_head_dim == 128
            ):
                from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
                    index_k_rope_pack,
                )

                indexer = layer.indexer
                k = indexer.k_norm(indexer.forward_wk(latent))
                index_k_rope_pack(
                    k,
                    freqs,
                    indexer.rope_head_dim,
                    cache=pool.get_index_k_with_scale_buffer(layer.layer_id),
                    loc=slots,
                )
            else:
                pool.set_index_k_fp4(
                    layer_id=layer.layer_id,
                    loc=slots,
                    cache_k=layer.indexer.index_keys(latent, freqs),
                )
        if pool.get_extra_key_layout(layer.layer_id) is KVLayout.V41_FP4:
            # The fp4 cache stores e2m1 codes: the kernel rotates the tail and
            # rounds once, with no fake quantization in between.
            pool.set_extra_key_buffer_fused(
                layer_id=layer.layer_id, loc=slots, cache_k=latent, freqs_cis=freqs
            )
            return
        # The fp8 FlashMLA caches requantize the FP4/E4M3 latent into their layout.
        if (
            fuse_rope_fq_store
            and _is_hcu
            and os.environ.get("SGLANG_HCU_OPT_DSV41_ROPE_FQ_STORE", "1") == "1"
            and latent.is_cuda
            and latent.dtype == torch.bfloat16
            and latent.is_contiguous()
            and latent.shape[-1] == 512
            and layer.rope_head_dim == 64
            and not pool.uniform_fp8
            and not pool._unified_kv
            and pool.dtype != torch.bfloat16
            and pool.get_extra_key_layout(layer.layer_id) is KVLayout.V4
            # The baseline pool only accepts freqs_cis for V41_FP4. A V4
            # implementation must explicitly advertise the extended contract;
            # otherwise use the single RoPE + store fallback below.
            and getattr(pool, "supports_fp8_rope_fq_store", False) is True
        ):
            # Preserve LayerSplit ownership and payload invalidation. Nonowners
            # skip the fused work as well as the store; latent stays pre-RoPE.
            pool.set_extra_key_buffer_fused(
                layer_id=layer.layer_id, loc=slots, cache_k=latent, freqs_cis=freqs
            )
            return
        latent = _rope_fq4(latent, freqs, layer.rope_head_dim, compressed_kv=True)
        pool.set_extra_key_buffer_fused(
            layer_id=layer.layer_id, loc=slots, cache_k=latent
        )

    def _low_ratio_index_topk(
        self,
        layer,
        x,
        q_lora,
        req,
        pos,
        forward_batch,
        *,
        rows_per_request=None,  # NOTE: only used in CP
    ) -> None:
        if _is_hcu:
            return self._hcu_low_ratio_index_topk(layer, x, q_lora, req, pos, forward_batch)
        is_source = layer.indexer.is_candidate_source
        is_consumer = layer.indexer.uses_candidates
        ratio = layer.compress_ratio
        published = self.forward_metadata.candidate_metadata
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                skip_candidate_filtering,
                skip_low_ratio_indexer,
            )

            if skip_low_ratio_indexer(ratio):
                return
            if skip_candidate_filtering():
                is_source = is_consumer = False

            inputs = self._make_low_ratio_decode_indexer_inputs(
                layer, x, q_lora, req, pos, mode
            )
            if is_source:
                published = self.decode_candidates.publish_decode(inputs)
                self._publish_candidate_metadata(published)
            elif is_consumer:
                self.decode_candidates.consume_decode(inputs, published)
            else:
                self.full_topk_indexer.topk_decode(inputs)
        else:
            inputs = self._make_low_ratio_prefill_indexer_inputs(
                layer, x, q_lora, req, pos, forward_batch, rows_per_request
            )
            if is_source:
                published = self.prefill_candidates.publish_prefill(inputs)
                self._publish_candidate_metadata(published)
            elif is_consumer:
                self.prefill_candidates.consume_prefill(inputs, published)
            else:
                self.full_topk_indexer.topk_prefill(inputs)

    def _low_ratio_index_topk_captured(self, layer, projected_q, projected_w) -> None:
        if _is_hcu:
            return self._low_ratio_index_topk_prefill_graph(layer, None, projected_q, projected_w)
        ratio = layer.compress_ratio
        indexer = layer.indexer
        core = self.forward_metadata.core_metadata
        metadata = (
            self.forward_metadata.c1_indexer_metadata
            if ratio == 1
            else self.forward_metadata.c2_indexer_metadata
        )
        assert metadata is not None, f"no prefill graph indexer metadata for {ratio = }"
        if indexer.uses_candidates or indexer.is_candidate_source:
            # Inside the window every block is a candidate: the full top-k applies.
            width = metadata.max_compressed_seq_len
            assert (
                width <= indexer.candidate_topk_blocks * indexer.candidate_block_size
            ), f"prefill graph indexer width {width} exceeds the candidate window"
        inputs = CapturedPrefillInputs(
            indexer=indexer,
            layer_id=layer.layer_id,
            q=projected_q,
            weights=projected_w,
            paged_metadata=metadata,
            out_page_indices=core.sparse_page_indices(ratio),
            out_raw_indices=core.sparse_raw_indices(ratio),
        )
        self.full_topk_indexer.topk_prefill_captured(inputs)

    def _make_low_ratio_decode_indexer_inputs(self, layer, x, q_lora, req, pos, mode):
        ratio = layer.compress_ratio
        metadata = (
            self.forward_metadata.c1_indexer_metadata
            if ratio == 1
            else self.forward_metadata.c2_indexer_metadata
        )
        assert metadata is not None, f"no decode indexer metadata for {ratio = }"
        return DecodeInputs(
            indexer=layer.indexer,
            layer_id=layer.layer_id,
            compress_ratio=ratio,
            freqs_cis=layer.freqs_cis,
            x=x,
            q_lora=q_lora,
            positions=pos,
            req_rows=req,
            paged_metadata=metadata,
            is_verify=mode.is_target_verify(),
            out_page_indices=self.forward_metadata.core_metadata.sparse_page_indices(
                ratio
            ),
        )

    def _make_low_ratio_prefill_indexer_inputs(
        self,
        layer,
        x,
        q_lora,
        req,
        pos,
        forward_batch,
        rows_per_request,
    ) -> PrefillInputs:
        core = self.forward_metadata.core_metadata
        tail = self.forward_metadata.late_layer_tail
        if rows_per_request is not None:
            rows_per_request_device = async_h2d(
                rows_per_request, dtype=torch.int32, device=x.device
            )
        elif tail is not None:
            rows_per_request = tail.extend_seq_lens_cpu
            rows_per_request_device = tail.extend_seq_lens
        else:
            rows_per_request = _as_int_list(forward_batch.extend_seq_lens_cpu)
            rows_per_request_device = forward_batch.extend_seq_lens
        return PrefillInputs(
            indexer=layer.indexer,
            layer_id=layer.layer_id,
            compress_ratio=layer.compress_ratio,
            freqs_cis=layer.freqs_cis,
            x=x,
            q_lora=q_lora,
            positions=pos,
            req_rows=req,
            req_pool_indices=forward_batch.req_pool_indices,
            kv_page_table=core.page_table,
            seq_lens_cpu=_as_int_list(forward_batch.seq_lens_cpu),
            rows_per_request=rows_per_request,
            rows_per_request_device=rows_per_request_device,
            out_raw_indices=core.sparse_raw_indices(layer.compress_ratio),
            out_page_indices=(
                core.sparse_page_indices(layer.compress_ratio)
                if self._low_ratio_prefill_reads_page_indices(forward_batch)
                else None
            ),
        )

    def _low_ratio_prefill_reads_page_indices(self, forward_batch: ForwardBatch):
        # The negation of the sparse-prefill gate in forward(), which reads only
        # raw_indices; the query-count clause is dropped, so this errs to True.
        return (
            self.trtllm_attn
            or not forward_batch.forward_mode.is_extend_without_speculative()
            or get_platform().is_sm120
            or self.tail_forward_metadata is not None
            or self.forward_metadata.late_layer_tail is not None
            or self.token_to_kv_pool.request_window is not None
            or not envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get()
        )

    def _publish_candidate_metadata(self, published: Optional[CandidateMetadata]):
        if published is None:
            return
        self.forward_metadata.candidate_metadata = published
        tail_metadata = self.tail_forward_metadata
        if tail_metadata is None or tail_metadata is self.forward_metadata:
            return
        tail = tail_metadata.late_layer_tail
        tail_metadata.candidate_metadata = published.tail(
            tail.local_lens_cpu
            if tail.cp_metadata is not None
            else tail.extend_seq_lens_cpu
        )

    # HCU preserves the validated LightOp dense/paged indexer and graph ABI.
    # Non-HCU dispatch above uses main's v41_indexer protocols.
    def _hcu_low_ratio_index_topk(self, layer, x, q_lora, req, pos, forward_batch) -> None:
        is_decode_or_verify = (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        if is_decode_or_verify:
            if _is_sm100_or_newer() or self.use_lightop_paged_indexer:
                # DeepGEMM pairs verify rows by request id; decode has one row each.
                req_ids = None if forward_batch.forward_mode.is_decode() else req
                self._low_ratio_index_topk_decode(layer, x, q_lora, pos, req_ids)
            else:
                self._low_ratio_index_topk_sm90_decode(layer, x, q_lora, req, pos)
        elif (
            self._use_dense_fp4_prefill_indexer(forward_batch)
            and (_is_hcu or _is_sm100_or_newer())
        ):
            self._low_ratio_index_topk_extend(layer, x, q_lora, pos, forward_batch)
        else:
            self._low_ratio_index_topk_torch(layer, x, q_lora, req, pos)

    @staticmethod
    def _use_dense_fp4_prefill_indexer(forward_batch) -> bool:
        return (
            not envs.SGLANG_DSV41_TORCH_PREFILL_INDEXER.get()
            and _has_dense_fp4_indexer()
            and forward_batch.forward_mode.is_extend()
            and forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

    def _low_ratio_index_topk_extend(
        self, layer, x, q_lora, pos, forward_batch, *, q_lens=None, q_lens_cpu=None
    ) -> None:
        # CP supplies rank-local query lengths; KV lengths remain global.
        if q_lens is None:
            tail = self.forward_metadata.late_layer_tail
            if tail is not None:
                q_lens, q_lens_cpu = tail.extend_seq_lens, tail.extend_seq_lens_cpu
            else:
                q_lens = forward_batch.extend_seq_lens
                q_lens_cpu = _as_int_list(forward_batch.extend_seq_lens_cpu)
        assert q_lens_cpu is not None
        self._low_ratio_index_topk_dense(
            layer, x, q_lora, pos, forward_batch, q_lens, q_lens_cpu
        )

    def _hcu_prefill_candidate_blocks(self, indexer, lc_per_req, q_lens_cpu):
        if (
            not _is_hcu
            or os.environ.get("SGLANG_HCU_OPT_DSV41_CANDIDATE_LOGITS", "1") != "1"
            or not _hcu_candidate_logits_available()
            or not indexer.uses_candidates
            or indexer.is_candidate_source
            or indexer.candidate_block_size != 8
            or indexer.n_local_heads != 32
            or max(lc_per_req, default=0) <= indexer.candidate_topk_blocks * 8
        ):
            return None
        candidate = self.forward_metadata.candidate_metadata
        if not isinstance(candidate, CandidateMasks):
            return None
        blocks = getattr(candidate, "request_block_ids", None)
        if blocks is None or len(blocks) != len(q_lens_cpu):
            return None
        if any(
            block.dim() != 2
            or block.shape[0] != rows
            or rows > 65535
            or block.dtype != torch.int32
            or (block.shape[1] and block.stride(1) != 1)
            for block, rows in zip(blocks, q_lens_cpu)
        ):
            return None
        return blocks

    def _low_ratio_index_topk_dense(
        self, layer, x, q_lora, pos, forward_batch, q_lens, q_lens_cpu
    ) -> None:
        from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
            quantize_fp4_indexer_tensor,
        )

        # EP/TP pads execution rows without adding requests. repeat_interleave
        # with output_size larger than sum(q_lens) leaves invalid K offsets;
        # native dense indexers assume every offset addresses their K buffer.
        # Keep padded sparse-page rows at -1 and score only real queries (rank
        # local lengths under CP, including a late-layer tail when present).
        num_queries = sum(q_lens_cpu)
        assert num_queries <= pos.shape[0]
        x, q_lora, pos = x[:num_queries], q_lora[:num_queries], pos[:num_queries]

        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        ratio = layer.compress_ratio
        indexer = layer.indexer
        page_indices = core.sparse_page_indices(ratio)
        raw_indices = core.sparse_raw_indices(ratio)

        seq_lens_cpu = _as_int_list(forward_batch.seq_lens_cpu)
        assert seq_lens_cpu is not None
        device = pos.device
        # Visible compressed positions per request at its newest token; the
        # per-token count (pos + 1) // ratio bounds each row below.
        lc_per_req = [s // ratio for s in seq_lens_cpu]
        empty_mask = torch.zeros(0, 0, dtype=torch.bool, device=device)
        num_tokens = pos.shape[0]
        # TODO(candidate): move this to candidate indexer
        if not any(lc_per_req) or num_tokens == 0:
            page_indices.fill_(-1)
            if raw_indices is not None:
                raw_indices.fill_(-1)
            if indexer.is_candidate_source:
                self.forward_metadata.candidate_metadata = CandidateMasks(
                    request_masks=[empty_mask for _ in lc_per_req]
                )
            return
        if _is_hcu and indexer.uses_candidates and not indexer.is_candidate_source:
            from sglang.srt.layers.attention.dsv4.prefill_sparse_lightop import (
                consume_prefill_candidate_sparse,
                prefill_paged_sparse_enabled,
            )

            if prefill_paged_sparse_enabled() and consume_prefill_candidate_sparse(
                pool=pool,
                indexer=indexer,
                layer_id=layer.layer_id,
                x=x,
                q_lora=q_lora,
                freqs_cis=layer.freqs_cis,
                positions=pos,
                req_to_token=self.req_to_token,
                request_pool_indices=forward_batch.req_pool_indices,
                lc_per_request=lc_per_req,
                rows_per_request=q_lens_cpu,
                candidate_metadata=self.forward_metadata.candidate_metadata,
                compress_ratio=ratio,
                page_indices=page_indices,
                raw_indices=raw_indices,
                budget_bytes=_TORCH_INDEXER_SCORE_BUDGET_BYTES,
            ):
                return
        page_indices.fill_(-1)
        if raw_indices is not None:
            raw_indices.fill_(-1)
        use_hcu_prep = (
            isinstance(self.forward_metadata, DSV4Metadata)
            and self.forward_metadata.low_ratio_query_lens is not None
            and q_lens is self.forward_metadata.low_ratio_query_lens
        )
        if use_hcu_prep:
            metadata = self.forward_metadata.low_ratio_dense_metadata.get(ratio)
            if metadata is None:
                from lightop import dsv41_mqa_prefill_metadata

                metadata = _LowRatioDenseMetadata(
                    *dsv41_mqa_prefill_metadata(
                        forward_batch.seq_lens,
                        q_lens,
                        pos,
                        forward_batch.req_pool_indices,
                        self.req_to_token,
                        ratio,
                        sum(lc_per_req),
                        max(max(q_lens_cpu, default=0), max(lc_per_req)),
                    )
                )
                self.forward_metadata.low_ratio_dense_metadata[ratio] = metadata
            k_slots = metadata.k_slots
            ks, ke, compress_lens = (
                metadata.ks,
                metadata.ke,
                metadata.compress_lens,
            )
            k_fp4, k_sf = pool.get_low_ratio_index_k_fp4(
                layer.layer_id, k_slots, use_hcu_fused_gather=True
            )
        else:
            if self.dsv41_hcu_indexer_kernels:
                k_slots, starts = _extend_k_slots(
                    self.req_to_token,
                    ratio=ratio,
                    lc_per_req=lc_per_req,
                    req_pool_indices=forward_batch.req_pool_indices,
                    device=device,
                )
            else:
                req_pool_indices = forward_batch.req_pool_indices.to(torch.int64)
                slot_chunks, starts, start = [], [], 0
                for r, lc in enumerate(lc_per_req):
                    starts.append(start)
                    if lc == 0:
                        continue
                    j = torch.arange(lc, device=device)
                    slot_chunks.append(
                        self.req_to_token[req_pool_indices[r], j * ratio].to(
                            torch.int64
                        )
                        // ratio
                    )
                    start += lc
                k_slots = torch.cat(slot_chunks)
            k_fp4, k_sf = pool.get_low_ratio_index_k_fp4(
                layer.layer_id,
                k_slots,
                use_hcu_fused_gather=self.dsv41_hcu_indexer_kernels,
            )

        q = indexer.queries(q_lora, layer.freqs_cis[pos])  # [T, H, 128] fp4 grid
        if not use_hcu_prep:
            compress_lens = ((pos + 1) // ratio).to(torch.int32)
            ks = torch.repeat_interleave(
                torch.tensor(starts, dtype=torch.int32, device=device),
                q_lens.to(torch.int64),
                output_size=num_tokens,
            )

        candidate_blocks = None
        if _is_hcu:
            weights = indexer.head_weights(x).float().contiguous()
            if not use_hcu_prep:
                ke = ks + compress_lens
            candidate_blocks = self._hcu_prefill_candidate_blocks(
                indexer, lc_per_req, q_lens_cpu
            )
            if (
                forward_batch.forward_mode == ForwardMode.EXTEND
                and get_disagg().disaggregation_mode != "decode"
            ):
                from sglang.srt.layers.attention.mqa_logits_utils import (
                    dsv41_mqa_logits_rows_per_chunk,
                )

                rows_per_chunk = dsv41_mqa_logits_rows_per_chunk(
                    num_rows=num_tokens,
                    num_cols=ceil_align(max(lc_per_req), 4),
                    device_index=device.index,
                )
                if rows_per_chunk is not None:
                    self._low_ratio_index_topk_chunked(
                        indexer,
                        q,
                        (k_fp4.contiguous(), k_sf.contiguous()),
                        weights,
                        ks,
                        ke,
                        compress_lens,
                        k_slots,
                        lc_per_req,
                        q_lens_cpu,
                        page_indices,
                        raw_indices,
                        candidate_blocks,
                        rows_per_chunk,
                    )
                    return
            logits = _hcu_dense_fp4_mqa_logits(
                (q.contiguous(), None),
                (k_fp4.contiguous(), k_sf.contiguous()),
                weights,
                ks.contiguous(),
                ke.contiguous(),
                # the fused top-k reads score rows through 16-byte vectors
                ceil_align(max(lc_per_req), 4),
                candidate_blocks=candidate_blocks,
                candidate_query_lens=q_lens_cpu,
            )
        else:
            num_heads = q.shape[1]
            q_fp4, q_sf = quantize_fp4_indexer_tensor(q.flatten(0, 1), rne=True)
            q_fp4 = q_fp4.view(num_tokens, num_heads, 64)
            q_sf = q_sf.view(num_tokens, num_heads)
            weights = indexer.head_weights(x).float()
            logits = _dense_fp4_mqa_logits(
                (q_fp4, q_sf),
                (k_fp4, k_sf),
                weights,
                ks,
                ks + compress_lens,
                # the fused top-k reads score rows through 16-byte vectors
                ceil_align(max(lc_per_req), 4),
            )
        if indexer.is_candidate_source or indexer.uses_candidates:
            self._publish_or_consume_candidates(
                indexer,
                logits,
                compress_lens,
                lc_per_req,
                q_lens_cpu,
                empty_mask,
                logits_already_masked=candidate_blocks is not None,
            )
        topk = indexer.index_topk
        selected = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
        topk_transform_ragged_v2(
            logits, compress_lens, out_offsets=ks, out_indices=selected
        )
        if _is_hcu:
            from lightop.attention import dsv41_ragged_topk_postprocess

            dsv41_ragged_topk_postprocess(
                logits,
                selected,
                ks,
                k_slots,
                page_indices[:num_tokens, :topk],
                raw_indices[:num_tokens, :topk] if raw_indices is not None else None,
                indexer.uses_candidates and not indexer.is_candidate_source,
            )
            return
        if indexer.uses_candidates and not indexer.is_candidate_source:
            selected = mask_topk_scores(logits, selected, ks)
        # ascending positions, padding last: the layout the consumers expect
        unselected = torch.iinfo(torch.int32).max
        selected = selected.masked_fill(selected < 0, unselected).sort(dim=-1).values
        chosen = selected != unselected
        page_indices[:num_tokens, :topk] = torch.where(
            chosen, k_slots[selected.clamp_max(k_slots.shape[0] - 1)], -1
        ).to(torch.int32)
        if raw_indices is not None:
            raw_indices[:num_tokens, :topk] = torch.where(
                chosen, selected - ks[:, None], -1
            )

    def _low_ratio_index_topk_chunked(
        self,
        indexer,
        q,
        kv,
        weights,
        ks,
        ke,
        compress_lens,
        k_slots,
        lc_per_req,
        q_lens_cpu,
        page_indices,
        raw_indices,
        candidate_blocks,
        rows_per_chunk,
    ) -> None:
        from lightop.attention import dsv41_ragged_topk_postprocess

        topk = indexer.index_topk
        width = ceil_align(max(lc_per_req), 4)
        publish = (
            [
                torch.empty((count, 0), dtype=torch.int32, device=q.device)
                for count in q_lens_cpu
            ]
            if indexer.is_candidate_source
            else None
        )
        consume = (
            published_masks(self.forward_metadata.candidate_metadata)
            if publish is None and indexer.uses_candidates
            else None
        )
        # Pack the real Q rows across requests; ks/ke still address the full
        # gathered K, including CP-global history. Only logits are budget-tiled.
        requests = []
        offset = 0
        for request, (lc, count) in enumerate(zip(lc_per_req, q_lens_cpu)):
            if count:
                requests.append((request, lc, offset, offset + count))
            offset += count
        step = (
            min(rows_per_chunk, 65535)
            if candidate_blocks is not None
            else rows_per_chunk
        )
        for start in range(0, offset, step):
            end = min(start + step, offset)
            rows = slice(start, end)
            segments = [
                (request, lc, lo, max(start, lo), min(end, hi))
                for request, lc, lo, hi in requests
                if lo < end and hi > start
            ]
            blocks = (
                [
                    candidate_blocks[request][lo - base : hi - base]
                    for request, _, base, lo, hi in segments
                ]
                if candidate_blocks is not None
                else None
            )
            logits = _hcu_dense_fp4_mqa_logits(
                (q[rows].contiguous(), None),
                kv,
                weights[rows].contiguous(),
                ks[rows].contiguous(),
                ke[rows].contiguous(),
                width,
                candidate_blocks=blocks,
                candidate_query_lens=[hi - lo for _, _, _, lo, hi in segments]
                if blocks is not None
                else None,
            )
            for request, lc, base, lo, hi in segments:
                if not lc:
                    continue
                local_rows = slice(lo - start, hi - start)
                request_rows = slice(lo - base, hi - base)
                if publish is not None:
                    scores = logits[local_rows, :lc]
                    lens = compress_lens[lo:hi, None]
                    scores.masked_fill_(
                        torch.arange(lc, device=q.device)[None, :] >= lens,
                        -torch.inf,
                    )
                    mask, ids = select_candidate_blocks(
                        scores,
                        lens,
                        indexer.candidate_topk_blocks,
                        indexer.candidate_block_size,
                        return_block_ids=True,
                    )
                    if lo == base:
                        publish[request] = torch.empty(
                            (q_lens_cpu[request], ids.shape[1]),
                            dtype=torch.int32,
                            device=q.device,
                        )
                    publish[request][request_rows].copy_(ids)
                    del scores, mask, ids
                elif consume is not None and blocks is None:
                    logits[local_rows, :lc].masked_fill_(
                        ~_prefill_candidate_mask(
                            consume,
                            request,
                            request_rows,
                            lc,
                            indexer.candidate_block_size,
                        ),
                        -torch.inf,
                    )
            selected = torch.empty(
                (end - start, topk), dtype=torch.int32, device=q.device
            )
            topk_transform_ragged_v2(
                logits,
                compress_lens[rows],
                out_offsets=ks[rows],
                out_indices=selected,
            )
            dsv41_ragged_topk_postprocess(
                logits,
                selected,
                ks[rows],
                k_slots,
                page_indices[rows, :topk],
                raw_indices[rows, :topk] if raw_indices is not None else None,
                indexer.uses_candidates and not indexer.is_candidate_source,
            )
            # Release all logits views before allocating the next budget tile.
            del selected, logits
        if publish is not None:
            self.forward_metadata.candidate_metadata = CandidateMasks(
                request_block_ids=publish
            )


    # TODO(candidate): dense-prefill level one / level two inline with masks; move
    # into the candidate indexer as publish_prefill / select_prefill.
    def _publish_or_consume_candidates(
        self,
        indexer,
        logits,
        compress_lens,
        lc_per_req,
        q_lens_cpu,
        empty_mask,
        *,
        logits_already_masked: bool = False,
    ) -> None:
        publish = [] if indexer.is_candidate_source else None
        if publish is None and logits_already_masked:
            # The candidate kernel leaves non-candidate and future positions -inf.
            return
        retain_blocks = (
            publish is not None
            and _is_hcu
            and os.environ.get("SGLANG_HCU_OPT_DSV41_CANDIDATE_LOGITS", "1") == "1"
            and _hcu_candidate_logits_available()
            and indexer.candidate_block_size == 8
            and indexer.n_local_heads == 32
        )
        if publish is not None and _is_hcu:
            from sglang.srt.layers.attention.dsv4.prefill_sparse_lightop import (
                prefill_paged_sparse_enabled,
            )

            retain_blocks = retain_blocks or (
                prefill_paged_sparse_enabled()
                and indexer.candidate_block_size == 8
                and indexer.n_local_heads == 32
            )
        publish_blocks = [] if retain_blocks else None
        consume = (
            None
            if publish is not None
            else published_masks(self.forward_metadata.candidate_metadata)
        )
        j = torch.arange(logits.shape[1], device=logits.device)
        tok_start = 0
        for b, (lc, t_len) in enumerate(zip(lc_per_req, q_lens_cpu)):
            rows = slice(tok_start, tok_start + t_len)
            tok_start += t_len
            if lc == 0 or t_len == 0:
                if publish is not None:
                    publish.append(empty_mask)
                    if publish_blocks is not None:
                        publish_blocks.append(
                            torch.empty((t_len, 0), dtype=torch.int32, device=logits.device)
                        )
                continue
            scores = logits[rows, :lc]
            if publish is None:
                scores.masked_fill_(
                    ~_prefill_candidate_mask(
                        consume, b, slice(None), lc, indexer.candidate_block_size
                    ),
                    -torch.inf,
                )
                continue
            lens = compress_lens[rows, None]
            # the block selection tells unreachable positions apart by -inf
            scores.masked_fill_(j[None, :lc] >= lens, -torch.inf)
            # the block selection pads and pools a copy of its rows; bound that copy
            step = max(1, _TORCH_INDEXER_SCORE_BUDGET_BYTES // (lc * 4))
            selections = [
                select_candidate_blocks(
                    scores[start : start + step],
                    lens[start : start + step],
                    topk_blocks=indexer.candidate_topk_blocks,
                    block_size=indexer.candidate_block_size,
                    return_block_ids=retain_blocks,
                )
                for start in range(0, t_len, step)
            ]
            masks = [item[0] for item in selections] if retain_blocks else selections
            publish.append(masks[0] if len(masks) == 1 else torch.cat(masks))
            if publish_blocks is not None:
                blocks = [item[1] for item in selections]
                publish_blocks.append(blocks[0] if len(blocks) == 1 else torch.cat(blocks))
        if publish is not None:
            self.forward_metadata.candidate_metadata = CandidateMasks(
                request_masks=publish, request_block_ids=publish_blocks
            )

    def _low_ratio_index_topk_prefill_graph(self, layer, pos, q, w) -> None:
        from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
            quantize_fp4_indexer_tensor,
        )

        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        ratio = layer.compress_ratio
        indexer = layer.indexer
        metadata = (
            self.forward_metadata.c1_indexer_metadata
            if ratio == 1
            else self.forward_metadata.c2_indexer_metadata
        )
        assert metadata is not None, f"no prefill graph indexer metadata for {ratio = }"
        assert indexer.n_local_heads == indexer.n_heads
        width = metadata.max_compressed_seq_len
        if indexer.uses_candidates or indexer.is_candidate_source:
            # Every reachable block is a candidate inside the window, so the
            # two-level selection collapses to the plain top-k below.
            assert (
                width <= indexer.candidate_topk_blocks * indexer.candidate_block_size
            ), f"prefill graph indexer width {width} exceeds the candidate window"

        num_tokens, num_heads = q.shape[0], q.shape[1]
        q_fp4, q_sf = quantize_fp4_indexer_tensor(q.flatten(0, 1), rne=True)
        q_fp4 = q_fp4.view(num_tokens, 1, num_heads, 64)
        q_sf = q_sf.view(num_tokens, 1, num_heads)
        weights = w.float()

        k_cache = pool.get_index_k_with_scale_buffer(layer.layer_id)
        assert k_cache.dim() == 2
        page_size = metadata.compressed_page_size
        k_cache = k_cache.view(k_cache.shape[0], page_size, 1, 68)

        lens = metadata.compressed_seq_lens
        page_table = metadata.page_table
        page_indices = core.sparse_page_indices(ratio)
        raw_indices = core.sparse_raw_indices(ratio)
        topk = min(indexer.index_topk, width)
        columns = torch.arange(width, device=lens.device)
        for rows, plan in metadata.row_chunks():
            logits = deep_gemm_fp4_paged_mqa_logits(
                (q_fp4[rows], q_sf[rows]),
                k_cache,
                weights[rows],
                lens[rows],
                page_table[rows],
                plan,
                width,
                table_block_size=metadata.compressed_page_size,
            )
            lens_c = lens[rows].unsqueeze(-1)
            # Columns past a row's length hold garbage.
            s = logits.masked_fill(columns[None, :] >= lens_c, -torch.inf)
            idx = s.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            reach = idx < lens_c
            slots = page_table[rows].gather(-1, idx // page_size) * page_size + (
                idx % page_size
            )
            page_indices[rows, :topk] = torch.where(reach, slots, -1).to(torch.int32)
            if raw_indices is not None:
                raw_indices[rows, :topk] = torch.where(reach, idx, -1).to(torch.int32)

    def _low_ratio_index_topk_decode(self, layer, x, q_lora, pos, req=None) -> None:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            skip_low_ratio_indexer,
        )

        if skip_low_ratio_indexer(layer.compress_ratio):
            # The compressor still writes index K for later, longer contexts.
            return

        from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
            quantize_fp4_indexer_tensor,
        )

        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        ratio = layer.compress_ratio
        indexer = layer.indexer
        metadata = (
            self.forward_metadata.c1_indexer_metadata
            if ratio == 1
            else self.forward_metadata.c2_indexer_metadata
        )
        assert metadata is not None, f"no decode indexer metadata for {ratio = }"

        # fp4 query as (payload, scale), kernel layout [bs, 1, n_heads, dim]. The
        # kernel sums head scores locally, so the indexer heads must be replicated.
        assert indexer.n_local_heads == indexer.n_heads
        use_hcu_pack = (
            _use_hcu_index_q_rope_pack
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and q_lora.dtype == torch.bfloat16
            and x.is_contiguous()
            and q_lora.is_contiguous()
            and indexer.n_local_heads in (32, 64)
            and indexer.index_head_dim == 128
            and indexer.rope_head_dim == 64
            and layer.freqs_cis.dtype == torch.complex64
            and layer.freqs_cis.is_contiguous()
            and pos.dtype in (torch.int32, torch.int64)
            and pos.is_contiguous()
            and not _has_native_hcu_rope_fake_quant()
        )
        if use_hcu_pack:
            from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hcu import (
                index_q_rope_pack_weights_hcu,
            )

            q, _ = indexer.wq_b(q_lora)
            q = q.view(q.shape[0], indexer.n_local_heads, indexer.index_head_dim)
            q_fp4, q_sf, weights = index_q_rope_pack_weights_hcu(
                q,
                layer.freqs_cis,
                pos,
                indexer.head_weights_raw(x),
                indexer.head_weight_scale,
                indexer.rope_head_dim,
            )
        elif (
            x.is_cuda
            and _supports_index_q_rope_pack()
            and x.dtype == torch.bfloat16
            and indexer.index_head_dim == 128
        ):
            from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
                index_q_rope_pack_weights,
            )

            q, _ = indexer.wq_b(q_lora)
            q = q.view(q.shape[0], indexer.n_local_heads, indexer.index_head_dim)
            # The fused pack also computes head_weights(x).float(), same rounding.
            q_fp4, q_sf, weights = index_q_rope_pack_weights(
                q,
                torch.view_as_real(layer.freqs_cis).flatten(-2),
                pos,
                indexer.head_weights_raw(x),  # [bs, n_local] bf16, n32k5120
                indexer.head_weight_scale,
            )
        else:
            q = indexer.queries(q_lora, layer.freqs_cis[pos])
            q_fp4, q_sf = quantize_fp4_indexer_tensor(q.flatten(0, 1), rne=True)
            weights = indexer.head_weights(x).float()  # [bs, n_local]
        bs = q.shape[0]
        q_fp4 = q_fp4.view(bs, 1, indexer.n_local_heads, 64)
        q_sf = q_sf.view(bs, 1, indexer.n_local_heads)

        k_cache = pool.get_index_k_with_scale_buffer(layer.layer_id)
        assert k_cache.dim() == 2
        # Index pool page (64 slots); metadata.page_table is expanded to match.
        page_size = metadata.compressed_page_size
        k_cache = k_cache.view(
            k_cache.shape[0], page_size, 1, 68
        )  # fp4: 64 payload + 4 scale

        page_indices = core.sparse_page_indices(ratio)
        raw_indices = core.sparse_raw_indices(ratio)
        inputs = IndexerInputs(
            q_fp4,
            q_sf,
            k_cache,
            weights,
            metadata,
            request_ids=req,  # one per query row; verify rows of a request share one
        )
        candidate_layer = not _every_request_fits()
        # use special selection for candidate layers
        if indexer.uses_candidates and candidate_layer:
            return self.candidate_indexer.select_decode(
                self.forward_metadata.candidate_metadata,
                inputs,
                page_indices,
                raw_indices,
            )
        if indexer.is_candidate_source and candidate_layer:
            self.forward_metadata.candidate_metadata = (
                self.candidate_indexer.publish_decode(inputs, page_indices, raw_indices)
            )
            return
        logits = deep_gemm_fp4_paged_mqa_logits(
            (q_fp4, q_sf),
            k_cache,
            weights,
            metadata.compressed_seq_lens,
            metadata.page_table,
            metadata.deep_gemm_metadata,
            metadata.max_compressed_seq_len,
            table_block_size=metadata.compressed_page_size,
            rows_per_request=metadata.rows_per_request,
        )
        # TODO(dark): add bf16 topk
        topk_transform_paged_from_metadata(logits, metadata, page_indices, raw_indices)

    # TODO(candidate): the candidate consumer still masks + torch top-ks inline
    # (the fused kernel does not skip -inf); move into the candidate indexer with
    # the prefill paths. The non-candidate path now shares the DeepGEMM fused top-k.
    def _low_ratio_index_topk_sm90_decode(self, layer, x, q_lora, req, pos) -> None:
        """Hopper/DCU decode or verify indexer: one query per row, all rows scored at
        once against its visible compressed positions straight off the fp4 page
        table using LightOp when SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4
        is enabled and supported, or the Triton BF16 fallback,
        then the same candidate / top-k contract as the DeepGEMM path: level-one
        candidate blocks where the layer publishes or consumes them, and -1 padded
        slots with the valid prefix first."""
        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        ratio = layer.compress_ratio
        indexer = layer.indexer
        page_indices = core.sparse_page_indices(ratio)
        raw_indices = core.sparse_raw_indices(ratio)
        page_indices.fill_(-1)
        if raw_indices is not None:
            raw_indices.fill_(-1)
        bs = req.shape[0]
        assert pos.shape[0] == bs, (
            f"decode expects one token per request, {pos.shape=} {bs=}"
        )
        if bs == 0:
            return
        lens = (pos + 1) // ratio
        metadata = (
            self.forward_metadata.c1_indexer_metadata
            if ratio == 1
            else self.forward_metadata.c2_indexer_metadata
        )
        assert metadata is not None
        # V4 reserves the replay bound in metadata; visibility stays on device.
        # A capture-time length read would both synchronize and truncate replay.
        lmax = min(metadata.max_compressed_seq_len, self.req_to_token.shape[1] // ratio)
        if lmax == 0:
            return
        q = indexer.queries(q_lora, layer.freqs_cis[pos])
        weights = indexer.head_weights(x)
        j = torch.arange(lmax, device=pos.device)
        valid = j[None, :] < lens[:, None]
        slots = (
            self.req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64)
            // ratio
        )
        slots = slots.masked_fill(~valid, 0)
        table = pool.get_index_k_with_scale_buffer(layer.layer_id)
        s = fp4_index_logits_decode(
            q, weights, slots, lens, table, table.shape[1] // 68
        )
        if indexer.is_candidate_source:
            mask = select_candidate_blocks(
                s,
                lens[:, None],
                topk_blocks=indexer.candidate_topk_blocks,
                block_size=indexer.candidate_block_size,
            )
            self.forward_metadata.candidate_metadata = CandidateMasks(mask=mask)
        elif indexer.uses_candidates:
            # Published this step by the candidate-source layer's decode pass above.
            consume = published_masks(self.forward_metadata.candidate_metadata).mask
            assert torch.is_tensor(consume) and consume.shape[0] == bs, (
                "candidate mask missing for decode"
            )
            # Pass the candidate mask to the fused kernel: it suppresses non-candidate
            # positions to -inf before running the radix top-k, so the output is
            # equivalent to the old masked_fill + torch.topk + sort + gather sequence
            # but in a single kernel launch.
            topk_transform_paged_from_metadata(
                s, metadata, page_indices, raw_indices,
                candidate_mask=consume[:, :lmax],
            )
            return
        # Fuse top-k + sort + paged slot lookup into the one kernel the DeepGEMM
        # decode path already uses. metadata.page_table (expanded to the index-K
        # pool's page granularity) yields the same compressed slots as the manual
        # slots.gather above, so page_indices matches column for column.
        topk_transform_paged_from_metadata(s, metadata, page_indices, raw_indices)

    # TODO(candidate): torch prefill still publishes / consumes masks inline; same
    # move as above.
    def _low_ratio_index_topk_torch(
        self, layer, x, q_lora, req, pos, *, req_order=None
    ) -> None:
        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        ratio = layer.compress_ratio
        indexer = layer.indexer
        # Attention scans sparse_topk_lengths slots and skips -1 entries.
        page_indices = core.sparse_page_indices(ratio)
        raw_indices = core.sparse_raw_indices(ratio)
        page_indices.fill_(-1)
        if raw_indices is not None:
            raw_indices.fill_(-1)
        q = indexer.queries(q_lora, layer.freqs_cis[pos])
        weights = indexer.head_weights(x)
        # A compressed position is visible once the query has passed its last token.
        compress_lens = (pos + 1) // ratio
        topk = indexer.index_topk
        publish = [] if indexer.is_candidate_source else None
        consume = (
            published_masks(self.forward_metadata.candidate_metadata)
            if indexer.uses_candidates
            else None
        )
        if req_order is None:
            req_order = torch.unique_consecutive(req)
        for b, r in enumerate(req_order.tolist()):
            tok = (req == r).nonzero().squeeze(1)
            if tok.numel() == 0:
                if publish is not None:
                    publish.append(
                        torch.zeros(0, 0, dtype=torch.bool, device=pos.device)
                    )
                continue
            lens = compress_lens[tok]
            lc = int(lens.max().item())
            if lc == 0:
                # Consumers address masks by request position, including empty requests.
                if publish is not None:
                    publish.append(
                        torch.zeros(0, 0, dtype=torch.bool, device=pos.device)
                    )
                continue
            j = torch.arange(lc, device=pos.device)
            if self.dsv41_hcu_indexer_kernels:
                row = self.req_to_token[int(r)]
                slots_j = row[: lc * ratio : ratio].to(torch.int64) // ratio
            else:
                slots_j = self.req_to_token[r, j * ratio].to(torch.int64) // ratio
            # Dequantize only this request's visible K rows; the table is pool-sized.
            if self.dsv41_hcu_indexer_kernels:
                k_fp4, k_sf = pool.get_low_ratio_index_k_fp4(
                    layer.layer_id,
                    slots_j,
                    use_hcu_fused_gather=True,
                )
                index_k = dequant_fp4_index_k(k_fp4, k_sf)
            else:
                index_k = pool.get_low_ratio_index_k_dequant(layer.layer_id, slots_j)
            k = min(topk, lc)
            # Every step below is per query row; chunk rows so the [rows, heads, lc]
            # bf16 scores stay under the budget (16 GiB at once for a 16k-token prompt).
            rows_per_chunk = max(
                1,
                _TORCH_INDEXER_SCORE_BUDGET_BYTES // (q.shape[1] * lc * 2),
            )
            masks = [] if publish is not None else None
            for start in range(0, tok.numel(), rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                tok_c, lens_c = tok[rows], lens[rows]
                s = indexer.scores(q[tok_c], index_k, weights[tok_c])
                s = s.masked_fill(j[None, :] >= lens_c[:, None], -torch.inf)
                if masks is not None:
                    masks.append(
                        select_candidate_blocks(
                            s,
                            lens_c[:, None],
                            topk_blocks=indexer.candidate_topk_blocks,
                            block_size=indexer.candidate_block_size,
                        )
                    )
                elif consume is not None:
                    s = s.masked_fill(
                        ~_prefill_candidate_mask(
                            consume, b, rows, lc, indexer.candidate_block_size
                        ),
                        -torch.inf,
                    )
                idx = s.topk(k, dim=-1, sorted=False).indices
                if consume is not None and masks is None:
                    idx = mask_topk_scores(s, idx)
                    idx = idx.masked_fill(idx < 0, lc)
                idx = idx.sort(dim=-1).values
                reach = idx < lens_c[:, None]
                page_indices[tok_c, :k] = torch.where(
                    reach, slots_j[idx.clamp_max(lc - 1)], -1
                ).to(torch.int32)
                if raw_indices is not None:
                    raw_indices[tok_c, :k] = torch.where(reach, idx, -1).to(torch.int32)
            if masks is not None:
                publish.append(torch.cat(masks) if len(masks) > 1 else masks[0])
        if publish is not None:
            self.forward_metadata.candidate_metadata = CandidateMasks(
                request_masks=publish
            )

    def get_swa_out_cache_loc(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Idle always re-translates at store time: its metadata may be stale, and
        translating the zero-padded out_cache_loc writes to the dummy slot.

        ==================================================================
        写 SWA KV 时的"目标 slot 从哪来" —— 三分支，优先级从上到下
        ==================================================================
        ① request_window 模式（encoder SWA replay）
             self.token_to_kv_pool.request_window is not None
             → 用 request_window_layout.write_loc
               它已经是"请求私有环形缓冲"的行号（history_rows + offset），
               不属于 full 池的 slot 空间，所以【不能也不需要】再翻译。
               顺便 activate(layout)：把当前 layout 绑定到 window，
               因为 write_loc 的有效性依赖"哪一个 layout 生效"。

        ② 尾段（decoder SWA bounded replay）
             metadata.late_layer_tail is not None
             → 用 tail 自己那份 swa_out_cache_loc
               原因：晚层的 q 行只是整个 extend 的一个子集（每请求最后 128 行），
               若沿用 forward_batch.out_cache_loc，长度就是整批、对不上。

        ③ 常规路径
             优先用元数据里缓存的 core.swa_out_cache_loc
               （init_forward_metadata_prefill 里已经翻译好的那份）；
             但三个前提任一不满足就现场重翻：
               · cached is None（没建过，例如 idle 批）
               · 是 idle 批（元数据可能是旧的，且 out_cache_loc 是零填充，
                 翻译后会写到 dummy slot）
               · cached 长度与 out_cache_loc 不一致（批大小变了）

        写到哪：调用方（MQALayer._forward_prepare 的融合分支 / store_cache）
        把它作为 swa_loc 传给 fused_qk_norm_rope_swa_store，由 kernel 直接
        按行号写 SWA 池 —— 所以这个张量就是"每一行 K/V 该落哪个 slot"。
        ==================================================================
        """
        metadata = self.forward_metadata
        if self.token_to_kv_pool.request_window is not None:
            layout = metadata.core_attn_metadata.request_window_layout
            self.token_to_kv_pool.request_window.activate(layout)
            return metadata.core_attn_metadata.swa_out_cache_loc
        if isinstance(metadata, DSV4Metadata) and metadata.late_layer_tail is not None:
            # The tail's q rows are a subset of the extend, so the full
            # out_cache_loc below would be the wrong length; the tail owns its own.
            return metadata.late_layer_tail.swa_out_cache_loc
        out_cache_loc = forward_batch.out_cache_loc
        core = getattr(self.forward_metadata, "core_attn_metadata", None)
        cached = core.swa_out_cache_loc if core is not None else None
        if (
            cached is not None
            and not forward_batch.forward_mode.is_idle()
            and cached.shape[0] == out_cache_loc.shape[0]
        ):
            return cached
        return self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
            torch.int32
        )

    def store_cache(
        self, layer_id: int, swa_k: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        swa_loc = self.get_swa_out_cache_loc(forward_batch)
        if self.token_to_kv_pool.is_bf16_attention_kv_cache or (
            envs.SGLANG_OPT_USE_FUSED_STORE_CACHE.get()
        ):
            self.token_to_kv_pool.set_swa_key_buffer_radix_fused(
                layer_id=layer_id,
                swa_loc=swa_loc,
                cache_k=swa_k,
            )
        else:
            if _is_hcu and _use_dpskv4_lightop_quant_k_cache:
                from lightop import kvcache as op

                if hasattr(op, "quantize_nope_fp8_rope_bf16_pack_store"):
                    self.token_to_kv_pool.set_swa_key_buffer_radix_lightop_fused(
                        layer_id=layer_id,
                        swa_loc=swa_loc,
                        cache_k=swa_k,
                    )
                    return
                swa_k_pack = quant_to_nope_fp8_rope_bf16_pack_lightop(swa_k)
            else:
                swa_k_pack = quant_to_nope_fp8_rope_bf16_pack_triton(swa_k)
            self.token_to_kv_pool.set_swa_key_buffer_radix(
                layer_id=layer_id,
                swa_loc=swa_loc,
                cache_nope_fp8_rope_bf16_pack=swa_k_pack,
            )

    def _call_flash_mla_with_kvcache(
        self,
        *,
        input_dict: Dict[str, object],
        compress_ratio: Literal[0, 4, 128],
        layer_id: int,
    ) -> torch.Tensor:
        backend = envs.SGLANG_HACK_FLASHMLA_BACKEND.get()
        if _is_hcu and backend == "auto":
            # HCU uses the external FlashMLA kernel rather than HIP's auto
            # selection between AITER and TileLang decode implementations.
            backend = "kernel"
        return flash_mla_with_kvcache_entrypoint(**input_dict, backend=backend)[0]

    def _allocate_dsv4_bf16_flashmla_workspace(
        self,
        slot: str,
        capacity: int,
        topk: int,
    ) -> None:
        if not self._dsv4_bf16_flashmla_decode or capacity <= 0 or topk <= 0:
            return
        current = self._dsv4_bf16_flashmla_workspaces.get(slot)
        if current is not None:
            current_capacity = current[0].shape[0]
            current_topk = current[0].shape[1]
            if current_capacity >= capacity and current_topk == topk:
                return
            # Drop the previous buffer before reallocating. c128 topk grows
            # every prefill chunk; keeping one workspace per topk OOMs on
            # long context with small chunked_prefill_size.
            del self._dsv4_bf16_flashmla_workspaces[slot]
            del current
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DSV4 BF16 FlashMLA gather workspace must be allocated before "
                "CUDA graph capture"
            )
        gathered_kv = torch.empty(
            (capacity, topk, 1, 512),
            dtype=torch.bfloat16,
            device=self.device,
        )
        compact_indices = torch.empty(
            (capacity, 1, topk),
            dtype=torch.int32,
            device=self.device,
        )
        self._dsv4_bf16_flashmla_workspaces[slot] = (
            gathered_kv,
            compact_indices,
        )

    def _get_dsv4_bf16_flashmla_workspace(
        self,
        slot: str,
        num_queries: int,
        topk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._allocate_dsv4_bf16_flashmla_workspace(slot, num_queries, topk)
        workspace = self._dsv4_bf16_flashmla_workspaces.get(slot)
        if workspace is None:
            raise RuntimeError("DSV4 BF16 FlashMLA gather workspace is unavailable")
        gathered_kv, compact_indices = workspace
        return gathered_kv[:num_queries], compact_indices[:num_queries]

    def _prepare_dsv4_bf16_flashmla_inputs(
        self,
        *,
        swa_k_cache: torch.Tensor,
        swa_indices: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        extra_k_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        assert swa_indices.ndim == 3 and swa_indices.shape[1] == 1
        num_queries, _, swa_topk = swa_indices.shape
        extra_topk = 0 if extra_indices is None else extra_indices.shape[-1]

        if self._dsv4_lightop_bf16_gather:
            op = self._dsv4_lightop_kvcache_op
            if op is None:
                raise RuntimeError("DSV4 LightOp gather backend was not initialized")

            swa_gathered, swa_compact = self._get_dsv4_bf16_flashmla_workspace(
                "swa", num_queries, swa_topk
            )
            swa_indices_2d = swa_indices[:, 0, :].contiguous()
            swa_lengths = swa_topk_lengths.reshape(-1).contiguous()
            swa_cache_u8 = swa_k_cache.view(torch.uint8)

            if extra_k_cache is None:
                op.dsv4_gather_upconvert_k_cache_paged(
                    swa_cache_u8,
                    swa_indices_2d,
                    swa_lengths,
                    swa_gathered,
                    swa_compact,
                    swa_k_cache.shape[1],
                )
                return (
                    swa_gathered,
                    swa_compact,
                    swa_lengths,
                    None,
                    None,
                    None,
                )

            assert extra_indices is not None and extra_topk_lengths is not None
            assert extra_indices.ndim == 3 and extra_indices.shape[1] == 1
            assert extra_indices.shape[0] == num_queries
            extra_gathered, extra_compact = self._get_dsv4_bf16_flashmla_workspace(
                "extra", num_queries, extra_topk
            )
            extra_indices_2d = extra_indices[:, 0, :].contiguous()
            extra_lengths = extra_topk_lengths.reshape(-1).contiguous()
            extra_cache_u8 = extra_k_cache.view(torch.uint8)
            op.dsv4_gather_upconvert_dual_k_cache_paged(
                swa_cache_u8,
                swa_indices_2d,
                swa_lengths,
                swa_gathered,
                swa_compact,
                swa_k_cache.shape[1],
                extra_cache_u8,
                extra_indices_2d,
                extra_lengths,
                extra_gathered,
                extra_compact,
                extra_k_cache.shape[1],
            )
            return (
                swa_gathered,
                swa_compact,
                swa_lengths,
                extra_gathered,
                extra_compact,
                extra_lengths,
            )

        # Preserve the original Triton fallback and its combined-cache ABI.
        combined_topk = swa_topk + extra_topk
        gathered_kv, compact_indices = self._get_dsv4_bf16_flashmla_workspace(
            "combined", num_queries, combined_topk
        )
        gather_upconvert_k_cache_paged(
            quant_k_cache=swa_k_cache,
            token_indices=swa_indices,
            topk_lengths=swa_topk_lengths,
            page_size=swa_k_cache.shape[1],
            out=gathered_kv,
            compact_indices=compact_indices,
        )
        combined_topk_lengths = swa_topk_lengths
        if extra_k_cache is not None:
            assert extra_indices is not None and extra_topk_lengths is not None
            assert extra_indices.ndim == 3 and extra_indices.shape[1] == 1
            assert extra_indices.shape[0] == num_queries
            gather_upconvert_k_cache_paged(
                quant_k_cache=extra_k_cache,
                token_indices=extra_indices,
                topk_lengths=extra_topk_lengths,
                page_size=extra_k_cache.shape[1],
                out=gathered_kv,
                compact_indices=compact_indices,
                output_offsets=swa_topk_lengths,
            )
            combined_topk_lengths = swa_topk_lengths + extra_topk_lengths
        return (
            gathered_kv,
            compact_indices,
            combined_topk_lengths,
            None,
            None,
            None,
        )

    def _build_flash_mla_input_dict(
        self,
        *,
        q: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_page_indices: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        flashmla_metadata,
        attn_sink: torch.Tensor,
        extra_k_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
    ) -> Dict[str, object]:
        return dict(
            q=q,
            k_cache=swa_k_cache,
            head_dim_v=self.head_dim_v,
            block_table=None,
            cache_seqlens=None,
            tile_scheduler_metadata=flashmla_metadata,
            softmax_scale=self.softmax_scale,
            is_fp8_kvcache=swa_k_cache.dtype != torch.bfloat16,
            indices=swa_page_indices,
            topk_length=swa_topk_lengths,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices,
            extra_topk_length=extra_topk_lengths,
        )

    def _reshape_prefill_flash_mla_inputs_to_seq_layout(
        self,
        *,
        q: torch.Tensor,
        swa_page_indices: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> Optional[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]
    ]:
        if q.ndim != 3:
            return None
        if dsa_use_prefill_cp(forward_batch):
            return None

        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        if not extend_lens_cpu:
            return None
        if len(set(extend_lens_cpu)) != 1:
            return None

        batch_size = len(extend_lens_cpu)
        seq_len_q = extend_lens_cpu[0]
        if batch_size <= 0 or seq_len_q <= 0:
            return None

        expected_num_tokens = batch_size * seq_len_q
        if q.shape[0] != expected_num_tokens:
            return None
        if swa_page_indices.shape[0] != expected_num_tokens:
            return None
        if swa_topk_lengths.shape[0] != expected_num_tokens:
            return None
        if extra_indices is not None and extra_indices.shape[0] != expected_num_tokens:
            return None
        if (
            extra_topk_lengths is not None
            and extra_topk_lengths.shape[0] != expected_num_tokens
        ):
            return None

        q = q.view(batch_size, seq_len_q, *q.shape[1:])

        if swa_page_indices.ndim == 2:
            swa_page_indices = swa_page_indices.view(batch_size, seq_len_q, -1)
        elif swa_page_indices.ndim == 3 and swa_page_indices.shape[1] == 1:
            swa_page_indices = swa_page_indices.view(batch_size, seq_len_q, -1)
        else:
            return None

        if swa_topk_lengths.ndim == 1:
            swa_topk_lengths = swa_topk_lengths.view(batch_size, seq_len_q)
        elif swa_topk_lengths.ndim == 2 and swa_topk_lengths.shape[1] == 1:
            swa_topk_lengths = swa_topk_lengths.view(batch_size, seq_len_q)
        else:
            return None

        if extra_indices is not None:
            if extra_indices.ndim == 2:
                extra_indices = extra_indices.view(batch_size, seq_len_q, -1)
            elif extra_indices.ndim == 3 and extra_indices.shape[1] == 1:
                extra_indices = extra_indices.view(batch_size, seq_len_q, -1)
            else:
                return None

        if extra_topk_lengths is not None:
            if extra_topk_lengths.ndim == 1:
                extra_topk_lengths = extra_topk_lengths.view(batch_size, seq_len_q)
            elif extra_topk_lengths.ndim == 2 and extra_topk_lengths.shape[1] == 1:
                extra_topk_lengths = extra_topk_lengths.view(batch_size, seq_len_q)
            else:
                return None

        return q, swa_page_indices, swa_topk_lengths, extra_indices, extra_topk_lengths

    def _forward_flash_mla_decode(
        self,
        *,
        q: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_page_indices: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        flashmla_metadata,
        attn_sink: torch.Tensor,
        extra_k_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
        compress_ratio: Literal[0, 4, 128],
        layer_id: int,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if q.ndim == 3:
            q = q.unsqueeze(1)
        if swa_page_indices.ndim == 2:
            swa_page_indices = swa_page_indices.unsqueeze(1)
        if extra_indices is not None and extra_indices.ndim == 2:
            extra_indices = extra_indices.unsqueeze(1)

        logical_forward_mode = _get_logical_forward_mode(forward_batch)
        # With the unified HCU MLA path (SPLIT_PREFILL_DECODE_MLA=0), ordinary
        # prefill also reaches this entrypoint with logical mode EXTEND.  Apply
        # the same FP8 KV gather/upconvert there so FlashMLA receives BF16 KV on
        # both P and D.  IDLE has no real queries and must not allocate a gather
        # workspace.
        use_bf16_gather = (
            self._dsv4_bf16_flashmla_decode and not logical_forward_mode.is_idle()
        )
        if use_bf16_gather and swa_k_cache.dtype != torch.bfloat16:
            (
                swa_k_cache,
                swa_page_indices,
                swa_topk_lengths,
                extra_k_cache,
                extra_indices,
                extra_topk_lengths,
            ) = self._prepare_dsv4_bf16_flashmla_inputs(
                swa_k_cache=swa_k_cache,
                swa_indices=swa_page_indices,
                swa_topk_lengths=swa_topk_lengths,
                extra_k_cache=extra_k_cache,
                extra_indices=extra_indices,
                extra_topk_lengths=extra_topk_lengths,
            )

        input_dict = self._build_flash_mla_input_dict(
            q=q,
            swa_k_cache=swa_k_cache,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=swa_topk_lengths,
            flashmla_metadata=flashmla_metadata,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices=extra_indices,
            extra_topk_lengths=extra_topk_lengths,
        )
        o = self._call_flash_mla_with_kvcache(
            input_dict=input_dict,
            compress_ratio=compress_ratio,
            layer_id=layer_id,
        )
        return o.squeeze(1)

    def _forward_flash_mla_prefill(
        self,
        *,
        q: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_page_indices: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        flashmla_metadata,
        attn_sink: torch.Tensor,
        extra_k_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        compress_ratio: Literal[0, 4, 128],
        layer_id: int,
    ) -> torch.Tensor:
        # On the current Hygon FlashMLA package, flash_mla_with_kvcache is backed
        # by the sparse decode kernel. It treats every query token as a batch
        # item and requires topk_length to have shape (b). Reshaping prefill into
        # [batch, seqlen, ...] makes topk_length [batch, seqlen] and fails with
        # "topk_length must have shape (b)". Keep the old mixed-batch path here;
        # true separated prefill is handled by _forward_prefill_sparse via
        # flash_mla_sparse_fwd.
        return self._forward_flash_mla_decode(
            q=q,
            swa_k_cache=swa_k_cache,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=swa_topk_lengths,
            flashmla_metadata=flashmla_metadata,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices=extra_indices,
            extra_topk_lengths=extra_topk_lengths,
            compress_ratio=compress_ratio,
            layer_id=layer_id,
            forward_batch=forward_batch,
        )

    def forward(self, q, k, v, layer, forward_batch, *args, **kwargs):
        result = self._forward_attention(q, k, v, layer, forward_batch, *args, **kwargs)
        window = self.token_to_kv_pool.request_window
        if (
            window is not None
            and not self.is_dspark_draft
            and not forward_batch.forward_mode.is_idle()
            and (
                not is_cp_cache_layer_split_deepseek_v4_pool(self.token_to_kv_pool)
                or self.token_to_kv_pool._owns_swa_layer_id(layer.layer_id)
            )
        ):
            window.commit(self.token_to_kv_pool._swa_local_layer_id(layer.layer_id))
        return result

    def _forward_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        save_kv_cache: bool = True,
        attn_sink: Optional[torch.Tensor] = None,
        **_,
    ) -> torch.Tensor:
        if self.mtp_enabled and forward_batch.forward_mode.is_idle():
            return q.new_empty(
                (q.shape[0], q.shape[1], layer.v_head_dim),
                dtype=torch.bfloat16 if self.trtllm_attn else q.dtype,
            )

        assert k is v, "DeepseekV4 shares k and v"
        swa_k = k

        layer_id = layer.layer_id
        metadata = self.forward_metadata
        core_attn_metadata = metadata.core_attn_metadata
        token_to_kv_pool = self.token_to_kv_pool
        assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)

        if isinstance(core_attn_metadata, DSV4AttnMetadata):
            if save_kv_cache:
                self.store_cache(layer_id, swa_k, forward_batch)
            swa_k_cache = token_to_kv_pool.get_swa_key_buffer_radix(layer_id)

            extra_k_cache, extra_indices, extra_topk_lengths = None, None, None
            if compress_ratio != 0:
                extra_k_cache = token_to_kv_pool.get_extra_key_buffer(layer_id)
                extra_indices = core_attn_metadata.sparse_page_indices(compress_ratio)
                extra_topk_lengths = core_attn_metadata.sparse_topk_lengths(
                    compress_ratio
                )

            swa_kv_page_size = token_to_kv_pool.get_swa_key_page_size()
            assert swa_k_cache.ndim == 2
            # The kernel detects each cache's format from the last dim of this
            # view: 584 (V4), 528 (V4.1 fp8) or 288 (V4.1 fp4, extra cache only).
            k_cache_total_dim = token_to_kv_pool.get_swa_key_bytes_per_token()
            swa_k_cache = swa_k_cache[:, : swa_kv_page_size * k_cache_total_dim].view(
                swa_k_cache.shape[0], swa_kv_page_size, 1, k_cache_total_dim
            )

            if extra_k_cache is not None:
                extra_page_size = token_to_kv_pool.get_extra_key_page_size(layer_id)
                extra_total_dim = token_to_kv_pool.get_extra_key_bytes_per_token(
                    layer_id
                )
                extra_k_cache = extra_k_cache[
                    :, : extra_page_size * extra_total_dim
                ].view(
                    extra_k_cache.shape[0],
                    extra_page_size,
                    1,
                    extra_total_dim,
                )
            swa_page_indices = core_attn_metadata.swa_page_indices
            swa_topk_lengths = core_attn_metadata.swa_topk_lengths
            if is_cp_cache_layer_split_deepseek_v4_pool(token_to_kv_pool):
                swa_page_indices = token_to_kv_pool.remap_swa_indices_for_read(
                    layer_id, swa_page_indices
                )
                if extra_indices is not None:
                    extra_indices = token_to_kv_pool.remap_extra_indices_for_read(
                        layer_id, extra_indices
                    )

            def match_num_queries(x, value):
                if x is None or x.shape[0] == q.shape[0]:
                    return x
                if x.shape[0] > q.shape[0]:
                    return x[: q.shape[0]]
                return _pad_tensor_to_size(x, q.shape[0], value=value)

            swa_page_indices = match_num_queries(swa_page_indices, value=0)
            swa_topk_lengths = match_num_queries(swa_topk_lengths, value=1)
            extra_indices = match_num_queries(extra_indices, value=-1)
            extra_topk_lengths = match_num_queries(extra_topk_lengths, value=1)

            if self.trtllm_attn:
                # The uniform-FP8 pool is readable only by trtllm-gen.
                return self._forward_trtllm(
                    q=q,
                    layer=layer,
                    compress_ratio=compress_ratio,
                    core_attn_metadata=core_attn_metadata,
                    forward_batch=forward_batch,
                    attn_sink=attn_sink,
                    swa_page_indices=swa_page_indices,
                    extra_indices=extra_indices,
                    extra_topk_lengths=extra_topk_lengths,
                )

            if not _is_hcu:
                if q.ndim == 3:
                    q = q.unsqueeze(1)
                if swa_page_indices.ndim == 2:
                    swa_page_indices = swa_page_indices.unsqueeze(1)
                if extra_indices is not None and extra_indices.ndim == 2:
                    extra_indices = extra_indices.unsqueeze(1)

            assert attn_sink is not None

            flashmla_metadata = core_attn_metadata.get_flashmla_metadata(compress_ratio)

            assert swa_page_indices.shape[-1] % 64 == 0, (
                f"{swa_page_indices.shape=}'s last dimension is not aligned to 64"
            )
            if extra_indices is not None:
                assert extra_indices.shape[-1] % 64 == 0, (
                    f"{extra_indices.shape=}'s last dimension is not aligned to 64"
                )

            if not _is_hcu:
                # RequestWindow sparse gathering does not support CP yet.
                if (
                    not _is_hcu
                    and forward_batch.forward_mode.is_extend_without_speculative()
                    and not get_platform().is_sm120
                    and (
                        (
                            token_to_kv_pool.request_window is None
                            and self.forward_metadata.late_layer_tail is None
                        )
                        or (
                            token_to_kv_pool.request_window is not None
                            and not is_cp_active(forward_batch)
                        )
                    )
                    and (
                        q.shape[0] > _LARGE_INDEXER_QUERY_THRESHOLD
                        or envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get()
                    )
                ):
                    if use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend):
                        return self._forward_prefill_sparse_q8kv8(
                            q=q,
                            layer_id=layer_id,
                            compress_ratio=compress_ratio,
                            forward_batch=forward_batch,
                            token_to_kv_pool=token_to_kv_pool,
                            core_attn_metadata=core_attn_metadata,
                            attn_sink=attn_sink,
                        )
                    return self._forward_prefill_sparse(
                        q=q,
                        layer_id=layer_id,
                        compress_ratio=compress_ratio,
                        forward_batch=forward_batch,
                        token_to_kv_pool=token_to_kv_pool,
                        core_attn_metadata=core_attn_metadata,
                        attn_sink=attn_sink,
                    )

                if (
                    self.is_dsv41
                    and get_platform().is_sm100
                    and can_use_swapab_attention(
                        q,
                        swa_k_cache,
                        extra_k_cache,
                        layer.tp_q_head_num,
                        self.head_dim_v,
                        self.softmax_scale,
                    )
                    and (
                        forward_batch.forward_mode.is_decode()
                        or forward_batch.forward_mode.is_target_verify()
                        or forward_batch.forward_mode.is_draft_extend_v2()
                    )
                ):
                    from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import (
                        swapab_attention,
                    )

                    return swapab_attention(
                        q[..., :16, :],
                        swa_k_cache,
                        swa_page_indices,
                        swa_topk_lengths,
                        attn_sink,
                        extra_k_cache,
                        extra_indices,
                        extra_topk_lengths,
                    )

                if get_platform().is_sm120:
                    from sglang.kernels.ops.attention.flash_mla_sm120 import (
                        SM120_DECODE_MAX_TOKENS,
                        flash_mla_with_kvcache_sm120,
                    )

                    # The 64-head pad only serves the decode kernel's h_q
                    # specialization; the prefill kernel takes any h_q, so drop it.
                    real_heads = layer.tp_q_head_num
                    if q.shape[0] > SM120_DECODE_MAX_TOKENS:
                        if q.shape[-2] > real_heads:
                            q = q[..., :real_heads, :].contiguous()
                        if attn_sink is not None and attn_sink.shape[0] > real_heads:
                            attn_sink = attn_sink[:real_heads]

                    o = flash_mla_with_kvcache_sm120(
                        q=q,
                        k_cache=swa_k_cache,
                        head_dim_v=self.head_dim_v,
                        softmax_scale=self.softmax_scale,
                        indices=swa_page_indices,
                        topk_length=swa_topk_lengths,
                        attn_sink=attn_sink,
                        extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices,
                        extra_topk_length=extra_topk_lengths,
                    )[0]
                else:
                    if _is_xpu:
                        from sgl_kernel import flash_mla_with_kvcache
                    else:
                        from sgl_kernel.flash_mla import flash_mla_with_kvcache

                    if self.is_dsv41:
                        _maybe_precompute_flashmla_sched_meta(
                            flashmla_metadata,
                            q=q,
                            indices=swa_page_indices,
                            topk_length=swa_topk_lengths,
                            extra_indices=extra_indices,
                            extra_topk_length=extra_topk_lengths,
                        )
                    o = flash_mla_with_kvcache(
                        q=q,
                        k_cache=swa_k_cache,
                        head_dim_v=self.head_dim_v,
                        block_table=None,
                        cache_seqlens=None,
                        tile_scheduler_metadata=flashmla_metadata,
                        softmax_scale=self.softmax_scale,
                        is_fp8_kvcache=True,
                        indices=swa_page_indices,
                        topk_length=swa_topk_lengths,
                        attn_sink=attn_sink,
                        extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices,
                        extra_topk_length=extra_topk_lengths,
                    )[0]

                o = o.squeeze(1)
                return o

            if not envs.SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA.get():
                return self._forward_flash_mla_decode(
                    q=q,
                    swa_k_cache=swa_k_cache,
                    swa_page_indices=swa_page_indices,
                    swa_topk_lengths=swa_topk_lengths,
                    flashmla_metadata=flashmla_metadata,
                    attn_sink=attn_sink,
                    extra_k_cache=extra_k_cache,
                    extra_indices=extra_indices,
                    extra_topk_lengths=extra_topk_lengths,
                    compress_ratio=compress_ratio,
                    layer_id=layer_id,
                    forward_batch=forward_batch,
                )

            if forward_batch.forward_mode.is_decode_or_idle() or (
                forward_batch.forward_mode.is_target_verify()
            ):
                return self._forward_flash_mla_decode(
                    q=q,
                    swa_k_cache=swa_k_cache,
                    swa_page_indices=swa_page_indices,
                    swa_topk_lengths=swa_topk_lengths,
                    flashmla_metadata=flashmla_metadata,
                    attn_sink=attn_sink,
                    extra_k_cache=extra_k_cache,
                    extra_indices=extra_indices,
                    extra_topk_lengths=extra_topk_lengths,
                    compress_ratio=compress_ratio,
                    layer_id=layer_id,
                    forward_batch=forward_batch,
                )

            if forward_batch.forward_mode.is_prefill(include_draft_extend_v2=True):
                if (
                    self.forward_metadata.late_layer_tail is None
                    and token_to_kv_pool.request_window is None
                    and _should_use_sparse_prefill(
                        q, forward_batch, allow_cp=self.is_dsv41
                    )
                ):
                    return self._forward_prefill_sparse(
                        q=q,
                        layer_id=layer_id,
                        compress_ratio=compress_ratio,
                        forward_batch=forward_batch,
                        token_to_kv_pool=token_to_kv_pool,
                        core_attn_metadata=core_attn_metadata,
                        attn_sink=attn_sink,
                    )
                return self._forward_flash_mla_prefill(
                    q=q,
                    swa_k_cache=swa_k_cache,
                    swa_page_indices=swa_page_indices,
                    swa_topk_lengths=swa_topk_lengths,
                    flashmla_metadata=flashmla_metadata,
                    attn_sink=attn_sink,
                    extra_k_cache=extra_k_cache,
                    extra_indices=extra_indices,
                    extra_topk_lengths=extra_topk_lengths,
                    forward_batch=forward_batch,
                    compress_ratio=compress_ratio,
                    layer_id=layer_id,
                )

            raise NotImplementedError(
                f"unsupported mode {forward_batch.forward_mode=} for DeepSeekV4 FlashMLA"
            )

        raise NotImplementedError("ragged attention")

    def _forward_prefill_sparse(
        self,
        q: torch.Tensor,
        layer_id: int,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        forward_batch: ForwardBatch,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        core_attn_metadata: DSV4AttnMetadata,
        attn_sink: torch.Tensor,
    ) -> torch.Tensor:
        """Gathers each request's SWA window and c4/c128 cache into a flat bf16
        workspace that flash_mla_sparse_fwd reads through per-query rebased indices."""
        if _is_hcu:
            try:
                from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
            except ImportError:
                from flash_mla import flash_mla_sparse_fwd
        elif _is_xpu:
            from sgl_kernel import flash_mla_sparse_fwd
        else:
            from sgl_kernel.flash_mla import flash_mla_sparse_fwd

        # q is (b, 1, h_q, d_qk); flash_mla_sparse_fwd takes (s_q, h_q, d_qk).
        q_flat = q.squeeze(1)

        compact_workspace = (
            self.is_dsv41
            and core_attn_metadata.request_window_layout is None
            and _use_dsv41_compact_sparse_prefill_workspace(forward_batch)
        )
        cache = self.forward_metadata.sparse_prefill_cache
        if cache is not None and (
            (getattr(cache, "compact_seq_lens_cpu", None) is not None)
            != compact_workspace
        ):
            cache = None
        if cache is None:
            cache = self._build_sparse_prefill_chunk_cache(
                forward_batch, core_attn_metadata, num_qo_tokens=q_flat.shape[0]
            )
            self.forward_metadata.sparse_prefill_cache = cache

        # Resolve the workspace + indices for this ratio, then dequant
        # SWA + compressed regions directly into the workspace (no torch.cat).
        compressed_slice = None
        extra_k_cache = None
        extra_k_layout = None
        extra_page_size = None
        flat_token_ids = None
        compressed_valid_count = None
        selected_topk = False
        compressed_topk = None
        if compress_ratio == 0:
            workspace = self.sparse_prefill_workspace.get(
                cache.swa_token_ids.shape[0], release_before_grow=compact_workspace
            )
            combined_indices = cache.c0_combined_indices
            combined_lens = cache.c0_combined_lens
            swa_slice = workspace
        else:
            extra_page_size = token_to_kv_pool.get_extra_key_page_size(layer_id)
            extra_k_cache = token_to_kv_pool.get_extra_key_buffer(layer_id)
            extra_k_layout = token_to_kv_pool.get_extra_key_layout(layer_id)
            flat_token_ids, combined_indices, combined_lens = cache.layer_inputs(
                compress_ratio, core_attn_metadata, extra_page_size
            )
            if (
                compact_workspace
                and compress_ratio in (1, 2)
                and q_flat.shape[0] > 0
                and envs.SGLANG_DSV41_PREFILL_TOPK_KV_WORKSPACE.get()
            ):
                compressed_topk = core_attn_metadata.sparse_raw_indices(
                    compress_ratio
                ).shape[-1]
                # With full capacity, logical positions already match Attention.
                # Select and dequantize after the pool's physical-ID remapping.
                selected_topk = (
                    _hcu_selected_topk_supported
                    and extra_k_layout is KVLayout.V4
                    and flat_token_ids.numel() <= q_flat.shape[0] * compressed_topk
                )
                if not selected_topk:
                    flat_token_ids, combined_indices, compressed_valid_count = (
                        cache.pack_compressed_topk(
                            flat_token_ids,
                            combined_indices,
                            combined_lens,
                            topk=compressed_topk,
                        )
                    )
            n_compressed = flat_token_ids.shape[0]
            workspace = self.sparse_prefill_workspace.get(
                n_compressed + cache.swa_token_ids.shape[0],
                release_before_grow=compact_workspace,
            )
            compressed_slice = workspace[:n_compressed]
            swa_slice = workspace[n_compressed:]

        swa_token_ids = cache.swa_token_ids
        if is_cp_cache_layer_split_deepseek_v4_pool(token_to_kv_pool):
            swa_token_ids = token_to_kv_pool.remap_flat_token_ids_for_read(
                layer_id, swa_token_ids, family="swa"
            )
            if flat_token_ids is not None:
                flat_token_ids = token_to_kv_pool.remap_flat_token_ids_for_read(
                    layer_id, flat_token_ids, family="extra"
                )

        swa_k_layout = token_to_kv_pool.get_swa_key_layout()
        if selected_topk:
            from lightop.kvcache import dsv4_dequantize_sparse_topk_out

            compressed_valid_count = dsv4_dequantize_sparse_topk_out(
                extra_k_cache.view(torch.uint8),
                flat_token_ids,
                combined_indices,
                combined_lens,
                compressed_slice,
                compressed_topk,
                extra_page_size,
                fp8_fnuz=fp8_dtype == torch.float8_e4m3fnuz,
            )
        # HCU LightOp reads the packed V4 page bytes directly; the V4.1 layouts
        # keep the generic dequantizer.
        if (
            _is_hcu
            and envs.SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED.get()
            and (compressed_slice is None or extra_k_layout is KVLayout.V4)
            and swa_k_layout is KVLayout.V4
            and (compressed_valid_count is None or selected_topk)
        ):
            from lightop.kvcache import dsv4_dequantize_k_cache_paged_out

            # Match the original wrapper's byte view; keep the caller's slices.
            if compressed_slice is not None and not selected_topk:
                dsv4_dequantize_k_cache_paged_out(
                    extra_k_cache.view(torch.uint8),
                    flat_token_ids,
                    compressed_slice,
                    extra_page_size,
                )
            dsv4_dequantize_k_cache_paged_out(
                token_to_kv_pool.get_swa_key_buffer_radix(layer_id).view(torch.uint8),
                swa_token_ids,
                swa_slice,
                cache.swa_page_size,
            )
        else:
            if compressed_slice is not None and not selected_topk:
                dequantize_k_cache_paged(
                    extra_k_cache,
                    flat_token_ids,
                    page_size=extra_page_size,
                    out=compressed_slice,
                    layout=extra_k_layout,
                    valid_count=compressed_valid_count,
                )
            dequantize_k_cache_paged(
                token_to_kv_pool.get_swa_key_buffer_radix(layer_id),
                swa_token_ids,
                page_size=cache.swa_page_size,
                out=swa_slice,
                layout=swa_k_layout,
            )
        kv = workspace

        o, _, _ = flash_mla_sparse_fwd(
            q=q_flat,
            kv=kv,
            indices=combined_indices.unsqueeze(1),
            sm_scale=self.softmax_scale,
            d_v=self.head_dim_v,
            attn_sink=attn_sink,
            topk_length=combined_lens,
        )
        return o

    def _prepare_q8kv8_q_and_sink(
        self,
        q: torch.Tensor,
        attn_sink: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Pad TP-local heads to the SM90 kernel's 64-head CTA granularity."""
        num_tokens, num_heads, head_dim = q.shape
        padded_heads = q8kv8_padded_num_heads(num_heads)

        qpad = getattr(self, "_q8kv8_qpad_buf", None)
        if (
            qpad is None
            or qpad.shape[0] < num_tokens
            or qpad.shape[1] != padded_heads
            or qpad.shape[2] != head_dim
            or qpad.device != q.device
        ):
            qpad = torch.empty(
                (num_tokens, padded_heads, head_dim),
                dtype=fp8_dtype,
                device=q.device,
            )
            self._q8kv8_qpad_buf = qpad

        qpad = qpad[:num_tokens]

        q_fp8, _ = cast_q_fp8_for_q8kv8_prefill(
            q,
            padded_num_heads=padded_heads,
            out=qpad,
        )

        sink_pad = getattr(self, "_q8kv8_attn_sink_pad", None)
        if (
            sink_pad is None
            or sink_pad.shape != (padded_heads,)
            or sink_pad.device != q.device
        ):
            sink_pad = torch.zeros(padded_heads, dtype=torch.float32, device=q.device)
            self._q8kv8_attn_sink_pad = sink_pad

        sink_pad[:num_heads].copy_(attn_sink.reshape(-1)[:num_heads])
        if padded_heads > num_heads:
            sink_pad[num_heads:].zero_()

        scale = getattr(self, "_q8kv8_identity_scale", None)
        if scale is None or scale.device != q.device:
            scale = torch.ones((), dtype=torch.float32, device=q.device)
            self._q8kv8_identity_scale = scale

        return q_fp8, sink_pad, scale, num_heads

    def _forward_prefill_sparse_q8kv8(
        self,
        q: torch.Tensor,
        layer_id: int,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        forward_batch: ForwardBatch,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        core_attn_metadata: DSV4AttnMetadata,
        attn_sink: torch.Tensor,
    ) -> torch.Tensor:
        """_forward_prefill_sparse with an FP8 workspace and the SM90 Q8KV8 kernel;
        SGLANG_DSV4_Q8KV8_PREFILL is a debug override on top of the CLI selection."""

        from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
            sparse_mla_q8kv8_prefill_fwd,
        )

        q_flat = q.squeeze(1)
        if q_flat.ndim != 3:
            raise ValueError(
                f"Q8KV8 sparse prefill expects 3D Q after squeeze, got {q_flat.shape}"
            )

        if attn_sink.numel() != q_flat.shape[1]:
            raise ValueError(
                f"attn_sink has {attn_sink.numel()} heads but Q has "
                f"{q_flat.shape[1]} local heads"
            )

        q_fp8, attn_sink_pad, identity_scale, active_heads = (
            self._prepare_q8kv8_q_and_sink(q_flat, attn_sink)
        )

        if not getattr(self, "_q8kv8_sparse_prefill_log_emitted", False):
            logger.info(
                "DSV4_Q8KV8_SPARSE_PREFILL_HIT layer_id=%s "
                "compress_ratio=%s q_shape=%s padded_heads=%s d_v=%s",
                layer_id,
                compress_ratio,
                tuple(q_flat.shape),
                q_fp8.shape[1],
                self.head_dim_v,
            )
            self._q8kv8_sparse_prefill_log_emitted = True

        cache = self.forward_metadata.sparse_prefill_cache
        if cache is None:
            cache = self._build_sparse_prefill_chunk_cache(
                forward_batch, core_attn_metadata, num_qo_tokens=q_flat.shape[0]
            )
            self.forward_metadata.sparse_prefill_cache = cache

        compressed_slice = None
        extra_k_cache = None
        extra_page_size = None
        flat_token_ids = None

        if compress_ratio == 0:
            workspace = self.sparse_prefill_workspace.get(
                cache.swa_token_ids.shape[0] + 1,
                dtype=fp8_dtype,
            )
            combined_indices = cache.c0_combined_indices
            combined_lens = cache.c0_combined_lens
            swa_slice = workspace
        else:
            extra_page_size = token_to_kv_pool.get_extra_key_page_size(layer_id)
            extra_k_cache = token_to_kv_pool.get_extra_key_buffer(layer_id)
            flat_token_ids, combined_indices, combined_lens = cache.layer_inputs(
                compress_ratio, core_attn_metadata, extra_page_size
            )

            n_compressed = flat_token_ids.shape[0]
            workspace = self.sparse_prefill_workspace.get(
                n_compressed + cache.swa_token_ids.shape[0] + 1,
                dtype=fp8_dtype,
            )
            compressed_slice = workspace[:n_compressed]
            swa_slice = workspace[n_compressed:]

        # The Q8KV8 gather reads the 584-byte V4 layout only (its kernel is SM90).
        assert token_to_kv_pool.get_swa_key_layout() is KVLayout.V4
        if compressed_slice is not None:
            gather_dequant_requant_fp8_paged(
                extra_k_cache,
                flat_token_ids,
                page_size=extra_page_size,
                out=compressed_slice,
            )

        gather_dequant_requant_fp8_paged(
            token_to_kv_pool.get_swa_key_buffer_radix(layer_id),
            cache.swa_token_ids,
            page_size=cache.swa_page_size,
            extra_rows=1,
            out=swa_slice,
        )

        sentinel_row = workspace.shape[0] - 1
        q8_indices = torch.where(
            combined_indices < 0,
            torch.full_like(combined_indices, sentinel_row),
            combined_indices,
        )

        o, _, _ = sparse_mla_q8kv8_prefill_fwd(
            q=q_fp8,
            kv=workspace,
            indices=q8_indices.unsqueeze(1),
            sm_scale=self.softmax_scale,
            q_scale=identity_scale,
            kv_scale=identity_scale,
            d_v=self.head_dim_v,
            attn_sink=attn_sink_pad,
            topk_length=combined_lens,
        )

        return o[:, :active_heads]

    def expand_prefill_casually(
        self,
        num_tokens: int,
        seq_lens: List[int],
        extend_seq_lens: List[int],
        req_pool_indices: torch.Tensor,
        padded_num_tokens: Optional[int],
        seq_lens_tensor: Optional[torch.Tensor] = None,
        extend_seq_lens_tensor: Optional[torch.Tensor] = None,
        extend_start_loc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert seq_lens_tensor is not None and extend_seq_lens_tensor is not None
        result = ExpandPrefillCausally.execute(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens_tensor,
            extend_seq_lens=extend_seq_lens_tensor,
            extend_start_loc=extend_start_loc,
            seq_lens_cpu=seq_lens,
            extend_seq_lens_cpu=extend_seq_lens,
            num_tokens=num_tokens,
            padded_num_tokens=padded_num_tokens,
        )
        return result.seq_lens_casual, result.req_pool_indices_repeated

    def _expand_prefill_casually_vectorized(
        self,
        num_tokens: int,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_start_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        padded_num_tokens: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        result = ExpandPrefillCausally.execute(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
            extend_start_loc=extend_start_loc,
            seq_lens_cpu=None,
            extend_seq_lens_cpu=None,
            num_tokens=num_tokens,
            padded_num_tokens=padded_num_tokens,
        )
        return result.seq_lens_casual, result.req_pool_indices_repeated

    def expand_extend_with_same_length(
        self,
        *,
        bs: int,
        qo_len: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ):
        seq_lens_casual = seq_lens[:, None] + torch.arange(
            -qo_len + 1, 1, **self.cuda_int32_kwargs
        )
        seq_lens_casual = seq_lens_casual.flatten()
        idx_to_req_repeated = torch.arange(
            bs, **self.cuda_int32_kwargs
        ).repeat_interleave(qo_len)
        req_pool_indices_repeated = req_pool_indices[idx_to_req_repeated]
        return seq_lens_casual, req_pool_indices_repeated

    def make_core_attn_metadata(
        self,
        req_to_token: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        max_seq_len: int,
        out_loc: torch.Tensor,
        need_compress: bool = True,
        is_prefill: bool = False,
        dspark_block_size: Optional[int] = None,
        num_tokens: Optional[int] = None,
        swa_replay_start: Optional[torch.Tensor] = None,
        num_groups: Optional[int] = None,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        window_num_tokens: Optional[int] = None,
    ) -> DSV4AttnMetadata:
        small_metadata = (
            not is_prefill
            and seq_lens_casual.is_cuda
            and 0 < seq_lens_casual.numel() <= 384
            and out_loc.numel() == seq_lens_casual.numel()
            and self.low_ratios == (1, 2)
            and set(self.present_ratios) == {1, 2}
            and get_parallel().attn_cp_size == 1
            and self.token_to_kv_pool.request_window is None
        )
        build_pages = BuildPageTablePositions.execute
        if small_metadata:
            from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
                build_low_ratio_metadata,
            )
            from sglang.kernels.ops.attention.dsv4_attn_metadata_kernels import (
                build_page_table_positions_small,
            )

            build_pages = build_page_table_positions_small
        prep = build_pages(
            req_to_token=req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            page_size=self.page_size,
            swa_window=SWA_WINDOW,
        )
        seq_lens_casual = prep.seq_lens_casual

        raw_positions = prep.positions_casual
        request_layout = None
        window_write_loc = None
        if self.token_to_kv_pool.request_window is not None:
            from sglang.srt.mem_cache.dsv41_request_window import window_layout

            # Build the request ring from real GLOBAL rows. CP query tables
            # are sharded later; execution padding must never commit tags.
            live = (
                raw_positions.shape[0]
                if window_num_tokens is None
                else window_num_tokens
            )
            window_positions = raw_positions[:live]
            window_req = req_pool_indices_repeated[:live]
            window_floor = (
                swa_replay_start[:live] if swa_replay_start is not None else None
            )
            if self.encoder_replay:
                starts = torch.ones_like(window_positions, dtype=torch.bool)
                starts[1:] = (
                    window_req[1:] != window_req[:-1]
                )
                offset = torch.arange(
                    window_positions.numel(), device=window_positions.device
                )
                group_first = torch.cummax(torch.where(starts, offset, 0), dim=0).values
                window_floor = window_positions - (offset - group_first)
            request_layout = window_layout(
                window_req,
                window_positions,
                capacity=self.token_to_kv_pool.request_window.capacity,
                floor=window_floor,
                num_groups=num_groups,
            )
            swa_page_indices = _pad_tensor_to_size(
                _pad_last_dim(request_layout.indices), raw_positions.shape[0], value=-1
            )
            swa_topk_lengths = _pad_tensor_to_size(
                request_layout.lengths, raw_positions.shape[0], value=1
            )
            # Padded stores use a workspace-only sink, outside live/history
            # rows. The ring commit still uses only layout.write_loc.
            window_write_loc = _pad_tensor_to_size(
                request_layout.write_loc, out_loc.shape[0], value=request_layout.size
            )
        elif dspark_block_size is not None:
            assert (
                self.is_dspark_draft
                and dspark_block_size == self.speculative_num_draft_tokens - 1
            ), (
                f"dspark_block_size={dspark_block_size} must equal gamma = "
                f"speculative_num_draft_tokens-1={self.speculative_num_draft_tokens - 1} "
                f"and is only valid on the DSpark draft backend "
                f"(is_dspark_draft={self.is_dspark_draft})."
            )
            assert swa_replay_start is None, (
                "swa_replay_start is not wired for the DSpark draft window"
            )
            if dspark_swa_buffers is None:
                swa_page_indices, swa_topk_lengths = self.get_dspark_swa_page_indices(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                    out_loc=out_loc,
                    block_size=dspark_block_size,
                )
            else:
                swa_page_indices, swa_topk_lengths = dspark_swa_buffers
        else:
            swa_page_indices = BuildCausalSwaPageIndices.execute(
                req_to_token=self.req_to_token,
                full_to_swa_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
                req_pool_indices_repeated=req_pool_indices_repeated,
                seq_lens_casual=seq_lens_casual,
                swa_window=SWA_WINDOW,
                page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
                swa_replay_start=swa_replay_start,
            )
            swa_topk_lengths = prep.swa_topk_lengths
            if swa_replay_start is not None:
                # Slots below the floor are -1; the valid count shrinks to match.
                floored = raw_positions - swa_replay_start.to(raw_positions.dtype) + 1
                swa_topk_lengths = torch.minimum(
                    swa_topk_lengths, floored.clamp_min(0).to(swa_topk_lengths.dtype)
                )

        page_table = prep.page_table

        core_attn_metadata = DSV4AttnMetadata(
            page_size=self.page_size,
            raw_out_loc=out_loc,
            seq_lens_casual=seq_lens_casual,
            cuda_int32_kwargs=self.cuda_int32_kwargs,
            positions_casual=raw_positions,
            page_table=page_table,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=swa_topk_lengths,
            index_topk=self.index_topk,
            present_ratios=self.present_ratios,
            low_ratios=self.low_ratios,
            request_window_layout=request_layout,
            swa_out_cache_loc=window_write_loc,
        )

        if need_compress:
            low_ratio_buffers = (
                build_low_ratio_metadata(seq_lens_casual, out_loc, self.index_topk)
                if small_metadata
                else None
            )
            core_attn_metadata.init_compression_metadata(num_tokens, low_ratio_buffers)
            core_attn_metadata.init_flashmla_related(
                is_prefill=is_prefill, low_ratio_buffers=low_ratio_buffers
            )
            if self.trtllm_attn:
                core_attn_metadata.init_trtllm_sparse_buffers()
        else:
            core_attn_metadata.c4_sparse_topk_lengths = None
            core_attn_metadata.c4_sparse_page_indices = None
            core_attn_metadata.c4_sparse_raw_indices = None
            core_attn_metadata.c0_flashmla_metadata = _create_flashmla_metadata()
            core_attn_metadata.c4_flashmla_metadata = None
            core_attn_metadata.c128_flashmla_metadata = None
            if self.trtllm_attn:
                core_attn_metadata.init_trtllm_sparse_buffers()
        return core_attn_metadata

    def get_dspark_swa_page_indices(
        self,
        *,
        seq_lens_casual: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        out_loc: torch.Tensor,
        block_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gather = ComputeDsparkWindowGather.execute(
            seq_lens_casual=seq_lens_casual,
            req_pool_indices_repeated=req_pool_indices_repeated,
            block_size=block_size,
            swa_window=SWA_WINDOW,
        )

        swa_page_indices, swa_topk_lengths = BuildDsparkSwaPageIndices.execute(
            req_to_token=self.req_to_token,
            full_to_swa_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
            req_pool_indices_per_request=gather.req_pool_indices_per_request,
            offsets=gather.offsets,
            invalid=gather.invalid,
            out_loc=out_loc[: gather.num_q],
            context_lens=gather.context_lens,
            block_size=block_size,
            swa_window=SWA_WINDOW,
            page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
        )
        return swa_page_indices, swa_topk_lengths


class DeepseekV4MultiStepBackend(DeepseekV4AttnBackend):
    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        super().__init__(model_runner)
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends: List[DeepseekV4AttnBackend] = []
        for i in range(self.speculative_num_steps):
            self.attn_backends.append(self._make_step_backend(model_runner, i))

    def _make_step_backend(
        self, model_runner: ModelRunner, step_id: int
    ) -> DeepseekV4AttnBackend:
        return DeepseekV4AttnBackend(
            model_runner,
            speculative_step_id=step_id,
            topk=self.topk,
            speculative_num_steps=self.speculative_num_steps,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from types import SimpleNamespace

        inner_fb = SimpleNamespace(
            batch_size=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
            # Propagate the real runtime mode so inner backends can detect IDLE
            # and apply their idle substitution.
            actual_forward_mode=getattr(
                forward_batch, "actual_forward_mode", forward_batch.forward_mode
            ),
            input_ids=getattr(forward_batch, "input_ids", None),
            positions=getattr(forward_batch, "positions", None),
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_sum=forward_batch.seq_lens_sum,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            encoder_lens=None,
            out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
            spec_info=forward_batch.spec_info,
        )
        if in_capture:
            for i in range(self.speculative_num_steps):
                self.attn_backends[i].init_forward_metadata_out_graph(
                    inner_fb, in_capture=True
                )
        else:
            if self.speculative_num_steps == 1:
                return
            self.attn_backends[0].init_forward_metadata_out_graph(inner_fb)
            temp_metadata = self.attn_backends[0].forward_metadata
            for i in range(1, self.speculative_num_steps - 1):
                self.attn_backends[i].replay_cuda_graph_metadata_from(
                    bs=forward_batch.batch_size,
                    temp_metadata=temp_metadata,
                    bucket=_GraphBucket.DECODE_OR_IDLE,
                )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: ForwardBatch
    ):
        ret = []
        for i in range(self.speculative_num_steps - 1):
            ret.append(
                self.attn_backends[
                    i
                ].init_forward_metadata_for_breakable_cuda_graph_capture(forward_batch)
            )
        return ret

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch: Optional[ForwardBatch] = None,
    ) -> None:
        assert len(capture_metadata) == self.speculative_num_steps - 1
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[
                i
            ].prepare_forward_metadata_for_breakable_cuda_graph_replay(
                capture_metadata[i],
                forward_batch,
                static_forward_batch=static_forward_batch,
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for i in range(self.speculative_num_steps):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)

    def on_after_cuda_graph_warmup(self):
        for backend in self.attn_backends:
            backend.on_after_cuda_graph_warmup()


def _pad_tensor_to_size(tensor: torch.Tensor, size: int, *, value: int = 0):
    if value == 0:
        return torch.cat(
            [tensor, tensor.new_zeros(size - tensor.shape[0], *tensor.shape[1:])],
            dim=0,
        )
    else:
        return torch.cat(
            [
                tensor,
                tensor.new_full((size - tensor.shape[0], *tensor.shape[1:]), value),
            ],
            dim=0,
        )
