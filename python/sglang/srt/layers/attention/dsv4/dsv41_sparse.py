"""DeepSeek V4.1 ratio-1/2 compressors and indexers.

Only kv_source layers own compressed latents; later layers of the same ratio
share that storage.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
from torch import nn

logger = logging.getLogger(__name__)
from sglang.kernels.ops.attention.dsv4.torch_quant import (
    fake_quant_compressed_kv,
    fake_quant_fp4,
)
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.gemm.router_gemv_hip import rocm_gemv_split_k_max_tokens
from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.utils import add_prefix, is_gfx95_supported, is_hcu


_is_hcu = is_hcu()

def _fused_dsv41_kernels(x: torch.Tensor) -> bool:
    # validated on CUDA and gfx950; other ROCm GPUs keep the torch forms
    return x.is_cuda and (torch.version.cuda is not None or is_gfx95_supported())


def _rope_fq4(x, freqs, rope_dim, *, compressed_kv=False, positions=None):
    """RoPE plus fake FP4 quantization, fused for bf16 inputs on CUDA and ROCm. With
    positions, freqs is the whole table and the fused kernel gathers freqs[positions]."""
    if not _is_hcu and _fused_dsv41_kernels(x) and x.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
            rope_tail_fake_quant_fp4,
        )

        return rope_tail_fake_quant_fp4(
            x, freqs, rope_dim, compressed_kv=compressed_kv, positions=positions
        )
    if positions is not None:
        freqs = freqs[positions]
    # HIP/DCU: fused sgl-kernel AOT path.
    if _is_hcu and x.is_cuda and x.dtype == torch.bfloat16:
        try:
            from sgl_kernel import rope_fp4_fake_quant as _rope_fp4_hip

            # Log once per process so the dispatch path is visible in service logs.
            if not getattr(_rope_fq4, "_hip_logged", False):
                logger.info(
                    "[dsv41] _rope_fq4: using HIP fused kernel (rope_fp4_fake_quant)"
                )
                _rope_fq4._hip_logged = True
            return _rope_fp4_hip(x, freqs, rope_dim, compressed_kv)
        except (ImportError, RuntimeError) as e:
            if not getattr(_rope_fq4, "_hip_warn_logged", False):
                logger.warning(
                    "[dsv41] _rope_fq4: HIP kernel unavailable (%s), falling back to Python", e
                )
                _rope_fq4._hip_warn_logged = True
            pass  # fall through to Python fallback

    # Pure-Python fallback (other platforms or unsupported configs).
    quant = fake_quant_compressed_kv if compressed_kv else fake_quant_fp4
    return quant(rope_tail(x, freqs, rope_dim))


class RMSNorm(nn.Module):
    """fp32 statistics and fp32 weight multiply, cast back at the very end."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # rmsnorm_fp32 is a portable Triton kernel (fp32 stats + fp32 weight mul);
        # it runs on ROCm/HIP too, so gate on is_cuda alone, not torch.version.cuda.
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float32)
            and self.weight.dtype in (torch.bfloat16, torch.float32)
            and x.shape[-1] in (128, 512)
            and x.is_contiguous()
            and self.weight.is_contiguous()
        ):
            return rmsnorm_fp32(x, self.weight, self.eps)
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


def token_req_indices(forward_batch, *, num_tokens=None) -> torch.Tensor:
    req = forward_batch.req_pool_indices.to(torch.int64)
    if forward_batch.forward_mode.is_decode():
        return req
    if forward_batch.forward_mode.is_target_verify():
        return torch.repeat_interleave(
            req, int(forward_batch.spec_info.draft_token_num), output_size=num_tokens
        )
    assert forward_batch.forward_mode.is_extend(), (
        "the V4.1 torch attention path serves extend, target-verify and decode"
    )
    if _is_hcu:
        repeats = forward_batch.extend_seq_lens.to(torch.int64)
        if num_tokens is not None:
            # HCU EP may pad the token dimension without adding a request. Assign
            # those masked tail rows to the last request so repeat_interleave's
            # declared output size still matches the sum of repeats. A mismatch
            # can make the HIP kernel access out of bounds instead of raising a
            # Python exception.
            num_extend_tokens = sum(forward_batch.extend_seq_lens_cpu)
            num_padding_tokens = num_tokens - num_extend_tokens
            assert num_padding_tokens >= 0, (
                f"num_tokens={num_tokens} is smaller than the extend token count "
                f"{num_extend_tokens}"
            )
            if num_padding_tokens:
                assert repeats.numel(), "padded extend requires a request row"
                repeats = repeats.clone()
                repeats[-1] += num_padding_tokens
        return torch.repeat_interleave(req, repeats, output_size=num_tokens)
    return torch.repeat_interleave(
        req, forward_batch.extend_seq_lens.to(torch.int64), output_size=num_tokens
    )


def rope_tail(
    x: torch.Tensor, freqs: torch.Tensor, rope_dim: int, inverse: bool = False
) -> torch.Tensor:
    """Rotate the last rope_dim features of x with complex freqs [T, rope_dim // 2]."""
    head, tail = x[..., :-rope_dim], x[..., -rope_dim:]
    tc = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
    f = freqs.conj() if inverse else freqs
    f = f.view(x.shape[0], *([1] * (x.ndim - 2)), rope_dim // 2)
    rotated = torch.view_as_real(tc * f).flatten(-2).to(x.dtype)
    return torch.cat([head, rotated], dim=-1)


def fused_low_ratio_compress_supported() -> bool:
    """The fused c1 / c2 / index-K decode kernels need sm100+ on CUDA (they pack fp4
    with `cvt.rn.satfinite.e2m1x2`) or gfx950 on ROCm; the answer also fixes the
    ratio-2 weight layout (`wkv_gate`, or `wkv` plus `wgate`)."""
    if not torch.cuda.is_available():
        return False
    if torch.version.hip is not None:
        return _is_hcu or is_gfx95_supported()
    return torch.cuda.get_device_capability()[0] >= 10


class DeepseekV41Compressor(nn.Module):
    """C1/C2 压缩器：把 token 序列压成"粗粒度 KV"（pre-RoPE latent）。

    ==================================================================
    它在整条链路里的位置
    ==================================================================
        hidden h_t (5120)
          ├─ wqkv_a ──────► 主 KV（SWA 用，576 维）        ← 另一路（并列）
          └─ 【本模块】───► 压缩 latent（512 维）          ← 这一路
                ├─ C1(ratio 1)：每 token 一个
                └─ C2(ratio 2)：每 2 个 token 池化成 1 个

    注意它【不是】"把主 KV 再压一遍"：两路都从同一个 hidden 出发，是并列投影，
    互不派生。这也是 CP 下压缩器要 all-gather hidden 的原因（它需要全序列输入）。

    ==================================================================
    数学定义
    ==================================================================
        u_t = W_kv   h_t        [n, 512]   逐 token，无 position 依赖
        s_t = W_gate h_t        [n, 512]   仅 ratio=2，逐通道打分（不是标量）

        C1：latent_t = RMSNorm(u_t)
        C2：对每组 g=(2i, 2i+1)，在【2 个 token 维】上逐通道做 softmax：
              α_t[d] = softmax_t( s_{2i}[d], s_{2i+1}[d] )
              latent_g = RMSNorm( Σ_t α_t ⊙ u_t )
        （见 pool_pairs；等价于"逐通道加权平均"）

    latent 落盘前还要由调用方（backend 的 _low_ratio_write_group）按 group_pos
    施加 RoPE 与 fp4 伪量化——本模块只负责到 norm 为止。

    ==================================================================
    dtype 链（"能不能省通信"的关键）
    ==================================================================
        hidden        bf16
        W_kv/W_gate    bf16
        投影输出      【fp32】（linear_bf16_fp32：bf16 输入、fp32 累加与输出）
        池化          在 fp32 上做 softmax / 加权
        finish()      转 bf16 → RMSNorm

    ⇒ C2 的 (kv, score) 每 token = 512×4B×2 = 4 KB（fp32），C1 的 latent = 1 KB。
      这个差别直接决定"gather 投影结果"的收益：C2 只省 2.5×，C1 省 10×。
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        compress_ratio: int,
        eps: float,
        *,
        fused_compress: Optional[bool] = None,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.norm = RMSNorm(head_dim, eps)
        # The loader concatenates ratio-2 wkv/wgate when it finds wkv_gate.weight;
        # ratio 1 must retain wkv.weight because there is no gate half to load.
        self.use_fused_compress = (
            fused_low_ratio_compress_supported()
            if fused_compress is None
            else bool(fused_compress)
        )
        # ratio=2 且平台支持融合 kernel 时，把 wkv 与 wgate 合成一个 [2D, K] 权重：
        #   一次 GEMM 出 [n, 2D]（前 D = kv，后 D = score），省一次 launch。
        # ratio=1 必须保留独立的 wkv（没有 gate 半，权重文件里也没有 wkv_gate）。
        self.use_fused_gate = compress_ratio > 1 and self.use_fused_compress
        if self.use_fused_gate:
            self.wkv_gate = nn.Linear(
                hidden_size, 2 * head_dim, bias=False, dtype=torch.bfloat16
            )
        else:
            self.wkv = nn.Linear(
                hidden_size, head_dim, bias=False, dtype=torch.bfloat16
            )
            if compress_ratio > 1:
                self.wgate = nn.Linear(
                    hidden_size, head_dim, bias=False, dtype=torch.bfloat16
                )

    def project(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """hidden [n, 5120] → (kv, score)；score 仅 ratio=2 时非 None。

        三个分支只差"融合程度"，语义完全相同：
          ① ratio=1            ：一次 nn.Linear → bf16 [n, 512]
          ② ratio=2 且 fused    ：project_fused → [n, 1024] fp32，前后半切开
          ③ ratio=2 未 fused    ：两次 linear_bf16_fp32 → 各自 [n, 512] fp32

        ★ 关键性质：全部是【逐 token 线性】——无 position、无跨 token 依赖。
          所以 gather(project(x_local)) == project(gather(x_local))，
          这是"CP 下 gather 投影结果而非 hidden"能成立的数学基础。
        ★ 分支 ③ 刻意不用一次 fused GEMM：c2_decode_pool 要求 kv/score 各是
          连续的 [n, D]，而 fused 输出的列切片不连续。
        """
        if self.compress_ratio == 1:
            return self.wkv(x), None
        if self.use_fused_gate:
            fused = self.project_fused(x)
            head_dim = fused.shape[-1] // 2
            return fused[..., :head_dim], fused[..., head_dim:]
        # Two GEMMs, not one fused [2D, K] projection: c2_decode_pool reads kv and
        # score as contiguous [n, D] rows; column slices of a fused output are not.
        kv = linear_bf16_fp32(x, self.wkv.weight)
        score = linear_bf16_fp32(x, self.wgate.weight)
        return kv, score

    def project_fused(self, x: torch.Tensor) -> torch.Tensor:
        """`[n, 2D]` fp32, 布局 `| kv | score |`。

        为什么返回一个张量而不是两个：C2 的配对/池化需要 (kv, score) 成对出现，
        拼在一起才能"一次 collective 搬两半"（见 CP 源层的 projected-gather）。
        """
        return linear_bf16_fp32(x, self.wkv_gate.weight)

    def finish(self, kv: torch.Tensor) -> torch.Tensor:
        # 池化完成 → 转 bf16 → RMSNorm → 得到最终的 pre-RoPE latent。
        # ★ 只做到 norm：RoPE 与 fp4 量化在写入侧完成，因为压缩后的 latent
        #   对应"组起点"的位置（group_pos），必须等分好组才知道相位。
        return self.norm(kv.to(torch.bfloat16))

    @staticmethod
    def pool_pairs(kv2: torch.Tensor, score2: torch.Tensor) -> torch.Tensor:
        """kv2, score2 [n, 2, D] fp32 -> [n, D]

        C2 的池化：对【每个通道 d】在 2 个 token 上做 softmax，再对 kv 加权求和：
            α[t][d] = exp(score2[t][d]) / Σ_t' exp(score2[t'][d])
            out[d]  = Σ_t α[t][d] · kv2[t][d]

        ★ softmax 的轴是 dim=1（token 维），不是通道维 → score 是"逐通道打分"
          （512 维），不是"每 token 一个标量"。这就是 wgate 是 [512, 5120]
          而不是 [1, 5120] 的原因。
        ★ 必须在 gather 之后做：α 依赖同一对的两个 token，跨 rank 边界会缺一半。
        """
        return (kv2 * score2.softmax(dim=1)).sum(dim=1)


def _small_weights_proj_max_m(n_heads: int, hidden_size: int) -> int:
    # -1 means the device or checkpoint shape requires the linear fallback.
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return -1
    from sglang.kernels.ops.gemm.small_gemm_bf16 import MAX_M, can_use_n32k5120_gemm

    return MAX_M if can_use_n32k5120_gemm(n_heads, hidden_size, 1) else -1


class DeepseekV41Indexer(nn.Module):
    """稀疏检索的"打分器"：给每个 query 行选出 top-k 个压缩位置（供 attention 读）。

    ==================================================================
    两个角色，由 owns_k 决定
    ==================================================================
        owns_k=True  （kv_source 层：L2/L8/L14/L20）
            · 生产 index-K：wk(latent) → norm → RoPE → fp4，写进 index 池
            · 同时给自己那 1/8 query 行打分
        owns_k=False （Reindex 层：L24/L28/L32/L36）
            · 没有 wk / k_norm，只读【别人写好的】index-K（L20 那份 C1）
            · 打分范围被候选块（candidate blocks）进一步缩小

    ==================================================================
    计算链
    ==================================================================
        index-K（每压缩位置一个，128 维）：
            κ = RMSNorm(W_k · latent)          latent 来自压缩器（512 维）
            k = RoPE(κ) → fp4 伪量化            写入 index 池（每 rank 全量副本）
        query（每 token 一个，32 头 × 128 维）：
            q = Wq_b(q_lora) → [t, 32, 128] → RoPE → fp4
        score（逐头 ReLU 后加权求和）：
            s[t, n] = Σ_h ReLU(q[t,h]·k[n]) · w[t,h],   w = weights_proj(hidden) × scale
        再对 s 做 top-k（或"候选块 + 块内 top-k"两阶段）。

    ==================================================================
    为什么 index-K 在 LS 下也不分片
    ==================================================================
        每个 rank 都要用【自己那 1/8 query 行】×【全量 index-K】打分，
        得到的 top-k 只属于自己那些行，不需要跨 rank 汇总。
        若把 index-K 也按层切，Reindex 层（L24/28/32/36，分散在 r4-r7）
        就得到 r4 去取 L20 的 key —— 给"省通信"的设计倒着加通信。
    """

    def __init__(
        self,
        config,
        layer_id: int,
        head_dim: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.n_local_heads = self.n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.owns_k = layer_id in config.kv_source_layer_ids
        self.is_candidate_source = layer_id == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_id
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.softmax_scale = self.index_head_dim**-0.5
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wq_b", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        # -1 off gfx950 or for shapes the split-K GEMV lacks
        self.weights_proj_hip_max_tokens = rocm_gemv_split_k_max_tokens(
            n=self.n_heads, k=config.hidden_size, weight_dtype=torch.bfloat16
        )
        # The decode GEMM matches tiny_gemm's reduction order, not cuBLAS's.
        self.weights_proj_small_max_m = _small_weights_proj_max_m(
            self.n_heads, config.hidden_size
        )
        if self.owns_k:
            self.wk = nn.Linear(
                head_dim, self.index_head_dim, bias=False, dtype=torch.bfloat16
            )
            self.k_norm = RMSNorm(self.index_head_dim, config.rms_norm_eps)

    def forward_wk(self, latent: torch.Tensor) -> torch.Tensor:
        # latent [n, 512] → [n, 128]，一次小 GEMM（K=512, N=128）。
        # 小 M 时走专用 n128k512 kernel（通用 cuBLAS 在这个形状下 launch 开销占比高）；
        # 形状不支持时退回 nn.Linear —— 注意 JIT kernel 是 raise 而不是静默降级，
        # 所以这里必须显式判断。
        from sglang.kernels.ops.gemm.small_gemm_bf16 import (
            can_use_n128k512_gemm,
            n128k512_gemm_bf16,
        )

        # The JIT kernel raises rather than falling back on an unsupported shape.
        if can_use_n128k512_gemm(
            self.index_head_dim, latent.shape[-1], latent.shape[0]
        ):
            return n128k512_gemm_bf16(latent, self.wk.weight)
        return self.wk(latent)

    def index_keys(self, latent: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """Pre-RoPE latents [n, D] -> fp4-rounded index keys [n, index_head_dim]。

        三步，缺一不可：
            ① W_k 投影     512 → 128（逐 token，小 GEMM）
            ② RMSNorm(128) 稳定 fp4 的动态范围（否则 scale 会被离群值拉爆）
            ③ RoPE + fp4   _rope_fq4：按 pos 施加旋转，再伪量化到 fp4 网格并
                           反量化回 bf16（per-32 UE8M0 scale）

        ★ 输入是【压缩器输出的 latent】，既不是 hidden，也不是主 KV。
          所以只要 latent 到手（全序列），index-K 就能本地算出来 → 零通信。
        ★ 只有 owns_k 的层才有 wk/k_norm；其它层调用会 AttributeError，
          调用方（_low_ratio_compress_torch 的 fuse_index_store）必须先判 owns_k。
        """
        k = self.k_norm(self.forward_wk(latent))
        return _rope_fq4(k, freqs, self.rope_head_dim)

    def queries(
        self,
        q_lora: torch.Tensor,
        freqs: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """每 token 的 32 头 query，形状 [t, 32, 128]。

        与 index_keys 的三点区别：
          · 输入是 q_lora（1280 维，query 链的低秩中间量），不是 latent
          · 32 个头（打分用），而 index-K 只有 1 个头
          · 同样过 RoPE + fp4，量化粒度与 K 保持一致（per-32 UE8M0）

        positions 传 None：freqs 已是每 token 一份；
        传 positions    ：freqs 是整表，在 fused RoPE launch 内部按位置 gather，
                          省掉一次显式索引。
        """
        q, _ = self.wq_b(q_lora)
        q = q.view(q.shape[0], self.n_local_heads, self.index_head_dim)
        return _rope_fq4(q, freqs, self.rope_head_dim, positions=positions)

    def head_weights_raw(self, x: torch.Tensor) -> torch.Tensor:
        """`weights_proj(x)` before the scale, [tokens, n_heads] bf16."""
        if 0 < x.shape[0] <= self.weights_proj_small_max_m and x.is_cuda:
            from sglang.kernels.ops.gemm.small_gemm_bf16 import n32k5120_gemm_bf16

            return n32k5120_gemm_bf16(x, self.weights_proj.weight)
        w, _ = self.weights_proj(x)
        return w

    @property
    def head_weight_scale(self) -> float:
        return self.softmax_scale * self.n_heads**-0.5

    def head_weights(self, x: torch.Tensor) -> torch.Tensor:
        # weights_proj：hidden(5120) → n_heads(32)，得到"每个头的话语权"。
        # 缩放 = index_head_dim^-0.5 · n_heads^-0.5：
        #   前一项是点积的常规缩放（与 attention 的 1/sqrt(d) 同源），
        #   后一项让"多头求和"的量级不随头数膨胀。
        # 小 M 时走 n32k5120 专用 GEMM（N=32 太窄，通用 kernel 效率低）。
        return self.head_weights_raw(x) * self.head_weight_scale

    def scores(
        self, q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """q [t, H, d], k [n, d], weights [t, H] -> [t, n], summed over all heads。

        两步：
            ① 逐头点积：s[b,h,n] = q[b,h,:] · k[n,:]
            ② ReLU + 逐头加权：out[b,n] = Σ_h ReLU(s[b,h,n]) · w[b,h]

        ★ 为什么用 ReLU 而不是 softmax：
          softmax 会把分数归一化到"该 query 的分布内"，不同请求/不同层的分数
          就不可比；而 top-k 只需在本 query 内排序，但【候选块选择】需要跨
          query 比较块内最大值，所以这里保留原始（只有正贡献）的量级。
        ★ 输出转 float()：后续 top-k 与阈值比较都在 fp32 上做，避免 bf16 抖动。
        """
        s = torch.einsum("bhd,nd->bhn", q, k)
        s = (s.relu() * weights.unsqueeze(-1)).sum(dim=1)
        return s.float()
