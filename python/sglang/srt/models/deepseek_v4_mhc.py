"""DeepSeek-V4.1 manifold-constrained hyper-connections (mHC).

The residual is ``R [T, hc_mult, hidden]`` -- hc_mult parallel streams per token --
and each sublayer is wrapped in a hyper-connection (DeepSeek's ``attn_hc`` and
``ffn_hc``) carrying a ``(pre, post, comb)`` triplet. Per hyper-connection:

    1. mix stats  predict ``(pre, post, comb)`` from ``R``
    2. combine    collapse the streams with the PREVIOUS triplet's ``pre``, then norm
    3. sublayer   attention or MoE, including its tensor-parallel reduction
    4. post       ``R'[i] = post[i] * y + sum_j comb[j][i] * R[j]``

Step 1's ``pre`` is consumed by step 2 of the *next* hyper-connection -- the lag
that lets step 1 run beside steps 2-3 and makes V4's fused post+pre inexpressible.
``attn_hc -> ffn_hc`` stays inside a layer; ``ffn_hc -> attn_hc`` crosses layers,
where an Engram or a row selection can replace ``R`` (`with_residual`/`take_rows`).

The layer owns parameters, parallelism and token-range policy; this module owns
the kernel dispatch.

======================================================================
符号表（后面所有公式都用这些名字）
======================================================================
  T              本批 token 行数
  d / hidden     5120
  n / hc_mult    残差流的条数 = 4
  R              [T, n, d]   残差：每 token n 条并行流
  H  (fn)        [n(2+n), n·d] = [24, 20480]   mixing 矩阵（fp32）
  s  (scale)     [3]          三段输出各自的缩放
  b  (base)      [n(2+n)] = [24]              三段输出各自的偏置
  m              scalar       post 的倍数（hc_post_mult_value）
  ε_pre          标量         pre 的下限（+eps，避免 0 把流彻底掐死）
  ε_rms / ε_sink 标量         数值保护
  I              20           Sinkhorn 迭代次数

  pre            [T, n]       压流系数：子层输入取哪几条流、各占多少
  post           [T, n]       写回系数：子层输出按比例加进每条流
  comb           [T, n, n]    流间混合矩阵：残差自身如何重组
  y              [T, d]       子层输出（attn 或 MoE）

======================================================================
一层的精确数据流（注意 pre 与 R 的"错位一个 block"）
======================================================================
  进来时 state 带着两样：(R_k, pre_{k-1})

    ① mix stats（在 R_k 上算，可与子层并行）
         x_flat = R_k.flatten(1)                          [T, n·d]
         rms    = 1/sqrt(mean(x_flat²) + ε_rms)            ← 均值跨 n·d 求
         M      = (x_flat @ Hᵀ) · rms                      [T, 24]
         pre_k  = σ(M[:, 0:n]·s0 + b0) + ε_pre             [T, n]
         post_k = 2σ(M[:, n:2n]·s1 + b1) · m               [T, n]
         comb_k = Sinkhorn(M[:, 2n:].view(T,n,n)·s2 + b2, I)  [T, n, n]

    ② combine（用的是【上一个】子层算出的 pre_{k-1}，不是 pre_k）
         x_k = norm( Σ_h pre_{k-1}[h] · R_k[h] )           [T, d]

    ③ 子层
         y_k = f_k(x_k)                                    [T, d]

    ④ post（用 ① 刚算出的 post_k / comb_k）
         R_{k+1}[i] = post_k[i]·y_k + Σ_j comb_k[i][j]·R_k[j]     [T, n, d]

    ⑤ 传给下一个子层：(R_{k+1}, pre_k)

  ★ 与论文/文档（A.4.3）的边界编号对照，避免看代码时对不上：
        文档把"子层 l-1 的 post"到"子层 l 的 combine"之间叫【边界 l】，
        边界 l 上有三件事： (a) 写回 X_l  (b) H(X_l)  (c) A·X_l 混合
        代码里 (a)(b) 挤在同一个函数（run_*_post）里，因为两者都在
        "y_l 已经出来"之后才能做，所以下标会差一拍：

          文档                       代码
          (a)@边界 l  写回 X_l   ↔   run_post(l-1) 里的残差写回
          (b)@边界 l  算 H(X_l)  ↔   run_post(l) 里的 _compute_triplet(R_l)
          (c)@边界 l  混合 X_l   ↔   combine(l)，用 pre_{l-1}

        注意 (b)@边界 l 在代码里落在 run_post(l)（即边界 l+1）—— 这不改变
        语义（它只依赖 X_l），正是"H 离开关键路径"的实现：先让 (c) 用旧 A 跑，
        新的 triplet 晚一拍再算。

  ★ 这个错位（pre_k 由 R_k 算出、却作用在 R_{k+1} 上）就是 single-pass mHC。
    它带来的收益只有一条，但很关键：② 不再依赖【本层】的 ①。
      没有错位（V4 Pro）：② 必须先拿到 pre_k，① 卡在关键路径上，
                         形状是 ①(R_k) → ② → ③，无法重叠。
      有错位（V4.1）    ：② 只用上层留下的 pre_{k-1}，于是 ① 可以被推迟发行，
                         形状是 ②③ 走主流、① 走 stats 流，两者并行。
    实现手法（见 fork_stats_stream / _compute_triplet）：
      · fork 点在 combine【之前】：stats_stream.wait_stream(main)
        —— 侧流只需要"combine 之前那一刻的残差"，不需要子层结果；
      · 发行点在 post（子层之后）：把 kernel 排进侧流队列，
        GPU 侧与主流上仍在执行的子层 kernel 并行；
      · join 点在 post 读 triplet 之前：current_stream.wait_stream(stats_stream)。
      即"依赖早、发行晚"——所以能重叠。
    代码证据：use_stats_stream 第一句就是 `if not cfg.pre_from_prev: return False`。

  ★ Sinkhorn 为什么必须做（comb 的约束）：
      先 exp(· - 行max) 做行归一，再列归一，交替 I 次 → 近似双随机矩阵。
      它保证各流的总质量守恒：没有这个约束时，40 层连乘会让某些流被指数级
      放大、另一些被压到 0（mixing 矩阵的谱半径失控）。

======================================================================
为什么 mHC 处处在融合：残差的带宽账（读这一节就能把后面串起来）
======================================================================
  一条残差 R = [T, 4, 5120] bf16 = 每 token 40 KB。
  一个子层要对它做三件事，天然是三次访问：

      M (mix stats) 读 R  → (pre, post, comb)
      C (combine)   读 R  → 压成 x
      P (post)      读 R，写 R'

  于是"融合"只有一种含义：**让这三件事共享同一次 R 的读写**。阶梯是

      无融合  : 读 R 三次 + 写 R' 一次       = 4 趟 × 40 KB/token
      P+C+norm: 写 R' 时顺手算 Σ pre·R' + norm = 3 趟   ← 主线（HcNormed）
      P+C+M   : 连 H·R' 也在同一 kernel 里   = 2 趟   ← gfx95（HcPending）

  每一级都要一个前提，这就是后面两个"机制"存在的原因：
      · 想做 P+C+norm  → 需要知道"下游那个 norm 折不折得动"
                          ⇒ HcNextBoundary（能力描述符）
      · 想做 P+C+M     → 需要"把 post 推迟"，否则 M 的输入 R' 还没落地
                          ⇒ HcPending（推迟句柄）

======================================================================
流程图：V4.1 的融合到底发生在哪
======================================================================
  记号（比 pre/attn/post 更细，因为"用 pre"和"算 pre"是两步）：
    M  mix stats : R → (pre, post, comb)      H·R + RMS + σ/Sinkhorn(20)
    C  combine   : norm(Σ pre·R) → 子层输入
    S  sublayer  : attn 或 ffn
    P  post      : R' = post·y + comb·R

  ── V4 Pro（无错位）：每步都串行，M 卡在关键路径 ──────────────────
       M_k ─▶ C_k ─▶ S_k ─▶ P_k ─▶ M_{k+1} ─▶ C_{k+1} ─▶ …
       （C_k 必须等 M_k 的 pre_k）

  ── V4.1（错位）：M 走侧流，P_k 顺带做 C_{k+1} ────────────────────
       main : C_k ─────▶ S_k ─────▶ P_k ─▶ C_{k+1} ─▶ S_{k+1} ─▶ …
       side :        M_k(R_k)              M_{k+1}(R_{k+1})
                     └ 与 S_k 并行         └ 与 S_{k+1} 并行
       ↑ C_k 用的是 pre_{k-1}（上一层留下的），所以不必等 M_k

  ── 一个层内的实际形状（融合边界用 ═ 标出）──────────────────────
     ┌─ layer i ─────────────────────────────────────────────────┐
     │  C_attn(用 pre_prev) ─▶ MQALayer ─▶ P_attn ═▶ C_ffn+norm   │
     │        ▲                    MQALayer 内部含               │
     │        │                    KV 写 + 稀疏注意力 + wo_a       │
     │        │                                                   │
     │   M_attn(侧流, 与 MQALayer 并行)                            │
     │                                                            │
     │  ── 下面是 ffn 段 ──                                        │
     │  C_ffn 已在上一行的 ═ 里做完，这里直接拿去用 → S_ffn(MoE)    │
     │  ─▶ P_ffn ═▶ C_{下一层 attn}+norm                           │
     │        │                                                   │
     │   M_ffn(侧流, 与 MoE 并行)                                  │
     └────────────────────────────────────────────────────────────┘

  ── 六个融合点，逐一标注在这张图上 ──────────────────────────────
     ① M 内部三合一      H·R(GEMM) + RMS + σ门控 + Sinkhorn(20 轮)
                          → mhc_pre / (HCU: rmsnorm_with_sinkhorn)
     ② C 内部二合一      加权求和 + RMSNorm
                          → hc_combine_norm
     ③ P 内部二合一      外积(post·y) + 流间混合(comb·R)
                          → mhc_post
     ④ P_k ═ C_{k+1} + norm     ★ V4.1 特有的跨子层融合
                          写完 R_{k+1} 立刻在同一 kernel 里做
                          norm(Σ pre_k·R_{k+1})，返回 HcNormed；
                          下一子层的 C 直接短路，一次 R_{k+1} 读写都不重复。
                          → mhc_post_combine_norm_prefill（blackwell）
                          → all_reduce_mhc_post_combine_norm（与 all-reduce 合并）
     ⑤ P + 集合通信      注意力侧：all-reduce 的 epilogue 里做 P
                          MoE 侧  ：finalize + shared add + all-reduce + P + C + norm
                          （+量化）→ moe_finalize_all_reduce_mhc_post_combine_norm_quant
     ⑥ 跨层 deferred     本层 P 推迟进下一层边界 kernel（gfx95）
                          → hc_boundary_fused_deferred

     注：④ 的 seam 分两种，对应 _init_boundaries 建的两个 boundary
         local_boundary : ATTN[i] → FFN[i]      （层内）
         next_boundary  : FFN[i]  → ATTN[i+1]   （跨层；Engram 层/尾段收窄时关闭）

  ★ 为什么"post + 下一层 combine + norm"能融合、而"post + 下一层 pre"不能：
      · 能：post 写完 R_{k+1} 之后，下一层的 combine 只需要
            norm(Σ pre_k·R_{k+1}) —— pre_k 此刻已经知道，R_{k+1} 就在手里，
            于是"写 R + 压流 + norm"可以一次做完（HcNormed / mhc_post_combine_norm_prefill）。
      · 不能：pre_{k+1} 要用 R_{k+1} 做一次 24×20480 的 GEMM + Sinkhorn，
            那是下一轮 mix stats 的活；硬塞进 post 的 kernel 里既拿不到
            H 的分块，也破坏了"① 与 ③ 并行"这个设计前提。

======================================================================
四步各自的融合清单（V4.1 到底有哪些融合，按生效范围排）
======================================================================
  ① mix stats（步骤 1）—— H·R + RMS + Sinkhorn(20 轮) + 门控 → (pre, post, comb)
       通用  : mhc_pre（kernels/ops/layernorm/mhc.py:1243）
       TileLang 变体 : mhc_pre_big_fuse_tilelang / mhc_pre_big_fuse_with_norm_tilelang
                       （连下一层 norm 一起做）
       HCU   : rmsnorm_with_sinkhorn / hc_mix_reduce_sinkhorn_vec
               （mhc_boundary_hip.py；条件 _use_hcu_hc_mix_stats =
                 is_hcu and SGLANG_USE_LIGHTOP and SGLANG_HCU_HC_MIX_STATS_OPT，
                 且权重已 split 成 tf32/bf16 两半，shape (24, 20480)）
       ★ 另有 stats_stream：把步骤 1 放独立流与 2~3 重叠（use_stats_stream）。
         ★ 但侧流本身只在 CUDA 且 blackwell/sm90 时创建
           （deepseek_v4.py: hc_stats_stream = Stream() if _is_cuda and
             (is_blackwell or is_sm90) and SGLANG_OPT_USE_MULTI_STREAM_OVERLAP
             and hc_pre_from_prev else None）。
           **HCU 上 hc_stats_stream 是 None** —— use_stats_stream 即使返回 True，
           下面把 stats_stream 赋成 None，所有 wait/record 都退化成 no-op，
           M 仍在主流程里内联执行（串在 S 之后、P 之前）。
           HCU 的补偿是 ① 本身走 lightop 融合 kernel（Mega mHC），
           而不是靠并行掩盖。

  ② combine（步骤 2）—— Σ_m pre[m]·R[m] + RMSNorm（+ 可选量化/打散）
       hc_combine（elementwise/hc_combine.py）/ hc_combine_norm
       （layernorm/hc_combine_norm.py）
       ★ 若上一个 post 已返回 HcNormed/HcQuantized，combine 直接短路，什么都不算

  ③ post（步骤 4）—— R'[i] = post[i]·y + Σ_j comb[j][i]·R[j]
       mhc_post / mhc_post_tilelang（mhc.py）
       mhc_post_split_h（gfx95，HC==4，小批按 hidden 切 CTA）

  ④ post + 下一层 combine + norm
       mhc_post_combine_norm_prefill（layernorm/...py）
       条件：can_fuse_post → blackwell + pre_from_prev + mult==4 + hidden==5120
             + attn_dp_size==1（另加行数 4096..65536）

  ⑤ post + combine + norm + TP all-reduce（注意力侧）
       all_reduce_mhc_post_combine_norm（communication/all_reduce_mhc.py）
       条件：_can_fuse_attn_mhc → tp_size == attn_tp_size == 4 + can_fuse_post

  ⑥ MoE finalize + all-reduce + post + combine + norm（+ 量化）
       moe_finalize_all_reduce_mhc_post_combine_norm[_quant]
       条件：_can_fuse_ffn_mhc → mlp.tp_size == 4 + 无 A2A + can_fuse_post
             （quant 版还要求 expert_weights.shape[0] <= 128）

  ⑦ 跨层 deferred post（把本层 post 推迟进下一层边界 kernel）
       hc_boundary_fused_deferred（mhc_boundary_hip.py；gfx95）
       条件：_is_gfx95_supported + hc_pre_from_prev + hc_mult == 4
             （见 deepseek_v4.py 块 11；defer_post 遇到 Engram/捕获层会放弃）

  ⑧ 出口 hc_head —— RMSNorm + F.linear(hc_fn) + 混合 + 最终 norm
       mhc_head.py（layernorm/mhc_head.py）

  ⑨ 入口 hc_broadcast（[T,H] → [T,hc_mult,H]）；
     HCU 的 CP 推迟路径可与切片融合（lightop mhc_repeat_cp_sglang）

  ⑩ 跨层"post + 下一层 pre"（V4 Pro 的 mhc_fused_post_pre）
       ★ 对 V4.1【结构性不可表达】：本模块 docstring 第 12-13 行说的 lag 就是它
         （pre 由上一个 post 产出，边界处已无 pre 可算）。所以
         use_fused_mhc_post_pre 被置 False，这不是平台缺失，是语义冲突。

TODO: move dsv4 MHC into the same abstraction
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Tuple, TypeAlias, Union

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner import compile_in_capture_mode
from sglang.srt.models.deepseek_v2 import MoEOutput, _is_hip, _is_npu, _is_xpu
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_hcu

_is_hcu = is_hcu()
_use_lightop = get_bool_env_var("SGLANG_USE_LIGHTOP")
_hc_mix_stats_opt = envs.SGLANG_HCU_HC_MIX_STATS_OPT.get()
_use_hcu_hc_mix_stats = _is_hcu and _use_lightop and _hc_mix_stats_opt
_use_aiter_tilelang_mhc = get_bool_env_var(
    "SGLANG_ROCM_USE_AITER_TILELANG_MHC", default="false"
)

_is_gfx95_supported = is_gfx95_supported()

# ---------------------------------------------------------------------------
# What a layer hands this module
# ---------------------------------------------------------------------------

# ══════════════════════════════════════════════════════════════════════════════
# ★ HcTriplet = mHC 一次前向要用的三组系数：(pre, post_mix, comb)
#
#   名字里的 "triplet" 是三个【语义不同】的混合系数，不是三个同义张量：
#
#     pre        残差流 → 子层输入 的加权系数
#                combine 用它：x = norm(Σ_k pre[k] · R[k])
#     post_mix   子层输出 → 写回残差 的加权系数
#                post 用它做外积：post_mix ⊗ y（把一列 y 摊回 hc_mult 条流）
#     comb       流间混合系数（Sinkhorn 归一后的跨流混合）
#                post 用它做：R_{k+1} = comb · R_k + post_mix ⊗ y
#
#   谁算：mix_stats(hc, residual) —— 只读 residual、不看子层输出，
#         所以能提前算（CUDA decode 可挂 side stream；HCU/prefill 在主流程内联，
#         原因见 deepseek_v4.py 的 hc_stats_stream 构造条件）。
#   谁存：HcState.stats —— 上一层 post 算完塞进去，下一层直接复用
#         （run_ffn_hc / run_attn_hc 里的 `precomputed = state.stats`，省一次 mix_stats）。
#   谁用：combine()                       读 pre
#         run_attn_post() / run_moe_post() 读 post_mix / comb
#         _compute_triplet()               产出或复用本元组
#   （一律用函数名、不写行号：本文件在持续加注释，行号必然漂移。）
#
#   ★★ 跨子层归属（错位流水的核心，最容易读错的地方）：
#      · pre       本子层算出，但由【下一个子层】的 combine 消费   ← 提前一个子层
#      · post_mix  本子层算出，由【本子层自己的】post 消费
#      · comb      同上
#      ⇒ 「M(j) 的 pre 服务 C(j+1)」而「M(j) 的 post_mix/comb 服务 P(j)」。
#      ⇒ 第一个子层没有"上一个 pre"，_combine 走等价化简
#         （X_0 的 4 行完全相同 ⇒ norm(A·X_0) ≡ norm(X_0[:,0,:])）。
#      ⇒ 这也是 mhc_mega_boundary 能把 C(j+1) 与 M(j+1) 塞进 P(j) 的原因：
#         C(j+1) 用【已有的】pre_j，M(j+1) 算新的，两者都只读 R_{j+1}，互不依赖。
#
#   ★ 形状：三个张量的具体排布由 mix_stats / 各 post 的 kernel 约定，未在本文件
#     用类型表达；按调用处看，前两个是 [T, hc_mult]，comb 参与 "comb · R" 的
#     流间混合，维数比前两者高一阶。
# ══════════════════════════════════════════════════════════════════════════════
HcTriplet = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class HcConfig(NamedTuple):
    """Everything about a layer's mHC that is fixed for the model's lifetime."""

    # 残差流条数 hc_mult（V4.1 = 4）：R 的形状 [T, mult, hidden]
    mult: int
    # Sinkhorn 归一迭代轮数（config.hc_sinkhorn_iters）：每多一轮，comb 更接近双随机
    sinkhorn_iters: int
    # Sinkhorn 的数值下限（config.hc_eps）：防除零，作用在 pre/post 的 sigmoid 之后
    eps: float
    # mix_stats 里 RMS 的 eps（= config.rms_norm_eps），只影响 rsqrt 那一项
    rms_eps: float
    # 隐藏维（V4.1 = 5120）；与 mult 一起决定 fn 的形状 [24, mult*hidden]
    hidden: int
    # ★ 错位流水开关：True 时 combine 用【上一子层】算的 pre（V4.1 写死 True）
    pre_from_prev: bool
    # 是否启用 CP prefill（--enable-prefill-cp）；它会让 norm 融合类分支整体跳过
    cp_prefill: bool


class HcSubLayer(NamedTuple):
    """One hyper-connection's fixed material. Holds the layer's Parameters by
    reference; a plain tuple registers nothing, so checkpoint keys stay put."""

    # 该子层共享的静态配置（见 HcConfig）
    cfg: HcConfig
    # 混合矩阵，形状 [mix_dim=24, mult*hidden]，mix_dim = mult * (2 + mult)
    #   · 前 mult 行 → pre（残差流 → 子层输入）
    #   · 中间 mult 行 → post_mix（子层输出 → 写回残差）
    #   · 后 mult*mult 行 → comb（流间混合，Sinkhorn 归一）
    fn: torch.Tensor
    # fn 输出（24 维）的缩放，形状 [3]：pre / post / comb 各一个
    scale: torch.Tensor
    # fn 输出（24 维）的偏置，形状 [mix_dim]；与 scale 一起做 affine
    base: torch.Tensor
    # 本子层输入用的 RMSNorm（weight + variance_epsilon）；
    # ★ 它同时是「上一子层 post 想把 norm 折进去」时需要的那个 norm
    norm: RMSNorm
    # fn 的 tf32 拆分（deepgemm 预归一化路径用）；None 表示该路径不可用
    tf32_parts: Optional[Any] = None
    # fn 的 bf16 高低位拆分（bf16x3 补偿乘加用）；None 表示不能走 bf16x3
    bf16_parts: Optional[Any] = None
    # ★ Mega 边界专用的“硬件打包版 fn”（mega_mhc_prepare_fn 产出）；
    #   None 有两种可能：没打包（非 HCU / 条件不满足）、或打包失败（自动回退）
    fn_packed: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# How far the previous hyper-connection got toward the next sublayer's input
# ---------------------------------------------------------------------------


class HcNormed(NamedTuple):
    """Summed and normed; the sublayer can take these rows as they are."""

    # 已 combine（Σ pre·R）且已过 RMSNorm 的 bf16 行，形状 [T, hidden]；
    # 下游可直接当子层输入，不必再算 combine+norm
    rows: torch.Tensor


class HcQuantized(NamedTuple):
    """Normed, and already swizzled for the sublayer's first projection."""

    # 与 HcNormed.rows 同一批行（已 norm 的 bf16）
    rows: torch.Tensor
    # 同一批行的 MXFP8 打散版本（128x4 tile），直接喂第一个投影的 GEMM；
    # ★ 只在 accepts_mxfp8=True（FlashInfer 后端）时才会产生
    swizzled: Mxfp8SwizzledInput


HcPreOutput: TypeAlias = Union[HcNormed, HcQuantized]
"""The next sublayer's input, built by the previous post; a receiver skips step 2
(and ``pre``) entirely. Always normed -- combine and norm travel together."""


class AttnOutput(NamedTuple):
    """Attention's wo_b rows with the TP reduction left to the fused post."""

    partial: torch.Tensor


# ---------------------------------------------------------------------------
# The real parameters: what crosses from one hyper-connection to the next
# ---------------------------------------------------------------------------


class HcPending(NamedTuple):
    """A post not run yet; the residual it would produce is implied. The backward
    counterpart of `HcPreOutput`: the HIP boundary kernel takes both and runs the
    previous post, this triplet and this collapse in one launch."""

    # 子层输出 y（[T, hidden]），还没被 post 处理
    rows: torch.Tensor
    # post 的基准残差 R（[T, mult, hidden]），即 y 对应的那次子层输入的残差
    residual: torch.Tensor
    # post_mix 系数（[T, mult]）：把 y 摊回 mult 条流
    post: torch.Tensor
    # comb 系数（[T, mult, mult]）：流间混合
    comb: torch.Tensor


class HcState(msgspec.Struct):
    """The mHC state of the stream between two hyper-connections.

    ``streams`` is the residual ``R``, or -- out of the HIP fused boundary -- the
    post that would rebuild it, still outstanding. Mutable for one reason:
    `release` must empty a consumed state in every frame that still binds it.
    """

    streams: Union[torch.Tensor, HcPending, None]      # 残差 R，或"还没兑现的 post"（HIP 融合边界）
    # ★★ 语义更正：这不是「本子层」的 pre，而是【上一个子层算好、给本子层 combine 用】的那份。
    #   错位设计（pre_from_prev=True）下：
    #     · 上一层 FFN 的 post → 返回 pre = 本层 ATTN 要用的（由 ffn_hc.fn 算）
    #     · 本层 ATTN 的 post → 返回 pre = 本层 FFN 要用的（由 attn_hc.fn 算）
    #   ⇒ run_attn_hc / run_ffn_hc 一进来就 `combine(state.pre)`，用的都是【别人的】pre。
    #   ⇒ 第一个子层 state.pre 为 None，_combine 走「4 行完全相同 ⇒ norm 不变」的等价化简。
    pre: Optional[torch.Tensor] = None                  # 上一子层算好、给本子层 combine 用
    input: Optional[HcPreOutput] = None                 # 上一层 post 预建好的输入（HcNormed / HcQuantized）
    # FFN coefficients computed from these residual rows by the attention post.
    # ★ 这就是 HcTriplet（本文件 :56）：attention 的 post 顺手把 FFN 子层的
    #   (pre, post_mix, comb) 一起算好塞进来，于是 run_ffn_hc 里
    #   `precomputed = state.stats` 能直接复用，省一次 mix_stats。
    stats: Optional[HcTriplet] = None

    def release(self) -> None:
        """Empty the state at its last reader, the combine; the residual the post
        still needs lives on through the caller's alias. Stale holders -- above
        all the model loop's binding across the layer call -- then stop pinning
        the dead residual through the next sublayer."""
        self.streams = None
        self.pre = None
        self.input = None
        self.stats = None

    @property
    def residual(self) -> torch.Tensor:
        """The materialized streams; run an outstanding post first (`materialized`)."""
        assert isinstance(self.streams, torch.Tensor)
        return self.streams

    def materialized(self, cfg: HcConfig) -> HcState:
        """Run the outstanding post, if any; residual readers call this first."""
        if not isinstance(self.streams, HcPending):
            return self
        p = self.streams
        return HcState(post(cfg, p.rows, p.residual, p.post, p.comb), self.pre)

    def with_residual(self, residual: torch.Tensor) -> HcState:
        """The residual was rewritten: drop ``input``; ``pre`` weights streams, not
        rows, so it survives."""
        return HcState(residual, self.pre)

    def take_rows(self, rows: Callable[[torch.Tensor], torch.Tensor]) -> HcState:
        """Keep only the rows ``rows`` selects -- the late-layer tail's narrowing."""
        pre = None if self.pre is None else rows(self.pre)
        assert self.streams is not None
        if isinstance(self.streams, HcPending):
            return HcState(HcPending(*(rows(t) for t in self.streams)), pre)
        else:
            return HcState(rows(self.streams), pre)


# ---------------------------------------------------------------------------
# The plan: how a hyper-connection intends to run its post
# ---------------------------------------------------------------------------


class HcNextBoundary(NamedTuple):
    """What the next hyper-connection can take off this one's post; resolved after
    weights load. None where the seam is closed (last layer, Engram).

    ==================================================================
    "boundary"（接缝）到底是什么
    ==================================================================
    它不是一条线，而是**两个子层之间的交接点**：上一个子层的 post
    产出 R'，下一个子层需要 norm(Σ pre·R')。这个交接点上有三件事可以
    被上游顺带做掉，能不能做取决于下面三个字段。

    一次 forward 里每层有两种 boundary（都在 _init_boundaries 里建）：
        local_boundary : ATTN[i] → FFN[i]       norm = post_attention_layernorm
        next_boundary  : FFN[i]  → ATTN[i+1]    norm = 下一层的 input_layernorm
    命名里的 next 是"下一个子层"，不是"下一层"——后者是 next_boundary 的特例。

    三个字段各自的用途：
        norm          上游 kernel 要把 norm 折进去，需要它的
                      weight 与 variance_epsilon（RMSNorm 的两个输入）。
        norm_fusable  这个 norm 折不折得动（见 make_boundary 的五项检查）。
                      False 时上游只做纯 post，下游自己算 combine+norm。
        accepts_mxfp8 下游是否接受 HcQuantized（normed + swizzled）。
                      True 时上游连"量化+打散"一起做，省一次量化 kernel；
                      False 时只返回到 HcNormed 为止。

    三个消费者（传进去的 next 就是这里的对象）：
        _post_fusion                → mhc_post_combine_norm_prefill
        run_attn_post(AttnOutput)   → all_reduce_mhc_post_combine_norm
        run_moe_post(deferred)      → moe_finalize_all_reduce_mhc_post_combine_norm[_quant]
                                      （_quant 版由 accepts_mxfp8 决定）

    seam 关闭的四级（严重程度递增）：
        ① 下一层挂 Engram / 末层 → bind_next 不绑 → next_boundary is None
        ② 尾段要把行收窄     → run_ffn_hc 里 seam_open=False → 传 None
        ③ norm 不可融合       → norm_fusable=False（seam 在，只是退化成纯 post）
        ④ 下游不吃打散输入     → accepts_mxfp8=False（只到 HcNormed）

    生命周期：
        bind_next(layers[i+1])          模型 build 完成后调用一次（记 _next_layer）
        _init_boundaries()              首次 forward（accepts_mxfp8 要等权重转换）
        refresh_mhc_norm_weight_cache() 权重变更后清空两者，下次 forward 重建

    ★ 与 HcPending（gfx95）的区别：
        本类 + HcNormed 是**数据流融合**：post 顺手把 combine+norm 算出来。
        HcPending 是**控制流融合**：把 post 整个推迟，让下一个边界 kernel
        一次做"上个 post + 本次 combine + 本次 mixing stats"，再把
        reduce/sinkhorn 挂在紧随的 RMSNorm launch 上（HcCoefficients）。
    """

    # 下一子层的输入 RMSNorm：上游 kernel 折 norm 时要用它的 weight / variance_epsilon
    norm: RMSNorm
    # 下一子层是否吃 HcQuantized（normed + 已打散）；True 时上游连量化一起做
    accepts_mxfp8: bool
    # 这个 norm 折不折得动（make_boundary 的五项检查）；False 时上游只做纯 post
    norm_fusable: bool
    # ★ 下一子层的完整 HcSubLayer（含 fn / fn_packed / cfg）；
    #   Mega 边界靠它取「下一子层的混合矩阵」，顺手把下一子层的 triplet 也算出来。
    #   上游 P4 只给 local_boundary 传了它，next_boundary 留空 ⇒ 层间 Mega 进不去。
    hc: Optional[HcSubLayer] = None


def is_deferred_finalize(routed) -> bool:
    """Whether a `MoEOutput` really carries an unfinalized handle for the post."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )

    return isinstance(routed, FlashInferTrtllmDeferredFinalizeOutput)


def make_boundary(
    norm: RMSNorm, *, accepts_mxfp8: bool, hc: Optional[HcSubLayer] = None
) -> HcNextBoundary:
    """构造"接缝能力描述符"：告诉上一个 post，它能在多大程度上顺手把下一层也做了。

    ★ 解决什么问题
      两个子层之间的接缝上，本来要串行做：post 写回残差 → 下一个子层 combine
      （加权求和）+ norm +（可选）量化。这些都能合进 post 的那个 kernel，
      但**不是总成立** —— 取决于下一层 norm 的形态、以及它的第一个投影
      能不能吃"已打散"的 MXFP8 输入。把判断结果一次性算好、存成字段，
      上游 post 就不用每层每批重新判断。

    ★ 四个字段各管一段融合
      norm          下一个子层的 RMSNorm 对象 —— 上游要它的 weight 与
                    variance_epsilon 才能把 norm 折进自己的 kernel。
      norm_fusable  这个 norm 能不能折（见下面五项检查）。False 时 post 只做
                    自己那步，下一个 combine 自己去算 norm。
      accepts_mxfp8 下一个子层是否接受 HcQuantized（normed + swizzled）。
                    True 时 post 的 kernel 连"量化+打散"一起做，
                    返回 HcQuantized，下一个 combine 直接拿去喂第一个 GEMM；
                    False 时只返回到 HcNormed 为止。
      hc            下一个子层的 HcSubLayer（★ 新分支新增）。
                    Mega mHC 边界（mhc_mega_boundary）要用它的
                    fn / scale / base / cfg 一次算完
                    "post + norm + 量化 + 下一个 combine"，
                    其中 fn 由 prepare_hcu_mega_weight 预先打包成 fn_packed。
                    为 None 时只走 deferred-finalize / 普通 post 两条老路。

    ★ 为什么 norm_fusable 要查这五项（每一项都对应一个 kernel 内联不了的形态）
        cast_x_before_out_mul   要在 out_mul 之前 cast，融合 kernel 里没这条路径
        variance_size_override  方差维度被改写，kernel 只支持标准 (…, 5120)
        weight.dtype == bf16    融合 kernel 的 ABI 是 bf16
        shape == (5120,)        当前实现只做了这个宽度（见 TODO）
        is_contiguous           要按连续地址读 weight

    ★ 何时调用（两次时机都很关键）
      构造后首次 forward 的 _init_boundaries 里：因为 accepts_mxfp8 依赖
      process_weights_after_loading 的结果（量化转换会改变"能否吃打散输入"）。
    """
    return HcNextBoundary(
        norm=norm,
        accepts_mxfp8=accepts_mxfp8,
        hc=hc,
        norm_fusable=(
            not norm.cast_x_before_out_mul
            and norm.variance_size_override is None
            and norm.weight.dtype == torch.bfloat16
            # TODO: support other norm shape
            and norm.weight.shape == (5120,)
            and norm.weight.is_contiguous()
        ),
    )


# ---------------------------------------------------------------------------
# Step 1 -- the mix GEMM and the triplet it splits into
# ---------------------------------------------------------------------------


def use_stats_stream(cfg: HcConfig, forward_batch: ForwardBatch, x: torch.Tensor):
    if not cfg.pre_from_prev:
        return False
    decode_like = forward_batch.forward_mode.is_decode() or (
        forward_batch.forward_mode.is_target_verify() and x.shape[0] > 0
    )
    return decode_like and (
        not get_platform().is_sm90
        or x.shape[0] == 1
        or (forward_batch.forward_mode.is_decode() and 1 < x.shape[0] <= 64)
    )


def mix_stats(
    hc: HcSubLayer, x: torch.Tensor, stats_stream: Optional[torch.cuda.Stream] = None
) -> HcTriplet:
    """Predict the triplet on the caller's stream or the stats stream."""
    if stats_stream is None:
        return _mix_stats_impl(hc, x)
    main_stream = torch.cuda.current_stream()
    x.record_stream(stats_stream)
    with torch.cuda.stream(stats_stream):
        coefficients = _mix_stats_impl(hc, x)
    for coefficient in coefficients:
        coefficient.record_stream(main_stream)
    return coefficients


def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcTriplet:
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats,
        hc_mix_stats_sinkhorn,
        hc_split_sinkhorn,
    )

    cfg = hc.cfg

    x_flat = x.flatten(1)

    from sglang.srt.batch_invariant_ops import (
        is_batch_invariant_mode_enabled,
    )

    parts = bf16_parts = None
    hopper_medium = get_platform().is_sm90 and 32 <= x_flat.shape[0] < 4096
    if (
        x.is_cuda
        and (x_flat.shape[0] >= 128 or hopper_medium)
        and x_flat.is_contiguous()
        and (get_platform().is_sm100 or get_platform().is_sm90)
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        and not is_batch_invariant_mode_enabled()
    ):
        parts, bf16_parts = hc.tf32_parts, hc.bf16_parts

    use_bf16_projection = bf16_parts is not None and (
        hopper_medium or 4096 <= x_flat.shape[0] <= 65536
    )
    hopper_fused_stats = get_platform().is_sm90 and (
        x.shape[0] == 1 or (bf16_parts is not None and 32 <= x.shape[0] <= 65536)
    )
    # gfx950 uses the fused Triton port at every row count (MI350X).
    use_fused_stats = _is_gfx95_supported or (
        torch.version.cuda is not None
        and (get_platform().is_blackwell or hopper_fused_stats)
    )
    if x.is_cuda and use_fused_stats and x.dtype == torch.bfloat16:
        # The default split-K/Sinkhorn fusion preserves batch invariance;
        # compensated projections above are disabled in batch-invariant mode.
        if use_bf16_projection:
            from sglang.kernels.ops.layernorm.mhc import (
                hc_mix_stats_sinkhorn_bf16x3,
            )

            pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
                x_flat,
                bf16_parts,
                hc.scale,
                hc.base,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
        elif parts is not None:
            from sglang.kernels.ops.layernorm.mhc import (
                hc_mix_stats_sinkhorn_deepgemm,
            )

            pre, post, comb = hc_mix_stats_sinkhorn_deepgemm(
                x_flat,
                parts,
                hc.scale,
                hc.base,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
        else:
            pre, post, comb = hc_mix_stats_sinkhorn(
                x_flat,
                hc.fn,
                hc.scale,
                hc.base,
                cfg.mult,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
        return pre, post, comb
    if (
        _use_hcu_hc_mix_stats
        and x_flat.dtype == torch.bfloat16
        and x_flat.is_contiguous()
        and not is_batch_invariant_mode_enabled()
    ):
        parts, bf16_parts = hc.tf32_parts, hc.bf16_parts
        use_bf16x3 = 4096 <= x_flat.shape[0] <= 65536
        if parts is not None and (not use_bf16x3 or bf16_parts is not None):
            from lightop import (
                hc_mix_stats_sinkhorn_bf16x3,
                hc_mix_stats_sinkhorn_deepgemm,
            )

            if use_bf16x3:
                return hc_mix_stats_sinkhorn_bf16x3(
                    x_flat,
                    bf16_parts,
                    hc.scale,
                    hc.base,
                    cfg.sinkhorn_iters,
                    cfg.rms_eps,
                    cfg.eps,
                )
            return hc_mix_stats_sinkhorn_deepgemm(
                x_flat,
                parts,
                hc.scale,
                hc.base,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
    if x.is_cuda and torch.version.cuda is not None:
        # cuBLAS/torch reductions can change order with num_tokens; this kernel
        # keeps the mixing and RMS reductions batch-invariant.
        mixes = hc_mix_stats(x_flat, hc.fn, cfg.rms_eps).unsqueeze(1)
    else:
        x_flat = x_flat.float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + cfg.rms_eps)
        mixes = (F.linear(x_flat, hc.fn) * rsqrt).unsqueeze(1)
    if _is_xpu:
        from sglang.srt.models.deepseek_v4 import get_mhc_ops

        split_sinkhorn = get_mhc_ops().hc_split_sinkhorn
    else:
        split_sinkhorn = hc_split_sinkhorn
    pre, post, comb = split_sinkhorn(
        mixes,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.eps,
    )
    return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)


# ---------------------------------------------------------------------------
# Step 2 -- collapse the streams and normalize
# ---------------------------------------------------------------------------


def fork_stats_stream(stats_stream: Optional[torch.cuda.Stream]) -> None:
    """Let the side stream pick up from here; the layers call it right before
    each combine (fork position measured indistinguishable across batch sizes)."""
    if stats_stream is not None:
        stats_stream.wait_stream(torch.cuda.current_stream())


def combine(
    hc: HcSubLayer,
    state: HcState,
    quantized: Optional[list] = None,
) -> torch.Tensor:
    """The sublayer's input: ``norm(sum_k pre[k] * R[k])``, short-circuited by
    whatever the previous post left in ``state.input``.

    ★ 两个短路的来源与语义（这是 Mega 融合的另一半收益，容易只看 kernel 看不到）：

      上一个子层的 post 在【算自己 R' 的同时】，可以把「本子层的 combine + norm
      (+ 量化)」顺手做掉 —— 因为两者都只依赖同一个新的 R'。做完后：
        · _post_fusion 的 Mega 分支 → 返回 HcNormed(normalized)   （不量化）
        · moe_finalize_..._quant   → 返回 HcQuantized(rows, swizzled)（量化）
      这两者被塞进 HcState.input，本子层就不再重算。

      HcQuantized 分支：rows 是已 norm 的 bf16 行，swizzled 是同一批行的
        MXFP8 打散版本。这里把 swizzled 追加进调用方传的 quantized list，
        调用方（run_attn_hc / run_ffn_hc）随后把它作为 x_quant 传给下游投影，
        于是下游省一次量化 kernel。
        ★ assert quantized is not None 是【契约检查】：既然上游判定了
          「下游吃 mxfp8」并产了 HcQuantized，下游就必须提供一个 list 来接。
          两边的判据是同一次 accepts_mxfp8_swizzled_input() 调用，正常不会失败。

      HcNormed 分支：只有 norm 结果，没有量化 —— 下游自己处理量化
        （HCU 走 INT8 hipBLASLt，见 run_attn_hc 里 quantized 恒 None 的说明）。

      ★★ 本仓（HCU）当前【两个短路都不命中】—— 这点很容易写错，必须对着条件核：

        产 HcNormed / HcQuantized 的地方只有三处，逐个检查在 HCU 上是否可达：

          ① _post_fusion 的 Mega 分支（本文件 :1084）
             条件：next_hc.fn_packed is not None
             ⇒ 需要 deepgemm 提供 mega_mhc / mega_mhc_prepare_fn。
               实测本机 deepgemm.mega 只导出 mega_moe 那族，
               没有 mega_mhc ⇒ hcu_mega_mhc_backend() 返回 None
               ⇒ prepare_hcu_mega_weight 返回 None ⇒ fn_packed=None ⇒ 【不可达】

          ② _post_fusion 的 mhc_post_combine_norm_prefill（本文件 :1109）
             条件含 get_platform().is_blackwell  ⇒ HCU 上 False ⇒ 【不可达】

          ③ run_attn_post 的 AttnOutput 分支（本文件 :1178）
             条件：out 是 AttnOutput，即注意力把 all-reduce 交给了 post，
             需要 _can_fuse_attn_mhc 且 can_fuse_all_reduce() 成功，
             而后者要求 ca_comm push plane（CUDA CustomAllReduceV2）
             ⇒ HCU 上 False ⇒ 【不可达】

        ⇒ state.input 恒 None ⇒ 每个子层都走下面的 _combine：
            _hc_combine_kernel（Triton，64 µs）+ fused_rms_kernel_opt（63 µs）
            ≈ 127 µs/子层

        ⇒ 想拿到这个短路（省 127 µs），必须先让 ①②③ 之一成立 ——
          在 HCU 上唯一现实的是 ①（换一个带 mega_mhc 的 deepgemm）。
          在它成立之前，不要把这个短路算进 Mega 的收益里。
    """
    # ── 短路 1：上一个 post 已“顺手”完成 norm + 量化 ────────────────────
    shortcut = state.input
    if isinstance(shortcut, HcQuantized):
        # 若这里失败，说明上游判定了「下游吃 mxfp8」并产了 HcQuantized，
        # 但调用方没提供 list 来接 —— 两边的 accepts_mxfp8 判据不一致。
        assert quantized is not None
        quantized.append(shortcut.swizzled)
        return shortcut.rows
    # ── 短路 2：上一个 post 已“顺手”完成 norm（无量化）──────────────────
    if isinstance(shortcut, HcNormed):
        return shortcut.rows
    # ── 都没有：现算（hc_combine + norm，或融合版 hc_combine_norm）────────
    return _combine(hc, state, quantized)


def _combine(
    hc: HcSubLayer,
    state: HcState,
    quantized: Optional[list],
) -> torch.Tensor:
    """The combine computed from the residual's rows."""
    from sglang.kernels.ops.layernorm.mhc import hc_combine

    cfg, norm = hc.cfg, hc.norm
    x, apply_pre = state.residual, state.pre
    quantize = quantized is not None
    x_flat = x.flatten(1)

    if apply_pre is None:
        # 只有【第一个子层】会走到这里：错位设计下"上一个 A"还不存在。
        #   X_0 = hc_broadcast(e) 的 4 行【完全相同】，所以
        #       A·X_0 = (Σ_k a_k)·e   —— 只是一个标量缩放
        #   而 RMSNorm 对输入整体缩放不变，于是
        #       norm(A·X_0) ≡ norm(e) = norm(X_0[:, 0, :])
        #   完全等价，不是近似。省掉一次 4 行读 + 一次加权求和。
        return norm(x[:, 0, :])
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    hopper_fused = (
        get_platform().is_sm90
        and not quantize
        and (0 < x.shape[0] <= 96 or 4096 <= x.shape[0] <= 65536)
        and not is_batch_invariant_mode_enabled()
    )
    if (
        x.is_cuda
        and (get_platform().is_blackwell or hopper_fused)
        and x.dtype == torch.bfloat16
        and apply_pre.stride(1) == 1
        and cfg.mult == 4
        and cfg.hidden == 5120
        and norm.weight.dtype == torch.bfloat16
        and not norm.cast_x_before_out_mul
        and norm.variance_size_override is None
    ):
        # One fused form for every row count. Each row's reduction order is
        # fixed regardless of the grid split, so this holds under
        # batch-invariant mode too.
        if quantize and x.shape[0] <= 128:
            from sglang.kernels.ops.layernorm.hc_combine_norm import (
                hc_combine_norm_mxfp8,
            )

            y, y_q, y_sf = hc_combine_norm_mxfp8(
                x_flat, apply_pre, norm.weight, norm.variance_epsilon
            )
            quantized.append(Mxfp8SwizzledInput(y_q, y_sf))
            return y
        from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm

        return hc_combine_norm(x_flat, apply_pre, norm.weight, norm.variance_epsilon)
    return norm(hc_combine(x_flat, apply_pre, cfg.mult, x.dtype))


# ---------------------------------------------------------------------------
# Step 4 -- rebuild the streams, optionally collapsing the next input too
# ---------------------------------------------------------------------------


def post(
    cfg: HcConfig,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """``R'[i] = post[i] * x + sum_j comb[j][i] * R[j]``, by whichever kernel fits."""
    if x.shape[0] == 0:
        return torch.empty((0, cfg.mult, x.shape[-1]), dtype=x.dtype, device=x.device)

    if _is_npu:
        if not is_npu_arch35():
            return torch.ops.custom.npu_hc_post(x, residual, post_mix, comb)
        # The A5 build of npu_hc_post is batched -- it requires a leading batch axis
        # on every operand.
        return torch.ops.custom.npu_hc_post(
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post_mix.unsqueeze(0),
            comb.unsqueeze(0),
        ).squeeze(0)

    if _is_xpu:
        from sglang.srt.models.deepseek_v4 import get_mhc_ops

        return get_mhc_ops().mhc_post(x, residual, post_mix, comb)

    if (
        get_platform().is_blackwell
        and cfg.pre_from_prev
        and cfg.mult == 4
        and cfg.hidden == 5120
        # This 384 is the kernel's own tile limit, unrelated to the collective's
        # push slots; it covers every narrow batch, not one particular regime.
        and x.shape[0] <= 384
    ):
        return mhc_post_split_h(x, residual, post_mix, comb)

    if (
        _is_hcu
        and _use_aiter_tilelang_mhc
        and envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
    ):
        from aiter.ops.tilelang import mhc_post_fwd

        return mhc_post_fwd(x, residual, post_mix, comb)

    if _is_hip:
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as _hip

        y = _hip.hc_post(cfg, x, residual, post_mix, comb)
        if y is not None:
            return y

    if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
        from flashinfer.mhc import mhc_post

        return mhc_post(x, residual, post_mix, comb)

    if envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get():
        if (
            cfg.pre_from_prev
            and get_platform().is_sm90
            and cfg.mult == 4
            and cfg.hidden == 5120
            and 1 <= x.shape[0] <= 64
        ):
            return mhc_post_split_h(x, residual, post_mix, comb)

        from sglang.kernels.ops.layernorm.mhc import mhc_post

        return mhc_post(x, residual, post_mix, comb)

    if _is_hip:
        from aiter.ops.mhc import mhc_post

        result = torch.empty_like(residual)
        mhc_post(result, x, residual, post_mix, comb)
        return result

    assert residual.shape == (x.shape[0], cfg.mult, x.shape[-1])
    assert post_mix.shape == (x.shape[0], cfg.mult)
    assert comb.shape == (x.shape[0], cfg.mult, cfg.mult)

    @compile_in_capture_mode
    def post_torch_impl(x, residual, post_mix, comb):
        return (
            post_mix.unsqueeze(-1) * x.unsqueeze(1)
            + (comb.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
        ).type_as(x)

    return post_torch_impl(x, residual, post_mix, comb)


# ---------------------------------------------------------------------------
# Planning the post
# ---------------------------------------------------------------------------


def can_fuse_post(cfg: HcConfig) -> bool:
    """Whether a fused post is expressible at all for this model, device and
    parallel layout.

    The capability half of the decision; which token ranges should take it, and what
    batch-invariant mode should do about it, are the caller's policy.
    """
    return (
        get_platform().is_blackwell
        and cfg.pre_from_prev
        and cfg.mult == 4
        and cfg.hidden == 5120
        and get_parallel().attn_dp_size == 1
        and not cfg.cp_prefill
    )


# ---------------------------------------------------------------------------
# Running the post
# ---------------------------------------------------------------------------


def _compute_triplet(
    hc: HcSubLayer,
    residual: torch.Tensor,
    stats_stream: Optional[torch.cuda.Stream],
    precomputed: Optional[HcTriplet] = None,
) -> HcTriplet:
    """Issue the triplet (on the side stream, beside the sublayer) and join before
    the post reads it."""
    if precomputed is not None:
        return precomputed
    coefficients = mix_stats(hc, residual, stats_stream)
    if stats_stream is not None:
        torch.cuda.current_stream().wait_stream(stats_stream)
    return coefficients


def prepare_hcu_mega_weight(hc: HcSubLayer, previous: Optional[torch.Tensor]):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    # Resolve framework policy and BF16 RMSNorm compatibility before capture.
    # Tensor contracts are checked by the native backend. CP shards token rows,
    # not the hidden dimension: the packed FFN weight is shared across shards.
    if not (
        _is_hcu
        and envs.SGLANG_HCU_MEGA_MHC_OPT.get()
        and hc.cfg.pre_from_prev
        and not hc.norm.cast_x_before_out_mul
        and hc.norm.variance_size_override is None
        and hc.norm.weight.dtype == torch.bfloat16
        and not is_batch_invariant_mode_enabled()
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        return None
    from sglang.kernels.ops.layernorm.mhc import hcu_mega_mhc_backend

    backend = hcu_mega_mhc_backend()
    if backend is None:
        return None
    packed = backend.mega_mhc_prepare_fn(hc.fn.detach())
    if previous is not None and previous.device == packed.device:
        # Captured graphs retain the original address across weight updates.
        previous.copy_(packed)
        return previous
    return packed


def _post_fusion(
    hc: HcSubLayer,
    y: torch.Tensor,                     # 子层输出（attention 或 MoE 的 [T, H]）
    residual: torch.Tensor,               # 本子层输入时那份 R_k，[T, hc_mult, H]
    coefficients: HcTriplet,              # (pre, post_mix, comb)，由 _compute_triplet 给出
    next: Optional[HcNextBoundary],       # 本子层 → 下一子层的接缝
    mode: Optional[ForwardMode] = None,   # 仅 Mega 分支需要；None 会跳过 Mega
) -> HcState:
    """Step 4 without a collective: the wide-tile kernel folds the next combine +
    norm in where it serves this seam, otherwise the pure post runs and the next
    combine computes itself.

    ★ 这是 P 段（post）的「无集合通信」版本 —— 与 all_reduce_mhc_post_combine_norm
      对称：那个版本把「all-reduce + post + 下一子层 combine + norm」塞进一个
      集合通信 kernel（需要 ca_comm push plane + AttnOutput），这个版本只做
      「post 及其可融合的邻居」。

    ★★ 三条路，按门槛从强到弱，命中即 return：

      路径①【Mega 边界】mhc_mega_boundary（deepgemm 提供）
        门槛 7 条：next.hc 非空 / fn_packed 非空 / mode 非空 /
                   mode ∈ {extend, decode} / (非 cp_prefill 或 extend 无投机) /
                   rows > 0 / y 与 residual 同为 bf16
        做 4 件事（一个 kernel）：
          ① R' = comb·R_k + post_mix ⊗ y
          ② x' = norm(Σ pre·R')            ← 注意用的是【本子层的】pre
          ③ (pre,post,comb)' = fn_next·R'  ← 下一子层的三元组
          ④ 需要时把 x' 量化（本仓不产量化，见 HcQuantized 的可达性注释）
        返回 HcState(updated=R', pre=本子层的 pre, input=HcNormed(x'), stats=③)
          ⇒ input 非空 ⇒ 下一子层 combine 短路（省 _hc_combine + fused_rms）
          ⇒ stats 非空 ⇒ 下一子层 _compute_triplet 短路（省一次 mix_stats）

      路径②【prefill 宽 tile 融合】mhc_post_combine_norm_prefill
        门槛 9 条，其中两条最关键：is_blackwell、4096 <= rows <= 65536
        做 3 件事：post + 下一子层 combine + norm（不产 stats，也不做量化）
        返回 HcState(updated, pre, HcNormed(normalized))
          ⇒ input 非空 ⇒ 短路 combine；但 stats 为空 ⇒ 下一子层仍要自己算 triplet

      路径③【纯 post】（兜底）
        return HcState(post(cfg, y, residual, post_mix, comb), pre)
          ⇒ input 为空 ⇒ 下一子层 combine 现算（_hc_combine + norm 两个 kernel）
          ⇒ stats 为空 ⇒ 下一子层 _compute_triplet 现算（mix_stats）
          ⇒ 三者中唯一「什么都不省」的一条，但永远可用

    ★★ 本仓（HCU）实际走哪条：
      · 路径①取决于 deepgemm：`-mhc` 布局把 /alexjlzheng/deepgemm-mhc 前置到
        PYTHONPATH 时可走（实测 mega_mhc / mega_mhc_prepare_fn 都在，且签名含
        fn_packed、gcnArch=gfx938）；用镜像自带 deepgemm 时 backend=None ⇒ 跳过。
      · 路径②要求 is_blackwell ⇒ HCU 恒不走。
      ⇒ 所以在 HCU 上只有①或③，二选一，没有中间态。

    ★ 返回值 HcState 的四个字段（此处是「谁写」的一侧）：
      streams ← updated（新的 4 条残差流 R'）
      pre     ← 本子层的 pre（**不是**下一子层的；下一子层的在 stats 里）
      input   ← HcNormed（仅①②产；③为 None）
      stats   ← 下一子层的 triplet（仅①产；②③为 None）
    """
    cfg = hc.cfg
    pre, post_mix, comb = coefficients
    next_hc = next.hc if next is not None else None
    # ── 路径①：Mega 边界（唯一能同时短路「下一子层 combine」与「下一子层 mix_stats」的）──
    if (
        next_hc is not None
        and next_hc.fn_packed is not None
        and mode is not None
        and (mode.is_extend() or mode.is_decode())
        and (not cfg.cp_prefill or mode.is_extend_without_speculative())
        and y.shape[0] > 0
        and y.dtype == residual.dtype == torch.bfloat16
    ):
        from sglang.kernels.ops.layernorm.mhc import mhc_mega_boundary

        updated, normalized, stats = mhc_mega_boundary(
            y,
            residual,
            pre,
            post_mix,
            comb,
            next_hc.fn,
            next_hc.scale,
            next_hc.base,
            next_hc.norm.weight,
            next_hc.cfg.rms_eps,
            next_hc.cfg.eps,
            next_hc.norm.variance_epsilon,
            next_hc.cfg.sinkhorn_iters,
            fn_packed=next_hc.fn_packed,
        )
        # input 非空（短路下一子层 combine）+ stats 非空（短路下一子层 mix_stats）
        return HcState(updated, pre, HcNormed(normalized), stats)
    # ── 路径②：prefill 宽 tile 融合（只短路 combine，不产 stats）──
    if (
        next is not None
        and next.norm_fusable
        and cfg.pre_from_prev
        and get_platform().is_blackwell
        and 4096 <= y.shape[0] <= 65536
        and cfg.hidden == 5120
        and cfg.mult == 4
        and get_parallel().attn_dp_size == 1
        and not cfg.cp_prefill
    ):
        from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import (
            mhc_post_combine_norm_prefill,
        )

        updated, normalized = mhc_post_combine_norm_prefill(
            y,
            residual,
            post_mix,
            comb,
            pre,
            next.norm.weight,
            next.norm.variance_epsilon,
        )
        # input 非空，但 stats 为空 ⇒ 下一子层的 triplet 仍要自己算
        return HcState(updated, pre, HcNormed(normalized))
    # ── 路径③：纯 post（兜底：不改下一子层任何东西）──
    #    只算 R' = comb·R_k + post_mix ⊗ y；input / stats 都留空，
    #    下一子层的 combine 与 mix_stats 各自现算。
    return HcState(post(cfg, y, residual, post_mix, comb), pre)


def run_attn_post(
    hc: HcSubLayer,
    out: Union[torch.Tensor, AttnOutput],   # AttnOutput = 未归约的 partial（deferred all-reduce）
    residual: torch.Tensor,                  # 本子层输入时那份 4 条残差流 R_k
    *,
    stats_stream: Optional[torch.cuda.Stream],
    next: Optional[HcNextBoundary],          # ATTN[i] → FFN[i] 的接缝（= local_boundary）
    world_size: int,
    mode: Optional[ForwardMode] = None,
) -> HcState:
    """The attention post. An `AttnOutput` rides the collective kernel (which also
    folds ``next``'s norm); the attention may decline the handover even when asked,
    so the type is the ground truth.

    ★★ 这是 ATTN 子层的「Step 3：post」，它有两个分支，且**返回值里携带下一子层的 pre**：

      ① out 是 AttnOutput（注意力把 all-reduce 交给了 post）
         → all_reduce_mhc_post_combine_norm：**一个集合通信 kernel** 里做
             all-reduce（跨 attn_tp 组）
           + post（R' = comb·R + post_mix ⊗ y）
           + 下一子层的 combine（norm(Σ pre·R')）
           + norm（用 next.norm 的权重）
         返回 HcState(updated, pre, HcNormed(normalized))
            ← input 非空：下一个子层的 combine 会【短路】

      ② out 是普通 Tensor（注意力自己已归约）
         → _post_fusion（内含三条进一步的路，见该函数）：
             Mega 边界（mhc_mega_boundary）> 预量化融合 > 纯 post

    ★ 为什么 `next` 在分支①里是必需的（assert 而不是 if）：
      那个 kernel 要把「下一子层的 norm」折进去（参数 next.norm.weight /
      variance_epsilon）。没有 next 就没有 norm 权重，kernel 无法工作。
      分支②里 next 可以为 None（纯 post 不需要它）。

    ★ 命名陷阱：`next` 是「下一个**子层**」（= 本层的 FFN），
      不是「下一**层**」。本层 FFN→下一层 ATTN 的接缝是 run_moe_post 的 next。

    ★ HCU / 本仓实际走向（三道门，任一不成立即不进分支①）：
      · `AttnOutput` 只在 `fuse_all_reduce_mhc` 为真时产生，而它是
          self._can_fuse_attn_mhc and can_fuse_all_reduce(rows, hidden)
        两道门的 conjunction：
          门① `_can_fuse_attn_mhc`（deepseek_v4.py:4441，load 时定死）
              要求 tp_size == attn_tp_size == 4
              ★ 本仓 tp_size=8、attn_tp_size=1（8 卡全给 CP）⇒ 不成立
              它内部还含 `can_fuse_post(cfg)`，要求 is_blackwell 且 not cp_prefill
              ★ 本仓两条都不满足
          门② `can_fuse_all_reduce`：要求 ca_comm push plane（CustomAllReduceV2）
              + rows<=384 ★ 本仓无 push plane ⇒ 直接 False
      · `and` 短路 ⇒ 门① False 时门② 连调用都不发生
      ⇒ 本仓恒走分支②（普通 Tensor → _post_fusion）。
      ⇒ 换句话说：分支①这段代码在本仓是死代码，但它不是"未被使用"，
        而是"三道门都过不了"（见 deepseek_v4.py 里 fuse_all_reduce_mhc 处的注释）。
    """
    if isinstance(out, AttnOutput):
        from sglang.kernels.ops.communication.all_reduce_mhc import (
            all_reduce_mhc_post_combine_norm,
        )

        # 分支①只能配 AttnOutput：partial 未归约，norm 必须由这个 kernel 折进去
        assert next is not None
        # triplet 在（可能的）side stream 上发起；本仓 stats_stream 恒 None → 内联算
        pre, post_mix, comb = _compute_triplet(hc, residual, stats_stream)
        # 一个 kernel：all-reduce + post + 下一个 combine + norm
        _, updated, normalized = all_reduce_mhc_post_combine_norm(
            out.partial,
            residual,
            post_mix,
            comb,
            pre,
            next.norm.weight,               # 下一子层（FFN）input 的 norm 权重
            next.norm.variance_epsilon,
            world_size=world_size,
        )
        # input=HcNormed(normalized) ⇒ 下一子层 combine 短路，不再重算 norm
        # pre 放的是【本子层的】pre（给下一子层？见 HcState.pre 的语义注释）
        return HcState(updated, pre, HcNormed(normalized))

    # 分支②：注意力已归约（或本就不需要 all-reduce）→ 交给 _post_fusion
    #   那里会按 next.hc.fn_packed / next.norm_fusable / mode / dtype 决定能融到第几级
    coefficients = _compute_triplet(hc, residual, stats_stream)
    return _post_fusion(hc, out, residual, coefficients, next, mode)


def run_moe_post(
    hc: HcSubLayer,
    out: Union[torch.Tensor, MoEOutput],
    residual: torch.Tensor,
    *,
    stats_stream: Optional[torch.cuda.Stream],
    next: Optional[HcNextBoundary],
    world_size: int,
    precomputed: Optional[HcTriplet] = None,
) -> HcState:
    """The MoE post. A deferred finalize the push plane can carry rides the
    collective kernel (finalize + shared add + all-reduce, quantizing ``next``'s
    input when a boundary is given); anything else is finalized here and takes
    the plain post.

    ★ 这是 FFN 子层的 P 段，与 run_attn_post 对称（都产出新的 HcState），
      但多一层复杂度：MoE 的输出可能是**未 finalize 的 handle**，而不是 Tensor。

      两种输入形态：
        · torch.Tensor  —— 普通 MoE 输出（已 finalize、已归约）
        · MoEOutput     —— 带 routed/shared 的未完成句柄：
                            routed 可能是 deferred finalize（push plane 可承运），
                            shared 可能是 replicated（跨 TP 只应计一次）

    ★★ 三条路（按"能融多深"从强到弱）：

      路径①【push-plane 融合】—— 一个集合通信 kernel 干完
        门槛三连：out 是 MoEOutput
                  and is_deferred_finalize(out.routed)   ← 句柄可被承运
                  and can_fuse_all_reduce(真实 token 数, hidden)
        真实 token 数取 out.routed.expert_weights.shape[0]，**不是** gemm2_out 的行数
          （后者是展开的 [T × top_k(padded)]，会把 plane 负载高估约 6 倍）
        内部再分两支：
          ①a（+ accepts_mxfp8 + norm_fusable + rows<=128）
              → moe_finalize_all_reduce_mhc_post_combine_norm_quant
              → 返回 HcQuantized（normed + 已打散），下一子层连量化都不用做
              ★ 128 是量化 epilogue 的 batch 上限，不是融合本身的上限
          ①b（其余情况）
              → moe_finalize_all_reduce_mhc_post
              → 返回 HcState(updated, pre)，input 为空
        注意：两条支路都**不产 stats**（不做下一子层的 mixing），
              所以下一子层的 triplet 仍要自己算。

      路径②【自己 finalize】—— out 是 MoEOutput 但融不了
        post_experts_all_reduce(pieces.get_merged())  ← 先做 routed 的 TP 归约
        再把 replicated 的 shared 加回来
          ★ 顺序不能反：shared 是「各 rank 相同」的，必须在归约**之后**加，
            否则会被算 TP 次
        之后落到路径③。

      路径③【交给 _post_fusion】—— out 已是普通 Tensor，或刚被路径② finalize
        coefficients = _compute_triplet(...)  →  _post_fusion(...)
          ⇒ 这里才有 Mega 的机会（见 _post_fusion 的三条路）

    ★★ 本仓（HCU）实际走向：
      · 路径①需要 ca_comm push plane（CustomAllReduceV2）⇒ HCU 无 ⇒ 不可达
      · 路径②要求 out 是 MoEOutput；而本仓 megamoe 路径下 return_moe_output
        恒 False（见 deepseek_v4.py 的 forward_mega_moe）⇒ out 是普通 Tensor
        ⇒ 也不进入
      ⇒ 恒走路径③ → _post_fusion

    ★★★ 一个已知缺口（G3）：本函数**没有 mode 参数**，末尾调用
        _post_fusion(hc, out, residual, coefficients, next)   ← 少第六个实参
      于是 _post_fusion 里 mode 取默认值 None，而它的 Mega 分支要求
      `mode is not None` ⇒ **层间 Mega（FFN → 下一层 ATTN）永远不会命中**。
      补齐方法是给本函数加 mode 形参并透传，调用处传 forward_batch.forward_mode
      （对应优化分支的 7e1c42f702）。加之前，任何"层间 Mega 已生效"的判断都不成立。
    """
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        can_fuse_all_reduce,
    )

    # ── 路径①：push-plane 融合（finalize + shared add + all-reduce 一个 kernel）──
    if (
        isinstance(out, MoEOutput)
        and is_deferred_finalize(out.routed)
        # expert_weights rows are the true token count; gemm2_out is the expanded
        # [T x top_k (padded)] view and overstates the plane load by ~6x.
        and can_fuse_all_reduce(out.routed.expert_weights.shape[0], hc.cfg.hidden)
    ):
        pre, post_mix, comb = _compute_triplet(hc, residual, stats_stream, precomputed)
        args = (
            out.routed.gemm2_out,
            out.routed.expanded_idx_to_permuted_idx,
            out.routed.expert_weights,
            out.routed.top_k,
            out.shared,
            residual,
            post_mix,
            comb,
        )
        # 子路径①a：能顺手量化下一子层输入（accepts_mxfp8 在本仓恒 False，
        # 因为 mxfp8_dense_backend 只认 FlashInfer）
        if (
            next is not None
            and next.accepts_mxfp8
            and next.norm_fusable
            # The quant epilogue supports at most 128 batch size
            and out.routed.expert_weights.shape[0] <= 128
        ):
            from sglang.kernels.ops.communication.all_reduce_mhc import (
                moe_finalize_all_reduce_mhc_post_combine_norm_quant,
            )

            _, updated, normalized, q, sf = (
                moe_finalize_all_reduce_mhc_post_combine_norm_quant(
                    *args,
                    pre,
                    next.norm.weight,
                    next.norm.variance_epsilon,
                    world_size=world_size,
                )
            )
            return HcState(
                updated, pre, HcQuantized(normalized, Mxfp8SwizzledInput(q, sf))
            )
        from sglang.kernels.ops.communication.all_reduce_mhc import (
            moe_finalize_all_reduce_mhc_post,
        )

        # 子路径①b：只做 finalize + post（不折下一子层的 norm / 不量化）
        _, updated = moe_finalize_all_reduce_mhc_post(*args, world_size=world_size)
        return HcState(updated, pre)
    # ── 路径②：自己 finalize（MoEOutput 但融不了）──
    if isinstance(out, MoEOutput):
        from sglang.srt.layers.moe import post_experts_all_reduce
        from sglang.srt.layers.moe.utils import should_add_replicated_moe_output

        # The post boundary owns the sum; a replicated shared expert is added
        # after the reduction so it is counted only once across TP ranks.
        pieces = out
        out = post_experts_all_reduce(pieces.get_merged())
        if (
            pieces.shared is not None
            and pieces.shared_is_replicated
            and should_add_replicated_moe_output()
        ):
            out += pieces.shared
    # ── 路径③：交给 _post_fusion（Mega 只在这条路上有机会）──
    #    ★ 注意这里**没有 mode 实参** ⇒ _post_fusion 收到 None
    #      ⇒ 它的 Mega 分支（要求 mode is not None）永不命中 ⇒ 层间 Mega 不生效。
    #      这是 G3 缺口，见 docstring 末段。
    coefficients = _compute_triplet(hc, residual, stats_stream, precomputed)
    return _post_fusion(hc, out, residual, coefficients, next)
