"""Staging buffers and index remap kernels for CP Cache LayerSplit."""

from __future__ import annotations

from math import prod
from typing import Callable, Optional

import torch

from sglang.srt.utils import is_hcu

_is_hcu = is_hcu()


@torch.compile(dynamic=True)
def build_active_pages_mask(
    indices: torch.Tensor,
    page_size: int,
    max_pages: int,
) -> torch.Tensor:
    """把"本 rank 要读的 token 下标"折成一张【定长页掩码】。

    背景：LayerSplit 下本 rank 只持有 part 的层，读别的层的 KV 前要先知道
    "要读哪些页"，再让 owner 把这些页搬过来。掩码就是这一步的中间表示。

    为什么是"定长"：它要参与 all-reduce（集合通信），所有 rank 的缓冲形状
    必须一致 → 长度恒为 max_pages（整池页数），与真实活跃页数无关。

    细节：
      · indices 里的 -1（无效行/padding）由 valid 掩掉；
        clamp(min=0) 既避免负下标，又把它们统一指到 page 0（不会置位，因为
        index_put_ 的值是 valid，-1 那格贡献 0）。
      · accumulate=True：同一页被多个 token 命中会累加，所以值可能 >1。
        后续只判"非零"（nonzero / all_reduce 求和），所以 >1 无害。
    """
    local_mask = torch.zeros(max_pages, dtype=torch.int32, device=indices.device)
    valid = (indices >= 0) & (indices < max_pages * page_size)
    safe_indices = torch.clamp(indices, min=0, max=max_pages * page_size - 1)
    page_ids = torch.div(safe_indices, page_size, rounding_mode="floor")
    local_mask.scatter_add_(
        0,
        page_ids.flatten().to(torch.long),
        valid.flatten().to(torch.int32),
    )
    return local_mask


def all_reduce_active_pages_mask(local_mask: torch.Tensor, pynccl_comm) -> torch.Tensor:
    """第 1 轮集合通信：跨 attention-CP 组求【并集】。

    用 sum 而不是 max 也能得到并集——因为后续只关心"是否非零"：
      某页只要有任一 rank 命中，求和后就 >0；全都没命中才是 0。
    ★ 这一步是所有 rank 都必须参与的集合通信（顺序固定、不可跳过），
      也是"空批/空 rank 也要调用 prefetch"的原因。
    """
    with pynccl_comm.change_state(enable=True):
        pynccl_comm.all_reduce(local_mask)
    return local_mask


def _staging_page_map(
    selected_pages: torch.Tensor,
    max_pages: int,
    static_selected_pages: bool = False,
) -> torch.Tensor:
    """建逆映射：池页号 → staging 页序号；-1 表示"这个页没被选中"。

    两个调用方分别关心不同的事：
      · remap_indices_to_staging：拿它把 token 下标里的页号换掉；
      · remap_page_table_to_staging：拿它直接换整张 page_table。
    两者都依赖同一条不变量：**未选中的页必须映射到 -1**（绝不能落成合法槽位）。

    ★ 静态选页为什么要把 -1 填充槽"挪到后面"
      nonzero_static 的输出是定长的，尾部用 -1 填满。若直接 `page_map[selected] = arange`：
        · 多个 -1 都会写 page_map[-1]（Python 负索引 = 最后一个真实槽）；
        · 结果是某个真实页的映射被覆盖 → 读该页时静默拿到别人的 KV。
      做法：把每个 -1 改成 max_pages + i（i 是它在 selected 里的序号），
            并把 page_map 加长到 max_pages + num_selected；
            真实页仍写 [0, max_pages)，填充槽落在 [max_pages, max_pages+n) ——
            这些位置永远不会被 page 号命中（page 号恒 < max_pages）。
    """
    selected = selected_pages.to(torch.long)
    num_selected = selected.numel()
    if static_selected_pages:
        # nonzero_static pads with -1; park the padding past the real pages.
        selected = torch.where(
            selected >= 0,
            selected,
            max_pages
            + torch.arange(num_selected, dtype=torch.long, device=selected.device),
        )
        num_rows = max_pages + num_selected
    else:
        num_rows = max_pages
    page_map = torch.full((num_rows,), -1, dtype=torch.int32, device=selected.device)
    page_map[selected] = torch.arange(
        num_selected, dtype=torch.int32, device=selected.device
    )
    return page_map


def contiguous_request_page_capacity(
    total_tokens: int, num_reqs: int, page_size: int, max_pages: int
) -> int:
    """Bound pages touched by per-request contiguous token spans.

    A span can touch at most ceil(length / page_size) + 1 pages. Summing across
    requests is bounded by ceil(total_tokens / page_size) + 2 * num_reqs; the
    extra per-request allowance also covers padded entries mapped to page 0.

    ★ 这个函数只算"上界"，静态选页靠它把输出长度变成主机已知的常量。

      ★ 为什么这个函数"看不到布局"也不影响正确性：
        入参只有 total_tokens / num_reqs / page_size / max_pages，
        **没有任何 slot 号** —— 因为这里【不需要】看物理布局：
        分配器是【整页、页对齐】发号的（paged.py:alloc）：
            out_indices = out_pages[:, None] * page_size + arange(page_size)
        所以一个请求的 slot 无论被切成几段，段边界都落在【页边界】上，
        段内页数 = 段长/ps 精确，不会因段边界多出"半满页"。
        ⇒ 覆盖页数 = ⌈L/ps⌉（+1 仅当读段起点不在页边界）
        ⇒ 上界只依赖两个**计数**：ΣL（= total_tokens）与 n（= num_reqs）。

      ── `2n` 的两个 n 各自买什么 ───────────────────────────────
        【严格账】Σ(⌈L_r/ps⌉ + 1) ≤ ⌈total/ps⌉ + (n−1) + n = ⌈total/ps⌉ + 2n − 1 ≤ +2n
            +n    ：每请求读段的【起点错位】（起点不在页边界 ⇒ 最坏多 1 页）
            +(n−1)：分别向上取整的累积（⌈a⌉+⌈b⌉ ≤ ⌈a+b⌉+1，n 项最多多 n−1）
            +1    ：page 0 的 padding 项        ⇒ 合计 2n

      ★★ 注意一个常见误解：**"前后各半页"并不会多出 2 页，只多 1 页**
         [S, S+L) 覆盖页数 = ⌊(S+L−1)/ps⌋ − ⌊S/ps⌋ + 1 ≤ ⌈L/ps⌉ + 1
         尾部的半页已被 ⌈L/ps⌉ 吸收，只有【头部错位】再 +1：
             ps=4, S=2, L=4 → 页 {0,1} = 2 页，⌈4/4⌉=1 ⇒ +1
             ps=4, S=2, L=6 → 页 {0,1} = 2 页，⌈6/4⌉=2 ⇒ +0
         所以第 2 个 n 是"分别取整的累积（+page 0 padding）"，不是"尾部半页"。

      ── 真正被依赖的前提（一条逻辑假设 + 一个实现事实）────────────
        ① 逻辑：每个请求的读集合是一段（extend + 其前滑窗）
           —— 调用方传的 total_tokens 已按 min(seq_len, extend + window − 1)
              折算，正是为了维持它；
        ② 实现事实：分配器整页、页对齐发号（paged.py:alloc）
           —— 这才使"段数"不影响页数。若换成分 token 发号（page_size=1）
              的分配器，段边界就会各多一个半满页，上界须改成 +ΣD_r。

    ── 三步推导 ────────────────────────────────────────────────
      ① 单请求：读段 [S, S+L)，S 未必对齐页边界
             跨页数 ≤ ⌈L / ps⌉ + 1
      ② 求和  ：Σ⌈L_r / ps⌉ ≤ ⌈ΣL_r / ps⌉ + (n − 1)
             （⌈a⌉ + ⌈b⌉ ≤ ⌈a+b⌉ + 1，n 项累积最多多 n−1）
      ③ 合并  ：Σ(⌈L_r/ps⌉ + 1) ≤ ⌈total/ps⌉ + (n−1) + n
                              = ⌈total/ps⌉ + 2n − 1 ≤ ⌈total/ps⌉ + 2n

      例（ps = 256，3 个请求读段长 327 / 177 / 80）：
            total = 584 → ⌈584/256⌉ = 3
            capacity = 3 + 2×3 = 9
            真实占页（各请求独立算）= 2 + 2 + 1 = 5   ⇒ 9 ≥ 5，余量 4

    ── 空批为什么返回 1 ────────────────────────────────────────
      total_tokens == 0 时上界可能算出 0，而 0 长度的张量会让下游
      staging[:0] / pynccl broadcast(0 字节) 变得尴尬，所以至少给 1
      （拷贝侧另有 broadcast_pages = max(1, active_pages) 兜底）。

    ★ HiCache 的 load_back 会不会打破这个上界？——【不会】（已更正）。
      理由同上：load_back 走的是同一个 paged allocator
      （_allocate_external_slots → alloc(need_size) → 整页、页对齐），
      它只改变"换了哪几页"，不改变"用了多少页"。
      ⇒ 一个请求哪怕被拆成 D 段，段边界都在页边界上，
        页数仍 = ⌈L/ps⌉（+1 头部错位），上界依然成立。

      （早期注释写过"页数 ≈ ⌈总长/ps⌉ + 段数"、并称 load_back 会打破上界；
        那只适用于 sub-page 粒度的分配，本 fork 的整页分配不适用，已删除。）

    ★ load_back 真正的风险是【读状态失效】，不是页数上界：
      ① 映射改变：它会为该请求重新分配 slot → req_to_token 变了
         → 本 batch 早先算好的 selected_pages / remapped 指向的是旧页
         → 必须 invalidate（reset_batch_active_pages）
      ② buffer 被覆写：它按层 H2D 写 owner 的 device buffer，
         上一层还在飞的广播 / staging 里引用的内容会变成"半新半旧"
         → 需要 invalidate_staging_for_hicache()
      ③ 层集合：HiCache 的层映射默认恒等（假设每层都有 buffer），
         而 LS 池只持有 owned 层 → 必然错位
      这三条正是 deepseek_v4_pool.py【与 HiCache 的冲突面】①②③ 的内容。
    """
    if total_tokens == 0:
        return min(max_pages, 1)
    return min(
        max_pages,
        (total_tokens + page_size - 1) // page_size + 2 * num_reqs,
    )


@torch.compile(dynamic=True, disable=_is_hcu)
def remap_indices_to_staging(
    indices: torch.Tensor,
    selected_pages: torch.Tensor,
    page_size: int,
    max_pages: int,
    static_selected_pages: bool = False,
) -> torch.Tensor:
    """把"全局池里的 token 下标"翻译成"staging 里的紧凑下标"。

    ── 它解决的是"地址换了"的问题 ────────────────────────────────
      第 2 轮里 owner 只把【选中的那几页】紧凑拷进 staging：
          staging 第 0 页 = 池里 selected_pages[0] 那一页
          staging 第 1 页 = 池里 selected_pages[1] 那一页  ...
      于是"池页号"与"staging 页号"不是同一个数，读者手里的 indices
      （池内 token 下标）必须整体改写一遍，否则会读错行。

    ── 输入 / 输出 ─────────────────────────────────────────────
      indices                [N]  要读的 token 在【池】里的下标（槽号）
      selected_pages         [K]  第 1 轮选出的页号（顺序 = staging 的页序）
      page_size                   一页多少 token
      max_pages                   池的总页数（= 掩码长度）
      static_selected_pages       选页是否用了 nonzero_static（尾部含 -1 填充槽）
      → 返回                  [N]  同一批 token 在【staging】里的下标；
                                  所在页没被选中的 token 得到【负值】（kernel 跳过）

    ── 算法（三步）─────────────────────────────────────────────
      ① 建逆映射  page_map[池页号] = staging 页序号
      ② 拆下标    page = idx // ps，off = idx % ps
      ③ 重拼      new = page_map[page] * ps + off

    ── 例子（ps=4, max_pages=8, selected_pages=[2,5]）─────────────
      page_map = [-1, -1,  0, -1, -1,  1, -1, -1]   ← 池页2→staging页0，池页5→页1
      indices  = [ 9, 10, 11, 21, -1, 13]
      remapped = [ 1,  2,  3,  5, -1, -3]
                   └─ 池页2 的 token 9..11 → staging 页0 的第 1..3 行
                                 ↑        ↑   └ 池页3 未被选中 ⇒ 负值
                          池页5 的 21   indices 的 -1 原样保留

      ★ 未选中的页给出的是【负值】而不是恰好 -1：
        page_map[page] = -1 ⇒ new = -ps + off ∈ [-ps, -1]，恒负 ⇒ kernel 一律跳过。
    """
    # ── HCU：整段交给 LightOp 融合核（commit 0c8baedbfa）──────────
    #   语义完全等价，只是把下面三步合成一个 HIP kernel；
    #   torch.compile 在 HCU 上也是关掉的（disable=_is_hcu）。
    if _is_hcu:
        from lightop.attention import dsv41_remap_indices_to_staging

        return dsv41_remap_indices_to_staging(
            indices, selected_pages, page_size, max_pages, static_selected_pages
        )

    # ── 拆下标 → 换页 → 重拼 ────────────────────────────────────────
    #   ① 建逆映射（池页号 → staging 页序号）已抽到 _staging_page_map：
    #      静态选页时它会把 -1 填充槽引到 [max_pages, max_pages+n) 的额外槽，
    #      避免 page_map[-1] 覆盖最后一个真实页（那会静默读错页）。
    #   ② 这里只做三件事：拆成 (页号, 页内偏移) → 查表换页 → 重拼成 staging 下标。
    #   ③ 三段保护，缺一不可：
    #      · indices 的 -1（无效行 / CP padding）必须原样保留；
    #      · 先 clamp 再拆，避免负下标或越界读到别人的页；
    #      · 未命中的页（page_map = -1）重拼后恒为负，最后统一成 -1 ——
    #        绝不能让它落成合法池索引（调用方会拿它读 staging，静默取错页的 KV）。
    valid = (indices >= 0) & (indices < max_pages * page_size)
    safe_indices = torch.clamp(indices, min=0, max=max_pages * page_size - 1)
    page_ids = torch.div(safe_indices, page_size, rounding_mode="floor")
    offsets = safe_indices - page_ids * page_size
    page_map = _staging_page_map(selected_pages, max_pages, static_selected_pages)
    new_pages = page_map[page_ids.to(torch.long)]
    valid &= new_pages >= 0
    remapped = new_pages.to(indices.dtype) * page_size + offsets
    # An unmapped index must not fall through as a pool index: the caller reads
    # the staging buffer with it, which would silently fetch another page's KV.
    return torch.where(valid, remapped, torch.where(indices < 0, indices, -1))


@torch.compile(dynamic=True)
def remap_page_table_to_staging(
    page_table: torch.Tensor,
    selected_pages: torch.Tensor,
    max_pages: int,
) -> torch.Tensor:
    valid = (page_table >= 0) & (page_table < max_pages)
    safe_pages = torch.clamp(page_table, min=0, max=max_pages - 1)
    page_map = _staging_page_map(selected_pages, max_pages)
    remapped = page_map[safe_pages.to(torch.long)]
    valid &= remapped >= 0
    return torch.where(
        valid,
        remapped.to(page_table.dtype),
        torch.where(page_table < 0, page_table, -1),
    )


def active_pages_for_indices(
    indices: torch.Tensor,
    page_size: int,
    max_pages: int,
    pynccl_comm,
    static_size: Optional[int] = None,
) -> torch.Tensor:
    """Select pages touched by any CP rank; all ranks must call in the same order.

    ★ LayerSplit 读非 owned 层的第 1 轮集合通信，分三步：

      1) build_active_pages_mask：把本 rank 要读的 token 下标转成页号，
         在长度固定为 max_pages 的 int32 掩码上置位（掩码本身大小恒定）。
      2) all_reduce_active_pages_mask：CP 组内求和 → "任意 rank 命中"的并集。
         所有 rank 必须同序调用（集合通信）。
      3) 从并集掩码里取出被选中的页号：
           static_size 不为 None → torch.nonzero_static(size=..., fill_value=-1)
                                   输出长度是常量，主机不需要读设备
           static_size 为 None   → torch.nonzero(...)
                                   输出长度设备才知道 → 主机必须等一次 D2H

      第 3 步的差别不在"结果对不对"，而在"主机能不能连续提交后续指令"：
      第 2 轮（owner 拷贝 + 广播）的字节数等于页数 × item_len，页数要作为
      主机侧参数提交；动态长度会把 主机 卡在同步点上，既让设备空转，
      也让旁路流排不进指令，于是整段只能留在主流上串行执行。

      填充槽（-1）由 remap_indices_to_staging 映射成越界哨兵，
      owner 侧拷贝时 clamp 成 0（重复拷 page 0，内容不会被读）。

      ── 两个函数的输出对照（mask = [0,1,0,1,1,0]，真实非零 3 个）──────
        torch.nonzero(mask)                      → [1, 3, 4]        形状 (3,)
        torch.nonzero_static(mask, size=5,
                             fill_value=-1)      → [1, 3, 4, -1, -1] 形状 (5,)
        ★ 前 k 项【完全相同】，差别只在长度：
            · nonzero         长度 = 真实个数 k —— 只有设备知道
            · nonzero_static  长度 = 调用方传入的整数 —— 主机一开始就知道
        ★ nonzero_static 不会多丢页，但它【不检查】size 是否够：
          若 size=2 → [1, 3]，第 3 个页被静默丢掉（无断言、无日志）
          ⇒ size 必须 ≥ 真实页数，这正是 static_size 上界要成立的原因
    """
    local_mask = build_active_pages_mask(indices, page_size, max_pages)
    local_mask = all_reduce_active_pages_mask(local_mask, pynccl_comm)
    if static_size is not None:
        return torch.nonzero_static(
            local_mask, size=static_size, fill_value=-1
        ).flatten()
    # Dynamic output size causes a device-to-host synchronization on HCU.
    return torch.nonzero(local_mask, as_tuple=False).flatten()


class StagingBufferManager:
    """Family-keyed staging buffers allocated before serving."""

    def __init__(self) -> None:
        self._buffers: dict[str, Optional[torch.Tensor]] = {}

    def allocate(
        self,
        family: str,
        num_pages: int,
        allocate_fn: Callable[[int], torch.Tensor],
    ) -> torch.Tensor:
        if family in self._buffers:
            raise RuntimeError(f"Staging buffer is already allocated: {family}")
        buffer = allocate_fn(num_pages)
        self._buffers[family] = buffer
        return buffer

    def get_existing(self, family: str) -> Optional[torch.Tensor]:
        return self._buffers.get(family)

    def allocate_shared(
        self, families: dict[str, tuple[int, Callable[[int], torch.Tensor]]]
    ) -> None:
        """Allocate aliased views for families with disjoint read/write lifetimes.

        Zero-page templates preserve each pool's padded page ABI without first
        allocating separate full-sized buffers. Callers must serialize reuse.
        """
        if not families:
            return
        for family, (num_pages, _) in families.items():
            if family in self._buffers:
                raise RuntimeError(f"Staging buffer is already allocated: {family}")
            if num_pages < 0:
                raise ValueError(f"Negative staging page count: {family}={num_pages}")

        templates = {
            family: allocate_fn(0)
            for family, (_, allocate_fn) in families.items()
        }
        first = next(iter(templates.values()))
        shapes = {}
        for family, template in templates.items():
            if template.ndim < 1 or template.shape[0] != 0:
                raise ValueError("Shared staging requires zero-page templates")
            if template.dtype != first.dtype or template.device != first.device:
                raise ValueError("Shared staging requires matching dtype and device")
            shapes[family] = (families[family][0], *template.shape[1:])

        storage = first.new_zeros(max(prod(shape) for shape in shapes.values()))
        for family, shape in shapes.items():
            self._buffers[family] = storage[: prod(shape)].view(shape)
