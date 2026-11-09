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

import logging
from array import array
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, cast

import numpy as np
import torch

from sglang.kernels.ops.memory.common import (
    _get_last_loc_safe_kernel as _get_last_loc_safe_kernel,
)
from sglang.kernels.ops.memory.common import get_last_loc_kernel as get_last_loc_kernel
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    MatchPrefixParams,
    MatchResult,
    zero_match_result,
)
from sglang.srt.mem_cache.hicache_storage import PoolTransfer
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_serving, get_spec
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


class RetractionBackup(NamedTuple):
    cpu_tensors: Any = None
    host_indices: Optional[torch.Tensor] = None
    pool_transfers: Optional[list[PoolTransfer]] = None
    # Set when the KV pool leaves the recurrent state to the caller.
    mamba_cpu: Any = None


def kv_to_page_indices(kv_indices: torch.Tensor, page_size: int) -> np.ndarray:
    return (kv_indices[::page_size] // page_size).cpu().numpy()


def kv_to_page_num(num_kv_indices: int, page_size: int):
    return (num_kv_indices + page_size - 1) // page_size


def page_align_floor(length: int, page_size: int) -> int:
    return (length // page_size) * page_size


def free_swa_out_of_window_slots(
    req: Req,
    pre_len: int,
    *,
    sliding_window_size: int,
    page_size: int,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    supports_prefix_sharing: bool = True,
    retain_floor: int | None = None,
    component_type: ComponentType = ComponentType.SWA,
    free_segment: Callable[..., None] | None = None,
    eviction_interval: int = 1,
) -> None:
    if not req.kv.holds_kv:
        return

    # For SWA-capable tree caches, we need to evict the tokens that are not in the tree cache and also not in the sliding window
    assert req.kv.cache_protected_len % page_size == 0, (
        "cache_protected_len must be page aligned"
    )
    # Protected rows limit what can be freed, not where the interval starts.
    evicted_seqlen = req.kv.get_evicted_seqlen(component_type)
    if pre_len - sliding_window_size < evicted_seqlen + eviction_interval:
        return
    dead_lo = (
        req.kv.swa_dead_lo(page_size)
        if component_type == ComponentType.SWA
        else req.kv.cache_protected_len
    )
    evicted_seqlen = max(evicted_seqlen, dead_lo)
    req.kv.set_evicted_seqlen(component_type, evicted_seqlen)

    if not supports_prefix_sharing:
        # Nothing is inserted into a tree, so no tombstone-leaf concern; evict
        # up to the window boundary (the trailing floor keeps it page-aligned).
        evict_threshold = pre_len - sliding_window_size
    else:
        # Prefix-sharing cache: keep max(window, page). The trailing floor page-aligns the
        # frontier, and subtracting at least one page keeps it below the insert
        # boundary (page_floor(seq_len)) so the last leaf is never all-tombstone.
        # No extra page margin is needed.
        evict_threshold = pre_len - max(sliding_window_size, page_size)
    if retain_floor is not None and supports_prefix_sharing:
        # The caller owns where the floor is (see BasePrefixCache.swa_retain_floor);
        # this only promises not to free past it. Without prefix sharing a retained
        # checkpoint could never be matched, so holding it is pure cost.
        evict_threshold = min(evict_threshold, retain_floor)

    new_evicted_seqlen = max(evicted_seqlen, evict_threshold)

    if page_size > 1:
        new_evicted_seqlen = (new_evicted_seqlen // page_size) * page_size

    if new_evicted_seqlen > evicted_seqlen:
        free_slots = req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, evicted_seqlen:new_evicted_seqlen
        ]
        if free_segment is None:
            assert component_type == ComponentType.SWA
            free_segment = token_to_kv_pool_allocator.free_swa_segment
        free_segment(free_slots, start_pos=evicted_seqlen)
        req.kv.set_evicted_seqlen(component_type, new_evicted_seqlen)


def coalesce_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge adjacent half-open ranges so a split that falls mid-page frees that page once."""
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start == merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def free_kv_row_segments(
    allocator: BaseTokenToKVPoolAllocator,
    segments: list[tuple[torch.Tensor, int]],
    *,
    swa_evicted_seqlen: int,
    swa_dead_lo: int = 0,
) -> None:
    """Free ascending disjoint ``(kv_indices, start_pos)`` segments of one
    request's kv row; ``[swa_dead_lo, swa_evicted_seqlen)`` goes back full-side only."""
    dead_lo, dead_hi = swa_dead_lo, max(swa_evicted_seqlen, swa_dead_lo)
    swa_dead: list[tuple[torch.Tensor, int]] = []
    swa_alive: list[tuple[torch.Tensor, int]] = []
    for kv_indices, start_pos in segments:
        end_pos = start_pos + kv_indices.numel()
        lo = min(max(dead_lo, start_pos), end_pos)
        hi = min(max(dead_hi, start_pos), end_pos)
        # start_pos <= lo <= hi <= end_pos
        # inside [lo, hi) is the swa dead segment
        if hi <= lo:
            swa_alive.append((kv_indices, start_pos))
            continue
        swa_dead.append((kv_indices[lo - start_pos : hi - start_pos], lo))

        if lo > start_pos:
            swa_alive.append((kv_indices[: lo - start_pos], start_pos))
        if end_pos > hi:
            swa_alive.append((kv_indices[hi - start_pos :], hi))

    if swa_dead and swa_alive:
        # The two sides are separate calls, so neither one's page-disjointness
        # check sees a boundary that splits a page between them.
        assert swa_evicted_seqlen % allocator.page_size == 0, (
            f"SWA eviction cursor {swa_evicted_seqlen} splits a page "
            f"(page_size {allocator.page_size})"
        )
    if swa_dead:
        allocator.free_full_segments(swa_dead)
    if swa_alive:
        allocator.free_segments(swa_alive)


def _req_radix_key(
    tree_cache: BasePrefixCache,
    req: Req,
    token_ids: array[int],
    max_prefix_len: Optional[int] = None,
) -> RadixKey:
    # unified_kv SWA lives in a per-request ring the tree never stores, so a reused
    # prefix carries stale SWA; cap the match so the window is re-prefilled.
    reprefill_tail = tree_cache.swa_reprefill_tail_tokens()
    key_limit = max(0, len(token_ids) - reprefill_tail) if reprefill_tail else None
    if max_prefix_len is not None:
        key_limit = (
            max_prefix_len if key_limit is None else min(key_limit, max_prefix_len)
        )
    return RadixKey(
        token_ids=token_ids,
        extra_key=req.extra_key,
        limit=key_limit,
        cache_salt=req.cache_salt,
    )


def touch_waiting_prefix(req: Req, tree_cache: BasePrefixCache) -> None:
    tree_cache.touch_prefix(
        _req_radix_key(tree_cache, req, req.origin_input_ids + req.output_ids)
    )


def match_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    token_ids: Optional[array] = None,
    *,
    cow_mamba: bool = False,
    max_prefix_len: Optional[int] = None,
    return_full_match: bool = False,
) -> MatchResult:
    """Match token_ids against tree_cache and adopt the hit as req's prefix."""
    if token_ids is None:
        token_ids = req.origin_input_ids + req.output_ids

    match_result = tree_cache.match_prefix(
        MatchPrefixParams(
            key=_req_radix_key(tree_cache, req, token_ids, max_prefix_len),
            return_full_match=return_full_match or bool(tree_cache.swa_reprefill_tail_tokens()),
            cow_mamba=cow_mamba,
            req=req,
        )
    )
    if envs.SGLANG_RADIX_FORCE_MISS.get():
        match_result = zero_match_result(
            tree_cache, match_result, extra_key=req.extra_key
        )
    req.prefix_len = match_result.device_prefix_len
    (
        req.last_node,
        req.last_host_node,
        req.best_match_node,
        req.host_hit_length,
        req.swa_host_hit_length,
        req.mamba_host_hit_length,
    ) = (
        match_result.last_device_node,
        match_result.last_host_node,
        match_result.best_match_node,
        match_result.host_hit_length,
        match_result.swa_host_hit_length,
        match_result.mamba_host_hit_length,
    )
    max_len = req._compute_max_prefix_len(len(token_ids))
    req.num_matched_prefix_tokens = min(req.prefix_len + req.host_hit_length, max_len)
    req.swa_branching_seqlen = match_result.swa_branching_seqlen
    # A probe match keeps what it did not report; a new round resets both.
    if match_result.mamba_branching_seqlen is not None:
        req.mamba_branching_seqlen = match_result.mamba_branching_seqlen
    if match_result.cache_protected_len is not None:
        req.kv.cache_protected_len = match_result.cache_protected_len
    return match_result


def checkpoint_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """把【请求到目前为止算好的 KV】发布进 radix 树（不释放设备槽位）。

    ★ 这是 KV 从"请求私有"变成"可被复用"的那一刻（文档 8·1·1 分支 B）。
      调用时机：chunked prefill 的每个 chunk 之后、或 decode 中途
                （见 batch_result_processor.process_batch_result_prefill :481/:572）。

    三个关键点：
      · up_to = req.extend_end —— 只发布【本 chunk 末尾】为止，不是整个请求；
        下一个 chunk 从 extend_end 继续（最后一行 req.prefix_len = req.extend_end）。
      · 只改树的账，不碰设备槽位：KV 仍在原地，树里记的是同一批 slot 号；
        free 由 release_kv_cache（请求结束时）负责。
      · 可以被 skip_radix_cache_insert 关掉（例如临时请求），
        但 allow_radix_cache_insert_once 允许"就这一次"破例。

    ══════════════════════════════════════════════════════════════════
    ★ 本函数只是一道【闸门】，SWA 的特殊处理全在下游 —— 别在这里找
    ══════════════════════════════════════════════════════════════════
    预置知识：SWA 只看最后 W 个位置，滑窗外的 KV【永远不会再被读到】，
    所以它必须尽早 free；但 free 之后节点的 key（长度）还在 —— 这种
    "有长度、没 KV" 的节点叫【墓碑（tombstone）】，用
    component_data[SWA].value is None 表示，配套 req.kv.evicted_seqlen 记录
    "前 N 位已作废"。SWA 的全部特殊处理都围绕"墓碑"展开：

      ① 插入时按墓碑边界劈节点
         swa.py::_clip_to_window      live_start = max(start, evicted_seqlen)
                                      前段不写 value；边界处 _split_node 劈开
      ② 叶子 cap 在一个窗口内
         swa.py::_maybe_split_leaf_for_swa_lock
                                      否则一个长 chunk 的叶子会锁住整段 SWA 池
      ③ 分支点截断
         swa.py::prepare_for_caching_req → insert_params.swa_branching_seqlen
                                      分叉点之后的 SWA 只属当前请求，共享无价值
      ④ 插入前先还掉窗口外的槽
         common.py::free_swa_out_of_window_slots
                                      （由 checkpoint_into_tree 第 ④ 步调用）

    它们的统一入口在：
        checkpoint_kv_cache  →  tree_cache.checkpoint()
                                  → checkpoint_into_tree（unified_radix_cache.py:1101）
                                       ├ ② comp.prepare_for_caching_req(...)   ← ①③
                                       ├ ④ comp.free_out_of_window_slots(...)  ← ④
                                       └ insert() → swa._clip_to_window        ← ①②

    ★ prompt 捐献（prompt donation）也走本函数
        DSV4 PD decode 侧默认 skip_radix_cache_insert=True（压缩 sidecar
        在 decode 阶段重插不安全）。但 decode 第一轮之后，会由
        batch_result_processor._maybe_insert_dsv4_decode_radix_prompt 把
        **prompt 段**捐给树一次：
            set_evicted_seqlen(SWA, prompt_len)    ← SWA 段做墓碑，不捐
            force_radix_leaf_creation = True       ← 强制新叶子（full-only）
            allow_radix_cache_insert_once = True   ← 让下面这段放行一次
        捐完立刻清标志（用完即焚），避免后续 decode 步把未定稿的输出塞进树。
    """
    # 树用 req.finished() 区分"中途发布"与"最终发布"：
    #   跑到这里说明还没结束；已结束的请求必须走 release_kv_cache。
    assert not req.finished(), f"checkpointing finished request {req.rid}"

    # ── allow_radix_cache_insert_once：给 skip_radix_cache_insert 开一个"一次性后门" ──
    #   背景：三类请求默认【不许进树】（skip_radix_cache_insert = True）
    #     ① fake/synthetic 压测请求（schedule_batch.py:1369）—— KV 是假的，进树会污染缓存
    #     ② beam search 的 leader（beam_search/coordinator.py:221）——
    #        它后半段是"beam 路径"，会分叉，不是可共享前缀
    #     ③ DSV4 + PD decode（disaggregation/decode.py:2820）——
    #        压缩 sidecar 在 decode 阶段重插不安全，整段插入被禁
    #
    #   但 ③ 有一个例外：decode 第一轮之后要**把 prompt 前缀捐给树**一次
    #   （_maybe_insert_dsv4_decode_radix_prompt，batch_result_processor.py:184）。
    #   那个函数会先把本标志置 True，于是这里放行一次；放行后立刻清掉
    #   （用完即焚），避免后续 decode 步把"还没定稿的输出 token"也塞进树。
    #
    #   用 getattr 是因为该属性只由 DSV4 的这条路径设置，普通 Req 上没有。
    allow_once = getattr(req, "allow_radix_cache_insert_once", False)

    # 允许发布 → 真正入树（可能被 skip 挡住）
    if not req.skip_radix_cache_insert or allow_once:
        req.allow_radix_cache_insert_once = False
        # ★ 入树：内部是 checkpoint → checkpoint_into_tree → insert，
        #   树的 BackupKV action 会在这里触发 L1→L2 备份（write_through 策略下）。
        tree_cache.checkpoint(req, up_to=req.extend_end)

    # 无论是否发布，下一段 prefill 都从本次末尾继续（prefix_len 是"已算到哪"）。
    req.prefix_len = req.extend_end


def evict_from_tree_cache(
    tree_cache: BasePrefixCache | None, num_tokens: int
) -> bool | None:
    if tree_cache is not None and tree_cache.supports_prefix_sharing():
        return tree_cache.token_to_kv_pool_allocator.evict_to_free_tokens(
            tree_cache, num_tokens
        )


def _evict_until_allocatable(
    tree_cache: BasePrefixCache, allocator, num_tokens: int
) -> None:
    """Keep evicting the shortfall until `num_tokens` are allocatable.

    Under classed page sharding available_size() reports the MIN-CLASS
    capacity floor, so a single evict() sized in tokens can raise that floor by
    less than the number of tokens it freed: the evicted pages spread across
    all owner classes. Looping is deterministic, so it stays mirrored across
    the ranks of a shard group. Stock allocators need no extra pass.
    """
    if page_interleave_shard_size(allocator) <= 1:
        return
    while True:
        available_size = allocator.available_size()
        if available_size >= num_tokens:
            return
        shortfall = num_tokens - available_size
        result = tree_cache.evict(
            EvictParams(num_tokens=max(shortfall, allocator.page_size))
        )
        if result.num_tokens_evicted == 0:
            return


def dsv41_dspark_needs_rebootstrap(
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
) -> bool:
    """V4.1's request-scoped pair ring and draft KV cannot use CPU tensor backup.

    ★ 为什么 retraction 要走"重新 prefill"而不是常规的 CPU 备份/恢复：
      V4.1 的 C2 配对环（pair ring）和 DSpark 的 draft KV 都是"按请求存放的
      请求级状态"，不是按 token 线性寻址的 KV，无法用一块连续的 CPU 张量
      拷回来。所以被抢占（retraction）后，只能让 P 侧重新 prefill 并重放
      边界 token，把请求级状态重新构建出来。

    触发条件是两个"与"关系：
      · 投机算法是 DSPARK；且
      · 池是 V4 池且压缩比里含 2（即 V4.1 形态）。
    两者都成立才走重算路径 —— V4 Pro 没有 ratio-2 层，因此不会触发。
    """
    if str(get_spec().speculative_algorithm).upper() != "DSPARK":
        return False

    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    pool = token_to_kv_pool_allocator.get_kvcache()
    return isinstance(pool, DeepSeekV4TokenToKVPool) and 2 in pool.compression_ratios


def backup_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    backend: str,
) -> bool:
    """Returns False when no backup can be taken ('none' backend, or the host
    pool cannot hold it); the caller aborts the request."""
    if dsv41_dspark_needs_rebootstrap(token_to_kv_pool_allocator):
        # Drain the in-flight verify before its slots can receive recomputed KV.
        device = token_to_kv_pool_allocator.get_kvcache().device
        torch.get_device_module(device).synchronize(device)
        return True
    if backend == "none":
        return False
    if backend == "cpu_tensor":
        req.offload_kv_cache(req_to_token_pool, token_to_kv_pool_allocator)
        return True
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.seqlen <= 1:
        return True

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    req.kv.retraction_backup = unified_cache.backup_kv_cache(req)
    return req.kv.retraction_backup is not None


def restore_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    backend: str,
) -> None:
    if backend == "cpu_tensor":
        req.load_kv_cache(req_to_token_pool, token_to_kv_pool_allocator)
        return
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.seqlen <= 1:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    assert req.kv.retraction_backup is not None
    unified_cache.restore_kv_cache(req, req.kv.retraction_backup)
    req.kv.retraction_backup = None


def discard_kv_cache_backup(
    req: Req, tree_cache: BasePrefixCache, backend: str
) -> None:
    if backend == "cpu_tensor":
        req.kv.retraction_backup = None
        return
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.kv.retraction_backup is None:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    unified_cache.discard_kv_cache_backup(req.kv.retraction_backup)
    req.kv.retraction_backup = None


def release_kv_cache(req: Req, tree_cache: BasePrefixCache, *, checkpoint: bool):
    """请求结束时归还它的 KV 行：**先发布进树（可选），再释放设备槽位**。

    ★ 这是 KV 生命周期里"最后一次入树 + 真正 free"的地方（文档 8·1·1 分支 A）。
      与 checkpoint_kv_cache 的差别只有两点：
        · up_to 用 owned_kv_len（整个请求）而不是 extend_end（本 chunk）；
        · 发布完立刻 free 设备槽位 —— 因为请求不会再算了。

      ★ 顺序不能反：
          insert（读 slot 映射、产生 BackupKV）
            → free（把 slot 交还 allocator）
        如果先 free 再 insert，备份时读到的 slot 可能已被别的请求复用，
        搬走的就是别人的 KV（静默错误）。所以 free 一定在 checkpoint 之后。
    """
    assert (not req.kv.holds_kv) == req.kv.is_kv_released

    # ── ① 还没分配过 KV（只有 mamba state）：直接还 mamba 槽位就结束 ──
    if not req.kv.holds_kv:
        assert tree_cache.supports_mamba(), (
            "Only a mamba-capable tree cache allows freeing before alloc"
        )
        # TODO (csy, hanming): clean up this early allocation logic
        if req.kv.holds_mamba:
            tree_cache.req_to_token_pool.mamba_allocator.free(
                req.kv.mamba_pool_idx.unsqueeze(-1)
            )
            req.kv.mamba_pool_idx = None
        return

    # ── ② 流式会话可能"接管"这行 KV（不释放，留给下一个请求复用）──
    if tree_cache.claim_kv_row(req):
        # A streaming session detached the kv record to keep the row.
        assert not req.kv.holds_kv
        return

    # ── ③ 要发布的范围：本请求自己拥有的那一段（不含受保护的前缀）──
    owned_kv_len = req.owned_kv_len()
    checkpoint = checkpoint and not req.skip_radix_cache_insert
    if checkpoint:
        # 接手组件状态（mamba）的树必须看到"已结束"，否则 insert 会复制状态、槽位泄漏。
        assert req.finished() or not tree_cache.supports_mamba(), (
            f"releasing unfinished request {req.rid} into a mamba tree"
        )
        # fill-id 数组滞后于 output_ids，直到下一次 prepare_for_decode 才更新。
        req.refresh_fill_ids()
        # ★ 最终入树：InsertParams 的 key 来自 token ids，value 来自 req_to_token 的 slot。
        #   树的 BackupKV action 在这里触发 L1→L2 备份（write_through 策略下）。
        tree_cache.checkpoint(req, up_to=owned_kv_len)

    # ── ④ 释放：只还"树没接手"的那一段，不是整段 KV ──
    #   checkpoint_into_tree 末尾有一句
    #       req.kv.cache_protected_len = len(new_indices)
    #   即：入树成功后，保护长度被推进到"树真正拥有的长度"（页对齐后的前缀）。
    #   所以这里的区间 [cache_protected_len, owned_kv_len) 通常只剩
    #   **页对齐余下的尾巴**（< page_size 个 token）；如果 checkpoint=False，
    #   则是"整段都没进树"，这段会被完整丢弃。
    #   ★ 交给树的那部分 KV **不会**在这里释放 —— 它已经变成可复用的前缀缓存。
    #   ★ 归还走 allocator 的延迟队列（本批由 free_group_begin/end 包住），
    #     真正的 free_pages 更新发生在 process_batch_result_prefill 的批末。
    tree_cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, owned_kv_len)])
    tree_cache.unlock(req.lock)
    req.lock = None
    # 预分配多出来的尾部（kv_allocated_len > owned_kv_len）也要还掉
    _release_overallocated_kv_indices(
        req, owned_kv_len, req.kv.kv_allocated_len, tree_cache
    )
    # 通知树"这个 req 走了"：清理组件状态；checkpointed=True 时跳过（已交接给树）
    tree_cache.on_release(req, checkpointed=checkpoint)

    # The DSV4-NPU ReqToTokenPool subclass's free() additionally releases the
    # c4/c128 state pages; other ReqToTokenPool subclasses are a no-op here.
    _release_donated_swa_slots(req, tree_cache)
    tree_cache.req_to_token_pool.free(req)
    req.kv.mark_kv_released()


def _release_donated_swa_slots(req: Req, tree_cache: BasePrefixCache) -> None:
    """Free SWA left ownerless by a DSV4 decode-radix prompt donation.

    The donated radix leaf is full-only: it keeps the full pages and tombstones
    their SWA, and the request's own release treats that prefix as tree-owned.
    Nobody frees the SWA underneath, so return it here, after the last decode
    step. swa_evicted_seqlen marks what the window-aware path already took.
    """
    donated = int(getattr(req, "dsv4_donated_swa_len", 0) or 0)
    if donated <= 0 or not req.kv.holds_kv:
        return
    # Clear first: this must run once even if the free below is a no-op.
    req.dsv4_donated_swa_len = 0
    allocator = tree_cache.token_to_kv_pool_allocator
    if not hasattr(allocator, "free_swa"):
        return
    # Deliberately not bounded by swa_evicted_seqlen: free_swa_out_of_window_slots
    # raises that watermark to cache_protected_len without freeing anything, so
    # for the donated prefix it reads as evicted while the slots are still held.
    indices = tree_cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :donated]
    allocator.free_swa(indices)


def _release_overallocated_kv_indices(
    req: Req, start_p: int, end_p: int, tree_cache: BasePrefixCache
) -> None:
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = allocator.page_size
    spec_algo = get_spec().speculative_algorithm

    # strip_thinking_cache intentionally reports output tokens as overallocated
    # so they fall into the free path below (#22373).
    if spec_algo is None and not get_serving().strip_thinking_cache:
        # A stop landing before the last committed token does the same, via
        # effective_kv_committed_len().
        assert start_p == end_p or (
            req.finished_len is not None
            and len(req.origin_input_ids) + req.finished_len < req.kv.kv_committed_len
        ), (
            f"Unexpected overallocated KV cache, {req.kv.kv_committed_len=}, {req.kv.kv_allocated_len=}"
        )

    # Align to the ALLOCATOR's page, which under DCP is wider than the kernel
    # page: paged free() releases the whole page containing any freed index, so
    # a boundary aligned only to the kernel page could free a widened page whose
    # head rows are still live.
    if page_size > 1:
        start_p = ceil_align(start_p, page_size)

    if start_p < end_p:
        # start_p is aligned to the allocator's page above, so it never shares a
        # page with the tail free_kv_row in this group.
        tree_cache.free_kv_row(req.kv, [(start_p, end_p)])


def available_and_evictable_str(tree_cache: BasePrefixCache) -> str:
    return tree_cache.available_and_evictable_str()
