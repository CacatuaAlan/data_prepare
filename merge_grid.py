import os
import json
import pickle
import logging
from typing import Dict, List, Tuple
import numpy as np


def merge_blocks_grid_adjacency_bfs_nearest(block_indices: List[np.ndarray],
                                            cell_indices: List[Tuple[int, int]],
                                            coords_local: np.ndarray,
                                            meta: Dict,
                                            min_points: int = 10000,
                                            use_8_neighbor: bool = True,
                                            logger: logging.Logger | None = None) -> List[np.ndarray]:
    """
    邻接严格版（BFS 壳层推进）：
      - 仅沿“存在点的网格邻接”逐步合并，保证“就近 + 保连续”
      - 对于每个不足阈值的小块，以其为源做 BFS：
          1) 找到图上“图距离”最近的目标块 t（同层内选 size 最大者）
          2) 按最短路径依次把邻接块 merge 进源（一步步贴着合并）
          3) 若仍不足，重复 1)~2) 直到达到 min_points 或再无路径
      - 若连通分量总点数 < min_points，会自然收缩为该分量内的单块（仍可能低于阈值）
    """
    from collections import defaultdict, deque

    def _log(msg: str):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    B = len(block_indices)
    if B == 0:
        return block_indices

    # --- 初始属性 ---
    sizes = np.array([int(len(ix)) for ix in block_indices], dtype=np.int64)
    active = [True] * B

    # 映射格子 -> 块 id 列表（理论允许同一格有多个 id）
    cell2ids = defaultdict(list)
    for b, (ix, iy) in enumerate(cell_indices):
        cell2ids[(ix, iy)].append(b)

    # 邻接（只在“非空块”之间建立）
    def neighbors_of(bi: int) -> List[int]:
        ix, iy = cell_indices[bi]
        nbrs = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                if not use_8_neighbor and abs(dx) + abs(dy) > 1:
                    continue
                for bj in cell2ids.get((ix + dx, iy + dy), []):
                    if bj != bi and active[bj]:
                        nbrs.add(bj)
        return list(nbrs)

    adj = [set(neighbors_of(b)) for b in range(B)]

    def centroid_xy_of(bi: int) -> np.ndarray:
        # 仅用于日志/调试时的“更近”展示；核心逻辑只看图距离
        pts = coords_local[block_indices[bi]]
        return pts[:, :2].mean(axis=0) if pts.size else np.array([np.inf, np.inf], dtype=np.float64)

    def merge_into(u: int, v: int):
        """
        把块 u 合并进 v（u 消亡，v 存在）。
        注意：这里统一用“把路径上的下一个邻居 merge 到源头”的策略，
             因此通常调用时 v 是“当前源头”。
        """
        if u == v or (not active[u]) or (not active[v]):
            return
        merged = np.unique(np.concatenate([block_indices[v], block_indices[u]])).astype(np.int64)
        block_indices[v] = merged
        sizes[v] += sizes[u]
        sizes[u] = 0
        active[u] = False

        # 维护邻接：把 u 的邻居转嫁给 v
        adj[v].update(adj[u])
        adj[v].discard(v)
        adj[v].discard(u)
        for w in list(adj[u]):
            adj[w].discard(u)
            if w != v and active[w]:
                adj[w].add(v)
        adj[u].clear()

    # 连通分量（按当前 active 初始化，用于日志；实际 BFS 每次针对源头做）
    visited = [False] * B
    for s in range(B):
        if visited[s] or (not active[s]):
            continue
        q = deque([s]); visited[s] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v] and active[v]:
                    visited[v] = True
                    q.append(v)
        total = int(sum(sizes[b] for b in comp))
        _log(f"[merge/bfs] component={len(comp)}, total_pts={total:,}, min={min_points:,}")

    # 按“最小图距离优先；同层点数更大优先”做 BFS 目标选择
    def bfs_target(src: int) -> Tuple[List[int] | None, int | None]:
        """
        从 src 出发，返回 (path, target)：
          - path: src -> ... -> target 的最短路径（列表形式）
          - target: 选定的目标块（同层中 size 最大者）
        若找不到任何其它 active 块，返回 (None, None)
        """
        if not active[src]:
            return None, None
        q = deque([src])
        prev = {src: -1}
        best_in_layer = []
        found = False

        while q and not found:
            layer_size = len(q)
            layer_nodes = []
            for _ in range(layer_size):
                u = q.popleft()
                layer_nodes.append(u)
            # 先把“本层的其它点”收集起来（排除 src 自身）
            layer_candidates = [u for u in layer_nodes if u != src and active[u]]
            if layer_candidates:
                # 在同层里选 size 最大者（保证“最近”，再“更大”）
                tgt = max(layer_candidates, key=lambda x: sizes[x])
                # 回溯路径
                path = [tgt]
                cur = tgt
                while prev[cur] != -1:
                    path.append(prev[cur])
                    cur = prev[cur]
                path.reverse()
                return path, tgt

            # 否则扩展到下一层
            for u in layer_nodes:
                for v in adj[u]:
                    if v not in prev and active[v]:
                        prev[v] = u
                        q.append(v)

        return None, None  # 隔绝/单点

    # 主循环：不断挑选小块，沿最短路径把邻接块并到它，直到过阈值或无路径
    # 为避免频繁扫描，简单做“线性扫描 + 多轮收敛”
    changed = True
    guard = 0
    while changed and guard < 10_000:
        changed = False
        guard += 1
        # 注意：合并会改变 active/sizes，逐个检查
        for u in range(B):
            if not active[u] or sizes[u] >= min_points:
                continue

            # 若此连通分量总点数都不够，直接把可达的都并进来（仍可能低于阈值）
            # 先做一次小 BFS 统计可达点数
            q = deque([u]); seen = {u}
            reach = [u]
            total = sizes[u]
            while q:
                x = q.popleft()
                for y in adj[x]:
                    if active[y] and y not in seen:
                        seen.add(y); q.append(y)
                        reach.append(y); total += sizes[y]
            if total < min_points and len(reach) > 1:
                _log(f"[merge/bfs] shrink small component around {u} (total={total:,} < min)")
                # 把 reach 中其它节点都并到 u（按 BFS 层序保证邻接一步步并）
                # 先重建一次父指针，再按路径依次 merge
                # 这里简单化：按邻接贪心并入（每次选与 u 邻接的任意节点）
                # 若不与 u 邻接，先对该节点做一次到 u 的 BFS 路径，再沿路径并
                # —— 这样仍是严格邻接推进
                def ensure_merge_by_path(src: int, dst: int):
                    """把 dst 沿最短路径一步步并入 src（src 保持为汇点）"""
                    if src == dst or (not active[src]) or (not active[dst]):
                        return
                    # BFS from dst to src
                    q2 = deque([dst]); prev2 = {dst: -1}; found2 = False
                    while q2 and not found2:
                        t = q2.popleft()
                        if t == src:
                            found2 = True
                            break
                        for w in adj[t]:
                            if active[w] and w not in prev2:
                                prev2[w] = t
                                q2.append(w)
                    if not found2:
                        return
                    # 回溯路径：dst -> ... -> src
                    path2 = [src]
                    cur = src
                    while prev2[cur] != -1:
                        path2.append(prev2[cur])
                        cur = prev2[cur]
                    path2.reverse()  # dst ... src
                    # 逐边：把 path2[k] 并到 path2[k+1]，最终并到 src
                    # 但我们想“都并到 src”，所以反向执行：从 dst 往 src 走，每步把前一个并到后一个，最后 src 吸收倒数第二个……
                    for k in range(len(path2) - 1):
                        a = path2[k]       # 远端
                        b = path2[k + 1]   # 更靠近 src
                        # 我们希望“汇点恒为 src”，而 b 在向 src 靠近
                        merge_into(a, b)
                    # 此时 dst 已被沿路并到 src
                for v in list(reach):
                    if v == u or (not active[v]):
                        continue
                    ensure_merge_by_path(u, v)
                changed = True
                continue

            # 正常情况：找最近目标层
            improved = False
            while active[u] and sizes[u] < min_points:
                path, tgt = bfs_target(u)
                if not path or tgt is None:
                    # 找不到其它 active 块（孤立）
                    break
                # path: u -> ... -> tgt
                if path[0] != u:
                    # 防御：若 BFS 返回的路径不是从 u 开始，重建成从 u 开始
                    if u in path:
                        pos = path.index(u)
                        path = path[pos:]
                    else:
                        # 退化：只合并邻接里点数最大的一个
                        nbrs = [v for v in adj[u] if active[v]]
                        if not nbrs:
                            break
                        tgt = max(nbrs, key=lambda x: sizes[x])
                        path = [u, tgt]

                # 逐边把下一个格子并到 u（严格邻接推进）
                for k in range(1, len(path)):
                    a = path[k]   # 当前要并入 u 的下一个邻接节点（在路径上）
                    if not active[u] or not active[a]:
                        continue
                    # 为保证“汇点恒为 u”，我们把 a 并到 u
                    # 但必须保证 a 与 u 邻接（路径定义保证前一个与后一个邻接；
                    # 若 k>1，a 与 u 可能不直接邻接，因此先把 path[k-1] 并到 u）
                    if k > 1 and active[path[k-1]]:
                        merge_into(path[k-1], u)
                    if active[a]:
                        # 此时 a 与 u 应该邻接（通过上一句把中间节点并到 u）
                        merge_into(a, u)
                    if sizes[u] >= min_points:
                        break

                improved = True
                changed = True
                if sizes[u] >= min_points:
                    break

            if improved:
                # 每轮仅推进一个源块，下一轮再找其它
                continue

    # 返回仍存活的块
    return [block_indices[i] for i in range(B) if active[i]]
