#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点云统一预处理脚本
============================================================
功能亮点：
- 自动遍历输入目录下的 LAS/LAZ/PLY 文件
- 可选 UTM 偏移与场景中心化，避免 float32 精度问题
- r×r 网格分块 + 基于邻接的“就近+保连续+达标”合并
- voxel 下采样时：坐标/属性取均值，标签取众数（并列取最小）
- 兼容输出 H5（仅 coords 与 offset，便于下游）
- 日志输出简洁可控（INFO/DEBUG 等）

使用文档见本文件末尾。
"""

import os
import json
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
import h5py
import laspy
from tqdm import tqdm

from merge_grid import merge_blocks_grid_adjacency_bfs_nearest

# 尝试加载 plyfile（PLY 读写）
try:
    from plyfile import PlyData, PlyElement  # pip install plyfile
    HAS_PLYFILE = True
except Exception:
    HAS_PLYFILE = False


# =============================================================
# 1) 工具：文件发现 & 基础数组处理
# =============================================================

def auto_discover_files(input_path: str) -> List[str]:
    """递归发现 input_path 下所有 .las/.laz/.ply 文件，返回排序列表。"""
    """
    只在 input_dir 目录的第一层查找 .las/.laz/.ply 文件（不递归）。
    - 若 input_dir 不是目录或不存在，返回 []。
    """
    exts = {'.las', '.laz', '.ply'}
    p = Path(input_path)
    if not p.is_dir():
        return []
    return sorted(
        str(f)
        for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in exts
    )
    # 下面是之前递归版本，保留注释：
    # valid_ext = ('.las', '.laz', '.ply')
    # files: List[str] = []
    # if os.path.isfile(input_path) and input_path.lower().endswith(valid_ext):
    #     files.append(input_path)
    # else:
    #     for root, _, fnames in os.walk(input_path):
    #         for f in fnames:
    #             if f.lower().endswith(valid_ext):
    #                 files.append(os.path.join(root, f))
    # return sorted(files)


def _to_numeric_array(arr) -> np.ndarray | None:
    """转成 numpy 数值数组（float32/int32/int8/uint8），无法转则返回 None。"""
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.uint8):
        return a
    if np.issubdtype(a.dtype, np.floating):
        return a.astype(np.float32, copy=False)
    if np.issubdtype(a.dtype, np.integer):
        if a.dtype == np.int8:
            return a
        return a.astype(np.int32, copy=False)
    if np.issubdtype(a.dtype, np.bool_):
        return a.astype(np.int8, copy=False)
    return None


def _ensure_2d(a: np.ndarray) -> np.ndarray:
    """把任何 (N,) 转为 (N,1)。"""
    a = np.asarray(a)
    if a.ndim == 1:
        return a[:, None]
    return a


def _ensure_dict_2d(d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """对属性字典内所有数组做二维化。"""
    out = {}
    for k, v in (d or {}).items():
        out[k] = _ensure_2d(np.asarray(v))
    return out


def _norm_name(name: str) -> str:
    """标准化属性名：小写 + 去掉前缀 scalar_。"""
    n = name.strip().lower()
    if n.startswith("scalar_"):
        n = n[len("scalar_"):]
    return n


def _norm_dataset_name(name: str) -> str:
    return (name or "").strip().lower()


# 可选：强度安全归一化（默认不启用） ----------------------------
def safe_normalize_intensity(arr: np.ndarray,
                             mode: str = "auto") -> np.ndarray:
    """
    将 intensity 归一化到 [0,1]。
    mode:
      - "auto": 若范围<=255 则除以255；否则按 min-max（或百分位）归一化
      - "uint8": 直接 clip 到[0,255] 后 /255
      - "minmax": min-max到[0,1]
    """
    x = np.asarray(arr, dtype=np.float32)
    x[~np.isfinite(x)] = 0.0

    if mode == "uint8":
        return np.clip(x, 0, 255) / 255.0

    vmin, vmax = float(np.nanmin(x)), float(np.nanmax(x))
    if mode == "minmax":
        if vmax > vmin:
            return (x - vmin) / (vmax - vmin)
        return np.zeros_like(x, dtype=np.float32)

    # auto
    if vmax <= 255.0:
        return np.clip(x, 0, 255) / 255.0
    # 99 分位裁剪更稳健（可按需改为 minmax）
    scale = np.percentile(x, 99)
    scale = 1.0 if scale <= 0 else scale
    x = np.clip(x / scale, 0, 1)
    return x.astype(np.float32)


# =============================================================
# 2) 读取点云（LAS/LAZ & PLY）
# =============================================================

def load_pointcloud(file_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """根据后缀自动分派到 LAS/PLY 加载函数。"""
    ext = Path(file_path).suffix.lower()
    if ext in ('.las', '.laz'):
        return load_las_all_attrs(file_path)
    if ext == '.ply':
        return load_ply_all_attrs(file_path)
    raise ValueError(f"Unsupported file type: {ext}")


def load_las_all_attrs(file_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    读取 LAS/LAZ：
      - 坐标 coords: (N,3) float32
      - 自动发现逐点属性（跳过 x/y/z）
      - red/green/blue → 合并到 color (N,3)
      - label → segment；若无 segment 且有 classification → segment
    """
    with laspy.open(file_path) as f:
        las = f.read()
        coords = np.vstack([las.x, las.y, las.z]).T.astype(np.float32)

        attrs: Dict[str, np.ndarray] = {}
        for dim in las.point_format.dimensions:
            orig = dim.name
            name = _norm_name(str(orig))
            if name in ("x", "y", "z"):
                continue
            arr = getattr(las, orig, None)
            arr_num = _to_numeric_array(arr) if arr is not None else None
            if arr_num is not None and arr_num.shape[0] == coords.shape[0]:
                attrs[name] = arr_num

        # 合并颜色
        if all(k in attrs for k in ("red", "green", "blue")):
            color = np.stack([attrs["red"], attrs["green"], attrs["blue"]], axis=1)
            attrs["color"] = color
            for k in ("red", "green", "blue"):
                attrs.pop(k, None)

        # 统一标签为 segment
        if "label" in attrs:
            seg = attrs.pop("label")
            if not np.issubdtype(seg.dtype, np.integer):
                seg = seg.astype(np.int32)
            attrs["segment"] = seg
        if "segment" not in attrs and "classification" in attrs:
            seg = attrs.pop("classification")
            if not np.issubdtype(seg.dtype, np.integer):
                seg = seg.astype(np.int32)
            attrs["segment"] = seg

        return coords, attrs


def load_ply_all_attrs(file_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    读取 PLY 顶点元素：
      - coords: (N,3) float32 from x/y/z
      - color: (N,3) 来自 red/green/blue（保持原类型，导出 PLY 时会转 u1）
      - label → segment（int32）
      - 其它数值属性按同名保存
    """
    if not HAS_PLYFILE:
        raise RuntimeError("读取 .ply 需要安装 plyfile：pip install plyfile")

    ply = PlyData.read(file_path)
    if 'vertex' not in ply:
        raise ValueError("PLY 中未找到 'vertex' 元素")

    vert = ply['vertex']
    N = vert.count

    raw: Dict[str, np.ndarray] = {}
    for prop in vert.properties:
        orig_name = prop.name
        name = _norm_name(orig_name)
        try:
            col = np.asarray(vert[orig_name])
        except Exception:
            continue
        arr = _to_numeric_array(col)
        if arr is None or arr.shape[0] != N:
            continue
        raw[name] = arr

    if not all(k in raw for k in ("x", "y", "z")):
        raise ValueError("PLY 缺少 x/y/z 顶点属性")

    coords = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)

    attrs: Dict[str, np.ndarray] = {}
    if all(k in raw for k in ("red", "green", "blue")):
        attrs["color"] = np.stack([raw["red"], raw["green"], raw["blue"]], axis=1)
        for k in ("red", "green", "blue"):
            raw.pop(k, None)

    if "label" in raw:
        seg = raw.pop("label")
        if not np.issubdtype(seg.dtype, np.integer):
            seg = seg.astype(np.int32)
        attrs["segment"] = seg

    if "intensity" in raw:
        attrs["intensity"] = raw.pop("intensity")

    for k, v in raw.items():
        if k not in ("x", "y", "z") and k not in attrs:
            attrs[k] = v

    return coords, attrs


# =============================================================
# 3) 分块（r×r）与邻接合并
# =============================================================

def block_split_by_ratio(coords: np.ndarray,
                         r: int = 10,
                         overlap_ratio: float = 0.0) -> Tuple[Dict, List[np.ndarray], List[Tuple[int, int]]]:
    """
    将 XY 平面划为 r×r 网格，支持重叠；返回每格内点索引。
    """
    assert coords.ndim == 2 and coords.shape[1] >= 3
    x_min, y_min = np.min(coords[:, :2], axis=0)
    x_max, y_max = np.max(coords[:, :2], axis=0)

    L = float(x_max - x_min)
    W = float(y_max - y_min)
    r = int(max(1, r))

    bx = L / r
    by = W / r

    overlap_ratio = float(np.clip(overlap_ratio, 0.0, 0.99))
    step_x = max(bx * (1.0 - overlap_ratio), 1e-9)
    step_y = max(by * (1.0 - overlap_ratio), 1e-9)

    nx = int(np.ceil(max(1.0, (L - 1e-12) / step_x)))
    ny = int(np.ceil(max(1.0, (W - 1e-12) / step_y)))

    block_indices: List[np.ndarray] = []
    cell_indices: List[Tuple[int, int]] = []

    for ix in range(nx):
        x0 = x_min + ix * step_x
        x1 = min(x0 + bx, x_max)
        for iy in range(ny):
            y0 = y_min + iy * step_y
            y1 = min(y0 + by, y_max)
            mask = ((coords[:, 0] >= x0) & ((coords[:, 0] < x1) | (np.isclose(coords[:, 0], x1) & (ix == nx - 1))) &
                    (coords[:, 1] >= y0) & ((coords[:, 1] < y1) | (np.isclose(coords[:, 1], y1) & (iy == ny - 1))))
            idx = np.nonzero(mask)[0]
            if idx.size > 0:
                block_indices.append(idx.astype(np.int64))
                cell_indices.append((ix, iy))

    meta = {
        "bbox": [float(x_min), float(y_min), float(x_max), float(y_max)],
        "r": int(r),
        "block_size_xy": [bx, by],
        "overlap_ratio": float(overlap_ratio),
        "step_xy": [float(step_x), float(step_y)],
        "grid_size_xy": [nx, ny],
    }
    return meta, block_indices, cell_indices


def merge_blocks_grid_adjacency_balanced(block_indices: List[np.ndarray],
                                         cell_indices: List[Tuple[int, int]],
                                         coords_local: np.ndarray,
                                         meta: Dict,
                                         min_points: int = 10000,
                                         use_8_neighbor: bool = True,
                                         logger: logging.Logger | None = None) -> List[np.ndarray]:
    """
    基于网格邻接的“就近 + 保连续 + 达标”合并策略：
    - 同一连通分量内，小块向“更小且更近”的邻居合并，直到达到 min_points 或无邻居。
    """
    from collections import defaultdict, deque
    import heapq

    def _log(msg: str):
        (logger.info if logger else print)(msg)

    B = len(block_indices)
    if B == 0:
        return block_indices

    sizes = np.array([len(ix) for ix in block_indices], dtype=np.int64)

    def centroid(idx: np.ndarray) -> np.ndarray:
        if idx.size == 0:
            return np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        return coords_local[idx].mean(axis=0)

    centroids = np.vstack([centroid(ix) for ix in block_indices])

    cell2ids = defaultdict(list)
    for b, (ix, iy) in enumerate(cell_indices):
        cell2ids[(ix, iy)].append(b)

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
                    if bj != bi:
                        nbrs.add(bj)
        return list(nbrs)

    # 连通分量（严格基于格子邻接）
    visited = [False] * B
    comps: List[List[int]] = []
    for s in range(B):
        if visited[s]:
            continue
        q = deque([s])
        visited[s] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in neighbors_of(u):
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(sorted(comp))

    active = [True] * B
    adj = [set(neighbors_of(b)) for b in range(B)]

    def merge_into(u: int, v: int):
        if u == v or (not active[u]) or (not active[v]):
            return
        merged = np.unique(np.concatenate([block_indices[v], block_indices[u]])).astype(np.int64)
        block_indices[v] = merged
        sizes[v] += sizes[u]
        sizes[u] = 0
        active[u] = False
        centroids[v] = centroid(block_indices[v])
        adj[v].update(adj[u])
        adj[v].discard(v)
        adj[v].discard(u)
        for w in list(adj[u]):
            adj[w].discard(u)
            if w != v:
                adj[w].add(v)
        adj[u].clear()

    for comp in comps:
        alive = [b for b in comp if active[b]]
        total = int(sum(sizes[b] for b in alive))
        _log(f"[merge/grid] component={len(alive)}, total_pts={total:,}, min={min_points:,}")

        if total < min_points and len(alive) > 1:
            # 分量整体不足 ⇒ 合并到质心最近者
            c2d = np.mean(centroids[alive, :2], axis=0)
            target = min(alive, key=lambda b: float(np.linalg.norm(centroids[b, :2] - c2d)))
            for u in alive:
                if u != target and active[u]:
                    merge_into(u, target)
            continue

        heap = [(sizes[b], b) for b in alive]
        heapq.heapify(heap)

        while heap:
            sz, u = heapq.heappop(heap)
            if not active[u] or sizes[u] >= min_points:
                continue
            nbrs = [v for v in adj[u] if active[v]]
            if not nbrs:
                _log(f"[merge/grid][warn] block {u} has no active neighbors; size={sizes[u]}")
                break

            # “更小优先、其次更近”
            v = min(nbrs, key=lambda w: (sizes[w], float(np.linalg.norm(centroids[u, :2] - centroids[w, :2]))))
            merge_into(u, v)

            if active[v]:
                heapq.heappush(heap, (sizes[v], v))
            for w in list(adj[v]):
                if active[w] and sizes[w] < min_points:
                    heapq.heappush(heap, (sizes[w], w))

    return [block_indices[i] for i in range(B) if active[i]]


# =============================================================
# 4) 下采样（通用）+ voxel 聚合（均值/众数）
# =============================================================

def downsample_points(points: np.ndarray,
                      method: str = 'voxel',
                      voxel_size: float = 0.1,
                      random_sample_ratio: float = 1.0,
                      fps_num: int | None = None,
                      seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    通用下采样接口：
      method: 'voxel' | 'random' | 'fps'
      返回: (down_points, keep_idx)   # voxel 模式这里是唯一体素索引
    """
    N = points.shape[0]
    if N == 0:
        return points, np.arange(0, dtype=np.int64)

    method = (method or 'voxel').lower()

    if method == 'voxel':
        if voxel_size is None or voxel_size <= 0:
            idx = np.arange(N, dtype=np.int64)
            return points, idx
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
        idx = np.sort(unique_idx).astype(np.int64)
        return points[idx], idx

    if method == 'random':
        r = float(random_sample_ratio)
        if not (0.0 < r <= 1.0):
            raise ValueError("random_sample_ratio 必须在 (0,1] 范围内")
        k = min(N, max(1, int(np.ceil(N * r))))
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(N, size=k, replace=False)).astype(np.int64)
        return points[idx], idx

    if method == 'fps':
        k = fps_num if fps_num is not None else N
        k = max(1, min(k, N))
        idx = np.zeros(k, dtype=np.int64)
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, N))
        idx[0] = start
        dist = np.full(N, np.inf, dtype=np.float32)
        last = points[start]
        for i in range(1, k):
            d = np.linalg.norm(points - last, axis=1)
            np.minimum(dist, d, out=dist)
            next_i = int(np.argmax(dist))
            idx[i] = next_i
            last = points[next_i]
        return points[idx], idx

    raise ValueError(f"未知下采样方式: {method}")


def _pack_keys_int(voxel_indices: np.ndarray) -> np.ndarray:
    """将 (ix,iy,iz) int32 打包成可 np.unique 的视图键。"""
    if voxel_indices.dtype != np.int32:
        voxel_indices = voxel_indices.astype(np.int32, copy=False)
    return voxel_indices.view(dtype=np.dtype((np.void, voxel_indices.dtype.itemsize * voxel_indices.shape[1]))).ravel()


def _mode_1d(arr: np.ndarray) -> np.ndarray:
    """1D 整数数组众数；并列取最小；空返回 0。"""
    if arr.size == 0:
        return np.array(0, dtype=np.int64)
    vals, counts = np.unique(arr, return_counts=True)
    return vals[np.argmax(counts)]


def voxel_downsample_with_aggregation(points: np.ndarray,
                                      attrs: Dict[str, np.ndarray],
                                      voxel_size: float,
                                      label_keys=('segment', 'label', 'classification'),
                                      return_representative_index: bool = True
                                      ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """
    体素聚合：
      - 坐标: 均值
      - 数值属性: 均值（float32）；整型/uint8 也转为 float32 均值
      - 标签字段: 按 label_keys 找到第一个存在者，取众数（并列取最小）
    返回:
      down_points: (M,3) float32
      down_attrs : dict[str, (M,D)] 全部二维
      rep_idx    : (M,) 每体素代表原索引（首次出现）
    """
    N = points.shape[0]
    if N == 0:
        empty_attrs = {k: _ensure_2d(v[:0]) for k, v in (attrs or {}).items()}
        return points, empty_attrs, np.arange(0, dtype=np.int64)

    if voxel_size is None or voxel_size <= 0:
        rep_idx = np.arange(N, dtype=np.int64)
        return points.astype(np.float32, copy=False), _ensure_dict_2d(attrs), rep_idx

    vox_idx = np.floor(points / float(voxel_size)).astype(np.int32)
    packed = _pack_keys_int(vox_idx)
    uniq, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    M = uniq.shape[0]

    # 代表索引（每组第一次出现位置）
    rep_idx = np.full(M, -1, dtype=np.int64)
    for i in range(N):
        g = inv[i]
        if rep_idx[g] == -1:
            rep_idx[g] = i

    attrs = attrs or {}
    attrs_np = {k: _to_numeric_array(v) for k, v in attrs.items() if _to_numeric_array(v) is not None}

    # 标签字段名
    lbl_name = None
    for key in label_keys:
        if key in attrs_np:
            lbl_name = key
            break

    # 分段聚合
    order = np.argsort(inv)
    inv_sorted = inv[order]
    points_sorted = points[order]

    # 坐标均值
    down_pts = np.empty((M, 3), dtype=np.float32)
    start = 0
    for g in range(M):
        end = start + counts[g]
        seg_pts = points_sorted[start:end]
        down_pts[g] = seg_pts.mean(axis=0, dtype=np.float64)
        start = end

    # 属性聚合
    down_attrs: Dict[str, np.ndarray] = {}
    for name, arr in attrs_np.items():
        arr_sorted = arr[order]
        start = 0
        if name == lbl_name:
            # 众数（1D 或 2D）
            if arr.ndim == 1:
                out = np.empty(M, dtype=np.int64)
                for g in range(M):
                    end = start + counts[g]
                    seg = arr_sorted[start:end]
                    out[g] = _mode_1d(seg.astype(np.int64, copy=False))
                    start = end
                down_attrs[name] = _ensure_2d(out)
            else:
                K = arr.shape[1]
                out = np.empty((M, K), dtype=np.int64)
                for g in range(M):
                    end = start + counts[g]
                    seg = arr_sorted[start:end]
                    for j in range(K):
                        out[g, j] = _mode_1d(seg[:, j].astype(np.int64, copy=False))
                    start = end
                down_attrs[name] = out.astype(np.int64, copy=False)
        else:
            # 均值（1D 或 2D）
            if arr.ndim == 1:
                out = np.empty(M, dtype=np.float32)
                for g in range(M):
                    end = start + counts[g]
                    seg = arr_sorted[start:end]
                    out[g] = seg.mean(dtype=np.float64)
                    start = end
                down_attrs[name] = _ensure_2d(out.astype(np.float32, copy=False))
            else:
                K = arr.shape[1]
                out = np.empty((M, K), dtype=np.float32)
                for g in range(M):
                    end = start + counts[g]
                    seg = arr_sorted[start:end]
                    out[g] = seg.mean(axis=0, dtype=np.float64)
                    start = end
                down_attrs[name] = out.astype(np.float32, copy=False)

    # 全部二维化
    for k in list(down_attrs.keys()):
        down_attrs[k] = _ensure_2d(down_attrs[k])

    return down_pts, down_attrs, rep_idx.astype(np.int64, copy=False)


# =============================================================
# 5) 缓存/导出工具（含 PLY）
# =============================================================

def save_index_cache(block_indices: List[np.ndarray],
                     offset: np.ndarray,
                     cache_path: str,
                     meta: Dict | None = None,
                     attr_names=None) -> None:
    """保存分块索引与偏移缓存。"""
    cache = {
        'num_blocks': len(block_indices),
        'block_indices': block_indices,
        'offset': offset.tolist(),
        'meta': meta or {},
        'attr_names': sorted(list(attr_names or []))
    }
    with open(cache_path, 'wb') as f:
        pickle.dump(cache, f)


def filter_point_attrs(attrs: Dict[str, np.ndarray], n_points: int) -> Dict[str, np.ndarray]:
    """仅保留与点数匹配的数值型 1D/2D 属性。"""
    clean: Dict[str, np.ndarray] = {}
    for k, v in (attrs or {}).items():
        arr = _to_numeric_array(v)
        if arr is None:
            continue
        if arr.ndim in (1, 2) and arr.shape[0] == n_points:
            clean[k] = arr
    return clean


def save_block_attrs(blk_dir: str, sub_attrs: Dict[str, np.ndarray]) -> None:
    """将属性逐项保存为 .npy。"""
    for k, v in sub_attrs.items():
        np.save(os.path.join(blk_dir, f"{k}.npy"), v)


# ---------- PLY 导出 ----------

def _ensure_uint8_color(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a
    a = np.clip(a.astype(np.float32), 0, 255)
    return a.astype(np.uint8)


def _infer_ply_dtype(arr: np.ndarray) -> str:
    if np.issubdtype(arr.dtype, np.floating):
        return 'f4'
    if arr.dtype == np.uint8:
        return 'u1'
    if arr.dtype == np.int8:
        return 'i1'
    if np.issubdtype(arr.dtype, np.integer):
        return 'i4'
    return 'f4'


def _make_ply_struct_all(coords: np.ndarray, attrs: Dict[str, np.ndarray]) -> np.ndarray:
    """组合 PLY 顶点结构；对 (N,1) 的 segment 做单列特判。"""
    N = coords.shape[0]
    fields = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    columns = [coords[:, 0].astype(np.float32),
               coords[:, 1].astype(np.float32),
               coords[:, 2].astype(np.float32)]

    # color 优先导出（列名 red/green/blue）
    if 'color' in attrs:
        col = np.asarray(attrs['color'])
        if col.ndim == 2 and col.shape[0] == N and col.shape[1] >= 3:
            c3 = _ensure_uint8_color(col[:, :3])
            fields += [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
            columns += [c3[:, 0], c3[:, 1], c3[:, 2]]

    # 其余字段
    for name, arr in attrs.items():
        if name == 'color':
            continue
        a = np.asarray(arr)
        if a.shape[0] != N:
            continue

        # 特判 segment 的 (N,1) 为单列 "segment"
        if name == 'segment' and a.ndim == 2 and a.shape[1] == 1:
            dtype_str = _infer_ply_dtype(a)
            fields.append(('segment', dtype_str))
            columns.append(a[:, 0])
            continue

        # 普通导出
        if a.ndim == 1:
            dtype_str = _infer_ply_dtype(a)
            fields.append((name, dtype_str))
            if dtype_str == 'f4':
                columns.append(a.astype(np.float32))
            elif dtype_str in ('i1', 'i4'):
                columns.append(a.astype(np.int32))
            else:
                columns.append(a.astype(np.uint8))
        else:
            K = a.shape[1]
            dtype_str = _infer_ply_dtype(a)
            for j in range(K):
                fname = f"{name}_{j}" if K > 1 else name
                fields.append((fname, dtype_str))
                if dtype_str == 'f4':
                    columns.append(a[:, j].astype(np.float32))
                elif dtype_str in ('i1', 'i4'):
                    columns.append(a[:, j].astype(np.int32))
                else:
                    columns.append(a[:, j].astype(np.uint8))

    dtype = np.dtype(fields)
    vertex = np.empty(N, dtype=dtype)
    for idx, (fname, _) in enumerate(fields):
        vertex[fname] = columns[idx]
    return vertex


def save_block_ply_all(ply_path: str, coords: np.ndarray, attrs: Dict[str, np.ndarray]) -> None:
    if not HAS_PLYFILE:
        raise RuntimeError("导出 PLY 需要安装 plyfile：pip install plyfile")
    vertex = _make_ply_struct_all(coords, attrs)
    el = PlyElement.describe(vertex, 'vertex')
    PlyData([el], text=False).write(ply_path)


# =============================================================
# 6) 配置打印（便于审计）
# =============================================================

def _summarize_config(effective_cfg: dict,
                      input_path: str | None = None,
                      output_dir: str | None = None,
                      pred_dir: str | None = None,
                      cache_dir: str | None = None,
                      merge_output: str | None = None) -> None:
    lines: List[str] = []
    lines.append("====== Effective Configuration ======")
    if input_path or output_dir:
        lines += [f"Preprocess:",
                  f"  input_dir      : {input_path}",
                  f"  output_dir     : {output_dir}"]
    if pred_dir or cache_dir or merge_output:
        lines += [f"Merge:",
                  f"  pred_dir       : {pred_dir}",
                  f"  cache_dir      : {cache_dir}",
                  f"  merge_output   : {merge_output}"]

    r = effective_cfg.get('r', 10)
    overlap_ratio = effective_cfg.get('block_overlap_ratio', effective_cfg.get('block_overlap', 0.0))
    min_block_points = effective_cfg.get('min_block_points', 10000)
    ds_method = str(effective_cfg.get('downsample_method', 'voxel')).lower()
    voxel_size = effective_cfg.get('voxel_size', 0.1)
    random_ratio = effective_cfg.get('random_sample_ratio', 1.0)
    fps_num = effective_cfg.get('fps_num', None)
    output_format = effective_cfg.get('output_format', 'h5')

    export_block_ply = bool(effective_cfg.get('export_block_ply', False))
    export_block_ply_mode = effective_cfg.get('export_block_ply_mode', 'downsampled')
    export_block_ply_dir = effective_cfg.get('export_block_ply_dir', None)

    dataset_name = effective_cfg.get('dataset_name', None)
    use_dataset_offset = effective_cfg.get('use_dataset_offset', 'auto')
    utm_offset = effective_cfg.get('utm_offset', [627285.0, 4841948.0, 0.0])

    lines += [
        "Parameters:",
        f"  dataset_name        : {dataset_name}",
        f"  use_dataset_offset  : {use_dataset_offset}",
        f"  utm_offset          : {utm_offset}",
        f"  r                   : {r}",
        f"  block_overlap_ratio : {overlap_ratio}",
        f"  min_block_points    : {min_block_points}",
        f"  downsample_method   : {ds_method}",
        f"    - voxel_size          : {voxel_size}",
        f"    - random_sample_ratio : {random_ratio}",
        f"    - fps_num             : {fps_num}",
        f"  output_format       : {output_format}",
        f"  export_block_ply    : {export_block_ply}",
        f"  export_block_ply_mode: {export_block_ply_mode}",
        f"  export_block_ply_dir : {export_block_ply_dir}",
        "===================================="
    ]
    for ln in lines:
        logging.info(ln)


# =============================================================
# 7) 预处理主流程 & 合并推理结果
# =============================================================

def preprocess_pointclouds(input_path: str, output_dir: str, config_path: str | None = None) -> None:
    """主入口：遍历场景 → 分块 → 合并 → 下采样 → 导出。"""
    # 读取配置
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    # 基本参数
    r = int(cfg.get('r', 10))
    min_block_points = int(cfg.get('min_block_points', 10000))
    output_format = str(cfg.get('output_format', 'h5'))

    # 下采样配置
    ds_method = str(cfg.get('downsample_method', 'voxel')).lower()
    voxel_size = float(cfg.get('voxel_size', 0.1))
    random_ratio = float(cfg.get('random_sample_ratio', 1.0))
    fps_num = cfg.get('fps_num', None)
    if fps_num is not None:
        fps_num = int(fps_num)

    # PLY 导出配置
    export_block_ply = bool(cfg.get('export_block_ply', False))
    export_block_ply_mode = str(cfg.get('export_block_ply_mode', 'downsampled')).lower()  # 'downsampled'|'original'
    if export_block_ply_mode not in ('downsampled', 'original'):
        export_block_ply_mode = 'downsampled'
    export_block_ply_dir = cfg.get('export_block_ply_dir', None)
    if export_block_ply:
        if not export_block_ply_dir:
            raise ValueError("export_block_ply 为 True 时，必须在 config.yaml 中提供 export_block_ply_dir")
        export_block_ply_dir = os.path.expanduser(export_block_ply_dir)
        os.makedirs(export_block_ply_dir, exist_ok=True)

    # 数据集偏移配置
    use_ds_off, utm_off = _get_dataset_offset(cfg)

    # 打印配置摘要
    _summarize_config(cfg, input_path=input_path, output_dir=output_dir)

    os.makedirs(output_dir, exist_ok=True)
    files = auto_discover_files(input_path)
    if len(files) == 0:
        raise FileNotFoundError(f'No LAS/LAZ/PLY files found in {input_path}')

    # 统一的 split-inverse 根目录
    split_base = os.path.join(output_dir, "split-inverse")
    os.makedirs(split_base, exist_ok=True)

    for file in tqdm(files, desc="Processing point clouds"):
        scene_name = Path(file).stem
        scene_dir = os.path.join(output_dir, scene_name)
        os.makedirs(scene_dir, exist_ok=True)

        coords, attrs = load_pointcloud(file)
        n_points = coords.shape[0]
        attrs = filter_point_attrs(attrs, n_points)

        logging.info(f"[{scene_name}] total points = {n_points:,}")
        logging.info(f"[{scene_name}] discovered attrs = {sorted(list(attrs.keys()))}")

        # ① 数据集 UTM 偏移（降低数值量级）
        coords_utm = coords.astype(np.float32)
        if use_ds_off:
            coords_utm = coords_utm - utm_off
            logging.info(f"[{scene_name}] applied dataset UTM offset: {utm_off.tolist()}")

        # ② 场景中心化
        center_off = coords_utm.mean(axis=0).astype(np.float32)
        coords_local = (coords_utm - center_off).astype(np.float32)

        # ③ 兼容全局坐标：coords_local + global_offset = 原始全局
        global_offset = (utm_off if use_ds_off else np.zeros(3, dtype=np.float32)) + center_off

        # 分块参数
        x_min, y_min = np.min(coords_local[:, :2], axis=0)
        x_max, y_max = np.max(coords_local[:, :2], axis=0)
        L = float(x_max - x_min)
        W = float(y_max - y_min)
        bx = L / max(1, r)
        by = W / max(1, r)
        if 'block_overlap_ratio' in cfg:
            overlap_ratio = float(cfg.get('block_overlap_ratio', 0.0))
        else:
            bo = float(cfg.get('block_overlap', 0.0))
            overlap_ratio = bo if bo < 1.0 else max(bo / bx, bo / by)
        overlap_ratio = float(np.clip(overlap_ratio, 0.0, 0.99))

        # 分块 & 合并
        meta, block_indices, cell_indices = block_split_by_ratio(coords_local, r=r, overlap_ratio=overlap_ratio)
        sizes_before = np.array([len(ix) for ix in block_indices], dtype=np.int64)
        logging.info(
            f"[{scene_name}] blocks before merge = {len(block_indices)} | "
            f"min/median/max = "
            f"{(sizes_before.min() if sizes_before.size else 0):,}/"
            f"{(int(np.median(sizes_before)) if sizes_before.size else 0):,}/"
            f"{(sizes_before.max() if sizes_before.size else 0):,}"
        )

        block_indices = merge_blocks_grid_adjacency_balanced(
            block_indices=block_indices,
            cell_indices=cell_indices,
            coords_local=coords_local,
            meta=meta,
            min_points=min_block_points,
            use_8_neighbor=True,
            logger=logging.getLogger(__name__)
        )

        # block_indices = merge_blocks_grid_adjacency_bfs_nearest(
        #     block_indices=block_indices,
        #     cell_indices=cell_indices,
        #     coords_local=coords_local,
        #     meta=meta,
        #     min_points=min_block_points,
        #     use_8_neighbor=False,
        #     logger=logging.getLogger(__name__)
        # )

        sizes_after = np.array([len(ix) for ix in block_indices], dtype=np.int64)
        logging.info(
            f"[{scene_name}] blocks after  merge = {len(block_indices)} | "
            f"min/median/max = "
            f"{(sizes_after.min() if sizes_after.size else 0):,}/"
            f"{(int(np.median(sizes_after)) if sizes_after.size else 0):,}/"
            f"{(sizes_after.max() if sizes_after.size else 0):,}"
        )

        # 缓存（把偏移分量都记录） -> 直接写到 split-inverse/<scene>/ 下
        meta_extra = dict(meta or {})
        meta_extra['utm_offset'] = utm_off.tolist() if use_ds_off else [0.0, 0.0, 0.0]
        meta_extra['center_offset'] = center_off.tolist()
        meta_extra['global_offset'] = global_offset.tolist()

        # 统一 split-inverse 的场景目录
        scene_split_dir = os.path.join(split_base, scene_name)
        os.makedirs(scene_split_dir, exist_ok=True)

        # 不再在 output_dir/scene 下保存 *_index_cache.pkl，而是仅保存到 split-inverse
        split_cache_path = os.path.join(scene_split_dir, scene_name + '_index_cache.pkl')
        save_index_cache(block_indices, global_offset, split_cache_path, meta=meta_extra, attr_names=attrs.keys())
        logging.info(f"[{scene_name}] Saved index cache (split-inverse): {split_cache_path}")

        # 输出每个 block（仍写到 output_dir/scene 下）
        all_blocks_data = []
        for i, idx in enumerate(block_indices):
            pts_block = coords_local[idx]
            n_before = pts_block.shape[0]

            if ds_method == 'voxel':
                # voxel：坐标/属性均值 + 标签众数；并统一二维化
                block_attrs = {k: attrs[k][idx] for k in attrs.keys()}
                down_pts, down_attrs, rep_idx = voxel_downsample_with_aggregation(
                    pts_block, block_attrs, voxel_size,
                    label_keys=('segment', 'label', 'classification'),
                    return_representative_index=True
                )
                n_after = down_pts.shape[0]
                logging.info(f"[{scene_name}][block {i:05d}] points: {n_before:,} → {n_after:,} (voxel-aggregate)")
                orig_idx = idx[rep_idx]          # 每体素代表原索引
                sub_attrs = down_attrs           # 已聚合且二维化
            else:
                # 其它方式：下采样 + 二维化
                down_pts, keep_idx = downsample_points(
                    pts_block,
                    method=ds_method,
                    voxel_size=voxel_size,
                    random_sample_ratio=random_ratio,
                    fps_num=fps_num
                )
                n_after = down_pts.shape[0]
                logging.info(f"[{scene_name}][block {i:05d}] points: {n_before:,} → {n_after:,} ({ds_method})")
                orig_idx = idx[keep_idx]
                raw_sub_attrs: Dict[str, np.ndarray] = {}
                for k, v in attrs.items():
                    try:
                        raw_sub_attrs[k] = v[idx][keep_idx]
                    except Exception:
                        continue
                sub_attrs = _ensure_dict_2d(raw_sub_attrs)

            # 写出 block 级 .npy 到 output_dir/scene_name/blockXXXXX 下（保持不变）
            blk_dir = os.path.join(scene_dir, f"{scene_name}_block{i:05d}")
            os.makedirs(blk_dir, exist_ok=True)
            np.save(os.path.join(blk_dir, "coord.npy"), down_pts.astype(np.float32))
            np.save(os.path.join(blk_dir, "orig_idx.npy"), orig_idx.astype(np.int64))
            save_block_attrs(blk_dir, sub_attrs)

            # 可选：导出 PLY（original / downsampled） -> 不变
            if export_block_ply:
                scene_ply_dir = os.path.join(export_block_ply_dir, scene_name)
                os.makedirs(scene_ply_dir, exist_ok=True)
                ply_path = os.path.join(scene_ply_dir, f"{scene_name}_block{i:05d}.ply")

                if export_block_ply_mode == 'original':
                    coords_to_export = pts_block
                    attrs_to_export = _ensure_dict_2d({k: attrs[k][idx] for k in attrs.keys()})
                else:
                    coords_to_export = down_pts
                    attrs_to_export = sub_attrs  # 已二维化

                try:
                    save_block_ply_all(ply_path, coords_to_export, attrs_to_export)
                    logging.info(f"[{scene_name}][block {i:05d}] saved PLY -> {ply_path} ({export_block_ply_mode})")
                except Exception as e:
                    logging.warning(f"[{scene_name}][block {i:05d}] save PLY failed: {e}")

            all_blocks_data.append({'coords': down_pts, 'offset': global_offset, 'block_id': i})

        # ====== 改动重点 ======
        # 三件套（json/h5/pkl）改为仅写到 input_dir/split-inverse/<scene>/ 下

        # 1) 写 attributes.json 到 split-inverse
        split_attributes_path = os.path.join(scene_split_dir, "attributes.json")
        with open(split_attributes_path, "w", encoding="utf-8") as jf:
            json.dump(sorted(list(attrs.keys())), jf, ensure_ascii=False, indent=2)
        logging.info(f"[{scene_name}] Saved attributes.json (split-inverse): {split_attributes_path}")

        # 2) 写 <scene>.h5 到 split-inverse（无视 output_format，总是写）
        split_h5_path = os.path.join(scene_split_dir, scene_name + '.h5')
        with h5py.File(split_h5_path, 'w') as f:
            for i, blk in enumerate(all_blocks_data):
                grp = f.create_group(f'block_{i}')
                grp.create_dataset('coords', data=blk['coords'])
                grp.attrs['offset'] = blk['offset']
        logging.info(f"[{scene_name}] Saved H5 (split-inverse): {split_h5_path}")

        # 不再在 output_dir/scene 下写 attributes.json 与 <scene>.h5
        logging.info(f"[{scene_name}] finished. final blocks = {len(block_indices)}")
        print(f'✅ Scene ready: {scene_dir} | blocks: {len(block_indices)}')
        print(f'📦 Split-inverse ready: {scene_split_dir} (json/h5/pkl)')

def merge_inference_results(pred_dir: str, cache_dir: str, output_path: str) -> None:
    """
    合并推理结果（支持 .npy 预测文件）：
      - 读取 pred_dir 下 *.npy（每个 block 的预测结果）
      - 使用 cache_dir 下的 *_index_cache.pkl 取 global offset
      - 输出合并后的全局坐标和预测结果到 merged.h5 或 merged.npy
    """
    import re

    logging.info("====== Effective Configuration ======")
    logging.info(f"Merge:")
    logging.info(f"  pred_dir     : {pred_dir}")
    logging.info(f"  cache_dir    : {cache_dir}")
    logging.info(f"  merge_output : {output_path}")
    logging.info("====================================")

    merged_points, merged_preds = [], []

    # 查找所有 block 预测文件
    pred_files = sorted(f for f in os.listdir(pred_dir) if f.endswith(".npy"))
    if not pred_files:
        raise FileNotFoundError(f"No .npy prediction files found in {pred_dir}")

    for file in tqdm(pred_files, desc='Merging .npy predictions'):
        m = re.match(r"(.+?)_block(\d+)", file)
        if not m:
            logging.warning(f"Skipping file {file}: not matching pattern <scene>_blockXXXXX.npy")
            continue
        scene_name = m.group(1)
        block_id = int(m.group(2))

        # 加载对应 cache
        cache_path = os.path.join(cache_dir, scene_name, f"{scene_name}_index_cache.pkl")
        if not os.path.exists(cache_path):
            logging.warning(f"Cache not found for {scene_name}, skipping {file}")
            continue

        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        offset = np.array(cache['offset'], dtype=np.float32)
        block_indices = cache['block_indices']

        # 加载预测
        pred = np.load(os.path.join(pred_dir, file))

        # 对应 block 坐标：从 cache 里的 block_indices
        if block_id >= len(block_indices):
            logging.warning(f"Block id {block_id} exceeds number of blocks for {scene_name}, skipping.")
            continue

        # block 的局部坐标
        idx = np.asarray(block_indices[block_id])
        coords_local = np.load(os.path.join(cache_dir, scene_name, f"{scene_name}_block{block_id:05d}", "coord.npy"))
        coords_global = coords_local + offset

        merged_points.append(coords_global)
        merged_preds.append(pred)

    if not merged_points:
        raise RuntimeError("No valid predictions merged.")

    merged_points = np.concatenate(merged_points, axis=0)
    merged_preds = np.concatenate(merged_preds, axis=0)

    # 根据扩展名保存
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".h5":
        with h5py.File(output_path, "w") as f:
            f.create_dataset("coords_global", data=merged_points)
            f.create_dataset("pred_label", data=merged_preds)
        logging.info(f"✅ Merged scene saved to H5: {output_path}")
    elif ext == ".npy":
        np.save(output_path, {"coords_global": merged_points, "pred_label": merged_preds})
        logging.info(f"✅ Merged scene saved to NPY: {output_path}")
    else:
        raise ValueError(f"Unsupported output format: {ext}")

    print(f"✅ Merged results saved: {output_path}")


# =============================================================
# 8) CLI
# =============================================================

def _xp(path_or_none: str | None) -> str | None:
    return os.path.expanduser(path_or_none) if path_or_none else None


def _get_dataset_offset(cfg: dict) -> Tuple[bool, np.ndarray]:
    """
    返回 (use_offset: bool, utm_offset: np.ndarray[3,float32])
    规则：
      - dataset_name == 'toronto3d' 时，默认启用
      - 也可用 use_dataset_offset: true/false/'auto' 控制
      - utm_offset 可在 config.yaml 指定，未提供时将使用 Toronto3D 示例
    """
    dname = _norm_dataset_name(cfg.get('dataset_name', ''))
    use_flag = cfg.get('use_dataset_offset', 'auto')  # true/false/'auto'
    if isinstance(use_flag, str):
        use_flag = use_flag.strip().lower()

    if use_flag in (True, 'true'):
        use = True
    elif use_flag in (False, 'false'):
        use = False
    else:
        use = (dname == 'toronto3d')

    if 'utm_offset' in cfg and isinstance(cfg['utm_offset'], (list, tuple)) and len(cfg['utm_offset']) >= 2:
        off = np.array([
            cfg['utm_offset'][0],
            cfg['utm_offset'][1],
            (cfg['utm_offset'][2] if len(cfg['utm_offset']) > 2 else 0.0)
        ], dtype=np.float32)
    else:
        off = np.array([627285.0, 4841948.0, 0.0], dtype=np.float32)  # Toronto3D 示例
    return use, off


def save_config(cfg: dict, path: str):
    """保存配置字典到指定的 YAML 文件"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(f"配置已保存到 {path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Point cloud preprocessing: grid split + adjacency merge + downsample (voxel mean/mode), unified (N,D) attrs, optional PLY/H5 export.'
    )
    # 预处理
    parser.add_argument('--input', required=False, help='输入 LAS/LAZ/PLY 路径或目录')
    parser.add_argument('--output', required=False, help='输出目录（每个场景一个文件夹）')
    parser.add_argument('--config', default='config.yaml', help='配置文件路径')
    # 合并
    parser.add_argument('--pred_dir', help='预测结果目录 (用于合并, 期望 *.h5，每组含 coords、可选 pred)')
    parser.add_argument('--cache_dir', help='缓存目录 (用于合并，包含各场景 index_cache)')
    parser.add_argument('--merge_output', help='合并输出路径 (.h5)')
    args = parser.parse_args()

    # 读取配置（可无）
    cfg: Dict = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            loaded = yaml.safe_load(f) or {}
            if not isinstance(loaded, dict):
                raise ValueError("配置文件格式错误：顶层应为字典")
            cfg.update(loaded)

    # 日志配置
    log_level = str(cfg.get('log_level', 'INFO')).upper()  # 支持: DEBUG/INFO/WARNING/ERROR
    verbose = bool(cfg.get('verbose', True))
    if not verbose:
        log_level = 'WARNING'
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format='[%(levelname)s] %(message)s'
    )

    # 从 config.yaml 读取路径（可被 CLI 覆盖）
    cfg_input = _xp(cfg.get('input_dir') or cfg.get('input'))
    cfg_output = _xp(cfg.get('output_dir') or cfg.get('output'))

    cfg_pred_dir = _xp(cfg.get('pred_dir'))
    cfg_cache_dir = _xp(cfg.get('cache_dir'))
    cfg_merge_out = _xp(cfg.get('merge_output'))

    input_path = _xp(args.input) or cfg_input
    output_dir = _xp(args.output) or cfg_output
    pred_dir = _xp(args.pred_dir) or cfg_pred_dir
    cache_dir = _xp(args.cache_dir) or cfg_cache_dir
    merge_output = _xp(args.merge_output) or cfg_merge_out

    # 打印一次有效配置
    _summarize_config(cfg,
                      input_path=input_path,
                      output_dir=output_dir,
                      pred_dir=pred_dir,
                      cache_dir=cache_dir,
                      merge_output=merge_output)

    # 模式选择
    if pred_dir and cache_dir and merge_output:
        merge_inference_results(pred_dir=pred_dir, cache_dir=cache_dir, output_path=merge_output)
    elif input_path and output_dir:
        preprocess_pointclouds(input_path=input_path, output_dir=output_dir, config_path=args.config)
    else:
        msg = [
            "⚠️ 未指定有效操作模式。",
            "可选两种方式：",
            "  1) 预处理模式：需要提供 input/output（可在 CLI 或 config.yaml 中设置）",
            "     - CLI:     --input <path> --output <path>",
            "     - config:  input_dir: <path> / output_dir: <path>",
            "  2) 合并模式：需要提供 pred_dir/cache_dir/merge_output（可在 CLI 或 config.yaml 中设置）",
            "     - CLI:     --pred_dir <dir> --cache_dir <dir> --merge_output <file.h5>",
            "     - config:  pred_dir: <dir> / cache_dir: <dir> / merge_output: <file.h5>",
        ]
        for m in msg:
            logging.error(m)
        print("\n".join(msg))
