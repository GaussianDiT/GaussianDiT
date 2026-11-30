"""Deterministic metric tiling of arbitrarily large Gaussian sources.

A single global lattice of root cells (``root_size`` metres) is shared by every
source; ``tile_roots`` root cells form one tile, which is the encoding unit of a
training microbatch. Every Gaussian is owned by exactly one leaf cell (half-open
ownership of its mean), hence by exactly one node per depth and one tile. Rows
are stored sorted by (tile, root, Morton code), so every node at every depth is a
contiguous row range and memberships are complete (no permanent subset).

The only coordinate change is a recorded, invertible translation. There is no
rescaling, rotation or crop. Halo rows (cells of ``halo_depth`` adjacent to a tile)
are Chorus context only; they never enter node membership or supervision.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STORE_SCHEMA = "gaussiandit.store.v1"


@dataclass(frozen=True)
class Lattice:
    origin: tuple[float, float, float] = (-5.12, -5.12, -1.28)
    root_size: float = 2.56
    tile_roots: tuple[int, int, int] = (4, 4, 2)
    max_depth: int = 4
    halo_depth: int = 1

    def validate(self) -> "Lattice":
        if len(self.origin) != 3 or len(self.tile_roots) != 3:
            raise ValueError("Lattice origin/tile_roots need three entries")
        if not np.isfinite(self.root_size) or self.root_size <= 0:
            raise ValueError("Invalid root size")
        if min(self.tile_roots) < 1 or not 0 <= self.max_depth <= 10:
            raise ValueError("Invalid tile size or depth")
        if not 0 <= self.halo_depth <= self.max_depth:
            raise ValueError("halo_depth must lie in [0, max_depth]")
        return self

    @property
    def leaf_size(self) -> float:
        return self.root_size / 2 ** self.max_depth

    @property
    def roots_per_tile(self) -> int:
        return int(np.prod(self.tile_roots))

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()

    def node_size(self, depth) -> np.ndarray:
        return self.root_size * np.power(2.0, -np.asarray(depth, np.float64))

    def node_center(self, gcoord: np.ndarray, depth) -> np.ndarray:
        size = self.node_size(depth)
        return np.asarray(self.origin, np.float64) + (np.asarray(gcoord, np.float64) + 0.5) * size[..., None]


TRANSLATION_RULE = "center_xy_bottom_z"


def centering_translation(means: np.ndarray, lat: "Lattice") -> np.ndarray:
    """Translation-only canonicalization (float64): bbox xy midpoint to 0 and the
    minimum z to the bottom of the z=0 tile band (lattice origin z). No scaling."""
    low, high = means.min(0).astype(np.float64), means.max(0).astype(np.float64)
    return np.array([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, lat.origin[2] - low[2]], np.float64)


def leaf_coords(means: np.ndarray, translation: np.ndarray, lat: Lattice) -> np.ndarray:
    p = means.astype(np.float64) + translation
    return np.floor((p - np.asarray(lat.origin, np.float64)) / lat.leaf_size).astype(np.int64)


def _morton(local: np.ndarray, depth: int) -> np.ndarray:
    """Child index ordering 4*x+2*y+z per level, matching geometry.tree.BITS."""
    code = np.zeros(len(local), np.int64)
    for k in range(1, depth + 1):
        shift = depth - k
        child = (((local[:, 0] >> shift) & 1) << 2) | (((local[:, 1] >> shift) & 1) << 1) | ((local[:, 2] >> shift) & 1)
        code = (code << 3) | child
    return code


def _decode_morton(code: np.ndarray, depth: int) -> np.ndarray:
    local = np.zeros((len(code), 3), np.int64)
    for k in range(depth):
        child = (code >> (3 * (depth - 1 - k))) & 7
        local = local * 2 + np.stack([(child >> 2) & 1, (child >> 1) & 1, child & 1], -1)
    return local


@dataclass
class TilePlan:
    order: np.ndarray        # sorted position -> original row
    tiles: np.ndarray        # [T,3] tile lattice coordinates
    tile_start: np.ndarray   # [T] first sorted row
    tile_count: np.ndarray   # [T]
    node_offset: np.ndarray  # [T+1] into node arrays
    node_depth: np.ndarray   # int8
    node_parent: np.ndarray  # int32, tile-local node index, -1 for roots
    node_start: np.ndarray   # int64 sorted-row start
    node_count: np.ndarray   # int64
    node_gcoord: np.ndarray  # int32 [N,3] global lattice coordinates at node depth
    halo_offset: np.ndarray  # [T+1] into halo arrays
    halo_start: np.ndarray   # int64 sorted-row starts of halo cells
    halo_count: np.ndarray   # int64


def plan_tiles(means: np.ndarray, translation: np.ndarray, lat: Lattice) -> TilePlan:
    """Complete ownership tree of every occupied tile (all 8 candidates below each split)."""
    lat.validate()
    if len(means) == 0:
        raise ValueError("Empty source")
    d = lat.max_depth
    tr = np.asarray(lat.tile_roots, np.int64)
    leaf = leaf_coords(means, translation, lat)
    root = leaf >> d
    tile = np.floor_divide(root, tr)
    rit = root - tile * tr
    root_index = (rit[:, 0] * tr[1] + rit[:, 1]) * tr[2] + rit[:, 2]
    morton = _morton(leaf - (root << d), d)
    rows = np.arange(len(means), dtype=np.int64)
    order = np.lexsort((rows, morton, root_index, tile[:, 2], tile[:, 1], tile[:, 0]))
    tile_s, ri_s, mo_s = tile[order], root_index[order], morton[order]
    change = np.ones(len(order), bool)
    change[1:] = (tile_s[1:] != tile_s[:-1]).any(1)
    tile_start = np.flatnonzero(change)
    tile_count = np.diff(np.append(tile_start, len(order)))
    tiles = tile_s[tile_start]
    rpt = lat.roots_per_tile
    node_parts, halo_parts = [], []
    depth_cells = []  # per tile: (gcoord at halo depth, start, count) of occupied halo-depth cells
    for t, (start, count) in enumerate(zip(tile_start, tile_count)):
        sl = slice(start, start + count)
        ri, mo = ri_s[sl], mo_s[sl]
        nodes = []
        # Level 0: every root of the tile, including empty candidates.
        prefixes = np.arange(rpt, dtype=np.int64)
        lo = np.searchsorted(ri, prefixes, "left")
        hi = np.searchsorted(ri, prefixes, "right")
        level = dict(prefix=prefixes, start=lo + start, count=hi - lo,
                     parent=np.full(rpt, -1, np.int64), depth=0)
        base = 0
        for depth in range(d + 1):
            n = len(level["prefix"])
            roots_of = level["prefix"] >> (3 * depth)
            rit_n = np.stack([roots_of // (tr[1] * tr[2]), (roots_of // tr[2]) % tr[1], roots_of % tr[2]], -1)
            local = _decode_morton(level["prefix"] & ((1 << (3 * depth)) - 1), depth) if depth else np.zeros((n, 3), np.int64)
            gcoord = ((tiles[t] * tr + rit_n) << depth) + local
            nodes.append(dict(depth=np.full(n, depth, np.int8), parent=level["parent"],
                              start=level["start"], count=level["count"], gcoord=gcoord))
            if depth == lat.halo_depth:
                occ = level["count"] > 0
                depth_cells.append((gcoord[occ], level["start"][occ], level["count"][occ]))
            if depth == d:
                break
            occupied = np.flatnonzero(level["count"] > 0)
            child_prefix = (level["prefix"][occupied, None] * 8 + np.arange(8)).reshape(-1)
            key = (ri.astype(np.int64) << (3 * (depth + 1))) | (mo >> (3 * (d - depth - 1)))
            lo = np.searchsorted(key, child_prefix, "left")
            hi = np.searchsorted(key, child_prefix, "right")
            parent = np.repeat(base + occupied, 8)
            base += n
            level = dict(prefix=child_prefix, start=lo + start, count=hi - lo, parent=parent, depth=depth + 1)
        node_parts.append({k: np.concatenate([x[k] for x in nodes]) for k in nodes[0]})
    # Halo: occupied halo-depth cells of OTHER tiles within one cell of this tile.
    all_g = np.concatenate([c[0] for c in depth_cells]) if depth_cells else np.zeros((0, 3), np.int64)
    all_s = np.concatenate([c[1] for c in depth_cells]) if depth_cells else np.zeros(0, np.int64)
    all_c = np.concatenate([c[2] for c in depth_cells]) if depth_cells else np.zeros(0, np.int64)
    span = tr << lat.halo_depth
    for t in range(len(tiles)):
        lo = tiles[t] * span
        hi = lo + span
        near = ((all_g >= lo - 1) & (all_g < hi + 1)).all(1)
        inside = ((all_g >= lo) & (all_g < hi)).all(1)
        pick = near & ~inside
        halo_parts.append((all_s[pick], all_c[pick]))
    node_offset = np.cumsum([0] + [len(p["depth"]) for p in node_parts]).astype(np.int64)
    halo_offset = np.cumsum([0] + [len(h[0]) for h in halo_parts]).astype(np.int64)
    cat = lambda k: np.concatenate([p[k] for p in node_parts])
    return TilePlan(order=order, tiles=tiles.astype(np.int32), tile_start=tile_start.astype(np.int64),
                    tile_count=tile_count.astype(np.int64), node_offset=node_offset,
                    node_depth=cat("depth"), node_parent=cat("parent").astype(np.int32),
                    node_start=cat("start").astype(np.int64), node_count=cat("count").astype(np.int64),
                    node_gcoord=cat("gcoord").astype(np.int32), halo_offset=halo_offset,
                    halo_start=np.concatenate([h[0] for h in halo_parts]).astype(np.int64),
                    halo_count=np.concatenate([h[1] for h in halo_parts]).astype(np.int64))


def check_plan(plan: TilePlan, means_sorted: np.ndarray, translation: np.ndarray, lat: Lattice) -> dict:
    """Independent ownership audit: every row in exactly one leaf/tile, nodes nest, cells contain means."""
    n = len(means_sorted)
    if plan.tile_count.sum() != n or plan.tile_start[0] != 0:
        raise AssertionError("Tiles do not partition the source rows")
    leaves = 0
    p = means_sorted.astype(np.float64) + translation
    for t in range(len(plan.tiles)):
        a, b = plan.node_offset[t], plan.node_offset[t + 1]
        depth, start, count = plan.node_depth[a:b], plan.node_start[a:b], plan.node_count[a:b]
        parent, gc = plan.node_parent[a:b], plan.node_gcoord[a:b]
        for dd in range(lat.max_depth + 1):
            m = depth == dd
            if count[m].sum() != plan.tile_count[t]:
                raise AssertionError("A depth level does not cover the tile exactly")
        kids = parent >= 0
        if (parent[kids] >= np.flatnonzero(kids)).any():
            raise AssertionError("Nodes are not topologically ordered")
        ps, pc = start[parent[kids]], count[parent[kids]]
        cs, cc = start[kids], count[kids]
        if ((cs < ps) | (cs + cc > ps + pc))[cc > 0].any():
            raise AssertionError("Child range escapes parent range")
        if (gc[kids] >> 1 != gc[parent[kids]]).any():
            raise AssertionError("Child coordinates do not nest")
        occ = np.flatnonzero(count > 0)
        t0, tn = int(plan.tile_start[t]), int(plan.tile_count[t])
        for dd in range(lat.max_depth + 1):
            sel = occ[depth[occ] == dd]
            # Occupied nodes of one depth tile the sorted rows contiguously and in order.
            if (np.diff(start[sel]) <= 0).any() or start[sel][0] != t0:
                raise AssertionError("Node ranges at one depth are not contiguous/in order")
            owner = np.repeat(sel, count[sel])
            lo = np.asarray(lat.origin) + gc[owner] * lat.node_size(dd)
            q = p[t0:t0 + tn]
            eps = 1e-9 * max(1.0, float(np.abs(q).max(initial=1.0)))
            if ((q < lo - eps) | (q >= lo + lat.node_size(dd) + eps)).any():
                raise AssertionError("A Gaussian mean lies outside its owning cell")
        leaves += int(((depth == lat.max_depth) & (count > 0)).sum())
    return dict(rows=int(n), tiles=int(len(plan.tiles)), occupied_leaves=leaves,
                nodes=int(len(plan.node_depth)), halo_cells=int(len(plan.halo_start)))


def write_store(path: str | Path, arrays: dict, plan: TilePlan, meta: dict) -> dict:
    """Atomic per-source store: sorted Gaussian arrays + tile/node tables + metadata."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        import shutil
        shutil.rmtree(temp)
    (temp/"gaussians").mkdir(parents=True)
    files = {}
    for key, value in arrays.items():
        target = temp/"gaussians"/f"{key}.npy"
        np.save(target, np.ascontiguousarray(value[plan.order]))
        files[key] = dict(dtype=str(value.dtype), shape=list(value.shape))
    np.save(temp/"gaussians"/"row_ids.npy", plan.order.astype(np.int64))
    tables = {k: getattr(plan, k) for k in TilePlan.__dataclass_fields__ if k != "order"}
    np.savez(temp/"tiles.npz", **tables)
    meta = {**meta, "schema": STORE_SCHEMA, "arrays": files, "rows": int(len(plan.order)),
            "tiles": int(len(plan.tiles)), "nodes": int(len(plan.node_depth))}
    (temp/"meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.rename(path)
    return meta


class _LazyNpz(dict):
    """Loads one table member on first access (manifest building only needs tile counts)."""

    def __init__(self, path):
        super().__init__()
        self._path = path

    def __missing__(self, key):
        with np.load(self._path) as f:
            value = f[key]
        self[key] = value
        return value


class SourceStore:
    """Read-only memory-mapped access to one prepared source."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path/"meta.json").read_text())
        if not {"lattice", "translation", "arrays", "rows"} <= set(self.meta):
            raise ValueError(f"Not a Gaussian store: {path}")
        self.lattice = Lattice(**{k: tuple(v) if isinstance(v, list) else v
                                  for k, v in self.meta["lattice"].items()})
        self.tables = _LazyNpz(self.path/"tiles.npz")
        self._arrays = None
        self.translation = np.asarray(self.meta["translation"], np.float64)

    @property
    def arrays(self) -> dict:
        if self._arrays is None:
            self._arrays = {k: np.load(self.path/"gaussians"/f"{k}.npy", mmap_mode="r")
                            for k in [*self.meta["arrays"], "row_ids"]}
        return self._arrays

    @property
    def num_tiles(self) -> int:
        return len(self.tables["tiles"])

    def tile_nodes(self, t: int) -> dict:
        a, b = self.tables["node_offset"][t], self.tables["node_offset"][t + 1]
        return {k: self.tables["node_" + k][a:b] for k in ["depth", "parent", "start", "count", "gcoord"]}

    def tile_rows(self, t: int) -> tuple[int, int]:
        return int(self.tables["tile_start"][t]), int(self.tables["tile_count"][t])

    def halo_ranges(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.tables["halo_offset"][t], self.tables["halo_offset"][t + 1]
        return self.tables["halo_start"][a:b], self.tables["halo_count"][a:b]

    def gather(self, rows: np.ndarray) -> dict:
        """Canonical float32 Gaussians (translated frame) for sorted-row indices."""
        a = self.arrays
        out = {k: np.asarray(a[k][rows]) for k in self.meta["arrays"]}
        return decode_arrays(out, self.translation)


def decode_arrays(raw: dict, translation: np.ndarray) -> dict:
    """Stored dtypes -> canonical metres/[0,1]/linear scales/normalized wxyz, translated frame."""
    means = (raw["means"].astype(np.float64) + translation).astype(np.float32)
    scales = np.exp(raw["log_scales"].astype(np.float32)) if "log_scales" in raw else raw["scales"].astype(np.float32)
    quats = raw["quats"].astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True).clip(1e-12)
    colors = raw["colors"].astype(np.float32)
    if raw["colors"].dtype == np.uint8:
        colors /= 255.0
    return dict(means=means, scales=scales, quats=quats, colors=colors,
                opacities=raw["opacities"].astype(np.float32).reshape(-1))
