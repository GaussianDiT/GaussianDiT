"""Units: the pieces of a source that one VAE visit encodes, and the manifests that list them.

A source (one scene) lives in a tiled store (gaussiandit.data.store). A *unit* is a set of whole tiles of one source
(or a block of root cells of one tile, when a tile alone exceeds the Chorus input budget). Units are fixed when the
manifests are built (scripts/data/build_manifests.py) and every training visit encodes exactly one unit plus a halo of
neighbouring Gaussians as context. Small isolated tiles ("strays") are never trained on but are still encoded at
evaluation / latent export, so every Gaussian of a scene is covered.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gaussiandit.data.store import SourceStore


@dataclass
class Unit:
    source: int
    tiles: tuple
    rows: int
    roots: tuple = ()   # root-cell indices within the single tile (empty = whole tiles)


def _root_index(store: SourceStore, tile: int, gcoord: np.ndarray, depth) -> np.ndarray:
    """Index (x*ty + y)*tz + z of each node's root cell within its tile."""
    tr = np.asarray(store.lattice.tile_roots, np.int64)
    root = np.asarray(gcoord, np.int64) >> np.asarray(depth, np.int64)[..., None]
    rit = root - store.tables["tiles"][tile].astype(np.int64) * tr
    return (rit[..., 0] * tr[1] + rit[..., 1]) * tr[2] + rit[..., 2]


def unit_layout(store: SourceStore, unit: Unit) -> tuple[np.ndarray, dict]:
    """Own sorted-row indices and the unit's node table (ctx-local starts, remapped parents).

    A unit owns complete root cells: every node below a selected root is included, so the
    ownership tree stays complete; nodes of other roots/tiles are never members.
    """
    if unit.roots and len(unit.tiles) != 1:
        raise ValueError("A root-block unit lives in exactly one tile")
    rows, parts, ctx_off, base = [], [], 0, 0
    for t in unit.tiles:
        n = store.tile_nodes(t)
        rpt = store.lattice.roots_per_tile
        roots = list(unit.roots) if unit.roots else list(range(rpt))
        root_start, root_count = n["start"][:rpt], n["count"][:rpt]   # level 0 = roots in index order
        offset = np.zeros(rpt, np.int64)
        for r in roots:
            offset[r] = ctx_off
            rows.append(np.arange(root_start[r], root_start[r] + root_count[r]))
            ctx_off += int(root_count[r])
        ri = _root_index(store, t, n["gcoord"], n["depth"])
        keep = np.isin(ri, roots)
        idx = np.flatnonzero(keep)
        remap = np.full(len(keep), -1, np.int64)
        remap[idx] = np.arange(len(idx)) + base
        parent = np.where(n["parent"][idx] >= 0, remap[np.maximum(n["parent"][idx], 0)], -1)
        start = n["start"][idx] - root_start[ri[idx]] + offset[ri[idx]]
        parts.append(dict(depth=n["depth"][idx].astype(np.int64), parent=parent, count=n["count"][idx],
                          start=start, gcoord=n["gcoord"][idx].astype(np.int64)))
        base += len(idx)
    own = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    if len(own) != unit.rows and unit.rows:
        raise ValueError(f"Unit row count mismatch: {len(own)} != {unit.rows}")
    return own, {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def make_units(store: SourceStore, source_index: int, dense_rows: int = 50000, min_unit_rows: int = 20000,
               max_span_m: float = 1000.0, return_strays: bool = False):
    """Training units of one source (deterministic).

    Dense tiles (>= dense_rows or >= 25% of the source) are units; a sparse tile adjacent
    (Chebyshev 1) to a dense tile joins the largest such neighbour; remaining sparse tiles form
    connected components that become units when they hold >= min_unit_rows. Smaller far
    components are strays: excluded from training visits (counted), still encoded per tile in
    validation/export. A unit never spans more than max_span_m (Chorus 16-bit serialization).
    """
    counts = store.tables["tile_count"].astype(np.int64)
    coords = store.tables["tiles"].astype(np.int64)
    total = int(counts.sum())
    n = len(counts)
    dense = [t for t in range(n) if counts[t] >= dense_rows or counts[t] >= 0.25 * total]
    groups = {t: [t] for t in dense}
    rest = [t for t in range(n) if t not in groups]
    leftover = []
    for t in rest:
        near = [d for d in dense if np.abs(coords[d] - coords[t]).max() <= 1]
        if near:
            groups[max(near, key=lambda d: (counts[d], -d))].append(t)
        else:
            leftover.append(t)
    comps, seen = [], set()
    for t in leftover:
        if t in seen:
            continue
        stack, comp = [t], []
        seen.add(t)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in leftover:
                if b not in seen and np.abs(coords[a] - coords[b]).max() <= 1:
                    seen.add(b)
                    stack.append(b)
        comps.append(sorted(comp))
    tile_m = np.asarray(store.lattice.tile_roots) * store.lattice.root_size
    def span_ok(tiles):
        c = coords[tiles]
        return float(((c.max(0) - c.min(0) + 1) * tile_m).max()) <= max_span_m
    units, strays = [], []
    for t in sorted(groups):
        units.append(Unit(source_index, tuple(sorted(groups[t])), int(counts[groups[t]].sum())))
    small = []
    for comp in comps:
        rows = int(counts[comp].sum())
        if rows >= min_unit_rows and span_ok(comp):
            units.append(Unit(source_index, tuple(comp), rows))
        else:
            small.append(comp)
    if not units and small:
        best = max(small, key=lambda c: (int(counts[c].sum()), -c[0]))
        if span_ok(best):
            small.remove(best)
            units.append(Unit(source_index, tuple(best), int(counts[best].sum())))
    for comp in small:
        strays.extend(comp)
    if not units:
        raise ValueError("Source has no trainable unit within the span limit")
    if return_strays:
        return units, sorted(strays)
    return units


def _halo_cells(store: SourceStore) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Occupied halo-depth cells of the whole source: (gcoord, start, count, tile), cached per store."""
    cache = getattr(store, "_halo_cells", None)
    if cache is None:
        hd = store.lattice.halo_depth
        g, s, c, t = [], [], [], []
        for tile in range(store.num_tiles):
            n = store.tile_nodes(tile)
            m = (n["depth"] == hd) & (n["count"] > 0)
            g.append(n["gcoord"][m].astype(np.int64))
            s.append(n["start"][m])
            c.append(n["count"][m])
            t.append(np.full(int(m.sum()), tile))
        cache = tuple(np.concatenate(x) for x in (g, s, c, t))
        store._halo_cells = cache
    return cache


def halo_rows(store: SourceStore, tiles: list[int], roots: tuple = ()) -> np.ndarray:
    """Rows of occupied halo-depth cells OUTSIDE the unit (other tiles, or other roots of the
    same tile) that touch (26-neighbourhood) an owned cell. Context only: never node members
    or targets."""
    g, s, c, t = _halo_cells(store)
    mine = np.isin(t, tiles)
    if roots:
        hd = store.lattice.halo_depth
        ri = np.full(len(t), -1, np.int64)
        sel = np.flatnonzero(mine)
        ri[sel] = _root_index(store, tiles[0], g[sel], np.full(len(sel), hd))
        mine &= np.isin(ri, roots)
    if mine.all() or not mine.any():
        return np.zeros(0, np.int64)
    key = lambda x: ((x[:, 0] + (1 << 20)) << 42) | ((x[:, 1] + (1 << 20)) << 21) | (x[:, 2] + (1 << 20))
    owned = key(g[mine])
    other = np.flatnonzero(~mine)
    near = np.zeros(len(other), bool)
    # Chebyshev distance 1 to any owned cell.
    for o in np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]):
        near |= np.isin(key(g[other] + o), owned)
    pick = other[near]
    if not len(pick):
        return np.zeros(0, np.int64)
    return np.concatenate([np.arange(a, a + b) for a, b in zip(s[pick], c[pick])])


def grid_points(store: SourceStore, unit: Unit, grid_size: float) -> int:
    """Exact Chorus input size of a unit (own + halo rows), same arithmetic as chorus_input."""
    own, _ = unit_layout(store, unit)
    rows = np.concatenate([own, halo_rows(store, list(unit.tiles), unit.roots)])
    xyz = store.gather(rows)["means"].astype(np.float64)
    low, high = xyz.min(0), xyz.max(0)
    shift = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    g = np.floor((xyz - shift) / grid_size).astype(np.int64)
    g -= g.min(0)
    dims = g.max(0) + 1
    return int(len(np.unique((g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2])))


def group_tiles(store: SourceStore, tiles: list[int], target_rows: int) -> list[list[int]]:
    """Deterministic BFS region growing on Chebyshev-1 tile adjacency, each group <= target_rows
    (a single tile may exceed it). Seeds and neighbours are visited in lexicographic tile order."""
    counts = store.tables["tile_count"].astype(np.int64)
    coords = {tuple(int(x) for x in store.tables["tiles"][t]): t for t in tiles}
    order = sorted(tiles, key=lambda t: tuple(store.tables["tiles"][t]))
    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
    assigned, groups = set(), []
    for seed in order:
        if seed in assigned:
            continue
        group, rows, queue = [seed], int(counts[seed]), [seed]
        assigned.add(seed)
        while queue:
            a = queue.pop(0)
            c = store.tables["tiles"][a]
            for o in offs:
                b = coords.get((int(c[0]) + o[0], int(c[1]) + o[1], int(c[2]) + o[2]))
                if b is None or b in assigned or rows + int(counts[b]) > target_rows:
                    continue
                assigned.add(b)
                group.append(b)
                rows += int(counts[b])
                queue.append(b)
        groups.append(sorted(group))
    # Merge groups below min_rows into an adjacent group (smallest such neighbour), deterministic.
    min_rows = 20000
    changed = True
    while changed and len(groups) > 1:
        changed = False
        owner = {t: i for i, g in enumerate(groups) for t in g}
        sizes = [int(counts[g].sum()) for g in groups]
        for i, g in enumerate(groups):
            if sizes[i] >= min_rows:
                continue
            near = set()
            for t in g:
                c = store.tables["tiles"][t]
                for o in offs:
                    b = coords.get((int(c[0]) + o[0], int(c[1]) + o[1], int(c[2]) + o[2]))
                    if b is not None and owner[b] != i:
                        near.add(owner[b])
            near = {k for k in near if sizes[k] + sizes[i] <= target_rows}   # never exceed the target
            if near:
                j = min(near, key=lambda k: (sizes[k], k))
                groups[j] = sorted(groups[j] + g)
                groups.pop(i)
                changed = True
                break
    return groups


def split_to_budget(store: SourceStore, unit: Unit, grid_size: float, budget: int) -> list[tuple[Unit, int]]:
    """Deterministic root-block tiling of a unit whose Chorus input exceeds `budget` grid points.

    Multi-tile units split into their tiles first; a tile's occupied roots are split by a median
    cut along the longest root-coordinate axis until each block fits. A single root that still
    exceeds the budget is an explicit failure (never a silent crop). Returns (unit, grid points).
    """
    rows_halo = len(halo_rows(store, list(unit.tiles), unit.roots))
    if unit.rows + rows_halo <= budget:
        return [(unit, -1)]          # grid points <= rows: cannot exceed the budget
    n = grid_points(store, unit, grid_size)
    if n <= budget:
        return [(unit, n)]
    if len(unit.tiles) > 1:
        # Regrow compact connected tile groups (not one unit per tile: sparse multi-tile clouds
        # would shatter into thousands of near-empty units), halving the row target if needed.
        # Every group holds <= target < unit.rows rows (single tiles excepted), so recursion terminates.
        target = max(1, min(unit.rows // 2, budget))
        groups = group_tiles(store, list(unit.tiles), target)
        if len(groups) == 1:
            groups = [[t] for t in unit.tiles]
        out = []
        for group in groups:
            rows = int(store.tables["tile_count"][group].sum())
            out += split_to_budget(store, Unit(unit.source, tuple(group), rows), grid_size, budget)
        return out
    t = unit.tiles[0]
    nodes = store.tile_nodes(t)
    rpt = store.lattice.roots_per_tile
    roots = list(unit.roots) if unit.roots else [r for r in range(rpt) if nodes["count"][r] > 0]
    if len(roots) <= 1:
        raise ValueError(f"A single root cell exceeds the Chorus grid budget ({n} > {budget}); "
                         "a finer split is not implemented")
    tr = store.lattice.tile_roots
    rc = np.array([((r // (tr[1] * tr[2])), (r // tr[2]) % tr[1], r % tr[2]) for r in roots])
    axis = int(np.argmax(rc.max(0) - rc.min(0)))
    order = np.argsort(rc[:, axis] * 10000 + np.arange(len(roots)), kind="stable")
    half = len(roots) // 2
    out = []
    for part in (order[:half], order[half:]):
        rs = tuple(sorted(int(roots[i]) for i in part))
        rows = int(nodes["count"][list(rs)].sum())
        out += split_to_budget(store, Unit(unit.source, (t,), rows, rs), grid_size, budget)
    return out


def read_manifest(path: str | Path) -> list[dict]:
    """Manifest rows (JSONL, one source per line) with `units` parsed into Unit objects."""
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ids = [r["source_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate source ids in {path}")
    for r in rows:
        r["units"] = [Unit(0, tuple(u["tiles"]), int(u["rows"]), tuple(u.get("roots", ()))) for u in r["units"]]
    return rows


def source_units(row: dict) -> list[Unit]:
    """Every unit of a manifest row plus each stray tile on its own (evaluation / export cover the whole scene)."""
    return [Unit(0, u.tiles, u.rows, u.roots) for u in row["units"]] + [Unit(0, (t,), 0) for t in row.get("stray_tiles", [])]
