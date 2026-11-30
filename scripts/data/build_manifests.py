#!/usr/bin/env python3
"""Build the train / val / test manifests (JSONL) from a converted store and the split lists.

Each scene is cut into *units* (the piece one VAE visit encodes): tiles with >= dense_rows Gaussians (or >= 25 % of
the scene) are units, sparse neighbouring tiles join them, remaining sparse components become units when they hold
>= 20k Gaussians and are otherwise "stray tiles" (not trained on, still encoded at evaluation / latent export). A unit
whose Chorus input exceeds grid_budget points is split into compact tile groups, then into blocks of root cells.
The result is deterministic, so these settings reproduce the paper's manifests.

    python scripts/data/build_manifests.py --store data/store --splits assets/splits/full_A --out data/manifests

Writes <out>/{train,val,test}.jsonl (one scene per line: source_id, domain, split, store, rows, tiles, units
[{tiles, rows, roots, grid_points}], stray_tiles, stray_rows) and <out>/summary.json. Scenes missing from the store
are listed in summary.json and left out.
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path

from gaussiandit.data.store import SourceStore
from gaussiandit.data.units import make_units, split_to_budget


def scene_row(job):
    sid, domain, split, store, dense_rows, grid_budget = job
    p = Path(store)/sid
    if not (p/"meta.json").is_file():
        return None, dict(source_id=sid, reason="not in the store")
    st = SourceStore(p)
    units, strays = make_units(st, 0, dense_rows, return_strays=True)
    try:
        sized = [x for u in units for x in split_to_budget(st, u, 0.02, grid_budget)]
    except ValueError as e:
        return None, dict(source_id=sid, reason=str(e))
    return dict(source_id=sid, domain=domain, split=split, store=str(p.resolve()), rows=st.meta["rows"],
                tiles=st.num_tiles, extent_m=st.meta["extent_m"],
                units=[dict(tiles=list(u.tiles), rows=u.rows, roots=list(u.roots), grid_points=g) for u, g in sized],
                stray_tiles=strays, stray_rows=int(st.tables["tile_count"][strays].sum()) if strays else 0), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--splits", required=True, help="directory with sources.tsv (source_id, split, domain, ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dense-rows", type=int, default=50000)
    ap.add_argument("--grid-budget", type=int, default=1400000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = (Path(a.splits)/"sources.tsv").read_text().splitlines()
    cols = lines[0].split("\t")
    scenes = [dict(zip(cols, l.split("\t"))) for l in lines[1:] if l.strip()]
    jobs = [(s["source_id"], s["domain"], s["split"], a.store, a.dense_rows, a.grid_budget) for s in scenes]
    rows, missing = collections.defaultdict(list), []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for row, miss in pool.imap(scene_row, jobs, chunksize=4):
            if row is None:
                missing.append(miss)
            else:
                rows[row["split"]].append(row)
    summary = dict(missing=missing, dense_rows=a.dense_rows, grid_budget=a.grid_budget, splits={})
    for split in ("train", "val", "test"):
        rs = sorted(rows[split], key=lambda r: r["source_id"])
        (out/f"{split}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rs))
        per = collections.Counter(r["domain"] for r in rs)
        summary["splits"][split] = dict(scenes=len(rs), units=sum(len(r["units"]) for r in rs),
                                        gaussians=sum(r["rows"] for r in rs), per_domain=dict(sorted(per.items())))
    (out/"summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "missing"} | dict(missing=len(missing)), indent=1))


if __name__ == "__main__":
    main()
