#!/usr/bin/env python3
"""Convert 3DGS scenes into the tiled Gaussian store the VAE reads (CPU only, resumable).

Input: an inventory JSONL, one scene per line:
    {"source_id": "scannetpp_0a5c013435", "domain": "ScanNet++", "path": "/raw/scannetpp/0a5c013435.ply"}
optional fields: "reader" ("3dgs_ply", default; standard uncompressed 3DGS PLY with x y z f_dc_* opacity scale_*
rot_*), "expected_sha256" (checked against the file). Every other field is kept as provenance in meta.json.

Output: <store>/<source_id>/{meta.json, tiles.npz, gaussians/*.npy} per scene, <store>/lattice.json and
<store>/conversion_log.jsonl (one line per scene: converted / exists / failed + error). Scenes whose meta.json exists
are skipped, so the command can be rerun after failures or interruptions.

    python scripts/data/convert_scenes.py --inventory inventory.jsonl --store data/store --workers 16
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

from gaussiandit.data.sources import build_store
from gaussiandit.data.store import Lattice


def work(job):
    row, root, lat = job
    out = Path(root)/row["source_id"]
    if (out/"meta.json").is_file():
        return dict(source_id=row["source_id"], status="exists")
    t = time.time()
    try:
        meta = build_store(dict(row, reader=row.get("reader", "3dgs_ply")), root, Lattice(**lat))
        return dict(source_id=row["source_id"], status="converted", seconds=round(time.time() - t, 2),
                    rows=meta["rows"], tiles=meta["tiles"], source_sha256=meta["source_sha256"], record=meta["record"])
    except Exception as e:  # recorded per scene, the conversion continues
        return dict(source_id=row["source_id"], status="failed", error=f"{type(e).__name__}: {e}",
                    traceback=traceback.format_exc()[-2000:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="convert only these source ids")
    a = ap.parse_args()
    # The lattice of the released VAE: 2.56 m roots, 4 x 4 x 2 roots per tile, 8 cm leaves (depth 5), 1-level halo.
    lat = Lattice((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1).validate()
    root = Path(a.store)
    root.mkdir(parents=True, exist_ok=True)
    stamp = root/"lattice.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != json.loads(json.dumps(lat.as_dict())):
            raise SystemExit(f"{root} was built with a different lattice; use a new store directory")
    else:
        stamp.write_text(json.dumps(lat.as_dict(), indent=2, sort_keys=True) + "\n")
    rows = [json.loads(l) for l in open(a.inventory) if l.strip()]
    if a.only:
        rows = [r for r in rows if r["source_id"] in set(a.only)]
    rows.sort(key=lambda r: -os.path.getsize(r["path"]) if os.path.exists(r["path"]) else 0)   # largest first
    ok = fail = 0
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=50) as pool, open(root/"conversion_log.jsonl", "a") as log:
        for i, res in enumerate(pool.imap_unordered(work, [(r, str(root), lat.as_dict()) for r in rows])):
            res["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            log.write(json.dumps(res, sort_keys=True) + "\n")
            log.flush()
            ok += res["status"] != "failed"
            fail += res["status"] == "failed"
            if i % 100 == 0 or res["status"] == "failed":
                print(f"[{time.time() - t0:7.0f}s] {i + 1}/{len(rows)} ok={ok} failed={fail} {res['source_id']} {res['status']}",
                      flush=True)
    print(json.dumps(dict(total=len(rows), ok=ok, failed=fail, seconds=round(time.time() - t0))))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
