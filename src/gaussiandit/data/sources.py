"""Source readers and the tiled AE store builder.

Readers (inventory field "reader"): "3dgs_ply" (standard 3DGS PLY; every dataset except InteriorGS),
"interiorgs_ply" (InteriorGS SuperSplat-compressed PLY, decoded by gaussiandit.data.interiorgs).
Readers return canonical degree-zero Gaussians plus a provenance/repair record.
Higher-order SH stays in the untouched original file; the declared target is
``dc_clip``: colour = clip(0.5 + C0 * f_dc, 0, 1). Every repair is counted.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from gaussiandit.data.store import TRANSLATION_RULE, Lattice, centering_translation, check_plan, plan_tiles, write_store

C0 = 0.28209479177387814
SCALE_FLOOR = 2.0 ** -24
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
             "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def sha256_file(path: str | Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ply_header(path: str | Path) -> tuple[list[tuple[str, int, list[tuple[str, str]]]], int, str]:
    with open(path, "rb") as f:
        lines, size = [], 0
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Truncated PLY header")
            size += len(line)
            text = line.decode("ascii", "replace").strip()
            lines.append(text)
            if text == "end_header":
                break
    fmt = next(x.split()[1] for x in lines if x.startswith("format"))
    elements = []
    for text in lines:
        parts = text.split()
        if parts[:1] == ["element"]:
            elements.append((parts[1], int(parts[2]), []))
        elif parts[:1] == ["property"]:
            if parts[1] == "list":
                raise ValueError("List properties are not supported in Gaussian PLYs")
            elements[-1][2].append((parts[2], PLY_TYPES[parts[1]]))
    return elements, size, fmt


def read_3dgs_ply(path: str | Path) -> tuple[dict, dict]:
    """Standard (uncompressed) 3DGS PLY -> canonical arrays + record. Raw bytes are not modified."""
    elements, header, fmt = read_ply_header(path)
    if fmt != "binary_little_endian":
        raise ValueError(f"Unsupported PLY format {fmt}")
    if [e[0] for e in elements] != ["vertex"]:
        raise ValueError(f"Expected a single vertex element, found {[e[0] for e in elements]} (compressed PLY?)")
    _, count, props = elements[0]
    dtype = np.dtype(props)
    expected = header + count * dtype.itemsize
    actual = Path(path).stat().st_size
    if actual != expected:
        raise ValueError(f"PLY size {actual} != header-implied {expected}")
    v = np.memmap(path, dtype=dtype, mode="r", offset=header, shape=(count,))
    names = set(dtype.names)
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    sh_degree = {0: 0, 9: 1, 24: 2, 45: 3}.get(len(rest))
    if sh_degree is None:
        raise ValueError(f"Unexpected f_rest count {len(rest)}")
    means = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32)
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], -1).astype(np.float32)
    color = 0.5 + C0 * dc
    log_scale = np.stack([v[f"scale_{i}"] for i in range(3)], -1).astype(np.float32)
    quat = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float32)
    logit = np.asarray(v["opacity"], np.float32)
    nonzero_rest = bool(sh_degree and np.any(np.stack([v[n] for n in rest[:3]], -1) != 0))
    g, rec = _canonicalize(means, color, log_scale, quat, 1 / (1 + np.exp(-logit.astype(np.float64))))
    rec.update(sh_degree=sh_degree, sh_rest_nonzero_sample=nonzero_rest, ply_properties=len(dtype.names),
               has_normals="nx" in names, source_format="3dgs_ply")
    return g, rec


def read_interiorgs_ply(path: str | Path) -> tuple[dict, dict]:
    """InteriorGS SuperSplat-compressed PLY (decoded here, SH-rest not decoded) -> canonical arrays + record."""
    from gaussiandit.data.interiorgs import decode_compressed
    f = decode_compressed(path)
    return _interiorgs(f["coord"], f["color_dc"], f["scale"], f["quat"], f["opacity"], "interiorgs_compressed_ply")


def read_interiorgs_npz(path: str | Path) -> tuple[dict, dict]:
    """The same decode stored as npz (coord, color_dc, scale, quat, opacity): how the released store was built."""
    with np.load(path, allow_pickle=False) as f:
        return _interiorgs(f["coord"], f["color_dc"], f["scale"], f["quat"], f["opacity"], "interiorgs_multileaf_npz")


def _interiorgs(coord, color_dc, scale, quat, opacity, fmt: str) -> tuple[dict, dict]:
    means = coord.astype(np.float32)
    color = color_dc.astype(np.float32)
    scale = scale.astype(np.float64)
    quat = quat.astype(np.float32)
    opacity = opacity.astype(np.float64).reshape(-1)
    if opacity.max() > 1.0 + 1e-6:
        raise ValueError("InteriorGS opacity expected activated in [0,1]")
    with np.errstate(divide="ignore"):
        log_scale = np.log(scale).astype(np.float32)
    g, rec = _canonicalize(means, color, log_scale, quat, opacity)
    rec.update(sh_degree=3, sh_rest_decoded=False, source_format=fmt)
    return g, rec


def _canonicalize(means, color, log_scale, quat, opacity) -> tuple[dict, dict]:
    n = len(means)
    rec = dict(rows_in=int(n))
    # A zero linear scale (log = -inf) is a flat-disk splat, not invalid data: apply the
    # explicit, counted floor 2^-24 m (smallest positive fp16, as in the v0.1 intake ledger).
    zero = np.isneginf(log_scale)
    log_scale = np.where(zero, np.float32(np.log(SCALE_FLOOR)), log_scale)
    rec.update(scale_floor_m=SCALE_FLOOR, floored_scale_axes=int(zero.sum()), floored_rows=int(zero.any(1).sum()))
    finite = np.isfinite(means).all(1) & np.isfinite(color).all(1) & np.isfinite(quat).all(1) & np.isfinite(opacity)
    finite &= np.isfinite(log_scale).all(1)
    norm = np.linalg.norm(quat.astype(np.float64), axis=1)
    degenerate_quat = finite & (norm < 1e-8)
    keep = finite & ~degenerate_quat
    rec.update(dropped_nonfinite=int((~finite).sum()), dropped_zero_quaternion=int(degenerate_quat.sum()))
    clipped = int(((color < 0) | (color > 1)).sum())
    rec.update(color_channels_clipped=clipped, color_target="dc_clip",
               opacity_min=float(opacity[keep].min()) if keep.any() else None)
    q = quat[keep] / norm[keep, None].astype(np.float32)
    q *= np.where(q[:, :1] < 0, -1, 1).astype(np.float32)
    g = dict(means=means[keep], colors=np.clip(color[keep], 0, 1).astype(np.float16),
             log_scales=log_scale[keep].astype(np.float32), quats=q.astype(np.float16),
             opacities=np.clip(opacity[keep], 0, 1).astype(np.float16))
    rec["rows"] = int(keep.sum())
    if rec["rows"] == 0:
        raise ValueError("No valid Gaussians after counted repairs")
    return g, rec


def build_store(source: dict, out_root: str | Path, lat: Lattice, *, check: bool = True) -> dict:
    """source: {source_id, domain, path, reader, ...provenance}. Writes <out_root>/<source_id>."""
    path = Path(source["path"])
    digest = sha256_file(path)
    if source.get("expected_sha256") and source["expected_sha256"] != digest:
        raise ValueError(f"Source bytes differ from the release record: {source['source_id']}")
    reader = {"3dgs_ply": read_3dgs_ply, "interiorgs_ply": read_interiorgs_ply,
              "interiorgs_npz": read_interiorgs_npz}[source["reader"]]
    g, rec = reader(path)
    translation = centering_translation(g["means"], lat)
    plan = plan_tiles(g["means"], translation, lat)
    audit = check_plan(plan, g["means"][plan.order], translation, lat) if check else None
    p = g["means"].astype(np.float64) + translation
    tile_rows = plan.tile_count
    meta = dict(source_id=source["source_id"], domain=source["domain"], source_path=str(path),
                source_sha256=digest, source_bytes=path.stat().st_size, lattice=lat.as_dict(),
                lattice_digest=lat.digest(), translation=translation.tolist(),
                translation_rule=TRANSLATION_RULE, record=rec, plan_audit=audit,
                extent_m=(p.max(0) - p.min(0)).tolist(), tile_rows_min=int(tile_rows.min()),
                tile_rows_max=int(tile_rows.max()),
                provenance={k: v for k, v in source.items() if k not in {"path", "reader"}})
    return write_store(Path(out_root)/source["source_id"], g, plan, meta)
