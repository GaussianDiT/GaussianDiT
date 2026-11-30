"""InteriorGS SuperSplat-compressed PLY (`<house>/3dgs_compressed.ply`) -> metric degree-zero Gaussian parameters.

Format reference: PlayCanvas engine gsplat-compressed-data.js (MIT). Every splat is kept (no opacity, scale or bounds
filter). Output: coord [N,3] metres, color_dc [N,3] (degree-zero RGB, may lie outside [0, 1]), scale [N,3] linear,
quat [N,4] wxyz with w >= 0, opacity [N] activated. Higher-order SH is not decoded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

POSITION = ["min_x", "min_y", "min_z", "max_x", "max_y", "max_z"]
SCALE = ["min_scale_x", "min_scale_y", "min_scale_z", "max_scale_x", "max_scale_y", "max_scale_z"]
COLOR = ["min_r", "min_g", "min_b", "max_r", "max_g", "max_b"]
VERTEX = ["packed_position", "packed_rotation", "packed_scale", "packed_color"]


def compressed_arrays(path):
    path, elements = Path(path), []
    with path.open("rb") as f:
        if f.readline() != b"ply\n" or f.readline() != b"format binary_little_endian 1.0\n":
            raise ValueError("Expected a binary little-endian SuperSplat PLY")
        for _ in range(256):
            line = f.readline().decode("ascii").strip()
            fields = line.split()
            if line == "end_header":
                break
            if not fields:
                raise ValueError("Truncated PLY header")
            if fields[0] == "comment":
                continue
            if fields[0] == "element":
                elements.append(dict(name=fields[1], count=int(fields[2]), properties=[]))
            elif fields[0] == "property":
                if not elements or len(fields) != 3 or fields[1] not in ("float", "uint", "uchar"):
                    raise ValueError("Unsupported compressed PLY property")
                elements[-1]["properties"].append((fields[2], {"float": "<f4", "uint": "<u4", "uchar": "u1"}[fields[1]]))
            else:
                raise ValueError(f"Unsupported PLY header line: {line}")
        else:
            raise ValueError("PLY header exceeds 256 lines")
        offset = f.tell()
    if [x["name"] for x in elements] not in (["chunk", "vertex"], ["chunk", "vertex", "sh"]):
        raise ValueError("Expected chunk / vertex and an optional sh element")
    chunks, vertices = elements[:2]
    if chunks["properties"] not in ([(n, "<f4") for n in POSITION + SCALE], [(n, "<f4") for n in POSITION + SCALE + COLOR]):
        raise ValueError("Unknown chunk layout")
    if vertices["properties"] != [(n, "<u4") for n in VERTEX]:
        raise ValueError("Unknown packed vertex layout")
    n = vertices["count"]
    if n < 1 or chunks["count"] != (n + 255) // 256:
        raise ValueError("Chunk / vertex count mismatch")
    expected = offset + sum(e["count"] * np.dtype(e["properties"]).itemsize for e in elements)
    if path.stat().st_size != expected:
        raise ValueError("Truncated or extra compressed PLY payload")
    cd = np.memmap(path, mode="r", dtype=np.dtype(chunks["properties"]), offset=offset, shape=chunks["count"])
    vd = np.memmap(path, mode="r", dtype=np.dtype(vertices["properties"]), offset=offset + cd.nbytes, shape=n)
    return cd, vd


def unorm111011(word):
    word = np.asarray(word, np.uint32)
    return np.stack([(word >> 21) / 2047., ((word >> 11) & 1023) / 1023., (word & 2047) / 2047.], -1)


def unpack_quaternions(word):
    word = np.asarray(word, np.uint32)
    abc = (np.stack([(word >> 20) & 1023, (word >> 10) & 1023, word & 1023], -1) / 1023. - .5) * np.sqrt(2.)
    remaining = 1. - (abc * abc).sum(-1)
    if (remaining < 0).any():
        raise ValueError("Invalid compressed rotation")
    largest = word >> 30
    out = np.empty((len(word), 4), np.float64)
    for axis in range(4):
        sel = largest == axis
        out[sel, axis] = np.sqrt(remaining[sel])
        out[np.ix_(sel, [j for j in range(4) if j != axis])] = abc[sel]
    out *= np.where(out[:, :1] < 0, -1., 1.)
    return out.astype(np.float32)


def decode_compressed(path, block_size: int = 131072) -> dict:
    chunks, vertex = compressed_arrays(path)
    n = len(vertex)
    data = {k: np.empty((n, d), np.float32) for k, d in (("coord", 3), ("color_dc", 3), ("scale", 3), ("quat", 4))}
    data["opacity"] = np.empty(n, np.float32)
    chunk = np.stack([chunks[name] for name in chunks.dtype.names], -1).astype(np.float64)
    if not np.isfinite(chunk).all():
        raise ValueError("Non-finite chunk parameters")
    for lo, hi in [(0, 3), (6, 9)] + ([(12, 15)] if chunk.shape[1] == 18 else []):
        if (chunk[:, lo:lo + 3] > chunk[:, hi:hi + 3]).any():
            raise ValueError("Reversed chunk parameter range")
    lerp = lambda a, b, t: a * (1 - t) + b * t
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        v, c = vertex[start:stop], chunk[np.arange(start, stop) // 256]
        data["coord"][start:stop] = lerp(c[:, :3], c[:, 3:6], unorm111011(v["packed_position"]))
        with np.errstate(over="raise", invalid="raise", under="raise"):
            data["scale"][start:stop] = np.exp(lerp(c[:, 6:9], c[:, 9:12], unorm111011(v["packed_scale"])))
        data["quat"][start:stop] = unpack_quaternions(v["packed_rotation"])
        color = v["packed_color"]
        rgb = np.stack([(color >> 24) & 255, (color >> 16) & 255, (color >> 8) & 255], -1) / 255.
        if c.shape[1] == 18:
            rgb = lerp(c[:, 12:15], c[:, 15:18], rgb)
        data["color_dc"][start:stop] = rgb
        data["opacity"][start:stop] = (color & 255) / 255.
    if not all(np.isfinite(x).all() for x in data.values()) or (data["scale"] <= 0).any():
        raise ValueError("Decoded non-finite values or non-positive scales")
    return data
