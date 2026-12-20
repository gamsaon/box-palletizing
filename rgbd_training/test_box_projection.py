"""Perspective stress test of the frozen RGB-D box pipeline, CPU only.

Synthetic scenes use the same catalogue and measured camera parameters as the
detector. These counts test the projection model and do not measure field accuracy.
"""
from collections import Counter
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch

import check_box_sizes as engine
from annotate import D, K, M, U, V, normal, size
from prepare import SHEETS, region
from recording import BASE, REF, MASKS, QUADS
from train_catalog import sha, write_json

MODEL = BASE / "runs/box_sizes/box_catalog.pt"
OUT = BASE / "runs/box_projection"
ANGLES = tuple(range(0, 180, 15))
# Top and two side colours, approximated from aggregate recorded intensities.
PALETTE = {"black": ((51, 50, 49), (45, 44, 43), (63, 60, 58)),
           "white": ((254, 253, 249), (180, 177, 174), (168, 165, 162))}
METHODS = ("direct", "previous", "network", "geometry", "combined")
SEED = 20261217
SS = 3
DEPTH_BIAS, DEPTH_SIGMA, MISSING = -6., 3., .10


def supports():
    for key, mm in sorted(size.items()):
        if key.startswith("box"):
            for h in sorted(set(mm)):
                base = list(mm)
                base.remove(h)
                yield key, (*sorted(base), h)


def trace(zone, lengths, yaw):
    """Cast 3x3 subpixel rays per cell and keep the first visible surface."""
    rad = np.deg2rad(yaw)
    a = np.cos(rad) * U + np.sin(rad) * V
    b = np.cos(rad) * V - np.sin(rad) * U
    basis = np.column_stack([a, b, normal])
    half = np.array(lengths) / 2.
    # The contact point does not move when the box turns on the table.
    uv = QUADS[(2, 4).index(zone)].mean(0)
    ray = M @ np.r_[uv, 1.]
    contact = ray * (-D / (ray @ normal))
    center = contact + normal * half[2]
    vertices = center + (np.array(list(product([-1, 1], repeat=3))) * half) @ basis.T
    assert np.allclose(np.sort(vertices @ normal + D), [0.]*4 + [lengths[2]]*4)
    projected = vertices @ K.T
    uv = projected[:, :2] / projected[:, 2:]
    x0, y0 = np.floor(uv.min(0)).astype(int) - 1
    x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
    ox, oy, right, bottom = SHEETS[zone]
    assert x0 >= ox and x1 <= right and y0 >= oy and y1 <= bottom
    h, w = y1-y0, x1-x0
    # Subsample offsets symmetric about each integer pixel centre.
    yy, xx = np.indices((h*SS, w*SS), dtype=float)
    rays = np.stack([x0+(xx-1)/SS, y0+(yy-1)/SS, np.ones_like(xx)], axis=-1) @ M.T
    directions = rays @ basis
    distance = center @ basis
    # Slab intersections for an oriented cuboid. The entry plane supplies
    # both the correct face colour and the distance to the visible surface.
    with np.errstate(divide="ignore"):
        t1 = (distance - half) / directions
        t2 = (distance + half) / directions
    entry = np.minimum(t1, t2)
    near = entry.max(-1)
    far = np.maximum(t1, t2).min(-1)
    visible = (near > 0.) & (near <= far)
    axis = entry.argmax(-1)
    top = visible & (axis == 2)
    assert top.any()
    rise = D + near * directions[..., 2]
    assert np.allclose(rise[top], lengths[2], atol=1e-4)
    assert np.all((rise[visible] >= -1.e-4) & (rise[visible] <= lengths[2] + 1.e-4))
    coverage = np.stack([cv2.resize((visible & (axis == k)).astype("f"),
                                    (w, h), interpolation=cv2.INTER_AREA)
                         for k in (2, 0, 1)], axis=-1)
    bounds = np.s_[y0-oy:y1-oy, x0-ox:x1-ox]
    assert np.all(coverage.sum(2)[MASKS[zone][y0:y1,x0:x1] == 0] == 0)
    hull = cv2.convexHull(uv.astype("f"))
    assert abs(coverage.sum()/cv2.contourArea(hull)-1.) < .02
    # Depth uses the centre ray. Subpixel colour coverage is anti-aliased.
    depth = np.where(visible, rise, 0.)[1::SS, 1::SS]
    return bounds, coverage, depth


def render(background, coverage, bounds, depth, color, jitter, lost):
    scene = np.zeros((*background.shape[:2], 4), dtype=np.uint8)
    scene[:, :, :3] = background
    crop = scene[bounds]
    alpha = coverage.sum(2, keepdims=True)
    rgb = (1.-alpha)*crop[:, :, :3] + coverage @ np.array(PALETTE[color])
    crop[:, :, :3] = np.rint(rgb).clip(0, 255)
    crop[:, :, 3] = np.rint(depth.clip(0, 120)*255/120)
    noisy = scene.copy()
    changed = np.where((depth > 0) & ~lost[bounds], depth+DEPTH_BIAS+jitter[bounds], 0.)
    noisy[bounds][:, :, 3] = np.rint(changed.clip(0, 120)*255/120)
    return scene, noisy


def stats(rows):
    def count(seq):
        return dict(n=len(seq), **{key:sum(r[key] == r["expected"] for r in seq)
                                   for key in METHODS})
    result = count(rows)
    for key in ("yaw", "zone", "color", "expected", "axis_distance"):
        result["by_"+key] = {str(val):count([r for r in rows if r[key] == val])
                            for val in sorted({r[key] for r in rows})}
    wrong = [r for r in rows if r["combined"] != r["expected"]]
    result["confusions"] = dict(Counter(r["expected"]+"->"+r["combined"] for r in wrong))
    result["outside_box_family"] = sum(not r["combined"].startswith("box") for r in wrong)
    return result


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert len(list(supports())) == 16
    checksum = sha(MODEL)
    nets = engine.load_model(MODEL, "cpu")
    with np.load(REF, allow_pickle=False) as f:
        base = f["empty_bgr"][:, :, ::-1].copy()
    paper = {z:region(base,z) for z in (2,4)}
    blanks = [np.dstack([im, np.zeros(im.shape[:2], "u1")]) for im in paper.values()]
    assert engine.predict(nets, blanks, [2,4], "cpu")["combined"].tolist() == ["-", "-"]
    rows = []
    rng = np.random.default_rng(SEED)
    for expected, dims in supports():
        frames, meta = [], []
        for z in paper:
            # Hold the noise map constant while changing only yaw and colour.
            h, w = paper[z].shape[:2]
            jitter = rng.normal(0., DEPTH_SIGMA, (h, w))
            lost = rng.random((h,w)) < MISSING
            for yaw in ANGLES:
                bounds, coverage, depth = trace(z, dims, yaw)
                for color in PALETTE:
                    pair = render(paper[z], coverage, bounds, depth, color, jitter, lost)
                    for condition, scene in zip(("clean", "biased"), pair):
                        frames.append(scene)
                        meta.append(dict(zone=z, yaw=yaw, axis_distance=min(yaw%90, 90-yaw%90),
                                         expected=expected, size_mm=dims, color=color,
                                         condition=condition))
        # Only colour, height above paper and zone are sent to the classifier.
        outputs = engine.predict(nets, frames, [r["zone"] for r in meta], "cpu")
        for i, r in enumerate(meta):
            r.update({m: str(outputs[m][i]) for m in METHODS})
        rows.extend(meta)
        print(expected, dims, len(rows), flush=True)
    assert len(rows)==16*2*len(ANGLES)*2*2 and sha(MODEL) == checksum
    assert len({(r["expected"], r["size_mm"], r["color"], r["zone"], r["yaw"],
                 r["condition"]) for r in rows}) == len(rows)
    summary = {case:stats([r for r in rows if r["condition"]==case])
               for case in ("clean","biased")}
    summary.update(scope="Synthetic stress test with shared dimensions, calibration and paper. "
                         "Not an independent capture. No shadow or stereo failure model.",
                   yaw="Degrees from camera-aligned board U to the shorter base edge, towards V.",
                   model_sha256=checksum, reference_sha256=sha(REF), code_sha256=sha(Path(__file__)),
                   color_rgb=PALETTE, depth_bias_mm=DEPTH_BIAS, sigma_mm=DEPTH_SIGMA,
                   dropout=MISSING, seed=SEED, supersampling=SS, empty_sheets_checked=2)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"frames.json", rows)
    summary["frames_sha256"] = sha(OUT/"frames.json")
    write_json(OUT/"summary.json", summary)
    for condition in ("clean","biased"):
        print(condition, summary[condition]["combined"], summary[condition]["n"])


if __name__ == "__main__":
    main()
