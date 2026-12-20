"""Run the frozen printed-sheet classifier on two archived green-board placements.

No calibration update, retraining, robot interface or camera is used. Historical
YOLO support masks are consulted only after inference for region diagnostics.
"""
from collections import Counter
from pathlib import Path
import json

import cv2
import numpy as np
import torch

import check_box_sizes as box
from prepare import BASE, RAW, SHEETS, height, region, rgbd
from recording import SERIAL, MASKS, REF, K, T, EMPTY
from train_catalog import CODES, CAT, OUT, sha, support, write_json

ARCHIVE = BASE.parent / 'log' / 'small_box_height_20261216.npz'
MODEL = BASE / 'runs' / 'box_sizes' / 'box_catalog.pt'
OUTPUT = BASE / 'runs' / 'green_board' / 'results.json'
CASES = [('two', 2), ('last', 4)]
EXPECTED = 'box1'


def seen_times():
    rows = json.loads((OUT / 'manifest.json').read_text())['rows']
    assert len(rows) == 104 and sum(r['key'].startswith('box') for r in rows) == 64
    times = set()
    for row in rows:
        path = RAW / row['file']
        assert sha(path) == row['sha256']
        with np.load(path, allow_pickle=False) as a:
            t = a['ts'].tolist()
            assert len(t) == 30 and times.isdisjoint(t)
            assert t[0] == row['t0'] and t[-1] == row['t1']
            times.update(t)
    assert len(times) == 3120
    return times


def stats(values):
    lo, mid, hi = np.percentile(values, [0, 50, 100])
    return dict(min=float(lo), median=float(mid), max=float(hi))


def check_roi(frames, z, archive, key, predictions, heights, depths):
    """Inspect whether the image component found the box or the surrounding board."""
    assert archive[key + '_eval_used'].tolist() == [z - 1]
    cx, cy = archive[key + '_eval_centres'][z - 1]
    masks = archive[key + '_eval_masks'][0]
    assert masks.shape == (90, 120, 120)
    area = region(MASKS[z], z).astype(bool)
    overlap, centers, sizes, relative, inside, ratios, angles = [], [], [], [], [], [], []
    proxy_height, extra_height, proxy_rgb, extra_rgb = [], [], [], []
    for i, (frame, mask) in enumerate(zip(frames, masks)):
        side = np.zeros((480, 640), np.uint8)
        side[cy-60:cy+60, cx-60:cx+60] = mask
        proxy = region(side, z) > 0
        assert proxy.any() and proxy.sum() == np.count_nonzero(side)
        assert (proxy & area).sum() == proxy.sum()
        observed, gain = box.lighting(frame, z)
        core, center, detected = support(observed, z)
        assert bool(predictions['direct'][i] != '-') == detected
        assert gain == predictions['gain'][i]
        pts = cv2.findNonZero(proxy.astype('u1'))
        angles.append(cv2.minAreaRect(pts)[-1] % 90)
        hit = core > 0
        # Compare depth and raw colour in the extra selected area to the old mask.
        # Relative heights retain signed values from the frozen reference.
        valid = region((depths[i] > 0) & np.isfinite(EMPTY) & (EMPTY > 0), z)
        for pixels, z_values, colors in ((proxy, proxy_height, proxy_rgb),
                                         (hit & ~proxy, extra_height, extra_rgb)):
            reliable = pixels & valid
            assert reliable.any()
            z_values.append(np.median(region(heights[i], z)[reliable]))
            colors.append(np.median(frame[reliable, :3], axis=0))
        overlap.append((hit & proxy).sum() / (hit | proxy).sum())
        sizes.append(hit.sum() / area.sum())
        relative.append(hit.sum() / proxy.sum())
        ratios.append(gain)
        if detected:
            inside.append(bool(proxy[tuple(np.rint(center[::-1]).astype(int))]))
            centers.append(np.linalg.norm(center - pts[:, 0, :].mean(0)))
    return dict(archived_mask_inside_zone=len(masks), centroid_inside_archived_mask=sum(inside),
                median_area_angle_from_axis_deg=float(np.median([min(a, 90-a) for a in angles])),
                detected_centroid_distance_px=stats(centers) if centers else None,
                mask_intersection_over_union=stats(overlap),
                support_fraction_of_zone=stats(sizes), support_to_archived_area=stats(relative),
                archived_mask_median_height_mm=stats(proxy_height),
                extra_foreground_median_height_mm=stats(extra_height),
                archived_mask_median_rgb=np.median(proxy_rgb, axis=0).tolist(),
                extra_foreground_median_rgb=np.median(extra_rgb, axis=0).tolist(),
                pre_correction_brightness_ratio=stats(ratios))


def assess(nets, frames, z, truth):
    result = box.predict(nets, frames, [z] * len(frames), 'cpu')
    # Match the actual one-shot use at three points in each recorded burst.
    check_ids = [0, len(frames)//2, len(frames)-1]
    for i in check_ids:
        single = box.predict(nets, [frames[i]], [z], 'cpu')
        for k in ('direct', 'combined', 'previous', 'network', 'geometry'):
            assert result[k][i] == single[k][0]
    labels = result['combined']
    res = dict(zone=z, crop_xyxy=SHEETS[z], truth=truth, n=len(labels),
               correct=int((labels == truth).sum()), detected=int((labels != '-').sum()),
               one_shot_agrees_zero_based=check_ids,
               counts={k: dict(Counter(result[k].tolist())) for k in
                       ('direct', 'projection', 'previous', 'network', 'geometry', 'combined')},
               frame_keys=labels.tolist())
    return res, result


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    frozen = json.loads(MODEL.with_name('results.json').read_text())
    assert frozen['program'] == sha(BASE / 'check_box_sizes.py')
    assert frozen['geometry_sha256'] == sha(BASE / 'box_geometry.py')
    assert frozen['model_sha256'] == sha(MODEL)
    nets = box.load_model(MODEL, 'cpu')
    assert all(not model.training for group in nets for model in group)
    trained = seen_times()
    evaluation = set()
    results = {}
    with np.load(ARCHIVE, allow_pickle=False) as a:
        assert str(a['reference_serial']) == SERIAL == 'SET_D435I_SERIAL'
        assert np.allclose(a['reference_k'], K)
        assert np.allclose(a['reference_color_from_depth'], T)
        for key, z in CASES:
            assert np.allclose(a[key + '_k'], K) and np.allclose(a[key + '_T_depth'], T)
            stamps = a[key + '_ts']
            assert len(stamps) == 90 and (np.diff(stamps)>0).all()
            assert trained.isdisjoint(stamps) and evaluation.isdisjoint(stamps)
            evaluation.update(stamps.tolist())
            colors, depths = a[key + '_bgr'], a[key + '_depth']
            assert colors.shape == (90, 480, 640, 3) and colors.dtype == np.uint8
            assert depths.shape == (90, 480, 640) and depths.dtype == np.uint16
            # Leave the printed-sheet reference, lighting and height pipeline in place.
            heights = [height(d) for d in depths]
            entry = dict(times_ns=stamps.tolist())
            for zone, name, truth in ((z, 'target', EXPECTED), (6-z, 'empty', '-')):
                frames = [rgbd(region(b, zone), region(h, zone)) for b,h in zip(colors, heights)]
                entry[name], result = assess(nets, frames, zone, truth)
                if name == 'target':
                    entry[name]['roi'] = check_roi(frames, zone, a, key, result, heights, depths)
            results[key] = entry
    assert len(evaluation) == 180 and max(evaluation) < min(trained)
    assert frozen['model_sha256'] == sha(MODEL)
    report = dict(
        scope='Real historical images, green floor. One black upright 40x44x70 mm box moved once. '
              'Two placements, each with 90 consecutive exposures. The other zone is an empty '
              'negative control in the same exposure. This is a background shift, not an isolated '
              'yaw experiment, a new object, or a six-size accuracy estimate.',
        reference='The printed sheet reference is unchanged for all measurements including depth.',
        label_source='Archive notes and user confirmation recorded on 2026-12-16 22:36. '
                     'Archived YOLO masks serve as approximate region checks only.',
        source=str(ARCHIVE), camera=SERIAL, hashes={str(p): sha(p) for p in
            [ARCHIVE, REF, MODEL, OUT / 'manifest.json', Path(__file__).resolve(),
             BASE / 'check_box_sizes.py', BASE / 'box_geometry.py']},
        checks=dict(camera_k_and_depth_extrinsics_match=True, training_exposures=len(trained),
                    training_time_overlap=len(evaluation & trained), unique_exposures=len(evaluation),
                    trained_first_ns=min(trained), evaluated_last_ns=max(evaluation)),
        codes=CODES, catalogue_mm=CAT, placements=results,
        target_correct=sum(v['target']['correct'] for v in results.values()),
        target_detected=sum(v['target']['detected'] for v in results.values()),
        empty_false_positives=sum(v['empty']['detected'] for v in results.values()))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, report)
    for k, v in results.items():
        print(k, v['target']['counts'], 'empty', v['empty']['counts']['combined'])
        print(v['target']['roi'])
    print(OUTPUT)


if __name__ == '__main__':
    main()
