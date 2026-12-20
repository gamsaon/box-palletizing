"""Render synthetic parcels in memory and check the actual CPU grasp estimator.

Run via run.py in this directory. Only synthetic pixels and timestamps enter estimate(). The estimator loads the
configured reference and weights. No ROS, camera or motion interface is needed.
This test checks fixed poses and does not measure field accuracy.
"""
import sys

import numpy as np


def blank_paper():
    """Procedural gray dots on an artificial background, BGR8."""
    y, x = np.indices((480, 640))
    shade = np.where((x % 7 < 2) & (y % 7 < 2), 124, 178)
    return np.repeat(shade[:, :, None], 3, axis=2).astype('u1')


def plane_depth(k, transform, normal, distance_mm):
    """Ideal aligned depth in mm, measured along the depth camera's Z axis."""
    y, x = np.indices((480, 640))
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(k).T
    axis = transform[:3, 2]
    z = -distance_mm * (rays @ axis) / (rays @ normal) - 1e3 * (axis @ transform[:3, 3])
    return z.astype('f')


def render(items, seed):
    import cv2
    from annotate import K, T, M, D, U, V, normal, size
    from recording import QUADS, ZONES, FACTOR
    from prepare import SHEETS
    from supply_scene import _solid, _trace

    blank = blank_paper()
    depth = plane_depth(K, T, normal, D)
    for zone, shape, yaw_deg, pose, white in items:
        x0, y0, x1, y1 = SHEETS[zone]
        uv = QUADS[ZONES.index(zone)].mean(axis=0)
        ray = M @ np.r_[uv, 1.]
        foot = -D * ray / (ray @ normal)
        angle = np.deg2rad(yaw_deg)
        c, s = np.cos(angle), np.sin(angle)
        basis = np.stack([U*c+V*s, V*c-U*s, normal])
        _, n, limits, h = _solid(shape, pose)
        radius = size[shape][0] / 2 if shape.startswith('cyl') else None
        y, x = np.mgrid[y0:y1, x0:x1]
        rays = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3) @ M.T
        hits, heights, normals = _trace(rays, basis, foot + normal*h/2,
                                        n, limits, h, radius)
        yy, xx = y.ravel()[hits], x.ravel()[hits]
        depth[yy, xx] -= heights / FACTOR[yy, xx]
        blank[yy, xx] = ((222 if white else 44) + (24 if white else 13)*np.maximum(normals @ normal, 0))[:, None]
    depth = np.rint(depth).astype('u2')
    image = cv2.GaussianBlur(blank, (5, 5), 0.65)
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(15):
        noise = rng.integers(-2, 3, size=(480, 640, 1), dtype='i2')
        frames.append((10**9 + i * 33_333_333, (image + noise).astype('u1'), depth))
    return frames


def write_preview(rows, name):
    """Use the live display's projection and closing-axis drawing on fake images."""
    from PyQt5 import QtGui as G, QtWidgets as W, QtCore as C
    from grasp_window import overlay

    app = W.QApplication.instance() or W.QApplication(['offline'])
    sheet = G.QImage(1520, 746, G.QImage.Format_RGB32)
    sheet.fill(G.QColor('#10253a'))
    pen = G.QPainter(sheet)
    pen.setRenderHint(G.QPainter.SmoothPixmapTransform)
    pen.setPen(G.QColor('#e4f8f5'))
    pen.setFont(G.QFont('DejaVu Sans', 18, G.QFont.Bold))
    pen.drawText(26, 45, 'NERO   /   RGB-D    +    G2                             SYNTHETIC INPUT    ·    NO MOTION')
    for i, (image, zone, row) in enumerate(rows):
        x, y = 26 + (i % 4)*370, 74 + (i//4)*334
        tile = overlay(image, zone, row)
        pen.drawPixmap(C.QRect(x, y, 356, 235), tile)
        pen.setFont(G.QFont('DejaVu Sans', 14, G.QFont.Bold))
        pen.setPen(G.QColor('#ffd389' if row['status'] == 'review' else '#90e7d5'))
        label = ' / '.join(str(row[k]) for k in ('code','color','posture') if row.get(k))
        pen.drawText(x, y+265, label or 'Empty')
        pen.setFont(G.QFont('DejaVu Sans', 13))
        pen.setPen(G.QColor('#c5d4e8'))
        result = {'candidate': 'grasp candidate', 'empty': 'no target', 'review': 'check axis / no TCP'}
        pen.drawText(x, y+292, f"Zone {zone}    {result[row['status']]}")
    pen.end()
    buf = C.QByteArray()
    device = C.QBuffer(buf)
    device.open(C.QIODevice.WriteOnly)
    if not sheet.save(device, 'PNG'):
        raise RuntimeError('PNG export failed')
    with open(name, 'xb') as f:
        f.write(buf)


def main():
    import torch
    import grasp_preview as gp
    from hover_camera import observation
    from hover_target import propose
    from pick_geometry import geometry
    from g2_effort import GripStop
    cfg = gp.yaml.safe_load((gp.FIELD / "field_setup.yaml").read_text())
    torch.set_num_threads(2)
    estimator = gp.Estimator('cpu')
    # Render inputs and expected outputs are deliberately separated from inference.
    scenes = [
        ([(2, 'box2', 17, 'upright', False), (4, 'cyl3', 0, 'upright', False)],
         [('B2', 'black', 'upright', 'candidate'), ('C3', 'black', 'upright', 'candidate')]),
        ([(2, 'hex', 27, 'upright', False)],
         [('H2', 'black', 'upright', 'candidate'), (None, None, None, 'empty')]),
        ([(2, 'hex', 27, '_side', False), (4, 'hex3', 25, '_side', True)],
         [('H2', 'black', 'side', 'candidate'), ('H3', 'white', 'side', 'candidate')]),
        ([(2, 'box2', 17, 'upright', True), (4, 'cyl3', 0, 'upright', True)],
         [('B2', 'white', 'upright', 'review'), ('C3', 'white', 'upright', 'candidate')]),
    ]
    dims = {'B2': [42, 45, 80], 'C3': [72, 110], 'H2': [61, 50], 'H3': [69, 90]}
    tiles = []
    for i, (scene, expected) in enumerate(scenes):
        frames = render(scene, seed=i)
        output = estimator.estimate(frames)
        for zone, (code, color, posture, status) in zip((2, 4), expected, strict=True):
            row = output[zone]
            tiles.append((frames[-1][1], zone, row))
            if not row['preview_only'] or row['motion_allowed']:
                raise RuntimeError('The synthetic example must be preview-only')
            if (row['status'], row.get('code')) != (status, code):
                raise RuntimeError(f"Unexpected result for zone {zone}: "
                                   f"{row['status']} {row.get('code')} {row['notes']}")
            if not code:
                print(f'Scene {i+1}, zone {zone}: empty')
                continue
            if row['posture'] != posture or row['color'] != color or row['dims_mm'] != dims[code]:
                raise RuntimeError(f'Invalid identity for {code}')
            if status == 'review':
                if not row['axis_ambiguous'] or 'tcp_mm' in row:
                    raise RuntimeError('Ambiguous axis should not provide a grasp point')
                print(f"Scene {i+1}, zone {zone}: {code} {color} {posture}, review, no TCP")
                continue
            xyz = np.asarray(row['tcp_mm'])
            if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.isfinite(row['closing_deg']):
                raise RuntimeError(f'Invalid synthetic {code} grasp preview')
            obs = observation(row, estimator.transform, source='isolated')
            proposal = propose(obs, cfg, pick=True, center_only=code.startswith('C'))
            pick = geometry(proposal, cfg)
            stroke = GripStop.fixed_stroke(pick.width_mm, cfg, family=pick.family) * 1000
            if not 0 < stroke < GripStop.OPEN_MM or not pick.floor_z_mm < pick.tcp_z_mm < pick.lift_z_mm:
                raise RuntimeError('Invalid pickup geometry')
            if posture == 'side' and (pick.extra_depth_mm != 7 or
                    not np.isclose(pick.tcp_z_mm - pick.floor_z_mm, {'H2': 3.5, 'H3': 7.5}[code])):
                raise RuntimeError('Unexpected groove alignment for a lying hexagonal prism')
            print(f"Scene {i+1}, zone {zone}: {code} {color} {posture} {row['dims_mm']} mm, "
                  f"votes {row['votes']}/{row['frames']}, preview TCP {xyz.round(2).tolist()} mm, "
                  f"closing {row['closing_deg']:.2f} deg, pick Z {pick.tcp_z_mm:.1f} mm, "
                  f"G2 {stroke:.2f} mm, lift Z {pick.lift_z_mm:.1f} mm, motion_allowed=False")

    from pair_replay import replay
    replay(estimator, render, scenes[0][0])
    if len(sys.argv) == 2:
        write_preview(tiles, sys.argv[1])


if __name__ == '__main__':
    main()
