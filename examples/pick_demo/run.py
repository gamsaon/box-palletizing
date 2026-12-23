"""Run the exported NERO vision and pick calculations in an offline workspace.

No link to the field workspace, saved camera frames, robot network or drivers.
The temporary tree contains Python source, fake setup files and demo weights.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SERIAL = 'SET_D435I_SERIAL'
TASKS = ('black.pt', 'white.pt', 'joint.pt')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root):
    vision = root/'rgbd_training'
    field = root/'inspection_demo'
    for folder in (field, vision):
        folder.mkdir()
        for path in (PROJECT/folder.name).glob('*.py'):
            shutil.copyfile(path, folder/path.name)
    shutil.copyfile(PROJECT/'inspection_demo/g2_pick_tip.stl', field/'g2_pick_tip.stl')
    manifest = json.loads((HERE/'manifest.json').read_text())
    if (manifest['demo_only'] is not True or digest(HERE/'paper.npz') != manifest['reference']
            or digest(vision/'field_hierarchy.py') != manifest['source']):
        raise ValueError('Demo reference or classification rules changed')
    exports = vision/'runs/field_finetune/exports'
    exports.mkdir(parents=True)
    expert = vision/'runs/scene_hour'
    expert.mkdir()
    for name in (*TASKS, 'box_catalog.pt'):
        path = HERE/'models'/name
        if digest(path) != manifest['weights'][name]:
            raise ValueError(f'Check downloaded model {name}')
        shutil.copyfile(path, (exports if name in TASKS else expert)/name)
    spec = dict(source=manifest['source'], weights={n: manifest['weights'][n] for n in TASKS})
    evaluation = exports.parent/'evaluation'
    evaluation.mkdir()
    (evaluation/'exploration.json').write_text(json.dumps(spec))
    reference = f'supply_paper_{SERIAL}.npz'
    shutil.copyfile(HERE/'paper.npz', field/reference)
    with np.load(field/reference, allow_pickle=False) as data:
        zones = {int(z): q.tolist() for z, q in zip(data['zones'], data['corners_px'], strict=True)}
        plane = dict(reference_stamp_ns=int(data['ts'][0]), normal=data['normal'].tolist(),
                     distance_mm=820.)
    view = dict(camera_name='d435i', camera_serial=SERIAL, preview_only=True,
                reference_name=reference, base_frame='base_link', optical_frame='d435i_color_optical_frame',
                printed_floor=plane, paper_zones_px=zones)
    (field/'supply_d435i.yaml').write_text(yaml.safe_dump(view))
    # A fictitious downward camera, 820 mm above an ideal flat plane.
    calibration = root/'synthetic_camera.json'
    calibration.write_text(json.dumps(dict(schema_version=1, base_frame='base_link',
        optical_frame='d435_color_optical_frame', base_to_optical=dict(
        translation=[-.1, -.3, .82], quaternion_xyzw=[1., 0., 0., 0.]))))
    cfg = yaml.safe_load((PROJECT/'inspection_demo/field_setup.example.yaml').read_text())
    cfg.update(calibration_file=str(calibration), d435i_offset_mm=[0, 0, 0],
               supply_xyz_mm=[0, -320, 0], supply_rpy_deg=[0, 0, 0])
    (field/'field_setup.yaml').write_text(yaml.safe_dump(cfg))
    shutil.copyfile(HERE/'synthetic.py', vision/'synthetic.py')
    shutil.copyfile(HERE/'pair_replay.py', vision/'pair_replay.py')
    link = root/'pc_link'
    link.mkdir()
    for name in ('auto_station', 'auto_supply', 'nero_feed', 'parcel_store', 'parcel_link',
                 'inspection_result', 'grid_adapter'):
        shutil.copyfile(PROJECT/'pc_link'/f'{name}.py', link/f'{name}.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Check geometry, mock G2, observations and pair state transitions')
    parser.add_argument('--gui-test', action='store_true', help='Run the optional offscreen PyQt5 tests')
    parser.add_argument('--preview', type=Path, help='Save a new PNG of synthetic grasp overlays (PyQt5)')
    args = parser.parse_args()
    if args.preview and (args.preview.suffix.lower() != '.png' or args.preview.exists()):
        parser.error('--preview requires a new .png file')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
               QT_QPA_PLATFORM='offscreen', YOLO_OFFLINE='true', PYTHONDONTWRITEBYTECODE='1')
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix='nero_demo_') as tmp:
        root = Path(tmp)
        prepare(root)
        def run(folder, *argv):
            subprocess.run([sys.executable, '-B', *argv], cwd=root/folder, env=env, check=True)
        preview = [str(args.preview.resolve())] if args.preview else []
        print('Offline simulation | synthetic RGB-D | no device commands', flush=True)
        run('rgbd_training', 'synthetic.py', *preview)
        if args.test:
            print('Offline geometry and simulated gripper tests', flush=True)
            run('inspection_demo', '-m', 'unittest', '-b', 'test_pick_geometry', 'test_pick_gripper')
            run('rgbd_training', '-m', 'unittest', '-b', 'test_grasp_preview',
                'test_field_sequence', 'test_pair_cycle', 'test_nero_auto', 'test_hover_camera.Observations')
        if args.gui_test:
            print('Offscreen operator window with a fake controller', flush=True)
            run('rgbd_training', '-m', 'unittest', '-b', 'test_pick_window', 'test_teach_keys',
                'test_load_chart', 'test_hover_camera.AlignmentWindow')


if __name__ == '__main__':
    main()
