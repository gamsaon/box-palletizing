"""Order confirmed parts by recognition time, then plan entry and retreat offline."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Thread

import numpy as np
import rclpy
import yaml
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from field_pick import NoPath, collision, workspace_objects
from field_runtime import CONFIG, MAX_STROKE, frame_pose
from grid_policy import planning_order
from shape_hover import PrismTarget
from side_entry import G2_BODY_FACE_MM, JOINTS, SideEntry
from slot_pick import Item, endpoint
from supply_grid import CENTRES, CORNERS, HALF_SIDE, ZONES, Layout, SAMPLES, station, station_clearance
from test_cycle import SyntheticCell


def placements(snapshot, *, frozen=False):
    if snapshot is None:
        for key, centre in zip(("B3", "C4"), CENTRES):
            yield SAMPLES[key][0], key, centre, np.array([1., 0., 0.])
        return
    rows = snapshot["zones"]
    if tuple(r["zone"] for r in rows) != ZONES:
        raise ValueError('Need both active zones')
    if frozen:
        # A hypothetical layout only. Its two measurements may have different
        # timestamps, and we have no evidence about the rest of the live scene.
        if (snapshot["depth_stamp_ns"] is not None or snapshot["outside"] is not None
                or not all(r.get("locked") and r["grasp_preview"]["preview_only"] is True
                           and r["status"] in ("matched", "estimated", "measured_only")
                           and len(r["items"]) == 1 and r["object_id"] == r["items"][0]["object_id"]
                           for r in rows) or len({r["object_id"] for r in rows}) != len(ZONES)):
            raise ValueError("Need two distinct frozen display records")
    else:
        if snapshot["outside"] or snapshot["stamp_ns"] != snapshot["depth_stamp_ns"]:
            raise ValueError('Need one synchronized two-zone observation')
        if any(row["status"] not in ("matched", "empty", "pending", "held", "unrecognized") for row in rows):
            raise ValueError('Check visibility, mat and occupancy before planning')
    seen = set()
    for number in planning_order(rows):
        idx = ZONES.index(number)
        row = rows[idx]
        if len(row["items"]) != 1:
            raise ValueError('Each selected square needs one current object')
        obj = row["items"][0]
        key = obj["model"]
        name = obj["object_id"]
        if frozen:
            supported = {"B1": "upright_cuboid", "B3": "upright_cuboid",
                         "H1": "lying_hexagonal_prism", "C4": "upright_cylinder"}
            if (row["grasp_preview"]["status"] != "depth" or obj.get("extended")
                    or obj["method"] in ("white_profile", "surface_model")
                    or key not in supported or obj["pose"] != supported[key]):
                raise ValueError('Unverified pose in depth-only test set')
        xy = np.array(obj["xy_mm"], dtype=float)
        axis = np.array(obj["axis_base"], dtype=float)
        if (key not in SAMPLES or name in seen or row.get("object_id", name) != name or
                (key == "H1" and obj["pose"] != "lying_hexagonal_prism") or
                xy.shape != (2,) or axis.shape != (2,) or not np.isfinite([xy, axis]).all() or
                not np.isclose(np.linalg.norm(axis), 1.) or
                np.any(np.abs(xy - CENTRES[idx]) > HALF_SIDE)):
            raise ValueError('Unexpected sample, orientation or centre')
        seen.add(name)
        yield name, key, xy, np.r_[axis/np.linalg.norm(axis), 0.]


def scene(cfg, snapshot, *, frozen=False):
    world = workspace_objects(cfg)
    pivot, radius, _ = station(cfg)
    bench = next(obj for obj in world if obj.id == 'field_bench')
    position = bench.primitive_poses[0].position
    np.testing.assert_allclose(pivot, [position.x*1000, position.y*1000], atol=1.e-5)
    np.testing.assert_allclose(radius, bench.primitives[0].dimensions[1]*1000)
    clearance = station_clearance(CENTRES, pivot, radius)
    assert min(clearance) > 0
    # Test the nominal installation as well as the live board checks in the viewer.
    mat = frame_pose(cfg, 'supply')
    local = (CENTRES[:, None, :] + CORNERS - mat[:2, 3]*1000) @ mat[:2, :2]
    assert np.all(np.abs(local) < np.array(cfg['supply_size_mm'])/2)
    print('Base radii mm', np.round(np.linalg.norm(CENTRES, axis=1), 1),
          'station edge to boxes mm', np.round(clearance, 1))
    targets = []
    parts = list(placements(snapshot, frozen=frozen))
    previews = {r["object_id"]: r["grasp_preview"] for r in snapshot["zones"]} if frozen else {}
    if snapshot:
        # Never route through an unresolved object. Reserve its square up to
        # the camera, including any nominal overhang beyond the placement box.
        layout = Layout(cfg)
        for row, (x, y) in zip(snapshot["zones"], CENTRES):
            if row["status"] in ("pending", "held", "unrecognized", "estimated", "measured_only"):
                lo, hi = np.array([x, y])-HALF_SIDE, np.array([x, y])+HALF_SIDE
                if frozen:
                    item = row["items"][0]
                    size = np.array(SAMPLES[item["model"]][1], dtype=float)
                    if item["model"].startswith("H"):
                        size[0] *= 2/np.sqrt(3)  # full diagonal, not flat-to-flat
                    radius = np.linalg.norm(size)/2
                    xy = np.asarray(item["xy_mm"])
                    lo, hi = np.minimum(lo, xy-radius), np.maximum(hi, xy+radius)
                column = np.eye(4)
                column[:3, 3] = [*((lo+hi)/2000), (layout.cam[2]+layout.z)/2000]
                size = [*((hi-lo)/1000), (layout.cam[2]-layout.z)/1000]
                world.append(collision(f'reserved_{row["zone"]}', SolidPrimitive.BOX, size, column))
                print('Reserved zone', row["zone"], row["status"])
    for name, key, (x, y), closing in parts:
        _, dims = SAMPLES[key]
        if key.startswith('H'):
            h, length = dims
            w = h*2/np.sqrt(3)
        elif key.startswith('C'):
            w, h = dims
            length = w
        else:
            w, length, h = dims
        # Use the operator's dimensions and the observed XY and closing axis.
        # The default centre test places the long edge along base Y.
        z = cfg['supply_xyz_mm'][2]
        target = PrismTarget(np.array([x, y, z+h/2]), np.array([0., 0., 1.]),
                             closing, h, w, length)
        obj = Item(key[0], key, target)
        center, high, _ = target.poses(np.eye(3), np.zeros(3), cfg['hover_above_top_mm'], None)
        world.append(obj.solid(name, center))
        # Match the side_entry calculation, including its clearance for short parts.
        band, minimum = cfg['tip_contact_to_end_mm'], cfg['tip_above_support_mm']
        reach = cfg['tcp_z_mm'] - G2_BODY_FACE_MM
        recess = max(h/2, band+minimum, h+band+minimum-reach)
        assert recess < h
        low = center.copy()
        low[2, 3] = (z + recess - band)/1000
        if frozen:
            g = previews[name]
            np.testing.assert_array_equal(np.round(low[:3, 3]*1000, 2), g["tip_midpoint_mm"])
            np.testing.assert_array_equal(np.round(high[:3, 3]*1000, 2), g["hover_mm"])
            np.testing.assert_equal(round(w, 2), g["span_mm"])
            axis_deg = round(np.degrees(np.arctan2(closing[1], closing[0])) % 180, 2) % 180
            np.testing.assert_equal(axis_deg, g["closing_deg"])
        targets.append((name, obj, high, low))
    return world, targets


def run(cfg, peer, snapshot, *, frozen=False):
    mission = SideEntry(cfg, 'object', 'offline')
    try:
        if not mission.plan.wait_for_service(timeout_sec=25.):
            raise RuntimeError('Offline MoveIt unavailable')
        mission.verify_model()
        world, targets = scene(cfg, snapshot, frozen=frozen)
        mission.apply(world)
        start = RobotState(joint_state=JointState(name=list(JOINTS),
                           position=[*peer.q.tolist(), MAX_STROKE/2, MAX_STROKE/2]))
        if not mission.call(mission.valid, GetStateValidity.Request(robot_state=start)).valid:
            raise RuntimeError('camera_ready collides in this scene')
        gap = MAX_STROKE + cfg['jaw_zero_gap_mm']/1000
        feasible = []
        for name, obj, high, low in targets:
            try:
                goals, paths, checks, width = mission.route_side(start, high, low, obj, gap)
                below = endpoint(start, paths[-1][0])
                retreat = mission.plan_pose(goals[0], True, state=below, publish=False)
                checks += mission.check_path(below, retreat, goals[0], goals[-1])
            except NoPath as error:
                print('SKIP', name, 'no verified entry and retreat', error)
                continue
            feasible.append(name)
            print('PASS', name, 'TCP mm', np.round(low[:3, 3]*1000, 2),
                  'closing XY', np.round(goals[-1][:2, 0], 3),
                  'width', round(width, 2), 'states', checks)
        assert not (peer.commands or peer.writes or peer.reserved)
        print('Verified sequence candidates', feasible, 'first', feasible[0] if feasible else 'WAIT')
        if snapshot is None and len(feasible) != len(ZONES):
            raise RuntimeError('Check paths to both active centres')
        print('Checked from camera_ready with open jaws, no actuation')
    finally:
        mission.destroy_node()


def main():
    if os.environ.get('ROS_DOMAIN_ID') != '119' or set(os.listdir('/sys/class/net')) != {'lo'}:
        raise RuntimeError('Only run through run_field.sh test-supply-grid with network disabled')
    cfg = yaml.safe_load(CONFIG.read_text())
    if sys.argv[1:] not in ([], ['--observed'], ['--frozen-grid']):
        raise ValueError('Use --observed or --frozen-grid with one JSON record on standard input')
    frozen = '--frozen-grid' in sys.argv
    if frozen:
        print("OFFLINE frozen-grid reconstruction. No live occupancy or motion approval.")
    snapshot = json.load(sys.stdin) if sys.argv[1:] else None
    if sys.argv[1:] and not snapshot:
        raise ValueError('Missing observation')
    print("Testing sample", snapshot['stamp_ns'] if snapshot else "nominal centres")
    rclpy.init(args=[])
    peer = SyntheticCell(cfg)
    peer.q = np.deg2rad(cfg['camera_ready_deg'])
    peer.goal = peer.q.copy()
    peer.stroke = MAX_STROKE
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(peer)
    thread = Thread(target=executor.spin, daemon=True)
    thread.start()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp)/'moveit.log'
        entry = ('import field_runtime as f,yaml; '
                 'f.start_moveit(yaml.safe_load(f.CONFIG.read_text()), False, plan_only=True)')
        with log.open('w') as stream:
            moveit = subprocess.Popen([sys.executable, '-u', '-c', entry], stdout=stream,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        try:
            run(cfg, peer, snapshot, frozen=frozen)
        except BaseException:
            print('\n'.join(log.read_text(errors='replace').splitlines()[-10:]))
            raise
        finally:
            if moveit.poll() is None:
                os.killpg(moveit.pid, signal.SIGINT)
                try:
                    moveit.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(moveit.pid, signal.SIGKILL)
                    moveit.wait()
            executor.shutdown()
            thread.join(timeout=1.)
            peer.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
