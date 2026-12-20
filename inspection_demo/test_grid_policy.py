"""Offline tests for the D435 viewer. No ROS, camera or hardware required."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from grid_grasp import side_preview
from grid_policy import Batch, ID_OBSERVATION_NS, box_faces, confirmation_order, footprint, sample_id
from supply_grid import (CENTRES, CORNERS, ZONES, RESET_BUTTONS, Display, Layout, SAMPLES, TemporalDepth,
                         carry_display, clear_depth, face_summary, mask_locked, open_detections, review)


def occupied(key=None, zone=1, region=(10, 10, 60, 60), pose="upright_cuboid"):
    items = [] if key is None else [dict(model=key, xy_mm=[0., 0.], axis_base=[1., 0.], pose=pose)]
    return dict(zone=zone, region=region, status="occupied", items=items)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.batch = Batch(SAMPLES)

    def observe(self, ms, key=None, **kw):
        row = occupied(key, **kw)
        self.batch.assign([row], ms*1_000_000)
        return row

    def test_timed_id_needs_current_match_and_elapsed_observation(self):
        self.batch = Batch(SAMPLES, min_observation_ns=ID_OBSERVATION_NS)
        for t in (0, 100, 230, 400, 1099):
            row = self.observe(t, "B1" if t else None)
            self.assertEqual(row["status"], "pending")
        self.assertEqual(row["observed_ns"], 999_000_000)
        self.assertEqual(self.observe(1100)["status"], "pending")
        confirmed = self.observe(1200, "B1")
        self.assertEqual(confirmed["status"], "matched")
        self.assertEqual(self.observe(1300, "B3"), confirmed)
        self.batch.reset(1)
        self.assertEqual(self.observe(1400, "B1")["observed_ns"], 0)

    def test_timed_id_does_not_use_pauses_or_other_candidates(self):
        self.batch = Batch(SAMPLES, min_observation_ns=ID_OBSERVATION_NS)
        self.observe(100, "B1")
        self.observe(600, "B1")
        self.batch.pause()
        self.assertEqual(self.observe(2000, "B1")["observed_ns"], 500_000_000)
        self.assertEqual(self.observe(3000, "B1")["status"], "pending")
        self.assertEqual(self.observe(3200, "B3")["observed_ns"], 0)
        self.assertEqual(self.observe(3900, "B3")["status"], "pending")
        self.assertEqual(self.observe(4200, "B3")["confirmed_model"], "B3")

    def test_temporal_depth_preserves_holes_edges_and_reset(self):
        smoother = TemporalDepth()
        geom = SimpleNamespace(scale=np.ones((1, 4), np.float32), offset=0.)
        def push(mm, stamp):
            z = np.array([mm], np.float32)*.001
            return np.rint(smoother.apply(z, geom, stamp)*1000).astype(int)[0].tolist()
        first = [840, 840, 840, 0]
        second = [845, 820, 0, 773]
        self.assertEqual(push(first, 1), first)
        self.assertEqual(push(second, 2), [842, 820, 0, 773])
        self.assertEqual(push([847, 820, 845, 773], 3), [844, 820, 842, 773])
        self.assertEqual(push(first, 1_500_000_000), first)
        smoother.reset()
        self.assertEqual(push(second, 1_530_000_000), second)

    def test_face_evidence_is_distinct_from_projected_pair(self):
        row = occupied("B1")
        row.update(locked=True, grasp_preview={"visible": None, "pair_px": [[1, 2], [3, 4]]})
        self.assertIn("미확인", face_summary(row))
        row["items"][0]["face_support_px"] = {"top": 520, "side": 0}
        self.assertIn("옆면 0", face_summary(row))

    def test_single_flank_needs_yolo_and_keeps_tcp_unavailable(self):
        try:
            from grid_depth import facet_profile
        except ModuleNotFoundError as exc:
            if exc.name not in {"rclpy", "onnxruntime", "cv_bridge", "robot1"}:
                raise
            self.skipTest("Needs the camera Python environment")
        layout = SimpleNamespace(cam=np.zeros(3), rot=np.eye(3), z=800.)
        outline = dict(height_m=.052, length_m=.069, center_camera_m=np.array([.1, .2, .8]),
                       closing_axis_camera=np.array([1., 0., 0.]))
        prism = dict(valid=False, top_depth_height_m=.0505, flank_depth_drop_m=[-.005, .025],
                     top_mask=np.ones((3, 5)), side_mask=np.ones((2, 3)))
        self.assertIsNone(facet_profile(prism, layout, SAMPLES, "H"))
        prism["outline_candidate"] = outline
        self.assertIsNone(facet_profile(prism, layout, SAMPLES, "B"))
        item = facet_profile(prism, layout, SAMPLES, "H")
        self.assertEqual((item["model"], item["supported_flanks"]), ("H1", 1))
        self.assertNotIn("height_mm", item)
        batch = Batch(SAMPLES, min_observation_ns=ID_OBSERVATION_NS)
        for t in (100, 500, 1100):
            row = dict(occupied(), items=[item.copy()])
            self.assertEqual(batch.assign([row], t*1_000_000), [])
        self.assertEqual(row["status"], "estimated")
        preview = side_preview(item, {}, layout, np.eye(3))
        self.assertEqual(preview["status"], "estimate")
        self.assertNotIn("tip_midpoint_mm", preview)
        self.assertNotIn("hover_mm", preview)
        valid = dict(prism, **outline, valid=True, flank_depth_drop_m=[.022, .025])
        self.assertEqual(facet_profile(valid, layout, SAMPLES, "B")["supported_flanks"], 2)
        for bad in (dict(length_m=.080), dict(top_depth_height_m=.045), dict(height_m=np.nan)):
            self.assertIsNone(facet_profile(dict(valid, **bad), layout, SAMPLES, "H"))

    def test_frozen_display_keeps_retired_preferred_id(self):
        for t in (1, 2, 3):
            rows = [occupied("B1", n) for n in ZONES]
            self.batch.assign(rows, t)
        snapshot = dict(stamp_ns=4, depth_stamp_ns=None, zones=rows, retired_ids=["OBJ_004"])
        self.batch = Batch(SAMPLES)
        with patch("supply_grid.side_preview", return_value={}):
            carry_display(snapshot, SimpleNamespace(cfg={}), self.batch, np.eye(3))
        self.batch.reset(4)
        for t in (5, 6, 7):
            row = self.observe(t, "H1", zone=4, pose="lying_hexagonal_prism")
        self.assertEqual(row["object_id"], "OBJ_006")

    def test_three_separated_hits_freeze_entire_record(self):
        self.observe(100, "B1")
        self.observe(250)
        self.assertEqual(self.observe(500, "B1")["hits"], 2)
        self.observe(700)
        confirmed = self.observe(850, "B1")
        self.assertEqual(confirmed["status"], "matched")
        self.assertTrue(confirmed["locked"])
        for t in range(900, 4500, 200):
            self.assertEqual(self.observe(t), confirmed)
        saved = deepcopy(confirmed)
        confirmed["items"][0]["xy_mm"][0] = 500.
        again = self.observe(4600, "B3", region=(80, 80, 100, 100))
        self.assertEqual(again, saved)
        again["items"][0]["axis_base"][1] = 1.
        self.assertEqual(self.observe(4800, "B1"), saved)

    def test_three_seconds_no_recognition_and_recovery(self):
        for t in range(0, 3000, 100):
            self.assertEqual(self.observe(t)["status"], "pending")
        self.assertEqual(self.observe(2999)["status"], "pending")
        self.assertEqual(self.observe(3000)["status"], "unrecognized")
        self.assertEqual(self.observe(3100, "B3")["hits"], 1)
        self.observe(3200, "B3")
        self.assertEqual(self.observe(3300, "B3")["status"], "matched")

    def test_one_success_restarts_clock(self):
        for t in range(0, 3000, 200):
            self.observe(t)
        self.observe(2990, "B1")
        for t in range(3000, 5900, 200):
            self.assertEqual(self.observe(t)["status"], "pending")
        self.assertEqual(self.observe(5990)["status"], "unrecognized")
        self.assertEqual(self.observe(6000, "B1")["hits"], 1)

    def test_pause_duplicate_timestamp_and_gap(self):
        self.observe(100, "B1")
        self.assertEqual(self.observe(100, "B1")["status"], "blocked")
        self.assertEqual(self.observe(200, "B1")["hits"], 2)
        self.batch.assign([dict(zone=1, status="blocked")], 250_000_000)
        self.assertEqual(self.observe(500)["missing_s"], 0)
        self.assertEqual(self.observe(7000)["missing_s"], 0)
        self.batch.pause()
        self.assertEqual(self.observe(7100)["missing_s"], 0)

    def test_replacement_and_conflicting_model(self):
        self.observe(100, "B1")
        self.observe(200, "B1")
        self.assertEqual(self.observe(300, "B3")["hits"], 1)
        self.assertEqual(self.observe(400, "B3", region=(40, 40, 80, 80))["hits"], 1)
        self.batch.assign([dict(zone=1, status="empty")], 500_000_000)
        self.assertEqual(self.observe(600, "B3")["hits"], 1)

    def test_no_automatic_release_on_obstruction_or_removal(self):
        for ms in (100, 200, 300):
            saved = self.observe(ms, "B1")
        self.batch.pause()
        for i, status in enumerate(["blocked", "empty", "multiple", "board", "station"]):
            row = dict(zone=1, status=status)
            self.assertEqual(self.batch.assign([row], (300+100*i)*1_000_000), [1])
            self.assertEqual(row, saved)

    def test_order_and_duplicate_types(self):
        for t in (100, 200, 300, 400):
            rows = [occupied("B1", 4), occupied("C4" if t > 100 else None, 1, pose="upright_cylinder"),
                    occupied("B1", 3)]
            order = self.batch.assign(rows, t*1_000_000)
        self.assertEqual(order, [3, 4, 1])
        self.assertEqual(len({row["object_id"] for row in rows}), 3)
        rows = [occupied(None, 4), occupied("C4", 1), occupied("B1", 3)]
        self.assertEqual(self.batch.assign(rows, 500_000_000), [3, 4, 1])

    def test_reset_one_and_new_test_batch(self):
        for t in (1, 2, 3):
            rows = [occupied("B1", n) for n in range(1, 5)]
            self.batch.assign(rows, t)
        other = deepcopy(rows[1:])
        self.batch.reset(1)
        for t in (4, 5, 6):
            rows = [occupied("B1", n) for n in range(1, 5)]
            order = self.batch.assign(rows, t)
            self.assertEqual(rows[1:], other)
            self.assertEqual(rows[0]["hits"], t-3)
        self.assertEqual(order, [2, 3, 4, 1])
        self.assertEqual(rows[0]["object_id"], "OBJ_008")
        self.batch.reset()
        self.assertFalse(self.batch.locked)
        for t in (7, 8, 9):
            first = self.observe(t, "B1")
        self.assertEqual(first["object_id"], "OBJ_001")

    def test_only_successful_transfer_of_current_lock_releases_it(self):
        for t in (1, 2, 3):
            first = self.observe(t, "B1")
        token = first["confirmed_ns"]
        ok = dict(object_id="OBJ_001", outcome=1, OUTCOME_PLACED=1, placed=True, arm_clear=True)
        for diff in [{"outcome": 3}, {"object_id": "OBJ_003"}, {"placed": False}, {"arm_clear": False}]:
            self.assertFalse(self.batch.transfer_complete(1, token, SimpleNamespace(**{**ok, **diff})))
        done = SimpleNamespace(**ok)
        self.assertTrue(self.batch.transfer_complete(1, token, done))
        self.assertFalse(self.batch.transfer_complete(1, token, done))
        self.batch.reset()
        for t in (4, 5, 6):
            self.observe(t, "B1")
        self.assertFalse(self.batch.transfer_complete(1, token, done))
        self.assertEqual(self.observe(7)["object_id"], "OBJ_001")

    def test_cylinder_and_missing_grasp_direction(self):
        for t in range(1, 5):
            row = occupied("C4", pose=None)
            row["items"][0].pop("axis_base")
            self.batch.assign([row], t)
        self.assertFalse(self.batch.locked)
        for t in (5, 6, 7):
            row = self.observe(t, "C4", pose=None)
        self.assertEqual(row["object_id"], "OBJ_003")

    def test_reset_clicks_must_start_and_end_on_same_button(self):
        display = Display.__new__(Display)
        display.resets = []
        for n, (a, b, c, d) in RESET_BUTTONS.items():
            display.mouse(cv2.EVENT_LBUTTONDOWN, a+1, b+1, 0, None)
            display.mouse(cv2.EVENT_LBUTTONUP, c-1, d-1, 0, None)
        display.mouse(cv2.EVENT_LBUTTONDOWN, 1300, 70, 0, None)
        display.mouse(cv2.EVENT_LBUTTONUP, 1300, 165, 0, None)
        self.assertEqual(display.resets, [0, 2, 4])

    def test_partial_lock_masks_input_keeps_live_view_and_other_depth(self):
        layout = SimpleNamespace(project=lambda xy, k: xy+[90, 555], clearance=np.ones(2), paper=None,
                                 bounds={n: xy+CORNERS for n, xy in zip(ZONES, CENTRES)})
        image = np.full((360, 360, 3), [150, 170, 20], np.uint8)
        z = np.ones(image.shape[:2], np.float32)
        k = np.eye(3)
        for t in (1, 2, 3):
            first = occupied("B1", zone=2, region=(227, 97, 273, 130))
            first["items"][0]["box"] = [220, 95, 270, 135]
            self.batch.assign([first], t)
        color, depth = mask_locked(layout, self.batch.locked, image, z, k)
        self.assertEqual(depth[115, 250], 0)
        self.assertEqual(depth[115, 272], 0)
        self.assertEqual(depth[115, 210], 1)  # mat beside the locked box
        self.assertTrue(np.all(color[115, 210] == 114))
        self.assertEqual(depth[90, 90], 1)
        cover = ("B", .94, [195, 60, 305, 170], None)
        target = ("C", .94, [60, 60, 120, 120], None)
        removed = ("B", .94, [220, 240, 280, 290], None)
        found = open_detections([cover, target, removed], layout, self.batch.locked, k)
        self.assertEqual(found, [target])
        self.assertTrue(np.all(color[115, 250] == 114))
        self.assertEqual(z[115, 250], 1)
        self.assertFalse(np.all(image[115, 250] == 114))
        tracks = [SimpleNamespace(box=np.r_[pt-10, pt+10]) for pt in layout.project(CENTRES, k)]
        h = SimpleNamespace(tracks=tracks.copy(), parts=tracks.copy())
        clear_depth(h, layout, k, 2)
        self.assertEqual([len(h.parts), len(h.tracks)], [1, 1])
        report = dict(stamp_ns=4, depth_stamp_ns=4, objects=[])
        with patch("supply_grid.footprint", return_value=("empty", None)) as measure:
            result = review(layout, self.batch, image, k, report, z)
            self.assertEqual(measure.call_count, 1)
            self.assertEqual([r["zone"] for r in result["zones"]], [2, 4])
            self.assertEqual(result["zones"][0], first)
        clear_depth(h, layout, k)
        self.assertFalse(h.parts or h.tracks)

    def test_visible_depth_without_yolo_and_missing_depth(self):
        green = np.ones((80, 80), np.uint8)
        z = np.zeros_like(green, dtype=float)
        corners = np.array([[0., 0.], [79., 0.], [79., 79.], [0., 79.]])
        self.assertEqual(footprint(green, z, corners)[0], "empty")
        z[20:60, 20:60] = 71.
        self.assertEqual(footprint(green, z, corners)[0], "occupied")
        z[:, :] = np.nan
        self.assertEqual(footprint(green, z, corners)[0], "blocked")

    def test_white_profile_locks_id_but_never_queues_a_grasp(self):
        for t in range(1, 4):
            white, direct = occupied("B3"), occupied("B1", zone=2)
            white["items"][0].update(method="white_profile", dims_mm=[55., 57.],
                                      nominal_height_mm=71)
            order = self.batch.assign([white, direct], t)
        self.assertEqual(confirmation_order([white, direct]), [1, 2])
        self.assertEqual(order, [2])
        self.assertEqual(white["status"], "estimated")
        self.assertEqual(white, self.observe(10))
        self.assertNotIn("height_mm", white["items"][0])

    def test_white_contours_in_camera_environment(self):
        try:
            from grid_depth import white_profile
        except ModuleNotFoundError as exc:
            if exc.name not in {"rclpy", "onnxruntime", "cv_bridge", "robot1"}:
                raise
            self.skipTest("Run in the D435 container for RGB-D geometry dependencies")
        layout = Layout.__new__(Layout)
        layout.cam, layout.z = np.array([0., 0., 833.]), 0.
        layout.rot = np.diag([1., -1., -1.])
        k = np.array([[609., 0., 100.], [0., 609., 100.], [0., 0., 1.]])
        y, x = np.ogrid[:200, :200]
        for key, w, h, z in [("B3", 44, 45, 71), ("C4", 62, 62, 45), ("H1", 55, 46, 24)]:
            with self.subTest(model=key):
                mask = ((np.abs(y-100) <= (h-1)/2) & (np.abs(x-100) <= (w-1)/2)).astype(np.uint8)
                if key == "C4":
                    mask = ((y-100)**2 + (x-100)**2 <= 31**2).astype(np.uint8)
                image = np.full((200, 200, 3), [130, 120, 20], np.uint8)
                image[mask > 0] = 185 if key == "H1" else 236
                depth = mask.astype(float)*z
                if key == "H1":
                    image[(mask > 0) & (np.abs(y-100) <= 11)] = 245
                else:
                    depth[90:110, 90:110] = 10.
                estimate = white_profile(key[0], mask, image, depth, mask, layout, k, SAMPLES)
                self.assertEqual(estimate["model"], key)
                self.assertNotIn("height_mm", estimate)
                if key == "H1":
                    self.assertEqual(estimate["nominal_height_mm"], 51)
                    self.assertEqual(estimate["pose"], "lying_hexagonal_prism")
                for missing in (np.zeros_like(depth), np.full_like(depth, np.nan)):
                    self.assertIsNone(white_profile(key[0], mask, image, missing, mask, layout, k, SAMPLES))
                image[mask > 0] = 30
                self.assertIsNone(white_profile(key[0], mask, image, depth, mask, layout, k, SAMPLES))

    def test_white_silhouette_rejects_missing_depth_edges_and_extra_parts(self):
        green = np.ones((100, 100), np.uint8)
        corners = np.array([[0, 0], [99, 0], [99, 99], [0, 99]])
        outline = np.array([[18, 18], [58, 18], [58, 58], [18, 58]])
        z = np.zeros_like(green, dtype=float)
        self.assertEqual(footprint(green, z, corners, outline)[0], "blocked")
        z[20:50, :50] = 60.
        self.assertEqual(footprint(green, z, corners)[0], "blocked")
        self.assertEqual(footprint(green, z, corners, outline)[0], "occupied")
        self.assertEqual(footprint(green, z, corners, outline-[18, 0])[0], "blocked")
        z[70:90, 70:90] = 45.
        self.assertEqual(footprint(green, z, corners, outline)[0], "blocked")
        z[:] = np.nan
        self.assertEqual(footprint(green, z, corners, outline)[0], "blocked")

    def test_box_dimensions_follow_support_face(self):
        self.assertEqual(box_faces((44, 70, 40)), ((44, 70, 40), (40, 70, 44), (40, 44, 70)))
        self.assertEqual(len(box_faces((66, 66, 70))), 2)
        for dims, expected in [([40.7, 72., 44.2], "B1"), ([44., 70., 40.], "B1"),
                               ([55., 71., 57.], "B3"), ([59., 70., 51.], None),
                               ([40., 70., 28.], None)]:
            obj = dict(width_mm=dims[0], length_mm=dims[1], height_mm=dims[2],
                       pose_kind="lying_cuboid", metric_valid=True, height_valid=True)
            obj["class"] = "B"
            self.assertEqual(sample_id(obj, dims, SAMPLES), expected)
            self.assertEqual(obj["pose_kind"], "lying_cuboid")
            self.assertEqual(obj["height_mm"], dims[2])

    def test_two_lying_boxes_have_distinct_ids_no_upright_plans(self):
        for t, h in enumerate([44, 40, 40, 40], 1):
            direct, white = [occupied("B1", i, pose="lying_cuboid") for i in (1, 4)]
            white["items"][0].update(method="white_profile", nominal_height_mm=h)
            self.assertFalse(self.batch.assign([direct, white], t))
            if t == 3:
                self.assertEqual(white["hits"], 2)
        self.assertEqual(confirmation_order([white, direct]), [1, 4])
        self.assertEqual((direct["status"], white["status"]), ("measured_only", "estimated"))
        self.assertNotEqual(direct["object_id"], white["object_id"])

    def test_big_box_reference_is_71(self):
        self.assertEqual(SAMPLES["B3"][1], (55, 57, 71))
        obj = {"class": "B", "width_mm": 55., "length_mm": 57., "height_mm": 71.,
               "metric_valid": True, "height_valid": True}
        self.assertEqual(sample_id(obj, [55., 57., 71.], SAMPLES), "B3")
        obj["height_mm"] = 76.
        self.assertIsNone(sample_id(obj, [55., 57., 76.], SAMPLES))


if __name__ == "__main__":
    unittest.main()
