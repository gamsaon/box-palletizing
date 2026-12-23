"""Synthetic RGB-D and fake transports. Never start ROS, Docker or a motor."""
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from synthetic import render
from local_vision import preview_pair
import hover_camera as host
from hover_target import propose

gp = host.gp


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gp.core.torch.set_num_threads(2)
        cls.net = gp.Estimator('cpu')
        cls.floor = host.PrintedFloor(yaml.safe_load(host.PROFILE.read_text()))
        cls.cfg = yaml.safe_load((gp.FIELD/'field_setup.yaml').read_text())
        scene = [(2, 'box2', 17, 'upright', False), (4, 'cyl3', 0, 'upright', False)]
        cls.video = render(scene, seed=0)
        cls.matches = cls.net.estimate(cls.video)

    def lock(self, z):
        return host.lock_sheet(self.video, self.matches[z], self.floor, self.net.transform,
                               source='isolated')

    def test_empty_sheet_needs_pattern_and_continuous_depth(self):
        clear = render([], seed=1)
        reading = preview_pair(clear, self.net)
        self.assertEqual(reading.empty, {2, 4})
        # Hold the classifier output fixed to isolate the empty-floor check.
        model = Mock()
        model.estimate.return_value = reading.rows
        t, bgr, depth = clear[5]
        clear[5] = t, bgr, np.zeros_like(depth)
        missing = preview_pair(clear, model)
        self.assertFalse(missing.empty)
        self.assertEqual(set(missing.reasons), {2, 4})
        clear[5] = t, bgr, depth
        with patch.object(host.PrintedFloor, 'present', return_value=False):
            self.assertFalse(preview_pair(clear, model).empty)
        with self.assertRaises(ValueError):
            preview_pair(clear[:-1], model)

    def test_pair_preview_isolated(self):
        reading = preview_pair(self.video, self.net)
        self.assertFalse(reading.empty or reading.reasons)
        self.assertEqual(set(reading.observations), {2, 4})
        for z, obs in reading.observations.items():
            self.assertEqual(obs['source'], 'isolated')
            self.assertEqual(reading.key(z)[0], self.matches[z]['code'])

    def test_both_sheets(self):
        # Shift the fictitious camera by a known vector, applied exactly once.
        shift = np.array([3., -4., 0.])
        reference = dict(self.cfg, d435i_offset_mm=shift.tolist())
        for z in gp.ZONES:
            with self.subTest(zone=z):
                track, obs = self.lock(z)
                self.assertEqual(track.last, obs['stamp_ns'])
                self.assertEqual(obs['source'], 'isolated')
                self.assertFalse({'tcp_mm', 'base_center_mm', 'motion_allowed'} & obs.keys())
                for center in (False, True):
                    goal = propose(json.loads(json.dumps(obs)), reference, center_only=center)
                    # Resolve the current optical centre in two independent
                    # ways and require exactly one application of the offset.
                    current = propose(obs, self.cfg, center_only=center)
                    np.testing.assert_allclose(current.center_mm, goal.center_mm - shift, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(current.center_mm, self.net.transform.point(obs['optical_mm']),
                                               rtol=0, atol=1e-9)
                    self.assertEqual(goal.zone, z)
                    self.assertAlmostEqual(goal.xyz_mm[2]-goal.top_mm, 100., delta=.051)
                    np.testing.assert_array_equal(goal.pose()[:3, 2], [0., 0., -1.])

    def test_preview_cannot_grant_authority(self):
        for changes in (dict(axis_ambiguous=True), dict(frames=14), dict(motion_allowed=True),
                        dict(preview_only=False), dict(status='empty'),
                        dict(status='review', notes=['uncertain'])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                host.observation(dict(self.matches[2], **changes), self.net.transform, source='isolated')

    def test_missing_sheet_and_blank(self):
        blank = render([], seed=1)
        for z, row in self.net.estimate(blank).items():
            with self.assertRaisesRegex(ValueError, '빈칸'):
                host.lock_sheet(blank, row, self.floor, self.net.transform, source='isolated')
        with patch.object(self.floor, 'present', return_value=False), self.assertRaisesRegex(ValueError, '무늬판'):
            self.lock(4)

    def test_watch_preserves_intermediate_loss(self):
        for z in gp.ZONES:
            track, _ = self.lock(z)
            t, b, d = self.video[-1]
            stream = SimpleNamespace(latest=deque([(t, b, d)], maxlen=gp.BURST+1))
            with tempfile.TemporaryDirectory() as tmp, patch.object(host.time, 'time_ns', return_value=t+300_000_000):
                watcher = host.Watch(stream, track, self.floor, Path(tmp))
                stream.latest.append((t+50_000_000, b, d))
                self.assertEqual(watcher.catch_up(), '')
                watcher.write('')
                msg = json.loads((Path(tmp)/'watch.json').read_text())
                self.assertEqual((msg['start'], msg['last'], msg['zone']), (t, t+50_000_000, z))
                # A lost frame between two clean images must revoke the observation.
                stream.latest.extend([(t+100_000_000, b, np.zeros_like(d)), (t+150_000_000, b, d)])
                self.assertTrue(watcher.catch_up())
                self.assertIsNone(track.item)
                self.assertTrue(watcher.catch_up())

    def test_interrupted_or_overwritten_watch(self):
        t, b, d = self.video[-1]
        for frames in ([], [(t+10, b, d)], [(t, b, d), (t+gp.PAIR_GAP_NS+1, b, d)]):
            track, _ = self.lock(4)
            with patch.object(host.time, 'time_ns', return_value=t+gp.PAIR_GAP_NS+5):
                self.assertTrue(host.Watch(SimpleNamespace(latest=deque(frames)), track,
                                           self.floor, None).catch_up())

    def test_session_uses_only_selection_and_never_powers_on(self):
        # Replace the camera transport and the robot process, including the
        # status probe. Neither ROS nor a child process can run in this test.
        raw = self.video
        end = raw[-1][0]
        rows = self.net.estimate(raw)
        peer = Mock()
        fake = {'capture': SimpleNamespace(Stream=Mock, rclpy=peer),
                'rclpy.signals': SimpleNamespace(SignalHandlerOptions=Mock())}
        received = []

        def burst(stream):
            stream.latest.append(raw[-1])
            return raw

        def call(argv):
            exe, mode, session, *args = argv
            self.assertEqual((exe, mode), (gp.FIELD/'run_field.sh', 'camera-hover'))
            here = Path(session)
            obs = json.loads((here/'camera.json').read_text())
            state = json.loads((here/'watch.json').read_text())
            self.assertEqual(state['reason'], '')
            self.assertEqual((obs['zone'], state['zone']), (2, 2))
            self.assertEqual((obs['stamp_ns'], state['last']), (end, end))
            self.assertNotIn('tcp_mm', obs)
            received.append((here, args))
            return 0

        net = SimpleNamespace(transform=self.net.transform, estimate=lambda _: rows)
        with (patch.dict(sys.modules, fake), patch.object(host, 'check_camera'),
              patch.object(host, 'capture', side_effect=burst), patch.object(gp, 'Estimator', return_value=net),
              patch.object(host.sys.stdin, 'isatty', return_value=True),
              patch.object(host.sys.stdout, 'isatty', return_value=True),
              patch.object(host.time, 'time_ns', return_value=end+10_000_000),
              patch.object(host, 'read_zone', return_value=2) as pick,
              patch.object(host.subprocess, 'call', side_effect=call) as start,
              patch.object(host.subprocess, 'run') as status):
            args = SimpleNamespace(check=True, execute=False, center_only=False)
            self.assertEqual(host.run(args), 0)
            pick.assert_not_called()
            start.assert_not_called()
            args.check = False
            self.assertEqual(host.run(args), 0)
            status.assert_not_called()
            self.assertEqual(received[-1][1], ['plan'])
            args.execute = True
            args.center_only = True
            status.return_value = SimpleNamespace(returncode=1, stdout='BLOCK')
            with self.assertRaisesRegex(RuntimeError, '기동'):
                host.run(args)
            self.assertEqual(start.call_count, 1)
            status.return_value = SimpleNamespace(returncode=0, stdout='OK NERO 7/7 · G2 ON · test')
            self.assertEqual(host.run(args), 0)
            self.assertEqual(received[-1][1], ['execute', '--center-only'])
            rows[2] = dict(rows[2], status='empty')
            with self.assertRaisesRegex(RuntimeError, '다른 칸'):
                host.run(args)
            self.assertEqual(start.call_count, 2)
            self.assertTrue(all(not d.exists() for d, _ in received))
            for request in status.call_args_list:
                self.assertEqual(request.args[0], [gp.FIELD/'start_nero.sh', '--status'])

    def test_terminal_selects_only_2_or_4(self):
        with patch('termios.tcflush'), patch.object(sys.stdin, 'fileno', return_value=0):
            for k in ('2', '4', '1', '3', '', '2 4', 'HOVER'):
                with patch('builtins.input', return_value=k):
                    if k in ('2', '4'):
                        self.assertEqual(host.read_zone(), int(k))
                    else:
                        with self.assertRaises(ValueError):
                            host.read_zone()


class AlignmentWindow(unittest.TestCase):
    """Exercise the actual Qt slots and pipe using a disposable fake receiver."""
    @classmethod
    def setUpClass(cls):
        import os
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import moveit_window as ui
        cls.ui = ui
        cls.app = ui.W.QApplication.instance() or ui.W.QApplication(['alignment_test'])
        cls.net = gp.Estimator('cpu')
        cls.cfg = yaml.safe_load((gp.FIELD/'field_setup.yaml').read_text())
        cls.cfg["home_deg"] = [0.0] * 7  # Only the fake receiver reads this test goal.
        raw = render([(4, 'cyl3', 0, 'upright', False)], seed=0)
        cls.video = raw
        cls.row = cls.net.estimate(raw, zones=(4,))[4]
        cls.floor = host.PrintedFloor(yaml.safe_load(host.PROFILE.read_text()))

    def wait_for(self, test):
        import time
        end = time.monotonic()+3
        while not test() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(test(), self.win.log.toPlainText())

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        (d/'field_setup.yaml').write_text(yaml.safe_dump(self.cfg))
        self.log = d/'steps'
        self.script = d/'run_field.sh'
        self.probe = patch.object(self.ui, 'probe', return_value=(False, 'BLOCK'))
        self.probe.start()
        self.addCleanup(self.probe.stop)
        self.field = patch.object(gp, 'FIELD', d)
        self.field.start()
        self.addCleanup(self.field.stop)
        self.tf = Mock()
        self.stream = SimpleNamespace(latest=deque(), error='no fake frames')
        self.win = self.ui.Window(self.stream, self.tf, self.net, self.cfg)
        self.addCleanup(self.win.close)
        self.wait_for(lambda: self.win.checkup is None)
        self.win.cards[4].click()
        self.assertFalse(self.win.go.isEnabled())
        self.assertFalse(self.win.save.isEnabled())
        self.win.timer.stop()

    def launch(self, ready, bad=False, *, home=False):
        # The GUI expects a live stream marker. Both the stream and receiver are fakes.
        track, obs = host.lock_sheet(self.video, self.row, self.floor, self.net.transform, source='live')
        target = propose(obs, self.cfg, center_only=True)
        signature = target.signature if not bad else 'CENTER 2 0 0 0'
        self.script.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
def entry(text):
    with Path({str(self.log)!r}).open('a') as log:
        print(text, file=log)
def ask(event, signature):
    req = dict(event=event, token='0'*32, signature=signature)
    print('NERO_GUI '+json.dumps(req),flush=True)
    line = sys.stdin.readline()
    if not line:
        entry('closed')
        sys.exit(1)
    assert json.loads(line) == req
    entry(event)
if sys.argv[1] == 'home-gui':
    assert len(sys.argv) == 2
    entry('plan')
    ask('home', {('wrong' if bad else 'HOME '+json.dumps(self.cfg['home_deg'], separators=(',', ':')))!r})
    print('NERO_GUI '+json.dumps(dict(event='started')),flush=True)
    sys.exit(0)
entry(sys.argv[3])
if sys.argv[3] == 'gui':
    ask('execute', {signature!r})
    print('NERO_GUI '+json.dumps(dict(event='started')),flush=True)
    ask('save', '')
""")
        self.script.chmod(0o700)
        if home:
            with patch.object(self.ui, 'probe', return_value=(ready, 'mock')):
                self.win.home.click()
                self.wait_for(lambda: self.win.task.done())
                self.win.tick()
            return
        with patch.object(self.ui, 'Watch') as fake:
            watcher = fake.return_value.__enter__.return_value
            watcher.stop_reason = ''
            self.win.launch((ready, 'test'), self.row, self.video[-1][1], track, target)

    def test_home_separate_from_sheet(self):
        self.launch(True, home=True)
        self.wait_for(lambda: self.win.phase == 'review')
        self.assertEqual(self.win.go.text(), '홈으로 이동')
        self.assertFalse(self.win.go.isEnabled() or self.win.save.isEnabled() or self.win.plan.isEnabled())
        self.assertEqual(self.log.read_text().splitlines(), ['plan'])
        self.win.approve.click()
        self.win.go.click()
        self.win.execute()
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['plan', 'home'])
        self.assertFalse(self.win.homing or self.win.approve.isChecked())
        self.assertIn('홈 도착', self.win.note.text())

    def test_home_reject_other_goal(self):
        self.launch(True, bad=True, home=True)
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['plan', 'closed'])

    def test_home_cannot_start_motors(self):
        self.launch(False, home=True)
        self.assertFalse(self.log.exists())
        self.assertEqual(self.win.phase, 'idle')
        self.assertFalse(self.win.go.isEnabled())

    def test_home_cancel(self):
        self.launch(True, home=True)
        self.wait_for(lambda: self.win.phase == 'review')
        self.win.cancel.click()
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['plan', 'closed'])

    def test_plan_only(self):
        self.launch(False)
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertFalse(self.win.go.isEnabled())
        self.assertEqual(self.log.read_text().splitlines(), ['view'])

    def test_review_save_and_no_replay(self):
        self.launch(True)
        self.wait_for(lambda: self.win.phase == 'review')
        self.assertEqual(self.log.read_text().splitlines(), ['gui'])
        self.assertFalse(self.win.go.isEnabled())
        self.assertFalse(self.win.cards[2].isEnabled())
        self.win.approve.click()
        self.assertTrue(self.win.go.isEnabled())
        self.win.go.click()
        self.win.execute()
        self.wait_for(lambda: self.win.phase == 'manual')
        self.assertFalse(self.win.go.isEnabled())
        self.win.save.click()
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['gui', 'execute', 'save'])
        self.assertFalse(self.win.approve.isChecked())

    def test_cancel(self):
        self.launch(True)
        self.wait_for(lambda: self.win.phase == 'review')
        self.win.cancel.click()
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['gui', 'closed'])

    def test_target_mismatch(self):
        self.launch(True, bad=True)
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['gui', 'closed'])

    def test_tf_change(self):
        self.launch(True)
        self.wait_for(lambda: self.win.phase == 'review')
        self.tf.check.side_effect = RuntimeError('TF conflict')
        self.win.approve.click()
        self.win.go.click()
        self.wait_for(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['gui', 'closed'])


if __name__ == '__main__':
    unittest.main()
