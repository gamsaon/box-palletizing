"""Offscreen Qt pickup tests using a private pipe and a fake controller only."""
from collections import deque
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import moveit_window as ui
from hover_target import FRAME, SERIAL, propose


class PickWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ui.W.QApplication.instance() or ui.W.QApplication(['pick_test'])
        cls.setup_text = (ui.gp.FIELD/'field_setup.yaml').read_text()
        cls.ref = yaml.safe_load(ui.PROFILE.read_text())['printed_floor']['reference_stamp_ns']

    def replace(self, obj, attr, **kw):
        p = patch.object(obj, attr, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.cfg = yaml.safe_load(self.setup_text)
        (d/'field_setup.yaml').write_text(self.setup_text)
        self.log = d/'accepted'
        self.script = d/'run_field.sh'
        self.replace(ui.gp, 'FIELD', new=d)
        self.probe = self.replace(ui, 'probe', return_value=(True, 'mock'))
        self.video = [(time.time_ns(), np.zeros((480, 640, 3), 'u1'), None)]
        self.track = Mock()
        self.lock = self.replace(ui, 'lock_sheet')
        self.replace(ui, 'capture', return_value=self.video)
        self.watch = self.replace(ui, 'Watch').return_value.__enter__.return_value
        self.watch.stop_reason = ''
        self.net = Mock()
        stream = SimpleNamespace(latest=deque(self.video), error='test')
        self.win = ui.Window(stream, Mock(), self.net, self.cfg)
        self.addCleanup(self.close)
        self.win.resize(756, 744)
        self.win.show()
        self.wait(lambda: self.win.checkup is None)
        self.win.timer.stop()
        self.assertFalse(self.win.pick.isEnabled())

    def close(self):
        if self.win.phase != 'idle':
            self.win.discard()
            self.wait(lambda: self.win.phase == 'idle')
        self.win.close()

    def wait(self, predicate):
        end = time.monotonic() + 4
        while not predicate() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.004)
        self.assertTrue(predicate(), self.win.log.toPlainText())

    def controller(self, events, *, standalone=False, center=False, teach=False):
        self.script.write_text(f"""#!{sys.executable}
import sys, json
from pathlib import Path
out = Path({str(self.log)!r})
if {standalone!r}:
    assert sys.argv[1:] == ['open-gui']
else:
    assert sys.argv[1] == 'camera-hover' and sys.argv[3:] == [{('teach' if teach else 'pick')!r}]+(['--center-only'] if {center!r} else [])
    assert json.loads((Path(sys.argv[2])/'camera.json').read_text())['source'] == 'live'
for idx, (event, sig) in enumerate({events!r}):
    req = dict(event=event)
    if event != 'started':
        req.update(signature=sig, token=str(idx).zfill(32))
    print('NERO_GUI '+json.dumps(req),flush=True)
    if event != 'started':
        line = sys.stdin.readline()
        if not line:
            sys.exit(1)
        assert json.loads(line) == req
        with out.open('a') as log:
            print(event, file=log)
if {teach!r}:
    import hashlib
    job = json.loads((Path(sys.argv[2])/'field.json').read_text())
    assert job['zone']==4 and job['config_sha256']==hashlib.sha256((out.parent/'field_setup.yaml').read_bytes()).hexdigest()
    for i, cmd in enumerate(['x+5', 'confirm', 'camera', 'station', 'finish']):
        req = dict(event='teach', stage='preview' if i==1 else 'ready', token=str(i+20).zfill(32),
                   signature={events[0][1]!r}, camera=i>=3, station=i>=4, notice='test',
                   tcp_mm=[1,2,211.8], bottom_mm=[1,2,165], goal_mm=[6,2,211.8] if i==1 else None)
        print('NERO_GUI '+json.dumps(req), flush=True)
        line = sys.stdin.readline()
        if not line:
            sys.exit(1)
        assert json.loads(line) == dict(signature=req['signature'], token=req['token'], command=cmd)
        with out.open('a') as log:
            print(cmd, file=log)
""")
        self.script.chmod(0o700)

    def launch(self, code='C3', height=110, bottom=235, *, side=False, change=None, teach=False):
        zone = 4
        xy = ui.gp.QUADS[ui.gp.ZONES.index(zone)].mean(0, keepdims=True)
        center = ui.gp.pose._xyz(xy, 0)[0] + ui.gp.normal*(height/2)
        obs = dict(code=code, zone=zone, height_mm=height, posture='side' if side else 'upright',
                   optical_mm=center.tolist(), axis_optical=ui.gp.U.tolist(), color='black',
                   frame=FRAME, serial=SERIAL, source='live', stamp_ns=self.video[-1][0], reference_ns=self.ref)
        self.lock.return_value = self.track, obs
        self.net.estimate.return_value = {zone: dict(obs, name=code)}
        cylinder = code.startswith('C')
        target = propose(obs, self.cfg, center_only=cylinder)
        sig = target.signature + f' Z{bottom}'
        events = [('open', sig), ('execute', sig), ('started', None), ('down', sig),
                  ('started', None), ('grip', sig), ('lift', sig), ('started', None)]
        if change:
            change(events)
        self.controller(events, center=cylinder, teach=teach)
        self.win.cards[zone].click()
        if teach:
            self.cfg['field_batch'].update(frame='base_link', cylinder_diameter_mm=72, cylinder_height_mm=110,
                     camera_mount='recessed', camera_obstacle=None, support_obstacle=None,
                     tf_verified=None, g2_hold_verified=None, workspace_verified=None)
            self.cfg['extra_obstacles'] = []
            (ui.gp.FIELD/'field_setup.yaml').write_text(yaml.safe_dump(self.cfg))
            self.assertFalse(self.win.teach.isCheckable())
            self.assertEqual(self.win.teach.text(), '④ 위치 찾기')
            self.assertTrue(self.win.teach.isEnabled())
        self.win.axis.setChecked(cylinder)  # Opposite to the required automatic choice.
        (self.win.teach if teach else self.win.pick).click()
        self.assertEqual(self.win.teaching, teach)
        self.assertFalse(self.win.teach.isEnabled())
        self.run_task()
        self.lock.assert_called_once_with(self.video, self.net.estimate.return_value[zone],
                                          self.win.floor, self.net.transform, source='live')

    def run_task(self):
        self.wait(lambda: self.win.task.done())
        self.video[-1] = time.time_ns(), self.video[-1][1], None
        self.win.stream.latest.append(self.video[-1])
        self.win.tick()

    def approve(self, event, bottom=None):
        w = self.win
        self.wait(lambda: w.phase == 'review')
        self.assertEqual(w.request['event'], event)
        if event == 'lift':
            self.assertFalse(w.approve.isEnabled())
            ns = time.time_ns()
            w.fixed_trial_ns = ns-1
            w.g2_trial = (ns-1, 'fixed', 2.986, time.monotonic())
            w.g2_width, w.g2_load = (ns, 41.), 2.986
            w.buttons()
        self.assertTrue(w.approve.isEnabled())
        if w.teaching and event == 'down':
            self.assertIn('중심·높이', w.approve.text())
        if w.teaching and event == 'lift':
            self.assertIn('미끄러짐', w.approve.text())
        self.assertFalse(w.approve.isChecked() or w.go.isEnabled() or w.save.isEnabled())
        self.assertFalse(w.pick.isEnabled() or w.open_g2.isEnabled() or w.plan.isEnabled())
        self.app.processEvents()
        self.assertLessEqual(w.width(), 756)
        self.assertLessEqual(w.height(), 744)
        for widget in (w.approve, w.go, w.item, w.xyz, w.summary):
            self.assertLessEqual(widget.sizeHint().width(), widget.width(), widget.text())
        self.assertLessEqual(w.note.heightForWidth(w.note.width()), w.note.height(), w.note.text())
        if bottom is not None:
            self.assertIn(f'Z{bottom}', w.approve.text())
            self.assertIn(f'Z{bottom}', w.item.text())
            self.assertEqual(bool(w.watch), event in ('open', 'execute'))
        w.approve.click()
        self.app.processEvents()
        self.assertTrue(w.go.isEnabled())
        w.go.click()
        w.execute()  # A second call must not produce a second reply.
        self.assertFalse(w.approve.isChecked() or w.go.isEnabled())

    def enter_teach(self):
        self.launch(teach=True, bottom=165)
        for name in ('open', 'execute', 'down', 'grip', 'lift'):
            self.approve(name, 165)
        self.wait(lambda: self.win.keys and self.win.keys.hasFocus())

    def test_keyboard_session(self):
        from PyQt5.QtTest import QTest
        self.enter_teach()
        cfg_path = ui.gp.FIELD/'field_setup.yaml'
        before = cfg_path.read_bytes()
        for key in ('Right', 'Return', 'C', 'T', 'F'):
            self.wait(lambda: self.win.keys and self.win.keys.stage)
            QTest.keyClick(self.win.keys, getattr(ui.C.Qt, 'Key_'+key))
        self.wait(lambda: self.win.phase == 'idle')
        self.assertIsNone(self.win.keys)
        self.assertEqual(cfg_path.read_bytes(), before)
        self.assertFalse(self.win.teaching)
        self.assertTrue(self.win.pick.isEnabled() and self.win.plan.isEnabled() and self.win.teach.isEnabled())
        self.assertIn('선택한 위치 기록 완료', self.win.note.text())
        self.assertEqual(self.log.read_text().splitlines()[-5:], ['x+5','confirm','camera','station','finish'])

    def test_keyboard_cancel_preview(self):
        from PyQt5.QtTest import QTest
        self.enter_teach()
        QTest.keyClick(self.win.keys, ui.C.Qt.Key_Right)
        self.wait(lambda: self.win.keys.stage == 'preview')
        QTest.keyClick(self.win.keys, ui.C.Qt.Key_Escape)
        self.wait(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines()[-1], 'x+5')
        self.assertIn('잡고', self.win.note.text())

    def test_keyboard_wrong_part(self):
        self.launch('C2', 60, teach=True)
        self.assertEqual(self.win.phase, 'idle')
        self.assertFalse(self.log.exists())
        self.assertIn('72', self.win.note.text())

    def test_teach_wrong_zone_or_frame_blocked_before_capture(self):
        self.cfg['field_batch'].update(frame='tool', tf_verified=None, g2_hold_verified=None)
        self.win.cards[2].click()
        self.assertFalse(self.win.teach.isEnabled())
        self.win.begin_teach()
        self.assertIsNone(self.win.task)
        self.win.cards[4].click()
        self.win.teach.click()
        self.assertIn('base_link', self.win.log.toPlainText())
        self.assertIn('base_link', self.win.note.text())
        self.assertNotIn('tf_verified', self.win.log.toPlainText())
        self.lock.assert_not_called()
        self.assertIsNone(self.win.task)
        self.assertFalse(self.win.teaching)

    def test_standalone_open(self):
        self.controller([('open', 'G2 71')], standalone=True)
        self.win.open_g2.click()
        self.run_task()
        self.approve('open')
        self.wait(lambda: self.win.phase == 'idle')
        self.assertIn('71 mm 목표 전송과 새 개도 수신', self.win.note.text())
        self.assertEqual(self.log.read_text().splitlines(), ['open'])
        self.lock.assert_not_called()

    def test_discard_after_open_command(self):
        self.launch()
        self.wait(lambda: self.win.phase == 'review')
        order = []
        proc = self.win.process
        close = proc.closeWriteChannel
        self.watch.__exit__.side_effect = lambda *_: order.append('watch stopped')
        with patch.object(proc, 'closeWriteChannel', side_effect=lambda: (order.append('closed'), close())):
            self.win.approve.click()
            self.win.go.click()
            self.win.cancel.click()
            self.win.execute()
            self.assertFalse(self.win.go.isEnabled() or self.win.approve.isEnabled())
            self.assertEqual(order, ['closed', 'watch stopped'])
        self.wait(lambda: self.win.phase == 'idle')
        self.assertIn('이미 보낸 71 mm 개방', self.win.note.text())
        self.assertEqual(self.log.read_text().splitlines(), ['open'])

    def test_discard_after_grip_command(self):
        self.launch()
        for e in ['open', 'execute', 'down', 'grip']:
            self.approve(e, 235)
        self.win.cancel.click()
        self.wait(lambda: self.win.phase == 'idle')
        self.assertIn('이미 보낸 파지 명령', self.win.note.text())
        self.assertEqual(self.log.read_text().splitlines(), ['open', 'execute', 'down', 'grip'])

    def test_changed_camera_offset_blocks_pick(self):
        expected = '  '.join(f'{name} {mm:+g}' for name, mm in zip('XYZ', self.cfg['d435i_offset_mm']))
        self.assertIn(expected, self.win.summary.text())
        stale = dict(self.cfg, d435i_offset_mm=[0, 8, 0])
        (ui.gp.FIELD/'field_setup.yaml').write_text(yaml.safe_dump(stale))
        self.launch()
        self.assertEqual(self.win.phase, 'idle')
        self.assertIn('설정이 바뀌었습니다', self.win.note.text())
        self.assertIsNone(self.win.process)
        self.assertFalse(self.log.exists())

    def test_pick_cylinder(self):
        self.launch()
        events = ['open', 'execute', 'down', 'grip', 'lift']
        for e in events:
            self.approve(e, 235)
        self.wait(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), events)
        self.assertIn('상승 완료', self.win.note.text())
        self.watch.__exit__.assert_called_once()

    def test_pick_box_fallback(self):
        self.launch('B1', 44, 165, side=True)
        self.wait(lambda: self.win.phase == 'review')
        self.assertIn('대체', self.win.item.text())
        self.assertAlmostEqual(self.win.pick_goal.lift_z_mm, 175.)
        for e in ['open', 'execute', 'down', 'grip', 'lift']:
            self.approve(e, 165)
        self.wait(lambda: self.win.phase == 'idle')
        self.assertIn('Z165', self.win.note.text())

    def test_cancel_before_lift(self):
        self.launch('H3', 69, side=True)
        for e in ['open', 'execute', 'down', 'grip']:
            self.approve(e, 235)
        self.wait(lambda: self.win.phase == 'review')
        self.win.cancel.click()
        self.wait(lambda: self.win.phase == 'idle')
        self.assertIn('물체를 잡고', self.win.note.text())
        self.assertEqual(self.log.read_text().splitlines(), ['open', 'execute', 'down', 'grip'])

    def test_reject_changed_height(self):
        def switch(events):
            events[1] = 'execute', events[1][1].replace('Z235', 'Z165')
        self.launch(change=switch)
        self.approve('open', 235)
        self.wait(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['open'])

    def test_reject_unsupported_height(self):
        self.launch(bottom=200)
        self.wait(lambda: self.win.phase == 'idle')
        self.assertFalse(self.log.exists())

    def test_reject_skipped_started(self):
        self.launch(change=lambda events: events.pop(2))
        self.approve('open', 235)
        self.approve('execute', 235)
        self.wait(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['open', 'execute'])

    def test_stop_on_preapproach_image_loss(self):
        self.launch()
        self.approve('open', 235)
        self.wait(lambda: self.win.phase == 'review')
        self.watch.stop_reason = 'lost'
        self.win.approve.click()
        self.win.go.click()
        self.wait(lambda: self.win.phase == 'idle')
        self.assertEqual(self.log.read_text().splitlines(), ['open'])

    def test_reject_lying_small_prism(self):
        self.launch('H1', 51, side=True)
        self.assertEqual(self.win.phase, 'idle')
        self.assertIn('4.5 mm', self.win.note.text())
        self.assertIsNone(self.win.process)

    def test_unavailable_gripper(self):
        self.probe.return_value = False, 'BLOCK'
        self.launch()
        self.assertEqual(self.win.phase, 'idle')
        self.assertIsNone(self.win.process)
        self.win.open_g2.click()
        self.run_task()
        self.assertEqual(self.win.phase, 'idle')
        self.assertIsNone(self.win.process)

    def test_separate_control_and_motor(self):
        self.win.feedback(SimpleNamespace(data=False))
        self.win.driver_feedback(SimpleNamespace(data='G2 control OFF / motor ON | G2 OFF unconfirmed | G2 PVT write rejected'))
        self.win.tick()
        self.assertIn('제어 OFF · 모터 ON', self.win.gripper.text())
        self.assertIn('PVT write rejected', self.win.gripper.toolTip())

    def test_grip_display_accepts_retained_load_only_after_contact(self):
        ns = time.time_ns()
        def report(stamp, state, effort):
            sec, nanosec = divmod(stamp, 10**9)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec))
            self.win.grip_feedback(SimpleNamespace(header=header, name=[state], position=[.041], effort=[effort]))
            return self.win.g2_trial[1]
        with patch('moveit_window.time.time_ns', return_value=ns+10):
            self.assertEqual(report(ns, 'closing', 0.), 'closing')
            self.assertEqual(report(ns, 'grip', 16.99), 'fault')
            for i, state in enumerate(('holding', 'adjusting'), 1):
                stamp = ns+i
                self.assertEqual(report(stamp, 'closing', 0.), 'closing')
                self.assertEqual(report(stamp, 'grip', 18.01), 'grip')
                self.assertEqual(report(stamp, 'holding', 17.43), 'holding')
                self.assertEqual(report(stamp, 'adjusting', 16.8), 'adjusting')
                self.assertEqual(report(stamp, 'holding', 15.), 'holding')
                self.assertEqual(report(stamp, state, 14.99), 'fault')
                self.assertEqual(report(stamp, 'holding', 18.), 'fault')

    def test_grip_threshold_exclusive_and_latched_per_trial(self):
        w = self.win
        stamp = time.time_ns()-1000
        def report(state, load):
            sec, ns = divmod(stamp, 10**9)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=ns))
            w.grip_feedback(SimpleNamespace(header=header, name=[state], position=[.041], effort=[load]))
        report('closing', 0.)
        report('grip', 18.)
        self.assertIsNone(w.grip_hit)
        stamp += 1
        report('closing', 0.)
        report('grip', 18.01)
        report('holding', 17.2)
        report('grip', 20.2)
        self.assertEqual(w.g2_trial[1], 'holding')
        report('hold_fault', 2.4)
        self.assertEqual(w.grip_hit, (stamp, 18.01))
        self.assertEqual(w.g2_trial[1], 'hold_fault')
        self.assertEqual(w.log.toPlainText().count('G2 파지 확정 · 최초'), 1)
        self.assertIn('당시 부하 +2.400', w.log.toPlainText())
        stamp += 1
        report('closing', 0.)
        self.assertIsNone(w.grip_hit)

    def test_fixed_command_allows_partial_travel_and_keeps_lift_separate(self):
        self.launch()
        for event in ('open', 'execute', 'down', 'grip'):
            self.approve(event, 235)
        w = self.win
        self.wait(lambda: w.phase == 'review')
        ns = time.time_ns() - 1000
        def msg(state, value, stroke=.04056, dt=0):
            sec, nanosec = divmod(ns+dt, 10**9)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec))
            return SimpleNamespace(header=header, name=[state], position=[stroke], effort=[value])
        w.grip_feedback(msg('closing', 0.))
        w.grip_feedback(msg('fixed', 2.986))
        w.width_feedback(msg('g2_joint', 2.986, .04556, -1))
        self.assertFalse(w.approve.isEnabled())
        w.width_feedback(msg('g2_joint', 2.986, .04556, 1))
        self.assertEqual(w.g2_trial[1], 'fixed')
        self.assertTrue(w.approve.isEnabled())
        self.assertFalse(w.go.isEnabled())
        w._send_reviewed()
        self.assertEqual(w.phase, 'review')
        w.approve.click()
        self.assertTrue(w.go.isEnabled())
        for effort in (2.4, 0., 17.76, 21.):
            w.grip_feedback(msg('fixed', effort))
            w.width_feedback(msg('g2_joint', effort, .04057, 2))
            self.assertTrue(w.go.isEnabled() and w.approve.isChecked())
        self.assertEqual(w.log.toPlainText().count('고정 파지 명령 완료'), 1)
        with patch('moveit_window.time.monotonic', return_value=w.g2_trial[3]+.15):
            w.tick()
        self.assertFalse(w.approve.isEnabled() or w.approve.isChecked() or w.go.isEnabled())
        w.grip_feedback(msg('fixed', 2.4))
        self.assertTrue(w.approve.isEnabled())
        self.assertFalse(w.go.isEnabled())
        w.approve.click()
        w.grip_feedback(msg('fault', 0.))
        w.grip_feedback(msg('fixed', 17.76))
        self.assertFalse(w.approve.isEnabled() or w.approve.isChecked() or w.go.isEnabled())
        w.grip_feedback(msg('closing', 0., dt=5))
        w.grip_feedback(msg('fixed', 17.76, dt=5))
        w.width_feedback(msg('g2_joint', 17.76, .04556, 7))
        self.assertFalse(w.approve.isEnabled())
        w.cancel.click()
        self.wait(lambda: w.phase == 'idle')

    def test_manual_hold_does_not_authorize_camera_lift_and_open_requires_fresh_feedback(self):
        self.launch()
        for event in ('open', 'execute', 'down', 'grip'):
            self.approve(event, 235)
        w = self.win
        self.wait(lambda: w.phase == 'review')
        ns = time.time_ns() - 1000
        def msg(name, load, stroke=.041, offset=0):
            sec, nanosec = divmod(ns+offset, 10**9)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec))
            return SimpleNamespace(header=header, name=[name], position=[stroke], effort=[load])
        self.assertFalse(w.approve.isEnabled())
        w.width_feedback(msg('g2_joint', 18., offset=1))
        for event in ('closing', 'grip', 'holding'):
            w.grip_feedback(msg(event, 18.01 if event == 'grip' else 18.))
        self.assertFalse(w.approve.isEnabled() or w.go.isEnabled())
        w.grip_feedback(msg('hold_fault', 14.9))
        self.assertEqual(w.grip_hit, (ns, 18.01))
        self.assertFalse(w.go.isEnabled())
        w.cancel.click()
        self.wait(lambda: w.phase == 'idle')
        w.feedback(SimpleNamespace(data=True))
        w.command_feedback(msg('g2_joint', 0., .071, 5))
        for offset, position, effort in ((4,.071,0.), (6,.041,0.), (7,.071,18.)):
            w.width_feedback(msg('g2_joint', effort, position, offset))
            w.tick()
            self.assertEqual(w.g2_trial[1], 'hold_fault')
            self.assertIn('파지 확정 이력', w.gripper.text())
            self.assertIn('유지 중단', w.gripper.text())
        w.width_feedback(msg('g2_joint', 0., .07098, 8))
        w.tick()
        self.assertIsNone(w.g2_trial)
        self.assertIsNone(w.grip_hit)
        w.grip_feedback(msg('closing', 0.))
        self.assertIsNone(w.g2_trial)

    def test_gap_display_ignores_stale_joints(self):
        ns = time.time_ns()
        stamp = SimpleNamespace(sec=ns//10**9, nanosec=ns%10**9)
        msg = SimpleNamespace(name=['g2_joint'], position=[.071], header=SimpleNamespace(stamp=stamp))
        self.win.feedback(SimpleNamespace(data=True))
        self.win.width_feedback(msg)
        self.win.tick()
        self.assertIn('97.4', self.win.gripper.text())
        stamp.sec -= 10
        self.win.width_feedback(msg)
        self.win.tick()
        self.assertEqual(self.win.gripper.text(), 'G2 ON')


if __name__ == '__main__':
    unittest.main()
