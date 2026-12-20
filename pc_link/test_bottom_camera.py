"""Bottom-camera protocol and optional isolated ROS 2 Humble round trips.

python3 -B test_bottom_camera.py runs the protocol checks without ROS.
Pass --isolated-ros only inside a Docker container with --network none.
The ROS tests publish synthetic images. No arm, camera or real data directory.
"""
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest

import bottom_camera as bc

ISOLATED = '--isolated-ros' in sys.argv
if ISOLATED:
    sys.argv.remove('--isolated-ros')


def packet(video=True):
    return dict(event='FACE_READY', ticket='a'*32 if video else 'b'*32,
                purpose='calibration' if video else 'field', video=video, object_id='P004')


def reply(sent):
    return dict(event='FACE_CAPTURED',ticket=sent['ticket'],object_id=sent['object_id'],
                purpose=sent['purpose'],captured=True,label='PENDING')


class Protocol(unittest.TestCase):
    def test_accept(self):
        for video in (True, False):
            sent = bc.request(json.loads(bc.encode(packet(video))))
            for label in ('PENDING', 'UNKNOWN', 'HEAVY', 'NORMAL', 'FRAGILE'):
                self.assertTrue(bc.matches(sent, dict(reply(sent), label=label)))

    def test_bad_request(self):
        for bad in [None, [], {}, dict(packet(),event='FACE_CAPTURED'), dict(packet(),video=1),
                    dict(packet(),object_id='../no'), dict(packet(),object_id='x'*81),
                    dict(packet(),purpose='anything'), dict(packet(),extra=1),
                    dict(packet(),ticket='a'*31), dict(packet(),ticket='z'*32)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bc.request(bad)

    def test_unrelated_or_duplicate(self):
        sent = packet()
        ok = reply(sent)
        for bad in [None, [], {}, dict(ok,object_id='P005'), dict(ok,ticket='c'*32),
                    dict(ok,event='FACE_READY'), dict(ok,purpose='field'), dict(ok,captured=False),
                    dict(ok,captured=1), dict(ok,label='UNEXPECTED'), dict(ok,extra=True)]:
            self.assertFalse(bc.matches(sent, bad))
        self.assertFalse(bc.matches(None, ok))

    def test_robot_domain_refused_before_ros_import(self):
        for domain in (32,119,-1,233):
            result = subprocess.run([sys.executable,'-B',bc.__file__,'receiver','--domain',str(domain)],
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2)
            self.assertIn('통신 도메인', result.stderr)


@contextmanager
def endpoint(role, work, *args):
    """Drain pipes even for JPEG bursts so neither node can stall on stdout."""
    with (work/(role+'.log')).open('w+') as err:
        cmd = [sys.executable, '-B', '-u', bc.__file__, role, '--domain', '49', *args]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True)
        out = queue.Queue()

        def read():
            for line in proc.stdout:
                if line.startswith('{'):
                    out.put(json.loads(line))
        reader = Thread(target=read, daemon=True)
        reader.start()
        try:
            yield proc, out
        finally:
            proc.stdin.close()
            if role == 'peer' and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join(timeout=2)
            proc.stdout.close()
            if proc.returncode and role != 'peer':
                err.seek(0)
                raise AssertionError(err.read()[-1800:])


@unittest.skipUnless(ISOLATED, 'requires --isolated-ros in a networkless container')
class IsolatedTransport(unittest.TestCase):
    def setUp(self):
        # Refuse to start middleware in the host namespace, even for a local-only setting.
        if not Path('/.dockerenv').is_file() or {name for _, name in socket.if_nameindex()} != {'lo'}:
            self.fail('Only docker --network none is allowed')
        os.environ.update(ROS_DOMAIN_ID='49', ROS_LOCALHOST_ONLY='1')
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        import numpy as np
        self.np, self.String, self.Image = np, String, Image
        self.scene = np.full((48,64,3), [25,80,205], dtype=np.uint8)
        self.scene[10:26,17:38] = [220,37,85]
        rclpy.init(args=[])
        self.addCleanup(rclpy.try_shutdown)
        self.node = rclpy.create_node('test_bottom_camera', enable_rosout=False,
                                      start_parameter_services=False)
        self.addCleanup(self.node.destroy_node)
        self.topic = '/test_bottom/synthetic'
        self.publisher = self.node.create_publisher(Image, self.topic, qos_profile_sensor_data)

    def publish(self, age=0):
        raw = self.Image(width=64,height=48,encoding='bgr8',step=64*3,data=self.scene.tobytes())
        raw.header.stamp.sec, raw.header.stamp.nanosec = divmod(time.time_ns()-age, 10**9)
        self.publisher.publish(raw)

    def run_pair(self, video, *, receiver_only=False):
        import cv2
        sent = packet(video)
        expected = reply(sent)
        with TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            output = root/'samples'
            path = output/(sent['ticket']+'.png')
            flags = ('--video',) if video else ()
            with endpoint('peer',root,'--topic',self.topic,'--output',str(output),*flags) as (peer, events), \
                    endpoint('receiver',root,*(('--video',) if receiver_only else flags)) as (receiver, stream):
                rows, shots = [], []

                def send(data):
                    receiver.stdin.write(bc.encode(data)+'\n')
                    receiver.stdin.flush()

                def poll():
                    for process in (peer, receiver):
                        self.assertIsNone(process.poll(), 'bottom camera transport stopped')
                    for source, target in ((stream, rows),(events,shots)):
                        while not source.empty():
                            target.append(source.get_nowait())

                def await_condition(condition, name, tick=None, timeout=8):
                    deadline = time.monotonic()+timeout
                    while time.monotonic() < deadline:
                        poll()
                        if condition():
                            return
                        if tick:
                            tick()
                        time.sleep(.04)
                    self.fail(name+' timed out '+str([{k: v for k,v in r.items() if k!='jpeg'} for r in rows[-3:]]))

                def spin_for(sec, tick):
                    end = time.monotonic()+sec
                    while time.monotonic()<end:
                        tick()
                        time.sleep(.04)
                        poll()

                def heartbeat():
                    return (self.publisher.get_subscription_count()==1 and
                            any(x.get('peers')==x.get('senders')==1 for x in rows))

                await_condition(heartbeat, 'peer discovery')
                await_condition(lambda: self.node.count_subscribers(bc.ROOT+'image/compressed') == int(video or receiver_only),
                                'preview subscriber')
                if video:
                    await_condition(lambda: any('jpeg' in r for r in rows), 'preview', self.publish)
                    data = base64.b64decode(next(r['jpeg'] for r in rows if 'jpeg' in r), validate=True)
                    image = cv2.imdecode(self.np.frombuffer(data,self.np.uint8),cv2.IMREAD_COLOR)
                    self.assertEqual(image.shape, (480,640,3))
                    self.np.testing.assert_allclose(image[30,30], self.scene[3,3], atol=5)
                self.assertFalse(path.exists())
                send(dict(sent,ticket='bad'))
                await_condition(lambda: any('error' in r for r in rows), 'invalid request')
                old = time.time_ns()
                send(sent)
                spin_for(.25, lambda: self.publish(age=time.time_ns()-old))
                self.assertFalse(path.exists(), 'pre-request frame must not be used')

                # A faulty second source injects plausible responses while the real
                # camera stays silent. None of these may complete the transaction.
                wrong = self.node.create_publisher(self.String,bc.ROOT+'face_captured',3)
                await_condition(lambda: wrong.get_subscription_count()==1, 'wrong-reply injector')
                for bad in [dict(expected, object_id='P005'),dict(expected,ticket='f'*32),
                            dict(expected, purpose='field' if video else 'calibration'),
                            dict(expected,captured=False)]:
                    wrong.publish(self.String(data=bc.encode(bad)))
                wrong.publish(self.String(data='not JSON'))
                spin_for(.3,lambda: self.publish(age=2_000_000_000))
                self.assertFalse(path.exists())
                self.assertFalse(any('reply' in r for r in rows))
                self.node.destroy_publisher(wrong)
                rows.clear()
                await_condition(heartbeat, 'single peer')
                await_condition(lambda: any('reply' in r for r in rows) and shots, 'fresh capture', self.publish)
                self.assertTrue(path.is_file())
                self.np.testing.assert_array_equal(cv2.imread(str(path)),self.scene)
                self.assertEqual(shots,[dict(expected,file=str(path))])
                stamp = path.stat().st_mtime_ns
                send(sent)
                await_condition(lambda: any('이미 보낸' in r.get('error','') for r in rows), 'duplicate request')
                # Replay the same command directly on ROS, bypassing sender-side filtering.
                replay = self.node.create_publisher(self.String,bc.ROOT+'face_ready',3)
                await_condition(lambda: replay.get_subscription_count()==1, 'peer replay')
                replay.publish(self.String(data=bc.encode(sent)))
                repeated = self.node.create_publisher(self.String,bc.ROOT+'face_captured',3)
                await_condition(lambda: repeated.get_subscription_count()==1, 'response replay')
                repeated.publish(self.String(data=bc.encode(expected)))
                spin_for(.45,self.publish)
                self.assertEqual([r['reply'] for r in rows if 'reply' in r], [expected])
                self.assertEqual(len(shots),1)
                self.assertEqual(path.stat().st_mtime_ns,stamp)
                self.assertEqual(list(output.glob('*.png')),[path])
                self.assertEqual(any('jpeg' in r for r in rows),video)

    def test_result_only(self):
        self.run_pair(False)

    def test_receiver_cannot_enable_preview_at_peer(self):
        self.run_pair(False, receiver_only=True)

    def test_preview_and_result(self):
        self.run_pair(True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
