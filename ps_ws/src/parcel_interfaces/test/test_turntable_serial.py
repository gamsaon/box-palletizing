"""Exercise the installed Humble service against Bench and Robot firmware frames over a PTY."""

import json
import os
import pty
import select
import subprocess
import threading
import time

import rclpy
from parcel_interfaces.srv import TurntableCommand
from std_msgs.msg import String

ORDER = (2, 1, 3)
# Isolate this test even if launched directly from a terminal used for the cell.
REMAP = ['--ros-args']
for topic in ('/turntable/command', '/inspection/state', '/inspection/events',
              '/nero/object_data', '/inspection/observation', '/inspection/pick_confirmed'):
    REMAP.extend(['-r', f'{topic}:=/pty_test_{os.getpid()}{topic}'])


class Board:
    def __init__(self, mode):
        self.master, self.slave = pty.openpty()
        self.path = os.ttyname(self.slave)
        self.mode = mode
        self.station = -1
        self.sequence = self.last_id = 0
        self.active = None
        self.sent = []
        self.ack = self.sensor_ok = self.reply_status = True
        self.wrong_plate = False
        self.where_count = 0
        self.running = True
        self.reader = threading.Thread(target=self.loop, daemon=True)
        self.reader.start()

    def emit(self, text):
        os.write(self.master, (text + '\r\n').encode())

    def loop(self):
        data = b''
        while self.running:
            if not select.select([self.master], [], [], 0.05)[0]:
                continue
            data += os.read(self.master, 1024)
            while b'\n' in data:
                line, data = data.split(b'\n', 1)
                cmd = line.decode().strip().split(',')
                if cmd[0] == 'WHERE':
                    self.where_count += 1
                    plate = ORDER[self.station] if self.station >= 0 else 'UNKNOWN'
                    self.emit(f"AT,{3 if self.wrong_plate else plate}")
                    continue
                if cmd[0] == 'STATUS':
                    if not self.reply_status:
                        continue
                    state = ({'INDEX': 'INDEXING', 'HOME': 'HOMING', 'SPIN': 'SPINNING'}
                             [self.active[0]] if self.active else
                             'UNHOMED' if self.station < 0 else 'READY')
                    status = f'STATUS,{state},{self.station},{self.sequence},0,0,1,-'
                    if not self.sensor_ok:
                        status = status.replace(',0,0,1,-', ',0,1,0,-')
                    if self.mode == 'ROBOT':
                        status += f',ROBOT,{self.last_id}'
                    self.emit(status)
                    continue
                self.sent.append(cmd)
                if cmd[0] == 'STOP':
                    self.station = -1
                    self.active = None
                    self.emit(f'STOPPED,REHOME,-1,{self.sequence}')
                elif cmd[0] in ('HOME', 'INDEX', 'SPIN'):
                    assert len(cmd) == (2 if self.mode == 'ROBOT' else 1), cmd
                    if self.mode == 'ROBOT':
                        self.last_id = int(cmd[1])
                        if self.ack:
                            self.emit(f'ACK,{cmd[1]},{cmd[0]}')
                    self.active = cmd

    def finish(self):
        cmd = self.active
        assert cmd is not None
        if cmd[0] == 'HOME':
            self.station = self.sequence = 0
        elif cmd[0] == 'INDEX':
            self.station = (self.station + 1) % 3
            self.sequence += 1
        self.active = None
        prefix = f'{self.last_id},' if self.mode == 'ROBOT' else ''
        detail = f'SPIN{ORDER[self.station]}_PULSES' if cmd[0] == 'SPIN' else cmd[0]
        self.emit(f'DONE,{prefix}{detail},{self.station},{self.sequence}')

    def close(self):
        self.running = False
        self.reader.join(1)
        os.close(self.master)
        os.close(self.slave)


def until(node, predicate, timeout=4.0):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, 'timed out awaiting event'
        rclpy.spin_once(node, timeout_sec=0.02)


def exercise(mode, monitor=False, unreadable=False):
    board = Board(mode)
    bridge = subprocess.Popen(['ros2', 'run', 'parcel_interfaces', 'turntable_serial',
                               *REMAP, '-p', f'port:={board.path}',
                               '-p', 'motion_timeout:=1.5', '-p', f'read_only:={str(monitor).lower()}'], start_new_session=True)
    node = rclpy.create_node('serial_bridge_test')
    client = node.create_client(TurntableCommand, '/turntable/command')

    def request(verb, session='', number=0, clear=False, placed=False):
        return client.call_async(TurntableCommand.Request(
            command=verb, session=session, request_id=number,
            arm_clear=clear, parcel_placed=placed))

    def result(future):
        until(node, future.done)
        return future.result()

    events, states = [], []
    node.create_subscription(String, '/inspection/events',
                             lambda m: events.append(json.loads(m.data)), 32)
    node.create_subscription(String, '/inspection/state',
                             lambda m: states.append(json.loads(m.data)), 10)
    nero = node.create_publisher(String, '/nero/object_data', 10)
    vision = node.create_publisher(String, '/inspection/observation', 10)
    panda = node.create_publisher(String, '/inspection/pick_confirmed', 10)

    def send(pub, data, expected):
        before = len(events)
        pub.publish(String(data=json.dumps(data)))
        until(node, lambda: len(events) > before)
        event = events[-1]
        assert event['event'] == expected, event
        return event

    def object_on(name, plate, label='UNKNOWN'):
        return dict(id=name, type='C2', height=60, pose=dict(x=12, y=0, z=135, yaw=0),
                    label=label, location=f'PLATE_{plate}')

    def observe(obj, after, **extra):
        return dict(source='vision', session=session, after=after, object=obj, **extra)

    def load(obj, after):
        send(nero, obj, 'NERO_PLACED')
        send(nero, obj, 'DUPLICATE')
        send(nero, dict(obj, id='queued', location='NERO', pose=None), 'REJECT')
        send(vision, observe(obj, after, released=True), 'LOAD_PENDING')
        assert not result(request('INDEX', session, after+1, True, True)).success
        send(vision, observe(obj, after, released=True, nero_clear=True), 'LOAD_ACCEPTED')

    def run(verb, number, success=True):
        call = request(verb, session, number, True, verb == 'INDEX')
        until(node, lambda: board.active)
        assert not call.done()
        board.finish()
        response = result(call)
        assert response.success == success, response
        return response

    def event_for(key, n):
        matching = lambda: [e for e in events if e['event'] == key and e.get('request_id') == n]
        until(node, matching)
        return matching()[-1]

    try:
        assert client.wait_for_service(timeout_sec=8.0)
        until(node, lambda: states and states[-1]['fresh'] and
              all(pub.get_subscription_count() for pub in (nero, panda, vision)), 7)
        state = result(request('STATUS'))
        assert state.success and state.mode == mode and state.station == -1 and not board.sent
        session, first = state.session, state.next_id
        assert result(request('WHERE')).message == 'AT,UNKNOWN'
        if monitor:
            for cmd in ('HOME', 'INDEX', 'SPIN', 'RUN', 'STOP'):
                assert not result(request(cmd, session, first, True, True)).success
            assert not board.sent
            print('Read-only: STATUS and WHERE only', flush=True)
            return
        assert not result(request('HOME', session, first)).success
        assert not result(request('INDEX', session, first, True, True)).success
        home = run('HOME', first)
        assert home.station == 0
        assert result(request('WHERE')).message == 'AT,2'
        event = event_for('HOME_DONE', first)
        assert (event['plate_at_entry'], event['plate_at_inspection'], event['plate_at_exit']) == (
            'PLATE_1', 'PLATE_2', 'PLATE_3')
        number = home.next_id
        assert not result(request('RUN', session, number, True)).success
        assert not result(request('INDEX', session, number, True, False)).success
        send(nero, 'INDEX,2', 'REJECT')
        one = object_on('A', 1)
        if mode == 'ROBOT':
            assert not result(request('INDEX', session, number, True, True)).success
            send(nero, object_on('A', 3), 'REJECT')
            load(one, first)
        else:
            send(nero, one, 'REJECT')
        assert [c[0] for c in board.sent] == ['HOME']
        index = request('INDEX', session, number, True, True)
        until(node, lambda: board.active)
        assert not result(request('INDEX', session, number, True, True)).success
        if mode == 'ROBOT':
            ack = event_for('INDEX_ACK', number)
            assert not ack['stopped'] and not ack['can_plan']
            board.emit(f'DONE,{number + 1},INDEX,1,1')
            send(nero, object_on('B', 3), 'REJECT')
        rclpy.spin_once(node, timeout_sec=0.1)
        assert not index.done()
        board.finish()
        done = result(index)
        assert done.success and (done.station, done.index_seq) == (1, 1)
        assert result(request('INDEX', session, number, True, True)).success
        assert [c[0] for c in board.sent] == ['HOME', 'INDEX']
        indexed = event_for('INDEX_DONE', number)
        assert indexed['plate_at_inspection'] == 'PLATE_1' and indexed['plate_at_entry'] == 'PLATE_3'
        assert indexed['stopped'] and indexed['detected'] and not indexed['repeat']
        if mode == 'ROBOT':
            assert indexed['objects']['PLATE_1']['pose'] is None
        spin = run('SPIN', done.next_id)
        assert (spin.station, spin.index_seq) == (1, 1)
        event_for('SPIN_PULSES_DONE', done.next_id)
        n = spin.next_id
        if mode == 'ROBOT':
            labeled = object_on('A', 1, 'HEAVY')
            send(vision, observe(labeled, number, tray_stopped=True), 'REJECT')
            send(vision, dict(observe(labeled, n-1), session='stale'), 'REJECT')
            send(vision, observe(labeled, n-1), 'LABEL_PENDING')
            load(object_on('B', 3), n-1)
            assert not result(request('INDEX', session, n, True, True)).success
            if unreadable:
                pending_label = send(vision, observe(one, n-1, tray_stopped=True), 'LABEL_PENDING')
                assert not pending_label['inspection_complete']
                assert not result(request('INDEX', session, n, True, True)).success
                send(vision, observe(one, n-1, status='unclassified'), 'REJECT')
                notice = send(vision, observe(one, n-1, tray_stopped=True, status='unclassified'),
                              'REMOVAL_REQUIRED')
                assert notice['inspection_complete'] and notice['removal_required']
                assert not notice['label_confirmed'] and not notice['can_remove']
                assert notice['removals']['PLATE_1'] == dict(id='A', size_mm=[64,64,60])
                send(vision, observe(labeled, n-1, tray_stopped=True), 'REJECT')
            else:
                send(vision, observe(labeled, n-1, tray_stopped=True), 'LABEL_CONFIRMED')
            assert not result(request('SPIN', session, n, True)).success
            nxt = run('INDEX', n)
            out = event_for('INDEX_DONE', n)
            assert out['plate_at_exit'] == 'PLATE_1' and not out['can_plan']
            pick = dict(source='panda', session=session, after=n, id='A',
                        arm_clear=True, picked=True, empty=True)
            send(panda, pick, 'REJECT')
            if unreadable:
                assert not out['can_remove'] and out['objects']['PLATE_1']['pose'] is None
                send(vision, observe(labeled, n), 'REJECT')
                send(vision, observe(one, n-1), 'REJECT')
                send(vision, observe(dict(one, pose=None), n), 'EXIT_PENDING')
                pick['destination'] = 'REJECT'
                send(panda, pick, 'REJECT')
                exit_event = send(vision, observe(one, n), 'REMOVAL_READY')
                assert exit_event['can_remove'] and not exit_event['can_plan']
                send(panda, dict(pick, destination='PALLET'), 'REJECT')
            else:
                assert send(vision, observe(labeled, n), 'EXIT_OBSERVED')['can_plan']
            send(vision, observe(object_on('B', 3, 'NORMAL'), n, tray_stopped=True),
                 'LABEL_CONFIRMED')
            load(object_on('C', 2), n)
            assert not result(request('INDEX', session, nxt.next_id, True, True)).success
            send(panda, dict(pick, empty=False), 'REJECT')
            picked = send(panda, pick, 'PLATE_EMPTY')
            assert 'PLATE_1' not in picked['objects'] and not picked['removals']
            assert not picked['can_remove']
            send(panda, pick, 'REJECT')
            n = nxt.next_id
        pending = request('INDEX', session, n, True, True)
        until(node, lambda: board.active)
        stop = request('STOP')
        assert not result(pending).success
        assert result(stop).success
        until(node, lambda: result(request('STATUS')).success)
        state = result(request('STATUS'))
        assert state.station == -1 and not result(request(
            'INDEX', session, state.next_id, True, True)).success
        home = request('HOME', session, state.next_id, True)
        until(node, lambda: board.active)
        assert not result(home).success  # ACK without DONE must time out.
        board.active = None
        board.station = -1
        board.last_id = 0
        board.emit(f'BOOT,{mode}')
        until(node, lambda: result(request('STATUS')).session != session)
        assert not result(request('HOME', session, 1, True)).success
        until(node, lambda: result(request('STATUS')).success)
        state = result(request('STATUS'))
        session, n = state.session, state.next_id
        if mode == 'ROBOT':
            board.ack = False
            assert 'ACK' in run('HOME', n, False).message
            board.ack = True
            n += 1
        board.sensor_ok = False
        assert 'STATUS' in run('HOME', n, False).message
        board.sensor_ok, board.wrong_plate = True, True
        assert 'WHERE' in run('HOME', n + 1, False).message
        assert not result(request('SPIN', session, n+2, True)).success
        board.wrong_plate = False
        run('HOME', n+2)
        board.reply_status = False
        until(node, lambda: states[-1]['session'] != session)
        assert not states[-1]['stopped'] and not states[-1]['can_plan']
        assert not result(request('STATUS')).success
        print(f'{mode} unreadable={unreadable}: PTY + ROS services, topics, duplicate, STOP, timeout, reboot, '
              'invalid ACK/STATUS/WHERE, stale connection passed', flush=True)
    finally:
        import signal
        os.killpg(bridge.pid, signal.SIGINT)
        bridge.wait(4)
        node.destroy_node()
        board.close()


if __name__ == '__main__':
    os.environ.update(ROS_DOMAIN_ID='119', ROS_LOCALHOST_ONLY='1')
    rclpy.init(args=REMAP)
    for operating_mode in ('BENCH', 'ROBOT'):
        exercise(operating_mode)
    exercise('ROBOT', unreadable=True)
    exercise('ROBOT', monitor=True)
    rclpy.shutdown()
