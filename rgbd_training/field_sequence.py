"""Two-zone validation plan and burst timing. No ROS, camera or file output.

Use the synthetic reference prepared by examples/pick_demo/run.py. Targets are
placement instructions and never enter the vision estimator.
"""
from annotate import size

BURST = 15
MAX_GAP_NS = 450_000_000
ORDER = ('box2', 'box4', 'box1', 'box3', 'box5', 'box6', 'hex1', 'hex', 'hex3',
         'cyl1', 'cyl2', 'cyl3', 'cyl4')


def plan():
    cases = []
    for key in ORDER:
        dims = size[key]
        if key.startswith('box'):
            a, b, h = dims
            poses = [('upright', h, f'{a} × {b}'), ('side', a, f'{b} × {h}')]
            if a != b:
                poses.append(('side', b, f'{a} × {h}'))
        elif key.startswith('hex'):
            poses = [('upright', dims[1], '육각형 끝면'), ('side', dims[0], '긴 옆면')]
        else:
            poses = [('upright', dims[1], '원형 밑면')]
        for pose, h, face in poses:
            for colors in (['white', 'black'], ['black', 'white']):
                cases.append(dict(step=len(cases)+1, key=key, pose=pose, nominal_mm=h,
                                  base_face=face, colors=colors))
    assert len(cases) == 52 and len(set(ORDER)) == 13
    return cases


PLAN = plan()


def targets(case):
    # Planned ground truth only. Nominal dimensions and camera outputs are not measurements.
    return [dict(key=case['key'], color=color, pose=case['pose'], height_mm=None,
                 center_mm=None, yaw_deg=None) for color in case['colors']]


class Cycle:
    """Require cleared sheets and a stable scene before taking 15 consecutive frames."""

    def __init__(self):
        self.last = 0
        self.change('idle')

    def change(self, state):
        self.state = state
        self.run = []
        self.since = None
        self.last_ready = None

    def feed(self, packet, observation):
        ts = int(packet[0])
        if ts <= self.last:
            return
        if self.last and ts - self.last > MAX_GAP_NS:
            if self.state in ('load', 'capture'):
                self.change('load')
            self.since = None
        self.last = ts
        if self.state in ('clear', 'unload'):
            if observation != 'empty':
                self.since = None
            elif self.since is None:
                self.since = ts
            elif ts - self.since >= 600_000_000:
                self.change('load')
                return 'cleared'
        elif self.state in ('load', 'capture'):
            # A reflective surface can split into two blobs for a single frame.
            # Keep that unfiltered frame. Motion or sustained absence cancels the burst.
            if observation == 'ready':
                self.last_ready = ts
            flicker = (observation == 'waiting' and self.last_ready is not None
                       and ts - self.last_ready <= 150_000_000)
            if observation != 'ready' and not flicker:
                self.change('load')
            elif self.state == 'load':
                if self.since is None:
                    self.since = ts
                elif ts - self.since >= 900_000_000:
                    self.change('capture')
                    self.last_ready = ts
                    self.run.append(packet)
            else:
                self.run.append(packet)
                if len(self.run) == BURST:
                    self.state = 'saving'
                    return 'save'
