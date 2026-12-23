"""Single-object validation plan and trigger for caller-supplied RGB-D frames."""
from collections import Counter

from field_sequence import PLAN as PAIRS, BURST, MAX_GAP_NS, Cycle
from recording import ZONES
from sequence_sensor import Sensor

EMPTY = ('empty', 'empty')


def make_plan():
    # Two different positions with each physical object. Test hard poses first.
    priorities = [('box4', 'upright', 70), ('box3', 'side', 58), ('hex1', 'side', 51)]
    cases = {}
    for pair in PAIRS:
        for z, color in zip(ZONES, pair['colors'], strict=True):
            p = (pair['key'], pair['pose'], pair['nominal_mm'], color, z)
            if p in cases:
                raise ValueError('중복 배치')
            cases[p] = dict(key=p[0], pose=p[1], nominal_mm=p[2], color=color,
                            zone=z, base_face=pair['base_face'], example_step=pair['step'])

    def order(p):
        k, pose, h, color, z = p
        if color == 'black' and p[:3] in priorities:
            return (0, priorities.index(p[:3]), z)
        return (1, ('box4', 'box3', 'hex1', 'box1', 'box2', 'box5', 'box6',
                    'hex', 'hex3', 'cyl1', 'cyl2', 'cyl3', 'cyl4').index(k),
                color, pose != 'upright', h, z)
    plan = {i: dict(step=i, **cases[p]) for i, p in enumerate(sorted(cases, key=order), 1)}
    assert len(plan) == 104 and len({p['key'] for p in plan.values()}) == 13
    assert Counter((p['zone'], p['color']) for p in plan.values()) == {
        (z, c): 26 for z in ZONES for c in ('black', 'white')}
    return plan


PLAN = make_plan()


def target(case):
    return dict(key=case['key'], pose=case['pose'], color=case['color'],
                height_mm=None, center_mm=None, yaw_deg=None)


class Trigger:
    """Collect one blank control or one stable object on the requested sheet."""

    def __init__(self):
        self.cycle = Cycle()
        self.sensor = Sensor()
        self.states = ('waiting', 'waiting')
        self.step = None

    @property
    def state(self):
        return self.cycle.state

    def start(self, step, needs_blank=False, transfer=False):
        if type(step) is not int or step not in PLAN:
            raise ValueError('검증 배치 번호를 확인하세요.')
        self.step = step
        self.index = ZONES.index(PLAN[step]['zone'])
        self.sensor.reset()
        self.states = ('waiting', 'waiting')
        self.cycle.change('blank' if needs_blank else ('load' if transfer else 'clear'))

    def stop(self):
        self.cycle.change('idle')

    @property
    def can_manual(self):
        return (self.state == 'load' and 'moving' not in self.states
                and self.states[1 - self.index] == 'empty')

    def manual(self):
        """Request a burst even when one reflective object has weak depth."""
        if not self.can_manual:
            raise ValueError('이동 중이거나 반대 칸이 비어 있지 않습니다.')
        self.cycle.change('manual')

    def feed(self, packet):
        t = int(packet[0])
        cycle = self.cycle
        if t <= cycle.last or self.state in ('idle', 'saving'):
            return
        self.states = self.sensor.observe_sheets(*packet[1:])
        other_empty = self.states[1 - self.index] == 'empty'
        if self.state in ('blank', 'manual'):
            gap = cycle.last and t - cycle.last > MAX_GAP_NS
            cycle.last = t
            blank = self.state == 'blank'
            if blank:
                if gap or self.states != EMPTY:
                    cycle.run.clear()
                    return
            elif gap or 'moving' in self.states or not other_empty:
                cycle.change('load')
                return
            cycle.run.append(packet)
            if len(cycle.run) == BURST:
                cycle.state = 'saving'
                return (0, 'empty') if blank else (self.step, 'manual')
            return
        observation = self.states[self.index] if other_empty else 'moving'
        if cycle.feed(packet, observation) == 'save':
            return self.step, 'automatic'
