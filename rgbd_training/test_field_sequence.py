"""Placement coverage, timing and synthetic occupancy. Run via the CPU demo."""
from collections import Counter
import unittest

from field_sequence import BURST, PLAN as PAIRS, Cycle, targets
from recording import ZONES
from field_validation import PLAN, Trigger, target
from synthetic import render


class ValidationPlan(unittest.TestCase):
    def test_placement_coverage(self):
        self.assertEqual(len(PAIRS), 52)
        self.assertEqual(len(PLAN), 104)
        self.assertEqual(len({c['key'] for c in PLAN.values()}), 13)
        self.assertEqual(Counter((c['zone'], c['color']) for c in PLAN.values()),
                         {(z, color): 26 for z in ZONES for color in ('white', 'black')})
        for step, case in PLAN.items():
            pair = PAIRS[case['example_step'] - 1]
            self.assertEqual(case['step'], step)
            self.assertEqual(case['nominal_mm'], pair['nominal_mm'])
            self.assertEqual(target(case), targets(pair)[ZONES.index(case['zone'])])
            # Dimensions for placement are not measurements of the physical pose.
            for key in ('height_mm', 'center_mm', 'yaw_deg'):
                self.assertIsNone(target(case)[key])

    def test_side_faces(self):
        def heights(key):
            return {c['nominal_mm'] for c in PAIRS if c['key'] == key and c['pose'] == 'side'}
        self.assertEqual(heights('box3'), {55, 58})
        self.assertEqual(heights('box4'), {66})
        self.assertEqual(heights('hex1'), {51})
        self.assertFalse(heights('cyl3'))


class Capture(unittest.TestCase):
    def test_clear_stable_and_single_save(self):
        cycle = Cycle()
        cycle.change('clear')
        for ms in (1, 301, 600):
            self.assertIsNone(cycle.feed((ms * 10**6,), 'empty'))
        self.assertEqual(cycle.feed((601 * 10**6,), 'empty'), 'cleared')
        for ms in (700, 1000, 1300, 1600):
            cycle.feed((ms * 10**6,), 'ready')
        self.assertEqual(len(cycle.run), 1)
        for ms in (1590, 1600):
            cycle.feed((ms * 10**6,), 'moving')
        self.assertEqual(cycle.state, 'capture')
        # Keep a short, ambiguous observation without cherry-picking frames.
        cycle.feed((1700 * 10**6,), 'waiting')
        self.assertEqual(len(cycle.run), 2)
        events = [cycle.feed((ms * 10**6,), 'ready') for ms in range(1800, 3600, 100)]
        self.assertEqual([e for e in events if e], ['save'])
        self.assertEqual(len(cycle.run), BURST)
        self.assertEqual(cycle.state, 'saving')

    def test_discontinuity_resets_capture(self):
        for delay, status in ((451, 'ready'), (151, 'waiting'), (50, 'moving')):
            with self.subTest(delay=delay, status=status):
                cycle = Cycle()
                cycle.change('load')
                for ms in (100, 400, 700, 1000):
                    cycle.feed((ms * 10**6,), 'ready')
                self.assertEqual(cycle.state, 'capture')
                cycle.feed(((1000 + delay) * 10**6,), status)
                self.assertEqual(cycle.state, 'load')
                self.assertFalse(cycle.run)

    def test_manual_capture_requires_empty_neighbor(self):
        trigger = Trigger()
        with self.assertRaises(ValueError):
            trigger.start(0)
        trigger.start(1, transfer=True)
        with self.assertRaises(ValueError):
            trigger.manual()
        trigger.sensor.observe_sheets = lambda: ('waiting', 'empty')
        trigger.feed((1,))
        trigger.manual()
        trigger.sensor.observe_sheets = lambda: ('waiting', 'ready')
        trigger.feed((2,))
        self.assertEqual(trigger.state, 'load')
        trigger.sensor.observe_sheets = lambda: ('waiting', 'empty')
        trigger.feed((3,))
        trigger.manual()
        for i in range(BURST):
            event = trigger.feed((i + 4,))
        self.assertEqual(event, (1, 'manual'))

    def test_blank_and_single_occupancy(self):
        trigger = Trigger()
        trigger.start(1, needs_blank=True)
        for frame in render([], seed=0):
            event = trigger.feed(frame)
        self.assertEqual(event, (0, 'empty'))
        trigger.start(1, transfer=True)
        for zone in (4, 2):
            sample = render([(zone, 'box4', 0, 'upright', False)], seed=1)
            events = []
            for n in range(50):
                _, bgr, depth = sample[n % BURST]
                event = trigger.feed((trigger.cycle.last + 40_000_000, bgr, depth))
                if event:
                    events.append(event)
            if zone == 4:
                self.assertFalse(trigger.can_manual)
                self.assertFalse(events)
            else:
                self.assertEqual(events, [(1, 'automatic')])
                self.assertEqual(len(trigger.cycle.run), BURST)
        trigger.stop()
        self.assertEqual(trigger.state, 'idle')


if __name__ == '__main__':
    unittest.main()
