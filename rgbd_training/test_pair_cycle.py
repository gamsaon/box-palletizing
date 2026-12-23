"""Queue decisions with invented observations. No device, network or model."""
from dataclasses import replace
import unittest

from pair_cycle import PairQueue, Reading


def scan(t, empty=()):
    rows, observations = {}, {}
    for zone, code, height in ((2, 'B2', 80), (4, 'C3', 110)):
        if zone in empty:
            rows[zone] = dict(status='empty')
        else:
            rows[zone] = dict(status='candidate')
            observations[zone] = dict(zone=zone, code=code, height_mm=height,
                                      posture='upright', color='black', stamp_ns=t+1)
    return Reading(rows, observations, frozenset(empty), {}, None, t, t+1)


class Queue(unittest.TestCase):
    def setUp(self):
        self.queue = PairQueue()

    def first(self):
        selection, _ = self.queue.preview(scan(1))
        self.assertEqual(selection.zone, 4)
        self.queue.commit(selection, scan(3))

    def test_incomplete_and_uncertain(self):
        for zone in (2, 4):
            self.assertIsNone(self.queue.preview(scan(zone, (zone,)))[0])
        reading = scan(6)
        reading.rows[4]['status'] = 'review'
        reading.observations.pop(4)
        self.assertIsNone(self.queue.preview(reading)[0])
        self.assertIsNone(self.queue.active)

    def test_inconsistent_observation(self):
        for attr, value in [('zone', 4), ('stamp_ns', 0)]:
            reading = scan(1)
            reading.observations[2][attr] = value
            with self.assertRaises(ValueError):
                PairQueue().preview(reading)
        with self.assertRaises(ValueError):
            self.queue.preview(replace(scan(1), reasons={4: 'uncertain'}))

    def test_approval_needs_fresh_unchanged_input(self):
        selection, _ = self.queue.preview(scan(1))
        with self.assertRaises(ValueError):
            self.queue.commit(selection, scan(2))  # Shares an exposure with the preview.
        for zone in (2, 4):
            reading = scan(3)
            reading.observations[zone]['color'] = 'white'
            with self.assertRaises(ValueError):
                self.queue.commit(selection, reading)
        self.assertIsNone(self.queue.active)
        self.queue.preview(scan(6))
        with self.assertRaises(ValueError):
            self.queue.commit(selection, scan(8))

    def test_wrong_or_duplicate_completion(self):
        self.first()
        with self.assertRaises(ValueError):
            self.queue.home(2)
        with self.assertRaises(ValueError):
            self.queue.preview(scan(5))
        self.queue.home(4)
        with self.assertRaises(ValueError):
            self.queue.home(4)
        self.assertEqual(self.queue.zone, 2)
        self.assertEqual(self.queue.number, 1)

    def test_remaining_must_match(self):
        self.first()
        self.queue.home(4)
        self.assertIsNone(self.queue.preview(scan(5))[0])
        for i, (key, value) in enumerate((('code', 'B3'), ('posture', 'side'),
                                         ('height_mm', 45), ('color', 'white'))):
            reading = scan(7 + 2*i, (4,))
            reading.observations[2][key] = value
            self.assertIsNone(self.queue.preview(reading)[0])
        with self.assertRaises(ValueError):
            self.queue.preview(scan(15, (2, 4)))

    def test_clear_between_pairs(self):
        self.first()
        self.queue.home(4)
        selection, _ = self.queue.preview(scan(5, (4,)))
        self.queue.commit(selection, scan(7, (4,)))
        self.queue.home(2)
        self.assertEqual(self.queue.number, 2)
        for t, empty in ((9, ()), (11, (4,)), (13, (2, 4))):
            self.assertIsNone(self.queue.preview(scan(t, empty))[0])
        self.assertFalse(self.queue.need_empty)
        self.assertEqual(self.queue.preview(scan(15))[0].zone, 4)


if __name__ == '__main__':
    unittest.main()
