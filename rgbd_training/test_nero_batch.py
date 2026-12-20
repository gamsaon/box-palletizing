"""NERO two-sheet policy. No camera, ROS, Qt or motor drivers are imported."""
import unittest

from nero_batch import Batch


def observed(zone, stamp=100, **changes):
    # Deliberately use identical cylinders to test identity independent of shape.
    return dict(dict(zone=zone, code='C3', posture='upright', color='black',
                     height_mm=110, stamp_ns=stamp, source='live',
                     optical_mm=[0., 0., 763.], axis_optical=[1., 0., 0.]), **changes)


def pair(source='live'):
    b = Batch()
    b.start()
    for z in (2, 4):
        b.observe(observed(z, source=source))
    return b


class BatchPolicy(unittest.TestCase):
    def test_start_and_both_slots_required(self):
        for z in (2, 4):
            with self.subTest(zone=z):
                b = Batch()
                self.assertEqual(b.state, 'idle')
                self.assertRaises(ValueError, b.observe, observed(z))
                self.assertRaises(ValueError, b.dispatch)
                b.start()
                self.assertRaises(ValueError, b.start)
                b.observe(observed(z))
                self.assertEqual(b.state, 'collecting')
                self.assertRaises(ValueError, b.observe, observed(z, 110))
                self.assertRaises(ValueError, b.dispatch)
                b.observe(observed(6 - z))
                self.assertEqual(b.state, 'ready')
                self.assertEqual(b.dispatch()[1].observation['zone'], 4)
                self.assertRaises(ValueError, b.dispatch)

    def test_invalid_zone_or_stamp_never_counts(self):
        b = Batch()
        b.start()
        for obs in [observed(3), observed(2, 0), observed(2, True), observed(4, None)]:
            self.assertRaises(ValueError, b.observe, obs)
        self.assertFalse(b.slots)
        self.assertEqual(b.state, 'collecting')

    def test_one_start_and_one_empty_confirmation_per_home(self):
        b = pair()
        ids = {p.identity for p in b.slots.values()}
        self.assertEqual(len(ids), 2)
        for z in (4, 2):
            token, item = b.dispatch()
            self.assertEqual(item.identity, b.slots[z].identity)
            self.assertRaises(ValueError, b.confirm_empty)
            self.assertFalse(b.result('unknown', 'home'))
            self.assertRaises(ValueError, b.result, token, 'placed')
            self.assertEqual(b.state, 'running')
            self.assertTrue(b.result(token, 'home'))
            self.assertFalse(b.result(token, 'home'))
            self.assertEqual(b.state, 'tray')
            self.assertRaises(ValueError, b.dispatch)
            self.assertRaises(ValueError, b.start)
            b.confirm_empty()
            self.assertRaises(ValueError, b.confirm_empty)
        self.assertEqual(b.completed, [4, 2])
        self.assertEqual(b.state, 'idle')
        b.start()
        b.observe(observed(4, 200))
        self.assertNotIn(b.slots[4].identity, ids)
        self.assertRaises(ValueError, b.dispatch)

    def test_fallback_requires_separate_approval_for_this_attempt(self):
        b = pair()
        token, _ = b.dispatch()
        self.assertRaises(ValueError, b.confirm_lower)
        self.assertTrue(b.result(token, 'fallback'))
        self.assertEqual(b.state, 'fallback')
        self.assertRaises(ValueError, b.result, token, 'home')
        self.assertRaises(ValueError, b.confirm_empty)
        self.assertEqual(b.confirm_lower(), token)
        self.assertRaises(ValueError, b.confirm_lower)
        self.assertTrue(b.result(token, 'home'))

    def test_path_failure_cannot_skip_to_second_slot(self):
        b = pair()
        token, _ = b.dispatch()
        self.assertTrue(b.result(token, 'blocked', 'NoPath'))
        self.assertEqual(b.reason, 'NoPath')
        self.assertEqual(b.zone, 4)
        self.assertFalse(b.completed)
        self.assertFalse(b.result(token, 'home'))
        self.assertRaises(ValueError, b.dispatch)
        self.assertRaises(ValueError, b.confirm_empty)
        b.reset_blocked()
        self.assertRaises(ValueError, b.dispatch)
        b.start()
        self.assertFalse(b.slots)

    def test_miss_remeasure_restart_preserves_both_ids_and_rejects_stale_events(self):
        b = pair()
        other = b.slots[2]
        old, obj = b.dispatch()
        self.assertTrue(b.result(old, 'miss'))
        self.assertRaises(ValueError, b.dispatch)
        self.assertRaises(ValueError, b.restart)
        for checked in (False, None, 1):
            self.assertRaises(ValueError, b.request_measurement, checked=checked)
        request = b.request_measurement(checked=True)
        self.assertFalse(b.measured('wrong', observed(4, 110)))
        new = observed(4, 120, optical_mm=[2., 3., 763.], axis_optical=[0., 1., 0.])
        self.assertTrue(b.measured(request, new))
        self.assertEqual(b.state, 'restart')
        self.assertFalse(b.measured(request, observed(4, 130)))
        self.assertRaises(ValueError, b.dispatch)
        b.restart()
        token, retry = b.dispatch()
        self.assertNotEqual(token, old)
        self.assertEqual(retry.identity, obj.identity)
        self.assertEqual(retry.observation, new)
        self.assertEqual(b.slots[2], other)
        for late in ('miss', 'home', 'blocked', 'fallback'):
            self.assertFalse(b.result(old, late))
        self.assertEqual(b.state, 'running')
        self.assertTrue(b.result(token, 'home'))
        b.confirm_empty()
        self.assertEqual(b.dispatch()[1], other)

    def test_failed_second_pick_only_retries_second(self):
        b = pair()
        b.result(b.dispatch()[0], 'home')
        b.confirm_empty()
        token, parcel = b.dispatch()
        b.result(token, 'miss')
        self.assertEqual(b.zone, 2)
        self.assertTrue(b.measured(b.request_measurement(checked=True), observed(2, 150)))
        b.restart()
        self.assertEqual(b.dispatch()[1].identity, parcel.identity)
        self.assertEqual(b.completed, [4])

    def test_changed_identity_or_stale_remeasurement_never_unlocks(self):
        b = pair()
        token, old = b.dispatch()
        b.result(token, 'miss')
        for obs in [observed(2, 120), observed(4, 120, color='white'),
                    observed(4, 120, code='C2'), observed(4, 120, posture='side'),
                    observed(4, 120, height_mm=90), observed(4, 120, source='isolated'),
                    observed(4, 99), observed(4, 100)]:
            with self.subTest(obs=obs):
                request = b.request_measurement(checked=True)
                self.assertFalse(b.measured(request, obs, replay=True))
                self.assertEqual(b.state, 'miss')
                self.assertEqual(b.slots[4], old)
                self.assertRaises(ValueError, b.restart)

    def test_bad_measurement_allows_fresh_request_without_losing_id(self):
        b = pair()
        token, original = b.dispatch()
        b.result(token, 'miss')
        partial = observed(4, 120)
        del partial['code']
        for malformed in (None, {}, partial):
            request = b.request_measurement(checked=True)
            self.assertFalse(b.measured(request, malformed))
            self.assertEqual(b.state, 'miss')
            self.assertEqual(b.slots[4], original)
            self.assertFalse(b.measured(request, observed(4, 130)))
        self.assertTrue(b.measured(b.request_measurement(checked=True), observed(4, 140)))

    def test_only_exact_isolated_replay_can_reuse_time(self):
        b = pair(source='isolated')
        token, old = b.dispatch()
        b.result(token, 'miss')
        self.assertFalse(b.measured(b.request_measurement(checked=True), old.observation))
        altered = dict(old.observation, optical_mm=[1., 2., 750.])
        self.assertFalse(b.measured(b.request_measurement(checked=True), altered, replay=True))
        self.assertTrue(b.measured(b.request_measurement(checked=True), old.observation, replay=True))
        self.assertEqual(b.state, 'restart')

    def test_confirmed_observation_isolated_from_outside_changes(self):
        b = Batch()
        b.start()
        obs = observed(4)
        b.observe(obs)
        obs['optical_mm'][0] = 99.
        b.observe(observed(2))
        _, item = b.dispatch()
        self.assertEqual(item.observation, observed(4))
        item.observation['axis_optical'][0] = -1.
        self.assertEqual(b.slots[4].observation, observed(4))

    def test_cancel_drops_pending_tokens_and_never_resumes(self):
        for stage in ('collecting', 'ready', 'running', 'fallback', 'miss', 'measuring', 'restart'):
            with self.subTest(stage=stage):
                b = Batch()
                b.start()
                token = request = 'not-issued'
                if stage != 'collecting':
                    for z in (2, 4):
                        b.observe(observed(z))
                if stage not in ('collecting', 'ready'):
                    token, _ = b.dispatch()
                if stage == 'fallback':
                    b.result(token, 'fallback')
                if stage in ('miss', 'measuring', 'restart'):
                    b.result(token, 'miss')
                if stage in ('measuring', 'restart'):
                    request = b.request_measurement(checked=True)
                if stage == 'restart':
                    b.measured(request, observed(4, 160))
                self.assertEqual(b.state, stage)
                b.stop('cancel')
                self.assertEqual(b.state, 'blocked')
                self.assertEqual(b.reason, 'cancel')
                self.assertFalse(b.result(token, 'home'))
                self.assertFalse(b.measured(request, observed(4, 180)))
                for action in (b.dispatch, b.restart, b.confirm_empty, b.confirm_lower):
                    self.assertRaises(ValueError, action)


if __name__ == '__main__':
    unittest.main()
