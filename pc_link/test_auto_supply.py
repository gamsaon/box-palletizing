"""Exercise the camera-to-feed boundary with synthetic rows, without devices or DDS."""
import unittest

from auto_supply import CATALOG, object_id, objects, placed, team_height
from nero_feed import Feed
from parcel_store import decode, encode, sha, validate

STAMP = 1000


def row_for(obs):
    """Minimal camera row corresponding to an already locked observation."""
    return dict(zone=obs['zone'], code=obs['code'], posture=obs['posture'], color=obs['color'],
                nominal_height_mm=obs['height_mm'], stamp_ns=obs['stamp_ns'], frames=15,
                preview_only=True, motion_allowed=False, frame_id='base_link', status='candidate',
                axis_ambiguous=False, dims_mm=list(CATALOG[obs['code']]),
                base_center_mm=[50., 10. * obs['zone'], 30.],
                closing_axis_base=[.6, .8, 0.])


def sample(zone, code, posture, height, color='black'):
    return dict(zone=zone, code=code, posture=posture, height_mm=height, color=color,
                source='live', stamp_ns=STAMP)


class Supply(unittest.TestCase):
    def setUp(self):
        self.obs = {4: sample(4, 'H2', 'side', 61), 2: sample(2, 'B1', 'side', 44, 'white')}
        self.rows = {z: row_for(o) for z, o in self.obs.items()}

    def test_approved_pair_feed_and_receipt(self):
        items = objects(1, self.obs, self.rows)
        feed = Feed('192.0.2.11', '192.0.2.12', log=lambda _: None, trial='Cell')
        feed.request(dict(trial='Cell', pair=1))
        feed.camera_line(encode(dict(pair=1, rgbd_objects=items)))
        text = feed.outgoing()
        self.assertIsNotNone(text)
        packet = decode(text)
        self.assertEqual(validate(packet, pair=True), text)
        self.assertRaises(ValueError, validate, packet)
        self.assertEqual(packet['batch'], 'Cell_01')
        two, four = packet['objects']
        self.assertEqual((two['id'], four['id']), ('NERO_01_2', 'NERO_01_4'))
        self.assertEqual([two['height'], four['height']], [45, 62])
        self.assertEqual(four['observation']['posture'], 'lying_hexagonal_prism')
        self.assertEqual(two['observation']['posture'], 'lying_cuboid')
        for item in items:
            source = item['observation']
            self.assertEqual(source['frame'], 'base_link')
            self.assertIsNone(item['pose'])
            self.assertEqual(source['status'], 'estimated')
            self.assertIsNone(source['dims_mm'])
            self.assertIsNone(source['height_mm'])
        self.assertEqual(placed(self.obs[4]), dict(type='H2', dimensions_mm=[61, 50],
                         color='black', height_mm=50, team_height_mm=50, posture='upright'))
        self.assertEqual(placed(self.obs[2]), dict(type='B1', dimensions_mm=[40, 44, 70],
                         color='white', height_mm=44, team_height_mm=45, posture='side'))
        feed.receipt(dict(sha256=sha(text), status='stored', message='OK'))
        self.assertEqual(feed.pair, 2)

    def test_every_local_profile_and_placement(self):
        seen = 0
        for code, dims in CATALOG.items():
            for h in set(dims):
                with self.subTest(code=code, height=h):
                    pose = 'upright' if h == dims[-1] else 'side'
                    obs = sample(4, code, pose, h)
                    obs_pair = {2: self.obs[2], 4: obs}
                    rows = {2: self.rows[2], 4: row_for(obs)}
                    if (code.startswith('C') and pose == 'side') or (code, h) in (('B1', 40), ('H1', 51)):
                        self.assertRaises(ValueError, objects, 1, obs_pair, rows)
                        continue
                    seen += 1
                    item = objects(11, obs_pair, rows)[1]
                    self.assertEqual(item['id'], 'NERO_11_4')
                    self.assertEqual(item['height'], {('B1', 44): 45, ('H2', 61): 62}.get((code, h), h))
                    target = placed(obs)
                    self.assertEqual(target['height_mm'], dims[-1] if code.startswith('H') else h)
                    self.assertEqual(target['posture'], 'upright' if code.startswith('H') else pose)
        self.assertEqual(seen, 24)
        self.assertRaises(ValueError, team_height, 'B3', 57)
        self.assertRaises(ValueError, placed, sample(4, 'H3', 'upright', 69))

    def test_consistent_identity_without_carrying_coordinates(self):
        pair = objects(1, self.obs, self.rows)
        self.rows[2]['base_center_mm'][0] += 20
        self.rows[2]['closing_axis_base'] = [.5, 0., .01]
        after = objects(1, self.obs, self.rows)
        self.assertEqual(pair[0]['id'], after[0]['id'])
        self.assertEqual(after[0]['observation']['axis_base'], [1., 0.])
        self.assertNotEqual(pair[0]['observation']['xy_mm'], after[0]['observation']['xy_mm'])
        self.assertNotEqual(pair[0]['id'], object_id(2, 2))
        self.assertNotEqual(pair[0]['id'], object_id(1, 4))
        for b, z in ((True, 4), (1., 4), (0, 2), (1, 1), (1, 2.)):
            self.assertRaises(ValueError, object_id, b, z)

    def test_incomplete_stale_mismatched_or_ambiguous_pair(self):
        self.assertRaises(ValueError, objects, 1, {4: self.obs[4]}, self.rows)
        for change in (dict(source='isolated'), dict(height_mm=40), dict(code='B7'), dict(zone=2)):
            bad = {**self.obs, 4: dict(self.obs[4], **change)}
            self.assertRaises(ValueError, objects, 1, bad, self.rows)
        for change in (dict(frames=14), dict(preview_only=False), dict(axis_ambiguous=True),
                       dict(zone=2), dict(frame_id='world'), dict(motion_allowed=True),
                       dict(base_center_mm=[1, float('nan'), 0]), dict(closing_axis_base=[0., 0., 1.]),
                       dict(status='review'), dict(stamp_ns=STAMP-1), dict(dims_mm=[62, 50]),
                       dict(posture='upright'), dict(color='white'), dict(nominal_height_mm=50)):
            bad = {**self.rows, 4: dict(self.rows[4], **change)}
            self.assertRaises(ValueError, objects, 1, self.obs, bad)
        self.obs[4]['stamp_ns'] -= 1
        self.rows[4]['stamp_ns'] -= 1
        self.assertRaises(ValueError, objects, 1, self.obs, self.rows)


if __name__ == '__main__':
    unittest.main()
