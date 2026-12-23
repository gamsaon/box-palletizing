"""Storage and status tests. No ROS, devices or network needed."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from auto_station import Receiver
from auto_supply import objects
from nero_feed import Feed
from inspection_result import result, source_object
from parcel_store import encode, open_store, sha

NERO, INSPECTION, TRIAL = '192.0.2.11', '192.0.2.12', 'Test01'


def packet(pair, stamp=None):
    stamp = pair * 100 if stamp is None else stamp
    observations, rows = {}, {}
    for zone, code, height in [(2, 'B1', 44), (4, 'H2', 61)]:
        ident = dict(zone=zone, code=code, posture='side', stamp_ns=stamp, color='white')
        observations[zone] = dict(ident, source='live', height_mm=height)
        rows[zone] = dict(ident, status='candidate', frames=15, frame_id='base_link',
                          nominal_height_mm=height, motion_allowed=False, preview_only=True,
                          base_center_mm=[1., 2., 3.], closing_axis_base=[1., 0., 0.])
    return dict(v=1, kind='grid', batch=f'{TRIAL}_{pair:02d}', revision=stamp,
                from_ip=NERO, to_ip=INSPECTION, objects=objects(pair, observations, rows))


class Inbox(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'inbox.sqlite3'
        self.db = open_store(self.path)
        self.addCleanup(self.db.close)
        self.receiver = Receiver(self.db, TRIAL, INSPECTION, NERO)

    def test_full_trial_and_lost_receipts(self):
        feed = Feed(NERO, INSPECTION, log=lambda _:None, trial=TRIAL, clock=lambda:1.)
        for pair in range(1, 12):
            feed.request(self.receiver.request())
            feed.camera_line(encode(dict(pair=pair, rgbd_objects=packet(pair)['objects'])))
            wire = feed.outgoing()
            self.assertEqual(wire, encode(packet(pair)))
            receipt = self.receiver.receive(wire)
            self.assertEqual((receipt['sha256'], receipt['status']), (sha(wire), 'stored'))
            # First receipt lost. On retransmission do not change the request cursor.
            retry = self.receiver.receive(wire)
            self.assertEqual(retry['status'], 'duplicate')
            feed.receipt(retry)
            feed.camera_line('Manual grid reset all')
        self.assertTrue(feed.done)
        self.assertIsNone(self.receiver.request())
        self.assertEqual(self.db.execute('SELECT count(*) FROM latest_objects').fetchone(), (22,))
        self.assertRaises(ValueError, Receiver, self.db, TRIAL, INSPECTION, NERO)

    def test_inspection_reads_by_id_in_pick_order(self):
        self.receiver.request()
        data = packet(1)
        self.assertEqual(self.receiver.receive(encode(data))['status'], 'stored')
        for obj in reversed(data['objects']):
            row, source = source_object(self.path, INSPECTION, data['batch'], obj['id'])
            self.assertEqual(row, obj)
            self.assertEqual(source['revision'], data['revision'])
        self.assertRaises(ValueError, source_object, self.path, INSPECTION, data['batch'], 'NERO_02_4')

    def test_two_zone_label_and_plate_require_confirmation(self):
        self.receiver.request()
        data = packet(1)
        self.assertEqual(self.receiver.receive(encode(data))['status'], 'stored')
        args = SimpleNamespace(db=self.path, local_ip=INSPECTION, batch=data['batch'],
                               id='NERO_01_4', plate=1, source_ip=NERO, source_revision=data['revision'])
        approved = dict(id=args.id, plate=1, label='H', status='confirmed')
        for change in (dict(id='NERO_01_2'), dict(plate=3), dict(status='review'), dict(label='UNKNOWN')):
            self.assertRaises(ValueError, result, args, dict(approved, **change))
        row = result(args, approved)
        self.assertEqual((row['id'], row['location'], row['label']), ('NERO_01_4', 'PLATE_1', 'HEAVY'))
        self.assertEqual(row['size_source'], 'catalogue')
        self.assertIsNone(row['pose'])

    def test_invalid_no_advance(self):
        self.assertEqual(self.receiver.receive(encode(packet(1)))['status'], 'invalid')
        self.receiver.request()
        for field, wrong in [('type', 'UNKNOWN'), ('id', 'NERO_01_4'), ('height', 40),
                             ('height', 70), ('label', 'NORMAL')]:
            bad = packet(1)
            bad['objects'][0][field] = wrong
            self.assertEqual(self.receiver.receive(encode(bad))['status'], 'invalid')
        for bad in ('', '{"v":1,"v":1}', encode(dict(packet(1), from_ip=INSPECTION)),
                    encode(dict(packet(1), batch='Different_01')), encode(dict(packet(1), batch=TRIAL+'_B_01'))):
            self.assertIsNone(self.receiver.receive(bad))
        self.assertEqual(self.receiver.receive(encode(packet(2)))['status'], 'invalid')
        self.assertEqual(self.receiver.request()['pair'], 1)
        self.assertEqual(self.db.execute('SELECT count(*) FROM deliveries').fetchone(), (0,))

    def test_conflicts_and_replays(self):
        rival = Receiver(self.db, TRIAL, INSPECTION, NERO)
        self.receiver.request()
        rival.request()
        self.assertEqual(self.receiver.receive(encode(packet(1)))['status'], 'stored')
        for other in (rival, self.receiver):
            self.assertEqual(other.receive(encode(packet(1, 101)))['status'], 'conflict')
        self.assertEqual(self.receiver.request()['pair'], 2)
        self.assertEqual(self.receiver.receive(encode(packet(2, 100)))['status'], 'invalid')
        self.assertEqual(self.db.execute('SELECT revision FROM deliveries').fetchall(), [(100,)])

    def test_storage_failure_is_never_an_ack(self):
        self.receiver.request()
        self.db.execute('PRAGMA query_only=1')
        self.assertRaises(sqlite3.OperationalError, self.receiver.receive, encode(packet(1)))
        self.assertEqual(self.receiver.request()['pair'], 1)

    def test_status_display_only(self):
        data = dict(trial=TRIAL, batch=1, zone=4, object_id='NERO_01_4', event='FACE_READY',
                    session='a'*32, index_seq=0, plate='PLATE_1', detail={})
        self.assertIsNone(self.receiver.status(encode(data)))
        self.receiver.request()
        self.receiver.receive(encode(packet(1)))
        self.assertEqual(self.receiver.status(encode(data)), data)
        self.assertIsNone(self.receiver.status(encode(data).replace('{}', '{"bad":1e400}')))
        for bad in (dict(zone=2), dict(index_seq=False), dict(plate='PLATE_2'),
                    dict(trial='old'), dict(event='INPUT_READY')):
            self.assertIsNone(self.receiver.status(encode(dict(data, **bad))))
        self.assertEqual(self.receiver.request()['pair'], 2)


if __name__ == '__main__':
    unittest.main()
