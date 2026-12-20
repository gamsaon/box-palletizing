"""Replay one synthetic pair in a temporary workspace. No network, ROS or motor calls."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'pc_link'), str(ROOT / 'rgbd_training')]

from auto_station import Receiver
from auto_supply import objects
from nero_feed import Feed
from inspection_result import source_object
from pair_cycle import PairQueue, Reading
from parcel_store import check, encode, open_store


def replay(estimator, render, scene):
    """Read new synthetic frames for each check, including the remaining item."""
    from hover_camera import observation

    tick = 0

    def scan(items):
        nonlocal tick
        tick += 1
        frames = [(t + tick * 10**9, image, depth)
                  for t, image, depth in render(items, seed=tick)]
        rows = estimator.estimate(frames)
        obs = {z: observation(row, estimator.transform, source='isolated')
               for z, row in rows.items() if row['status'] == 'candidate'}
        empty = frozenset(z for z in rows if rows[z]['status'] == 'empty')
        return Reading(rows, obs, empty, {}, None, frames[0][0], frames[-1][0])

    queue = PairQueue()
    first = scan(scene)
    target, reason = queue.preview(first)
    check(target is not None and target.zone == 4, reason)
    pair = objects(queue.number, first.observations, first.rows, isolated=True)
    check([p['id'] for p in pair] == ['NERO_01_2', 'NERO_01_4'], 'unexpected wire order')
    # RFC 5737 addresses are fields in an in-memory message. No socket is opened.
    feed = Feed('192.0.2.11', '192.0.2.12', log=lambda _: None, trial='Demo', clock=lambda: 1.)
    with TemporaryDirectory() as tmp, closing(open_store(Path(tmp) / 'demo.sqlite3')) as db:
        inbox = Receiver(db, 'Demo', feed.peer, feed.local)
        feed.request(inbox.request())
        feed.camera_line(encode(dict(pair=1, rgbd_objects=pair)))
        wire = feed.outgoing()
        check(wire and inbox.receive(wire)['status'] == 'stored', 'missing snapshot')
        # Drop the first receipt and replay identical data.
        retry = inbox.receive(wire)
        check(retry['status'] == 'duplicate', 'retry was not recognized')
        feed.receipt(retry)
        count = db.execute('SELECT count(*) FROM latest_objects').fetchone()[0]
        check(count == 2 and feed.pair == 2 and not queue.active, 'unexpected state after receipt')
        for parcel in reversed(pair):
            loaded, _ = source_object(Path(tmp) / 'demo.sqlite3', feed.peer, 'Demo_01', parcel['id'])
            check(loaded == parcel, 'failed inspection lookup by ID')
        print('Pair replay | SQLite 2 -> 4 | 2 IDs | duplicate ignored | no motion')

    queue.commit(target, scan(scene))
    queue.home(4)  # simulated completion, independent of the storage receipt
    remaining = [item for item in scene if item[0] == 2]
    target, reason = queue.preview(scan(remaining))
    check(target is not None and target.zone == 2, reason)
    queue.commit(target, scan(remaining))
    queue.home(2)
    check(queue.need_empty and queue.preview(scan(scene))[0] is None,
          'new batch accepted without an intervening empty view')
    queue.preview(scan([]))
    check(not queue.need_empty and queue.number == 2, 'empty transition missing')
    print('Pair replay | simulated pickup 4 -> 2 | both empty | waiting for batch 2')
