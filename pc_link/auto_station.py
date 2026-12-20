"""Inspection inbox and status checks without ROS or controller endpoints."""
import re
import sqlite3

from inspection_result import NOMINAL
from nero_feed import PAIRS
from parcel_link import BAD_DATA
from parcel_store import MAX_BYTES, check, decode, encode, sha, store, validate

EVENTS = {'INPUT_REQUEST', 'GRIP_REQUEST', 'FACE_READY', 'RELEASED', 'NERO_PLACED', 'NERO_CLEAR'}


class Receiver:
    """One new trial per process. Retry the same committed bytes, never replace a pair."""

    def __init__(self, db, trial, local, peer):
        check(isinstance(trial, str) and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,39}', trial),
              '시험 이름은 영문으로 시작하고 영문, 숫자, 밑줄로 40자 이내입니다.')
        existing = db.execute('SELECT 1 FROM deliveries WHERE batch GLOB ? LIMIT 1',
                              (trial + '_[0-9][0-9]',)).fetchone()
        check(not existing, '이미 저장된 시험 이름입니다. 저장 내용을 확인하고 새 이름을 사용하세요.')
        # parcel_store normally permits newer revisions. On this connection only,
        # forbid races between two receivers that started before either first insert.
        db.execute('''CREATE TEMP TRIGGER IF NOT EXISTS freeze_auto_pair
            BEFORE INSERT ON deliveries
            WHEN EXISTS (SELECT 1 FROM deliveries WHERE batch=NEW.batch)
            BEGIN SELECT RAISE(ABORT, 'existing auto pair'); END''')
        self.db, self.trial, self.local, self.peer = db, trial, local, peer
        self.saved = {}
        self.last_stamp = 0
        self.requested = None

    def request(self):
        pair = len(self.saved) + 1
        if pair <= PAIRS:
            self.requested = pair
            return dict(trial=self.trial, pair=pair)

    def _save(self, data, digest):
        validate(data, pair=True)
        check(data['kind'] == 'grid', 'only new grid observations are allowed')
        name = data['batch']
        pair = int(name[-2:])
        check(1 <= pair <= PAIRS and name == f'{self.trial}_{pair:02d}', 'wrong trial or pair')
        if pair in self.saved:
            return 'duplicate' if self.saved[pair] == digest else 'conflict'
        check(pair == self.requested, 'unrequested pair')
        stamps = []
        for zone, row in zip((2, 4), data['objects']):
            obs, code = row['observation'], row['type']
            check(obs['zone'] == zone and row['id'] == f'NERO_{pair:02d}_{zone}', 'wrong zone or ID')
            check(obs['status'] == 'estimated' and obs['method'] == 'rgbd_15', 'unexpected RGB-D source')
            side = obs['posture'].startswith('lying_')
            heights = NOMINAL[code][:-1] if side else NOMINAL[code][-1:]
            check(row['height'] in heights and (code, row['height']) != ('B1', 40)
                  and not (side and (code.startswith('C') or code == 'H1')), 'unsupported height or posture')
            stamps.append(obs['confirmed_ns'])
        check(self.last_stamp < stamps[0] == stamps[1] == data['revision'], 'stale pair or revision')
        try:
            outcome = store(self.db, data, pair=True)
        except sqlite3.IntegrityError:
            return 'conflict'
        if outcome != 'stored':
            return 'conflict'
        self.saved[pair] = digest
        self.last_stamp = data['revision']
        self.requested = None
        return outcome

    def receive(self, text):
        if not isinstance(text, str) or len(text) > MAX_BYTES:
            return None
        try:
            data = decode(text)
            if (not isinstance(data, dict) or data.get('from_ip') != self.peer
                    or data.get('to_ip') != self.local or not isinstance(data.get('batch'), str)
                    or data['batch'].rpartition('_')[0] != self.trial):
                return None
            digest = sha(text)
        except BAD_DATA:
            return None
        try:
            code = self._save(data, digest)
            message = data['batch']
        except BAD_DATA as exc:
            code, message = 'invalid', str(exc)[:180]
        return dict(sha256=digest, status=code, message=message)

    def status(self, text):
        """Status is informational only. A missing or delayed notice cannot advance the trial."""
        if not isinstance(text, str) or len(text) > MAX_BYTES:
            return None
        try:
            msg = decode(text)
            if not isinstance(msg, dict):
                return None
            batch, zone = msg['batch'], msg['zone']
            if (type(batch) is not int or batch not in self.saved or msg['trial'] != self.trial
                    or type(zone) is not int or zone not in (2, 4)):
                return None
            seq = (batch - 1) * 2 + int(zone == 2)
            if (msg['event'] in EVENTS and msg['object_id'] == f'NERO_{batch:02d}_{zone}'
                    and type(msg['index_seq']) is int and msg['index_seq'] == seq
                    and msg['plate'] == ('PLATE_1', 'PLATE_3', 'PLATE_2')[seq % 3]
                    and re.fullmatch('[0-9a-f]{32}', msg['session']) and isinstance(msg['detail'], dict)):
                encode(msg)  # Reject overflowing nested numeric fields before display.
                return msg
        except BAD_DATA:
            return None
