"""Offline NERO handoff messages. This module performs no I/O.

The caller supplies each request, observation and clock reading. Role names are
unverified metadata. Accepted messages cannot establish physical readiness.
"""
import re

if __package__:
    from .parcel_store import ID, MAX_BYTES, decode, encode
else:
    from parcel_store import ID, MAX_BYTES, decode, encode

# Topic names document the original std_msgs/String contract only.
REQUEST_TOPIC = '/palletizing/nero/pair/request'
REPLY_TOPIC = '/palletizing/nero/pair/reply'
STATUS_TOPIC = '/palletizing/nero/pair/status'

FIELDS = {'session', 'token', 'event', 'batch', 'zone', 'object_id'}
HEX = re.compile('[0-9a-f]{32}')
TRIAL = re.compile('[A-Za-z][A-Za-z0-9_]{0,39}')
ENTRY = ('PLATE_1', 'PLATE_3', 'PLATE_2')  # BenchTracker, after HOME, INDEX, INDEX.
EMPTY = 'panda', {'tray_empty', 'panda_clear', 'tray_stopped'}
RULES = {
    'INPUT_READY': EMPTY,
    'GRIP_VERIFIED': ('gripper', {'supported'}),
    'PLACEMENT_VERIFIED': ('inspection', {'placed', 'released'}),
    'TRAY_CLEAR': EMPTY,
}
INDEXED = {
    'INPUT_READY': ('inspection', {'tray_stopped', 'tray_empty', 'panda_clear', 'reserved'}),
    'GRIP_VERIFIED': RULES['GRIP_VERIFIED'],
    'PLACEMENT_VERIFIED': ('inspection', {'placed', 'released', 'tray_stopped'}),
    'TRAY_CLEAR': ('inspection', {'load_accepted', 'index_done', 'tray_empty', 'panda_clear', 'tray_stopped'}),
}


def indexed_fields(trial, batch, zone):
    if (type(trial) is not str or not TRIAL.fullmatch(trial) or type(batch) is not int
            or not 1 <= batch <= 11 or type(zone) is not int or zone not in (2, 4)):
        raise ValueError('Invalid trial, supply batch or zone')
    seq = 2 * (batch - 1) + int(zone == 2)
    return dict(trial=trial, index_seq=seq, plate=ENTRY[seq % 3])


def rule(request):
    return (INDEXED if 'trial' in request else RULES)[request['event']]


def valid_request(request):
    if type(request) is not dict or not FIELDS <= request.keys():
        return False
    if not (all(type(request[k]) is str and HEX.fullmatch(request[k]) for k in ('session', 'token'))
            and type(request['event']) is str and request['event'] in RULES
            and type(request['batch']) is int and request['batch'] >= 1
            and type(request['zone']) is int and request['zone'] in (2, 4)
            and type(request['object_id']) is str and ID.fullmatch(request['object_id'])):
        return False
    if 'trial' not in request:
        return request.keys() == FIELDS
    try:
        fields = indexed_fields(request['trial'], request['batch'], request['zone'])
    except ValueError:
        return False
    return (request.keys() == FIELDS | fields.keys()
            and all(type(request[k]) is type(v) and request[k] == v for k, v in fields.items())
            and request['object_id'] == f"NERO_{request['batch']:02d}_{request['zone']}")


def valid_reply(request, reply):
    """Validate a single decoded report. Callers must also consume its token once."""
    if (not valid_request(request) or type(reply) is not dict
            or reply.keys() != request.keys() | {'sender', 'evidence'}
            or any(type(reply[k]) is not type(v) or reply[k] != v for k, v in request.items())):
        return False
    sender, fields = rule(request)
    evidence = reply['evidence']
    if type(reply['sender']) is not str or reply['sender'] != sender or type(evidence) is not dict:
        return False
    extra = set()
    if 'trial' in request and sender == 'inspection':
        board = evidence.get('board_session')
        if type(board) is not str or not HEX.fullmatch(board):
            return False
        extra.add('board_session')
        if request['event'] == 'TRAY_CLEAR':
            seq = request['index_seq'] + 1
            if (type(evidence.get('next_index_seq')) is not int or evidence['next_index_seq'] != seq
                    or evidence.get('next_plate') != ENTRY[seq % 3]):
                return False
            extra.update(('next_plate', 'next_index_seq'))
    return evidence.keys() == fields | extra and all(evidence[k] is True for k in fields)


def make_reply(request, sender, evidence):
    """Peer helper. Supply independent, freshly verified evidence for this request."""
    if not valid_request(request):
        raise ValueError('Invalid pair request')
    reply = dict(request, sender=sender, evidence=evidence)
    if not valid_reply(request, reply):
        raise ValueError('Wrong sender or missing positive pair evidence')
    reply['evidence'] = evidence.copy()
    return reply


class Pending:
    """At most one outstanding challenge. Cancellation also retires the token."""
    def __init__(self):
        self.used = set()
        self.request = None

    def submit(self, request):
        self.request = None
        if request is None:
            return
        if not valid_request(request) or request['token'] in self.used:
            raise ValueError('Invalid or reused pair request')
        self.used.add(request['token'])
        self.request = request.copy()
        self.next_send = None

    def due(self, now):
        if self.request and (self.next_send is None or now >= self.next_send):
            self.next_send = now + .5
            return encode(self.request)

    def accept(self, text):
        if not self.request or self.next_send is None or type(text) is not str or len(text) > MAX_BYTES:
            return None
        try:
            reply = decode(text)
        except (ValueError, RecursionError):
            return None
        if valid_reply(self.request, reply):
            self.request = None
            return reply
