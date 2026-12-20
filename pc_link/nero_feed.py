"""Data-only part of the two-zone NERO sender. No ROS, sockets or device launch."""
import re
from time import monotonic

from parcel_store import check, decode, sha, validate

PAIRS = 11


class Feed:
    """Keep one pair, freeze its bytes at first send and advance only on a matching receipt."""
    def __init__(self, local, peer, log=print, clock=monotonic, *, trial=None, notify=None):
        self.expected = trial
        self.notify = notify or (lambda *args: None)
        self.local, self.peer, self.log, self.clock = local, peer, log, clock
        self.trial = None
        self.pair = 1
        self.floor = 0
        self.armed = False
        self.requested = self.pending = self.candidate = None

    @property
    def done(self):
        return self.pair > PAIRS

    def request(self, data):
        if (self.done or type(data) is not dict or data.keys() != {'trial', 'pair'}
                or type(data['trial']) is not str or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,39}', data['trial'])
                or type(data['pair']) is not int or data['pair'] != self.pair
                or self.expected not in (None, data['trial']) or self.trial not in (None, data['trial'])):
            return
        if self.trial is None:
            self.trial = data['trial']
            self.armed = True
            self.log(f'시험 {self.trial} · 공급대 ②·④에 한 개씩 놓으세요. D435i 영상이 필요합니다.')
        if self.requested is None:
            self.notify(self.pair, 'request')
            self.log(f'{self.pair}/{PAIRS} 묶음 요청 수신 · 두 칸 모두 확정되면 자동 전송합니다.')
        self.requested = self.clock()

    def camera_line(self, line):
        if not self.trial or self.done:
            return
        line = line.strip()
        if self.pending:
            if line.startswith('Manual grid reset '):
                self.log('저장 응답 대기 중 · 현재 전송은 바뀌지 않습니다. 응답 후 전체 초기화하세요.')
            return
        if line.startswith('Manual grid reset '):
            self.candidate = None
            if line == 'Manual grid reset all':
                self.armed = True
                self.log(f'{self.pair}/{PAIRS} 묶음 · ②·④ 새 인식 대기')
            elif not self.armed:
                self.log('다음 묶음을 시작하려면 두 물체를 교체하고 전체 초기화를 누르세요.')
            return
        if not self.armed or not line.startswith('{'):
            if line.startswith('Waiting for synchronized'):
                self.log('NERO D435i 동기화 영상 대기 · 카메라 드라이버와 연결을 확인하세요.')
            return
        try:
            grid = decode(line)
            if type(grid) is not dict:
                return
            if grid.keys() == {'pair', 'rgbd_objects'}:
                check(type(grid['pair']) is int and self.pair == grid['pair'] and self.requested is not None,
                      '현재 요청한 묶음이 아닙니다.')
                check(self.clock() - self.requested <= 2, '검사대 요청이 끊겼습니다. 연결을 확인하세요.')
                items = grid['rgbd_objects']
                check(type(items) is list and len(items) == 2 and
                      [o['observation']['zone'] for o in items] == [2, 4], '②·④ 순서를 확인하세요.')
            else:
                return  # This replay only accepts the two-zone RGB-D format.
            stamps = [o['observation']['confirmed_ns'] for o in items]
            check(all(type(ts) is int and ts > self.floor for ts in stamps), '이전 물체의 확정 시각')
            check(all(o['height'] is not None for o in items), '규격 높이 미확정')
            revision = max(stamps)
            text = validate(dict(v=1, from_ip=self.local, to_ip=self.peer, kind='grid',
                                 batch=f'{self.trial}_{self.pair:02d}', revision=revision, objects=items), pair=True)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
            self.armed = False
            self.candidate = None
            self.notify(self.pair, 'invalid', str(exc))
            self.log(f'인식 보류 · {exc} · 두 물체 확인 후 전체 초기화하세요.')
            return
        if self.candidate is None:
            self.candidate = text, revision
            summary = ' / '.join(f"{o['observation']['zone']}번 {o['id']} {o['type']} {o['height']} mm"
                                 for o in items)
            self.log(f'{self.pair}/{PAIRS} 묶음 확정 · {summary} · 검사대 요청 대기')

    def outgoing(self):
        now = self.clock()
        if not self.pending:
            if not self.candidate or self.requested is None or now - self.requested > 2:
                return
            self.pending, self.floor = self.candidate
            self.candidate = None
            self.deadline, self.retry = now + 20, now
        if now >= self.deadline:
            raise TimeoutError(f'{self.pair}번 묶음 저장 응답 없음 · 저장 여부와 물체 ID를 확인하세요.')
        if now >= self.retry:
            self.retry = now + .5
            return self.pending

    def receipt(self, data):
        if (not self.pending or type(data) is not dict
                or data.keys() != {'sha256', 'status', 'message'} or data['sha256'] != sha(self.pending)
                or type(data['message']) is not str
                or data['status'] not in ('stored', 'duplicate', 'invalid', 'conflict')):
            return
        reason = ''.join(c for c in data['message'] if c.isprintable())[:256]
        if data['status'] == 'conflict':
            raise RuntimeError(f'검사대 저장 충돌 · {reason} · 공급 순서와 물체를 확인하세요.')
        self.pending = None
        self.armed = False
        if data['status'] == 'invalid':
            self.notify(self.pair, 'invalid', reason)
            self.log(f'검사대 수신 보류 · {reason} · 같은 묶음을 바로잡고 전체 초기화하세요.')
            return
        self.log(f'{self.pair}/{PAIRS} 묶음 검사대 저장 확인 · {reason}')
        self.notify(self.pair, 'done' if self.pair == PAIRS else 'stored', reason)
        self.pair += 1
        self.requested = None
        if self.done:
            self.log('22개 인식 전송 완료 · 마지막 두 물체의 하단 검사와 투입 순서를 확인하세요.')
        else:
            self.log('두 물체 처리 후 새 묶음을 준비하세요.')
