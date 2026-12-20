"""Two-sheet NERO dispatch policy. No ROS, motor commands or timers here."""
from copy import deepcopy
from dataclasses import dataclass
from secrets import token_hex


@dataclass(frozen=True)
class Parcel:
    identity: str
    # Keep the ID separate from the strict observation schema used by MoveIt.
    observation: dict

    @property
    def key(self):
        return tuple(self.observation[k] for k in ('zone', 'code', 'color', 'height_mm', 'posture'))


class Batch:
    """One start for two parcels. A worker must verify deposit, retreat and HOME."""
    order = (4, 2)

    def __init__(self):
        self.state = 'idle'
        self.serial = 0
        self.slots = {}
        self.completed = []
        self.ticket = None
        self.reason = ''
        self.pending = None

    def require(self, *states):
        if self.state not in states:
            raise ValueError(f'현재 단계에서 처리할 수 없습니다 · {self.state}')

    @property
    def zone(self):
        return next((z for z in self.order if z not in self.completed), None)

    def start(self):
        self.require('idle')
        self.slots.clear()
        self.completed.clear()
        self.state = 'collecting'
        self.reason = ''

    def observe(self, obs):
        self.require('collecting')
        zone = obs['zone']
        if zone not in self.order or zone in self.slots:
            raise ValueError('대기하던 칸의 새 관측이 아닙니다.')
        if type(obs.get('stamp_ns')) is not int or obs['stamp_ns'] <= 0:
            raise ValueError('관측 시각 오류')
        self.serial += 1
        self.slots[zone] = Parcel(f'P{self.serial:03}', deepcopy(obs))
        if len(self.slots) == len(self.order):
            self.state = 'ready'

    def dispatch(self):
        self.require('ready')
        if set(self.slots) != set(self.order) or self.zone is None:
            raise ValueError('두 칸의 확정 결과가 필요합니다.')
        self.ticket = token_hex(16)
        self.state = 'running'
        self.reason = ''
        return self.ticket, deepcopy(self.slots[self.zone])

    def stop(self, reason):
        self.require('collecting', 'ready', 'running', 'fallback', 'measuring', 'restart', 'miss')
        self.ticket = self.pending = None
        self.state = 'blocked'
        self.reason = reason or '작업 중단'

    def result(self, ticket, event, reason=''):
        """Reject stale/duplicate events, including replies to the previous attempt."""
        if not self.ticket or ticket != self.ticket:
            return False
        if event == 'blocked':
            self.stop(reason)
            return True
        self.require('running')
        if event == 'fallback':
            self.state = 'fallback'
        elif event == 'miss':
            self.state = 'miss'
            self.ticket = None
            self.reason = reason or 'G2 최초 접촉 부하 기준 미도달'
        elif event == 'home':
            self.completed.append(self.zone)
            self.ticket = None
            self.state = 'tray'
        else:
            raise ValueError('알 수 없는 동작 결과')
        return True

    def confirm_lower(self):
        self.require('fallback')
        self.state = 'running'
        return self.ticket

    def confirm_empty(self):
        self.require('tray')
        self.state = 'ready' if self.zone is not None else 'idle'

    def request_measurement(self, *, checked):
        self.require('miss')
        if checked is not True:
            raise ValueError('정지·빈손·주변과 같은 물체를 확인하세요.')
        self.state = 'measuring'
        self.pending = token_hex(16)
        return self.pending

    def measured(self, request, obs, *, replay=False):
        if not self.pending or request != self.pending:
            return False
        self.require('measuring')
        self.pending = None
        previous = self.slots[self.zone]
        if not isinstance(obs, dict) or not all(k in obs for k in previous.observation):
            self.state = 'miss'
            self.reason = '관측 항목 누락 · 다시 측정하세요.'
            return False
        parcel = Parcel(previous.identity, deepcopy(obs))
        stamp = obs.get('stamp_ns')
        if (parcel.key != previous.key or type(stamp) is not int or stamp <= 0 or
                obs.get('source') != previous.observation.get('source') or
                (stamp <= previous.observation['stamp_ns'] and not (
                    replay and obs == previous.observation and obs.get('source') == 'isolated'))):
            self.state = 'miss'
            self.reason = '동일 칸·규격·색·자세와 새 측정 시각 확인 필요'
            return False
        self.slots[self.zone] = parcel
        self.reason = ''
        # A measurement can never restart the arm by itself.
        self.state = 'restart'
        return True

    def restart(self):
        self.require('restart')
        self.state = 'ready'

    def reset_blocked(self):
        self.require('blocked')
        # A failed batch must not silently hand the other zone to the worker.
        self.slots.clear()
        self.completed.clear()
        self.state = 'idle'
        self.reason = ''
