"""Two supply sheets, one tray. Recognition alone never grants motion."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    rows: dict
    observations: dict
    empty: frozenset
    reasons: dict
    image: object
    start: int
    end: int

    def key(self, zone):
        obs = self.observations.get(zone)
        if obs is None:
            return None
        if (obs['zone'] != zone or obs['stamp_ns'] != self.end or
                self.rows[zone]['status'] != 'candidate' or zone in self.reasons or zone in self.empty):
            raise ValueError('공급 칸과 측정 정보 불일치')
        return tuple(obs[name] for name in ('code', 'height_mm', 'posture', 'color'))


@dataclass(frozen=True)
class Selection:
    """Snapshot of labels, never a stored pose or a motion authorization."""
    zone: int
    first: tuple
    second: tuple
    stamp: int

    def matches(self, reading):
        if (self.zone not in (2, 4) or not self.second or not 0 < self.stamp < reading.start <= reading.end
                or reading.key(2) != self.second):
            return False
        if self.zone == 4:
            return bool(self.first and reading.key(4) == self.first)
        return self.first is None and 4 in reading.empty and reading.key(4) is None


class PairQueue:
    """Keep the remaining ② identity through HOME and require a visible empty transition."""
    def __init__(self):
        self.number = 1
        self.remaining = None
        self.need_empty = False
        self.active = None
        self.last = 0

    @property
    def zone(self):
        return 2 if self.remaining is not None else 4

    def preview(self, reading):
        if self.active or not (0 < reading.start <= reading.end and reading.end > self.last):
            raise ValueError('이전 영상 또는 작업 중 측정')
        self.last = reading.end
        if self.need_empty:
            if reading.empty != {2, 4}:
                return None, '이전 묶음 완료 · 두 칸 모두 빈 상태 확인 후 투입하세요'
            self.need_empty = False
            return None, '빈 두 칸 확인 · 다음 두 개 투입 대기'
        first, second = reading.key(4), reading.key(2)
        if self.remaining is not None:
            if 2 in reading.empty:
                raise ValueError('승인한 ②가 비었습니다. 새 물체에는 새 묶음 승인이 필요합니다.')
            if 4 not in reading.empty:
                return None, '④ 빈칸 확인 중 · 두 개 완료 전까지 재투입 금지'
            if second != self.remaining:
                return None, '② 재측정 중 · 첫 측정의 규격·자세·색과 대조'
        elif not first or not second:
            missing = '·'.join(z for z,k in [('②',second),('④',first)] if not k)
            return None, missing+' 인식 대기 · 두 칸이 모두 필요합니다'
        return Selection(self.zone, first, second, reading.end), '두 칸 측정 완료' if first else '② 재측정 완료'

    def commit(self, selection, reading):
        if (self.active or self.need_empty or selection.zone != self.zone
                or selection.stamp != self.last or not selection.matches(reading)
                or self.remaining is not None and self.remaining != selection.second):
            raise ValueError('승인 후 물체 변경 · 두 칸을 다시 측정하세요.')
        self.last = reading.end
        self.active = selection.zone
        self.remaining = selection.second

    def home(self, zone):
        if self.active != zone or zone not in (4, 2):
            raise ValueError('HOME 응답과 이번 공급 칸 불일치')
        self.active = None
        if zone == 2:
            self.remaining = None
            self.need_empty = True
            self.number += 1
