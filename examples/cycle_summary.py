"""Recalculate the published NERO timings using only anonymised durations."""
import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parents[1] / 'docs' / 'cycle_times.csv'
LABELS = {'initial': '초기 연동', 'two': '두 칸 회전', 'one': '한 칸 회전'}


def load():
    with DATA.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if Counter(r['index_mode'] for r in rows) != {'initial': 3, 'two': 7, 'one': 3}:
        raise ValueError('Expected all 13 completed linked trials')
    for i, row in enumerate(rows, 1):
        for k in ('home_s', 'total_s', 'entry_wait_s', 'place_wait_s', 'clear_wait_s'):
            row[k] = Decimal(row[k])
            if not row[k].is_finite() or row[k] < 0:
                raise ValueError(f'Invalid duration at row {i}')
        row['after_s'] = row['total_s'] - row['home_s']
        row['adjusted_s'] = row['home_s'] - row['entry_wait_s'] - row['place_wait_s']
        if (int(row['trial']) != i or row['adjusted_s'] < 0
                or row['after_s'] < row['clear_wait_s']):
            raise ValueError(f'Inconsistent trial {i}')
    return rows


def main():
    rows = load()
    print('NERO 연동 완료 기록 · 단위 초')
    print('회전 조건 | 건수 | 선택→복귀 | 복귀→투입 준비 | 전체 중앙값')
    for mode, label in LABELS.items():
        subset = [r for r in rows if r['index_mode'] == mode]
        values = [median(r[k] for r in subset) for k in ('home_s', 'after_s', 'total_s')]
        print(label, len(subset), *(f'{v:.2f}' for v in values), sep=' | ')
    total = sum(r['total_s'] for r in rows)
    clear = sum(r['clear_wait_s'] for r in rows)
    print(f'전체 {total:.2f}초 중 빈 받침 확인 {clear:.2f}초 ({100 * clear / total:.2f}%)')
    print("선택→복귀 평균 %.2f초" % mean(r['home_s'] for r in rows))
    print("투입·안착 승인 대기를 제외한 계산값 %.2f초" % mean(r['adjusted_s'] for r in rows))
    print('빈 받침 응답 대기는 다른 장비의 검사·반출과 겹칠 수 있습니다.')


if __name__ == '__main__':
    main()
