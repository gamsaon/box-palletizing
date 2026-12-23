"""Passive two-sheet inspection extracted from the operator window.

The caller supplies a synthetic video and an estimator. No live stream, robot
configuration, controller or external signal is opened by this function.
"""
import yaml

from hover_camera import PrintedFloor, PROFILE, gp, lock_sheet
from local_cycle import select
from pair_cycle import Reading
from sequence_sensor import Sensor


def preview_pair(video, model):
    """Report a cleared sheet only after seeing its pattern and all 15 empty frames."""
    if len(video) != gp.BURST:
        raise ValueError('컬러·깊이 15쌍이 필요합니다.')
    gp.check_time([t for t, _, _ in video])
    floor = PrintedFloor(yaml.safe_load(PROFILE.read_text()))
    rows = model.estimate(video)
    observations = {}

    def inspect(zone, row):
        _, obs = lock_sheet(video, row, floor, model.transform, source='isolated')
        observations[zone] = obs
        return obs

    _, reasons = select(rows, (4, 2), inspect)
    empty = set()
    if any(row['status'] == 'empty' for row in rows.values()):
        sensor = Sensor()
        states = [sensor.observe_sheets(bgr, depth) for _, bgr, depth in video]
        background = floor.background(video[-1][1], gp.K)
        for index, zone in enumerate(gp.ZONES):
            if rows[zone]['status'] == 'empty':
                if floor.present(background, index) and all(s[index] == 'empty' for s in states):
                    empty.add(zone)
                else:
                    reasons[zone] = '빈 무늬판과 깊이 확인 중'
    return Reading(rows, observations, frozenset(empty), reasons, video[-1][1],
                   int(video[0][0]), int(video[-1][0]))
