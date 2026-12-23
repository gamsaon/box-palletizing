"""In-memory replay of two indexed handoffs, with synthetic evidence only.

No controller, ROS, camera, clock, network or hardware. The field worker is
not part of this example. A successful replay is a message-format check.
"""
from pathlib import Path
from secrets import token_hex
import sys

from local_cycle import SIGNALS, STAGES, select
from local_route import stand_path
from transfer_preview import CATALOG, grasp, settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pc_link import pair_link


def signal_request(event, batch, row, trial, ticket, token):
    """Bind an existing supply ID to the current stage and indexed plate."""
    zone = row['zone']
    request = dict(session=ticket, token=token, event=SIGNALS[event], batch=batch,
                   zone=zone, object_id=row['object_id'],
                   **pair_link.indexed_fields(trial, batch, zone))
    if not pair_link.valid_request(request):
        raise ValueError('묶음·칸과 물체 ID가 일치하지 않습니다.')
    return request


def mock_reply(request):
    """Supply a fabricated report for each step. No external messages are sent."""
    if request['event'] == 'GRIP_VERIFIED':
        return pair_link.make_reply(request, 'gripper', dict(supported=True))
    evidence = dict(board_session='b'*32, tray_stopped=True)
    if request['event'] == 'INPUT_READY':
        evidence.update(tray_empty=True, panda_clear=True, reserved=True)
    elif request['event'] == 'PLACEMENT_VERIFIED':
        evidence.update(placed=True, released=True)
    elif request['event'] == 'TRAY_CLEAR':
        seq = request['index_seq'] + 1
        evidence.update(load_accepted=True, index_done=True, tray_empty=True, panda_clear=True,
                        next_index_seq=seq, next_plate=pair_link.ENTRY[seq % len(pair_link.ENTRY)])
    return pair_link.make_reply(request, 'inspection', evidence)


def replay(first, remaining, peer=mock_reply, *, trial='Demo', batch=1):
    """Replay one confirmed pair in 4→2 order and reject an inconsistent rescan."""
    cfg, _, _ = settings(165)

    def inspect(zone, row):
        if row.get('object_id') != f'NERO_{batch:02d}_{zone}':
            raise ValueError('묶음·칸과 물체 ID가 일치하지 않습니다.')
        if row.get('code') not in CATALOG or type(row.get('height_mm')) is not int:
            raise ValueError('물체 규격과 높이를 확인하세요.')
        return grasp(cfg, row['code'], row['height_mm'])

    board = None
    results = []
    for zone, rows in ((4, first), (2, remaining)):
        chosen, rejected = select(rows, (4, 2), inspect)
        if rejected or chosen is None or chosen[0] != zone:
            raise ValueError(f'②·④ 인계 보류 · {rejected}')
        if zone == 4:
            if first[2]['status'] != 'candidate':
                raise ValueError('두 칸 모두 확정해야 합니다.')
            waiting = first[2].copy()
        elif rows[4]['status'] != 'empty' or rows[2] != waiting:
            raise ValueError('④ 빈칸과 ② 물체를 다시 확인하세요.')

        row, g = rows[zone], chosen[1]
        if g.side_hex:
            heights = [z for _, z in stand_path(g, 1, 0., 0.)]
        else:
            heights = [g.height_mm / 2]

        # Exchange data for the four external checks only. Intermediate arm
        # and camera stages are assumed. Never reuse another replay's ticket.
        ticket = token_hex(16)
        for event in STAGES:
            if event not in SIGNALS:
                continue
            req = signal_request(event, batch, row, trial, ticket, token_hex(16))
            reply = peer(req.copy())
            if not pair_link.valid_reply(req, reply):
                raise ValueError(f'현재 물체와 일치하는 외부 확인 신호가 없습니다 · {event}')
            if reply['sender'] == 'inspection':
                observed = reply['evidence']['board_session']
                if board is None:
                    board = observed
                elif observed != board:
                    raise ValueError('검사대 세션이 변경됐습니다.')
        results.append(dict(object_id=row['object_id'], plate=req['plate'],
                            next_plate=reply['evidence']['next_plate'],
                            center_heights_mm=heights))
    return results


def example():
    """A lying prism on ④ and an upright box on ②, followed by a new snapshot."""
    first = {4: dict(zone=4, status='candidate', object_id='NERO_01_4', code='H3', height_mm=69),
             2: dict(zone=2, status='candidate', object_id='NERO_01_2', code='B2', height_mm=80)}
    return first, {4: dict(zone=4, status='empty'), 2: first[2].copy()}


if __name__ == '__main__':
    print('오프라인 모의 · 합성 입력과 응답 · 실제 촬영·경로 검증·장치 명령 없음')
    for item in replay(*example()):
        h = item['center_heights_mm']
        print(f"{item['object_id']} · {item['plate']} → {item['next_plate']} · "
              f"물체 중심 높이 {h[0]:.1f} → {h[-1]:.1f} mm · 표본 최대 {max(h):.1f} mm")
