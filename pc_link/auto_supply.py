"""Encode one approved RGB-D pair without depending on the vision or robot runtime.

A grid snapshot records the supply posture in team units. The separate placement
description is a nominal target. Neither represents measured placement or a permit.
"""
import math

if __package__:
    from .parcel_store import ID, LIVE_ZONES, check, vector
else:
    from parcel_store import ID, LIVE_ZONES, check, vector


# Mirror hover_target.CATALOG for the data-only Humble container. Cuboids list
# ascending edges, cylinders diameter × length, hexagons across flats × length.
CATALOG = {
    'B1': (40, 44, 70), 'B2': (42, 45, 80), 'B3': (55, 58, 72),
    'B4': (66, 66, 70), 'B5': (45, 56, 76), 'B6': (60, 60, 110),
    'C1': (50, 80), 'C2': (63, 60), 'C3': (72, 110), 'C4': (80, 45),
    'H1': (51, 70), 'H2': (61, 50), 'H3': (69, 90),
}
_TEAM = {('B1', 44): 45, ('C2', 63): 64, ('H1', 51): 52, ('H2', 61): 62}
_FAMILY = {'B': 'cuboid', 'C': 'cylinder', 'H': 'hexagonal_prism'}


def object_id(batch, zone):
    """The trial name travels separately in the supply envelope."""
    check(type(batch) is int and batch > 0 and type(zone) is int and zone in LIVE_ZONES,
          '묶음 번호와 공급 칸 ②·④를 확인하세요.')
    name = f'NERO_{batch:02d}_{zone}'
    check(ID.fullmatch(name), '묶음 번호가 너무 깁니다.')
    return name


def team_height(code, height_mm):
    """Map only a known local edge to the ObjectData v1.0 catalogue."""
    check(type(code) is str and code in CATALOG and type(height_mm) is int
          and height_mm in CATALOG[code], '규격과 수직 변 길이를 확인하세요.')
    return _TEAM.get((code, height_mm), height_mm)


def placed(obs):
    """Describe the planned placement, retaining both local and team heights."""
    check(type(obs) is dict, '물체 관측값이 필요합니다.')
    code, h = obs.get('code'), obs.get('height_mm')
    posture, color = obs.get('posture'), obs.get('color')
    check(type(code) is str and code in CATALOG and type(h) is int and
          color in ('black', 'white') and posture in ('upright', 'side'),
          '규격·색·자세를 확인하세요.')
    dims = CATALOG[code]
    check(h in (dims[:-1] if posture == 'side' else dims[-1:]), '자세와 높이가 다릅니다.')
    check((code, h) != ('B1', 40), '높이 40 mm인 B1은 인계할 수 없습니다. 밑면을 바꿔 주세요.')
    if code[0] in 'CH':
        check(posture == 'upright' or code in ('H2', 'H3'),
              '원기둥과 대변 51 mm 육각기둥은 세워 주세요.')
        posture, h = 'upright', dims[-1]
    return dict(type=code, color=color, dimensions_mm=list(dims), posture=posture,
                height_mm=h, team_height_mm=team_height(code, h))


def _item(batch, zone, obs, row, *, isolated):
    target = placed(obs)
    code, h = target['type'], obs['height_mm']
    stamp = obs.get('stamp_ns')
    check(obs.get('source') == ('isolated' if isolated else 'live') and type(stamp) is int and 0 < stamp < 2**63
          and obs.get('zone') == zone and type(obs['zone']) is int,
          '새 실시간 공급 관측이 필요합니다.')
    check(type(row) is dict and row.get('status') == 'candidate' and row.get('frames') == 15
          and row.get('preview_only') is True and row.get('motion_allowed') is False
          and row.get('frame_id') == 'base_link' and not row.get('axis_ambiguous'),
          '15쌍의 RGB-D 영상에서 중심과 방향을 확인하세요.')
    check(all(type(row.get(k)) is type(obs[k]) and row[k] == obs[k]
              for k in ('zone', 'stamp_ns', 'code', 'color', 'posture'))
          and type(row.get('nominal_height_mm')) is int and row['nominal_height_mm'] == h
          and row.get('dims_mm', target['dimensions_mm']) == target['dimensions_mm'],
          '승인한 관측과 인식 결과가 다릅니다.')
    center, axis = row.get('base_center_mm'), row.get('closing_axis_base')
    check(vector(center, 3) and vector(axis, 3), 'NERO 기준 중심과 파지축을 확인하세요.')
    length = math.hypot(*axis[:2])
    check(length > 1e-6, '수평 파지축이 필요합니다.')
    # Preserve the input orientation even if NERO later stands a hexagon up.
    # The nominal edges above may never populate the two measured fields.
    posture = ('lying_' if obs['posture'] == 'side' else 'upright_') + _FAMILY[code[0]]
    source = dict(zone=zone, confirmed_ns=stamp, frame='base_link', xy_mm=center[:2],
                  axis_base=[v / length for v in axis[:2]], posture=posture,
                  status='estimated', method='rgbd_15', dims_mm=None, height_mm=None)
    return dict(id=object_id(batch, zone), type=code, height=team_height(code, h),
                location='TABLE', label='UNKNOWN', pose=None, observation=source)


def objects(batch, observations, rows, *, isolated=False):
    """Return the same ②,④ wire order as Feed, independent of pickup order."""
    for mapping in (observations, rows):
        check(type(mapping) is dict and mapping.keys() == LIVE_ZONES
              and all(type(z) is int for z in mapping), '공급 칸 ②·④가 모두 필요합니다.')
    items = [_item(batch, z, observations[z], rows[z], isolated=isolated) for z in sorted(LIVE_ZONES)]
    check(items[0]['observation']['confirmed_ns'] == items[1]['observation']['confirmed_ns'],
          '같은 영상에서 두 칸을 다시 확인하세요.')
    return items
