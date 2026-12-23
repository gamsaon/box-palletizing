"""Read-only checks from the attended console. No launcher or motion interface."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

FIELD = str(Path(__file__).resolve().parents[1] / 'inspection_demo')
if FIELD not in sys.path:
    sys.path.append(FIELD)
from local_cycle import check_home_joints


def home_issue(data, model):
    """Return a display warning for an inconsistent simulated HOME observation."""
    if (data.get('stationary') is not True or data.get('arm_fresh') is not True
            or data.get('moving') is not False):
        return '정지 피드백 대기'
    try:
        check_home_joints(np.deg2rad(data['arm_deg']), model.cfg['home_deg'])
        target = model.forward(model.home, 0.)['tcp_link']
        position = np.asarray(data['tcp_mm'], dtype=float)
        angles = np.asarray(data['rpy_deg'], dtype=float)
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in (position, angles)):
            return 'HOME 실측값 확인 필요'
        rotation = Rotation.from_euler('xyz', angles, degrees=True)
        delta = (rotation.inv() * Rotation.from_matrix(target[:3, :3])).magnitude()
        if not np.linalg.norm(position - target[:3, 3]*1000) <= 2. or not delta <= .04:
            return '저장 HOME의 팁 위치와 방향을 확인하세요.'
    except (ValueError, KeyError, TypeError) as exc:
        return str(exc) or 'HOME 실측값 확인 필요'
    return ''


def feedback_issue(data, model, after_ns):
    """Both transform and gripper feedback must postdate the simulated stop."""
    if not all(type(data.get(key)) is int and data[key] > after_ns
               for key in ('tf_stamp_ns', 'g2_stamp_ns')):
        return 'HOME 정지 후 새 팔·그리퍼 피드백 확인 필요'
    return home_issue(data, model)
