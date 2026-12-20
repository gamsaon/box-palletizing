"""HOME feedback check used by power_on. The separate transfer protocol is out of scope."""
import numpy as np
from hover_target import vec

HOME_ERROR_DEG = 1.


def check_home_joints(raw_rad, home_deg):
    """Compare the seven unmodified encoders with the saved HOME, including J7."""
    raw = vec(raw_rad, 7)
    home = vec(home_deg, 7)
    outside = (raw < np.deg2rad(home - HOME_ERROR_DEG)) | (raw > np.deg2rad(home + HOME_ERROR_DEG))
    if outside.any():
        error = np.rad2deg(raw) - home
        detail = ' · '.join(f'J{i+1} {error[i]:+.4f}°' for i in np.flatnonzero(outside))
        raise ValueError(f'저장 HOME 관절 편차 ±{HOME_ERROR_DEG:g}° 초과 · {detail} · 실제 자세를 확인하세요.')
