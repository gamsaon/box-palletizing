"""Two-sheet capture trigger. No object labels, model predictions or robot commands."""
import cv2
import numpy as np

if __package__:
    from .recording import CROP, EMPTY, FACTOR, MASKS, ZONES
else:
    from recording import CROP, EMPTY, FACTOR, MASKS, ZONES


_OPEN = np.ones((5, 5), np.uint8)
_CLOSE = np.ones((9, 9), np.uint8)
_MASKS = tuple(MASKS[z][CROP] for z in ZONES)
_EDGES = tuple(m - cv2.erode(m, _OPEN) for m in _MASKS)
_BOTH = cv2.dilate(_MASKS[0] | _MASKS[1], _CLOSE)
_FLOOR = EMPTY[CROP].astype(np.float32)
_VALID = np.isfinite(_FLOOR) & (_FLOOR > 0)


class Sensor:
    """Detect occupancy and changes. The caller times consecutive stable frames."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._anchor = None

    @staticmethod
    def _sheet(foreground, raised, valid, mask, edge):
        if np.count_nonzero(valid & mask) < .80 * cv2.countNonZero(mask):
            return 'waiting'
        # Suppress printed texture and single-pixel depth noise before filling holes.
        blob = cv2.morphologyEx(foreground & mask, cv2.MORPH_OPEN, _OPEN)
        blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, _CLOSE)
        if cv2.countNonZero(blob & edge) >= 55:
            return 'moving'
        _, labels, stats, _ = cv2.connectedComponentsWithStats(blob)
        areas = stats[1:, cv2.CC_STAT_AREA]
        if not areas.size or areas.max() < 90:
            return 'empty' if np.count_nonzero(raised & mask) < 180 else 'waiting'
        if np.count_nonzero(areas >= 145) != 1 or not 400 <= areas.max() <= 9500:
            return 'waiting'
        # A little depth support is sufficient even with a reflective white surface.
        if np.count_nonzero(raised & (labels == 1 + areas.argmax())) < 100:
            return 'waiting'
        return 'ready'

    def observe_sheets(self, bgr, depth):
        """Per-sheet observations. Motion across the view invalidates both sheets."""
        gray = cv2.cvtColor(bgr[CROP], cv2.COLOR_BGR2GRAY)
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._anchor is None:
            self._anchor = smooth
        elif np.count_nonzero((cv2.absdiff(smooth, self._anchor) > 20) & _BOTH) > 100:
            self._anchor = smooth
            return ('moving', 'moving')
        d = depth[CROP]
        valid = _VALID & (d > 0) & np.isfinite(d)
        height = (_FLOOR - d) * FACTOR[CROP]
        if np.count_nonzero(valid & (height > 135) & _BOTH) > 80:
            return ('moving', 'moving')
        raised = valid & (height > 14)
        foreground = (raised | (gray < 93) | (gray > 214)).astype(np.uint8)
        states = [self._sheet(foreground, raised, valid, m, e)
                  for m, e in zip(_MASKS, _EDGES)]
        if 'moving' in states:
            return ('moving', 'moving')
        return tuple(states)

    def observe(self, bgr, depth):
        """Preserve the original simultaneous two-sheet trigger."""
        states = self.observe_sheets(bgr, depth)
        return states[0] if states[0] == states[1] else 'waiting'
