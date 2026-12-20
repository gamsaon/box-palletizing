"""Recognition state for the four-zone preview. No arm or gripper commands."""
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np

from object_identity import MODELS, STABLE_FRAMES, TOLERANCE_MM, identify_object


# A hit is one distinct RGB-D exposure. Reuse the existing count, but allow
# gaps. The timeout concerns recognition only, never motion or gripper state.
NO_MATCH_NS = 3_000_000_000
STALE_NS = 1_000_000_000
ID_OBSERVATION_NS = 1_000_000_000  # preview only, from first complete match


def box_faces(dims):
    """Each distinct support face as (short side, long side, vertical edge)."""
    edges = sorted(dims)
    return tuple(dict.fromkeys(tuple(edges[:i] + edges[i+1:] + [h])
                               for i, h in enumerate(edges)))


def first_free_id(samples):
    return 1 + max((int(name.removeprefix("OBJ_")) for name, _ in samples.values() if name),
                   default=0)


def overlaps_prism(width, length, height, samples):
    """Do not resolve an ambiguous side view as a box by dimensions alone."""
    for key, nominal in MODELS["H"].items():
        flats, span = samples[key][1] if key in samples else nominal
        if max(abs(width-2*flats/np.sqrt(3.)), abs(length-span), abs(height-flats)) <= TOLERANCE_MM:
            return True
    return False


def preview_identity(obj, history=None):
    # The common catalogue accepts unordered box edges with no pose. Keep the
    # real vertical axis in the preview instead of sorting the observation.
    if obj.get("pose_kind") == "lying_cuboid" and obj["class"] == "B":
        obj = dict(obj, pose_kind=None)
    return identify_object(obj, history)


def sample_id(obj, dimensions, samples):
    """One exposure, before the consecutive-frame filter used by the arm."""
    if not dimensions:
        return None
    side = obj.get("pose_kind") == "lying_cuboid" and obj["class"] == "B"
    if side and (len(dimensions) != 3 or overlaps_prism(*dimensions, samples)):
        return None
    single = preview_identity(obj)
    if single["status"] in ("unmeasured", "ambiguous"):
        return None
    # Use the operator's dimensions for this batch. In particular, B3 is
    # 55 x 57 x 71 here. Do not rewrite the common STL catalogue.
    measured = sorted(dimensions) if side else dimensions
    candidates = [key for key, (_, ref) in samples.items()
                  if key[0] == obj["class"] and len(ref) == len(dimensions)
                  and all(abs(a-b) <= TOLERANCE_MM for a, b in zip(measured, ref))]
    if len(candidates) != 1 or single.get("id") not in (None, candidates[0]):
        return None
    return candidates[0]


def footprint(green, height, corners, outline=None):
    """Return a visible raised region, 'empty', or 'blocked' for unknown occupancy.

    Use the same minimum feature size and valid-depth fraction as grid_depth.
    A missed YOLO detection is different from a visibly empty mat.
    """
    if height is None:
        return "blocked", None
    polygon = np.rint(corners).astype(np.int32)
    x, y, w, h = cv2.boundingRect(polygon)
    if x < 0 or y < 0 or x+w > height.shape[1] or y+h > height.shape[0]:
        return "blocked", None
    inside = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), polygon-[x, y], 1).astype(bool)
    crop = np.s_[y:y+h, x:x+w]
    z = height[crop]
    valid = np.isfinite(z) & inside
    if valid.sum() < .8*inside.sum():
        return "blocked", None
    mat = green[crop] != 0
    # Shadows and the green cast on black plastic overlap the mat in HSV.
    # Segment the raised population per zone, using colour only to verify emptiness.
    heights = np.where(valid, z, 0).clip(0, 255).astype(np.uint8)
    threshold = cv2.threshold(heights[valid], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    raised = valid & (z > max(10., threshold))
    kernel = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(raised.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    # A verified white silhouette may have displaced stereo edges. Accept only
    # a complete colour contour inside the square, with overlapping relief.
    # A separate raised component still blocks the square.
    if outline is not None:
        hull = np.asarray(outline, dtype=np.int32)
        if any(cv2.pointPolygonTest(polygon, tuple(map(float, p)), False) <= 0 for p in hull):
            return "blocked", None
        white = cv2.fillConvexPoly(np.zeros_like(clean), hull-[x, y], 1)
        if not (white & clean).any():
            return "blocked", None
        clean |= white
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    regions = [i for i, (_, _, width, length, area) in enumerate(stats[1:], 1)
               if min(width, length) >= 12 and area >= 12*12]
    if not regions:
        if np.count_nonzero(mat & valid & (np.abs(z) < 10.)) >= .8*valid.sum():
            return "empty", None
        return "blocked", None
    if len(regions) != 1:
        return "blocked", None
    i = regions[0]
    if outline is not None:
        a, b, width, length = cv2.boundingRect(hull)
        return "occupied", (a, b, a+width, b+length)
    region = labels == i
    boundary = inside & ~cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if (region & boundary).any():
        return "blocked", None
    a, b, width, length = map(int, stats[i, :4])
    return "occupied", (x+a, y+b, x+a+width, y+b+length)


def same_region(a, b):
    """Associate consecutive silhouettes of a stationary item by overlap."""
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - dx*dy)
    return dx*dy > .5*union


@dataclass
class Track:
    number: int
    region: tuple
    signature: tuple = ()
    hits: int = 0
    missing_ns: int = 0
    previous_ns: int = -1
    confirmed_ns: int = 0
    observed_ns: int = 0

    def update(self, stamp, signature, min_observation_ns=0):
        delta = stamp-self.previous_ns if self.previous_ns >= 0 else 0
        self.previous_ns = stamp
        # Missing detections may interrupt a match. Only a new matching exposure
        # can finish the observation. Pauses and stale frames do not advance it.
        if self.signature and 0 < delta < STALE_NS:
            self.observed_ns += delta
        if signature:
            if self.signature != signature:
                self.observed_ns = self.hits = self.confirmed_ns = 0
                self.signature = signature
            self.hits = min(self.hits+1, STABLE_FRAMES)
            self.missing_ns = 0
            if (self.hits == STABLE_FRAMES and not self.confirmed_ns
                    and self.observed_ns >= min_observation_ns):
                self.confirmed_ns = stamp
        elif 0 < delta < STALE_NS:
            self.missing_ns += delta
            if self.missing_ns >= NO_MATCH_NS and not self.confirmed_ns:
                self.hits = self.observed_ns = 0
                self.signature = ()


class Batch:
    """Lock a complete measurement for display until an explicit release."""

    def __init__(self, samples, *, min_observation_ns=0):
        self.samples = samples
        self.min_observation_ns = min_observation_ns
        self.tracks = {}
        self.locked = {}
        self.used = set()
        self.next_id = first_free_id(samples)
        self.serial = 0
        self.last_ns = -1

    def pause(self):
        for track in self.tracks.values():
            track.previous_ns = -1

    def reset(self, zone=None):
        """A single release retires its ID. Reset-all starts a new test batch."""
        if zone is None:
            self.tracks.clear()
            self.locked.clear()
            self.used.clear()
            self.next_id = first_free_id(self.samples)
            self.serial = 0
        else:
            self.tracks.pop(zone, None)
            self.locked.pop(zone, None)

    def transfer_complete(self, zone, confirmed_ns, result):
        """Accept a successful FeedParcel result only for the dispatched lock."""
        row = self.locked.get(zone)
        if (not row or row["confirmed_ns"] != confirmed_ns or
                row["object_id"] != result.object_id or not result.placed or
                not result.arm_clear or result.outcome != result.OUTCOME_PLACED):
            return False
        self.reset(zone)
        return True

    def assign(self, rows, stamp):
        fresh = stamp > self.last_ns
        self.last_ns = max(self.last_ns, stamp)
        for row in rows:
            zone = row["zone"]
            if zone in self.locked:
                row.clear()
                row.update(deepcopy(self.locked[zone]))
                continue
            if not fresh:
                row["status"] = "blocked"
                continue
            status = row["status"]
            if status in ("empty", "multiple"):
                self.tracks.pop(zone, None)
                continue
            region = row.get("region")
            if status != "occupied" or region is None:
                if zone in self.tracks:
                    self.tracks[zone].previous_ns = -1
                continue
            track = self.tracks.get(zone)
            if track is None or not same_region(track.region, region):
                self.serial += 1
                track = self.tracks[zone] = Track(self.serial, region)
            obs = row["items"][0] if row["items"] else None
            key = obs.get("model") if obs else None
            # The upright cylinder has no separate pose_kind.
            complete = (key in self.samples and
                        obs.get("xy_mm") is not None and obs.get("axis_base") is not None)
            signature = ()
            if complete:
                # A new proposed vertical edge must earn its own three hits.
                edge = tuple(obs.get("height_choices_mm", ())) or obs.get("nominal_height_mm")
                signature = key, obs["pose"], edge
            track.update(stamp, signature, self.min_observation_ns)
            row.update(track_id=track.number, hits=track.hits,
                       missing_s=round(track.missing_ns/1e9, 3))
            if self.min_observation_ns:
                row.update(observed_ns=track.observed_ns, required_ns=self.min_observation_ns)
            if track.confirmed_ns:
                model, pose, _ = track.signature
                preferred = self.samples[model][0]
                if not preferred or preferred in self.used:
                    preferred = f"OBJ_{self.next_id:03d}"
                    self.next_id += 1
                self.used.add(preferred)
                obs["object_id"] = preferred
                state = "estimated" if obs.get("method") in ("white_profile", "surface_model") else "matched"
                original_pose = ((model in ("B1", "B3") and pose == "upright_cuboid")
                                 or (model == "C4" and pose in (None, "upright_cylinder"))
                                 or (model == "H1" and pose == "lying_hexagonal_prism"))
                if state == "matched" and (not original_pose or obs.get("extended")):
                    # Only the original four setups have a matching offline scene.
                    state = "measured_only"
                row.update(status=state, locked=True, confirmed_ns=stamp,
                           object_id=preferred, confirmed_model=model, confirmed_pose=pose)
                self.locked[zone] = deepcopy(row)
                del self.tracks[zone]
            elif track.missing_ns >= NO_MATCH_NS:
                row["status"] = "unrecognized"
            else:
                row["status"] = "pending"
        # Only the planner can decide whether both approach and retreat exist.
        return planning_order(rows)


def confirmation_order(rows):
    """Old recordings lack confirmation times, so break ties by zone number."""
    current = (row for row in rows if row["status"] in ("matched", "estimated", "measured_only"))
    return [row["zone"] for row in sorted(current, key=lambda r: (r.get("confirmed_ns", 0), r["zone"]))]


def planning_order(rows):
    """An outline-only height estimate must not become a motion target."""
    return confirmation_order(row for row in rows if row["status"] == "matched")
