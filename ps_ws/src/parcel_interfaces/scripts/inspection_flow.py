"""Inspection PC event rules. No ROS, serial writes or motion side effects."""

import json

from bench_tracker import BenchTracker
from object_data import Label, ObjectData, PLATES


def unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return data


class InspectionFlow:
    def __init__(self):
        self.tracker = BenchTracker()
        self.loaded = False
        self.scanned = False
        # A failed final classification stays with the physical plate across INDEX.
        self.removals = {}
        self.unclassified = False
        self.ready_after = None

    def snapshot(self):
        state = self.tracker.snapshot()
        plate = state['plate_at_exit']
        state['removals'] = {
            p: dict(id=marker[0], size_mm=list(self.tracker.plates[p].size_mm()))
            for p, marker in self.removals.items()
        }
        state['can_remove'] = (plate in self.removals and self.ready_after == state['last_id']
                               and state['handoff_issues'] == ['LABEL_UNKNOWN'])
        if plate in self.removals:
            state['can_plan'] = False
        return state

    def invalidate(self):
        # Retain occupancy across a lost connection, but discard spatial evidence.
        self.tracker.lose_position()
        self.loaded = self.scanned = self.unclassified = False
        self.ready_after = None

    def before_motion(self, wire):
        verb = wire.split(',')[0]
        if verb == 'SPIN' and (self.scanned or self.unclassified):
            raise ValueError('Inspection already complete for this stop')
        if verb == 'INDEX':
            scan = self.tracker.snapshot()['plate_at_inspection']
            if not self.loaded or self.tracker.incoming is not None:
                raise ValueError('Entry placement, release and NERO clearance not confirmed')
            if scan in self.tracker.plates and not (self.scanned or self.unclassified):
                raise ValueError('Final inspection result and tray stop not confirmed')
        self.tracker.before_send(wire)  # Also blocks INDEX if exit still occupied.
        if verb != 'SPIN':
            self.loaded = False
        self.scanned = self.unclassified = False
        self.ready_after = None

    def accept(self, channel, payload, session):
        """Called only while a stable ROBOT stop has been verified by the bridge."""
        item = json.loads(payload, object_pairs_hook=unique_fields)
        if not isinstance(item, dict):
            raise ValueError("Expected an object")
        tracker = self.tracker
        snap = tracker.snapshot()
        if not tracker.stopped:
            raise ValueError("No confirmed stop")
        if channel == 'nero':
            obj = ObjectData.from_dict(item)
            if obj.location in ('TABLE', 'NERO') and snap['plate_at_entry'] in tracker.plates:
                raise ValueError("Entry occupied, wait for the next verified stop")
            duplicate = tracker.plates.get(obj.location) == obj
            tracker.receive_nero(obj)
            if duplicate:
                return 'DUPLICATE', obj.id
            return ('NERO_PLACED' if obj.location in PLATES else 'NERO_OBJECT'), obj.id

        if item.get('session') != session or item.get('source') != channel:
            raise ValueError("Wrong source or board session")
        after = item.get('after')
        if channel == 'vision':
            obj = ObjectData.from_dict(item.get('object'))
            scan = obj.location == snap['plate_at_inspection']
            status = item.get('status')
            if status is not None and (not scan or status not in ('confirmed', 'unclassified')):
                raise ValueError('Invalid inspection decision')
            # A stopped tray can be visible before all planned faces have been seen.
            # Only the classifier's final status can turn UNKNOWN into a removal.
            if status == 'confirmed' and obj.label == Label.UNKNOWN:
                raise ValueError('Confirmed decision requires a label')
            if scan and self.scanned and (obj.label != tracker.plates[obj.location].label
                                          or item.get('tray_stopped') is not True):
                raise ValueError('Inspection already complete for this stop')
            final_failure = status == 'unclassified'
            if final_failure and (obj.label != Label.UNKNOWN or obj.type == 'UNKNOWN'
                                  or item.get('tray_stopped') is not True or self.scanned):
                raise ValueError('Final unreadable label requires a known item and stopped tray')
            marker = self.removals.get(obj.location)
            if marker:
                expected_seq = snap['index_seq'] if scan else snap['index_seq'] - 1
                if (marker != (obj.id, session, expected_seq) or obj.label != Label.UNKNOWN
                        or (scan and not final_failure)
                        or obj.location == snap['plate_at_entry']):
                    raise ValueError('Conflicting removal decision, plate or stop')
            tracker.observe(obj, after)
            if obj.location == snap['plate_at_entry']:
                self.loaded = (obj.pose is not None and item.get('released') is True
                               and item.get('nero_clear') is True)
                return ('LOAD_ACCEPTED' if self.loaded else 'LOAD_PENDING'), obj.id
            if scan:
                if final_failure:
                    self.removals[obj.location] = (obj.id, session, snap['index_seq'])
                    self.unclassified = True
                    return 'REMOVAL_REQUIRED', obj.id
                self.scanned = (obj.label != Label.UNKNOWN and obj.type != 'UNKNOWN'
                                and item.get('tray_stopped') is True)
                return ('LABEL_CONFIRMED' if self.scanned else 'LABEL_PENDING'), obj.id
            if marker:
                self.ready_after = after
                return ('REMOVAL_READY' if self.snapshot()['can_remove']
                        else 'EXIT_PENDING'), obj.id
            return ('EXIT_OBSERVED' if tracker.snapshot()['can_plan']
                    else 'EXIT_PENDING'), obj.id

        if channel == 'panda':
            if not all(item.get(key) is True for key in ('picked', 'arm_clear', 'empty')):
                raise ValueError("Pick, arm clearance and empty plate must all be confirmed")
            plate = snap['plate_at_exit']
            marker = self.removals.get(plate)
            if marker:
                if (marker != (item.get('id'), session, snap['index_seq'] - 1)
                        or item.get('destination') != 'REJECT' or not self.snapshot()['can_remove']):
                    raise ValueError('Missing current exit observation or REJECT destination')
            elif item.get('destination') == 'REJECT':
                raise ValueError('No matching removal decision')
            picked = tracker.confirm_pick(item.get('id'), after, remove_unreadable=bool(marker))
            self.removals.pop(plate, None)
            self.ready_after = None
            return 'PLATE_EMPTY', picked.id
        raise ValueError("Unknown channel")
