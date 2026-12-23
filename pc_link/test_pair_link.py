"""Synthetic handoff requests. No ROS, devices, sockets or saved data."""
import unittest

if __package__:
    from . import pair_link as link
else:
    import pair_link as link

REQ = dict(session='a'*32, token='b'*32, batch=1, zone=2, object_id='NERO_01_2',
           event='INPUT_READY')
TRAY = dict(tray_empty=True, panda_clear=True, tray_stopped=True)
CASES = [('INPUT_READY', 'panda', TRAY), ('GRIP_VERIFIED', 'gripper', dict(supported=True)),
         ('PLACEMENT_VERIFIED', 'inspection', dict(placed=True, released=True)),
         ('TRAY_CLEAR', 'panda', TRAY)]


class Protocol(unittest.TestCase):
    def test_roles_evidence_and_immutable_echo(self):
        for event, sender, evidence in CASES:
            request = dict(REQ, event=event)
            values = evidence.copy()
            msg = link.make_reply(request, sender, values)
            values.clear()
            self.assertEqual(msg, dict(request, sender=sender, evidence=evidence))
            self.assertTrue(link.valid_reply(request, msg))
            for key in msg:
                self.assertFalse(link.valid_reply(request, {k: v for k, v in msg.items() if k != key}))
            for bad in (None, [], {}, dict(evidence, extra=True)):
                self.assertRaises(ValueError, link.make_reply, request, sender, bad)
            for key in evidence:
                for wrong in (False, 1, 1., 'true', None):
                    self.assertRaises(ValueError, link.make_reply, request, sender,
                                      dict(evidence, **{key: wrong}))
            self.assertRaises(ValueError, link.make_reply, request, 'nero', evidence)
            self.assertFalse(link.valid_reply(request, dict(msg, extra=True)))
            for name, wrong in dict(session='5'*32, token='2'*32, batch=2, zone=4,
                                    object_id='P2-2', event='BAD').items():
                self.assertFalse(link.valid_reply(request, dict(msg, **{name: wrong})))

    def test_strict_values(self):
        good = link.make_reply(REQ, 'panda', TRAY)
        for key, value in [('zone', True), ('batch', True), ('batch', 0), ('batch', 1.),
                           ('zone', 2.), ('zone', 1), ('session', 'A'*32), ('token', 'a'*31),
                           ('token', 4), ('event', []), ('object_id', ''), ('extra', False)]:
            bad = dict(REQ, **{key: value})
            self.assertFalse(link.valid_request(bad))
            self.assertFalse(link.valid_reply(REQ, dict(good, **{key: value})))
            self.assertRaises(ValueError, link.make_reply, bad, 'panda', TRAY)
        for bad in (None, True, [], {}):
            self.assertFalse(link.valid_reply(bad, good))
            self.assertFalse(link.valid_reply(REQ, bad))

    def test_cancel_duplicate_malformed_and_retransmit(self):
        p = link.Pending()
        msg = link.encode(link.make_reply(REQ, 'panda', TRAY))
        request = REQ.copy()
        p.submit(request)
        request['batch'] = 52
        self.assertIsNone(p.accept(msg))
        self.assertEqual(link.decode(p.due(1)), REQ)
        self.assertIsNone(p.due(1.4))
        self.assertTrue(p.due(1.5))
        for bad in ('', 'null', '{', '['*2000, msg+' '*link.MAX_BYTES,
                    msg.replace('"panda_clear":true', '"panda_clear":false,"panda_clear":true'),
                    msg.replace('"batch":1', '"batch":1,"batch":1')):
            self.assertIsNone(p.accept(bad))
        self.assertEqual(p.accept(msg), link.decode(msg))
        self.assertIsNone(p.accept(msg))
        self.assertIsNone(p.due(10))
        self.assertRaises(ValueError, p.submit, REQ)
        new = dict(REQ, token='7'*32)
        p.submit(new)
        self.assertTrue(p.due(10))
        self.assertIsNone(p.accept(msg))
        p.submit(None)
        self.assertIsNone(p.accept(link.encode(link.make_reply(new, 'panda', TRAY))))
        self.assertIsNone(p.due(20))
        self.assertRaises(ValueError, p.submit, new)

    def test_indexed_handoff(self):
        # Supply messages list 2 then 4. The simulated pickup order is 4 then 2.
        plates = ('PLATE_1', 'PLATE_3', 'PLATE_2')
        board = dict(board_session='c' * 32)
        cases = [
            ('INPUT_READY', 'inspection', dict(TRAY, **board, reserved=True)),
            ('GRIP_VERIFIED', 'gripper', dict(supported=True)),
            ('PLACEMENT_VERIFIED', 'inspection', dict(board, placed=True, released=True, tray_stopped=True)),
            ('TRAY_CLEAR', 'inspection', dict(TRAY, **board, load_accepted=True, index_done=True)),
        ]
        pending = link.Pending()
        previous = None
        for seq in range(22):
            batch, zone = seq // 2 + 1, (4, 2)[seq % 2]
            fields = link.indexed_fields('Demo', batch, zone)
            self.assertEqual(fields, dict(trial='Demo', index_seq=seq, plate=plates[seq % 3]))
            for step, (event, sender, evidence) in enumerate(cases):
                request = dict(REQ, **fields, token=f'{4 * seq + step:032x}', batch=batch, zone=zone,
                               object_id=f'NERO_{batch:02d}_{zone}', event=event)
                if event == 'TRAY_CLEAR':
                    evidence = dict(evidence, next_index_seq=seq + 1, next_plate=plates[(seq + 1) % 3])
                pending.submit(request)
                self.assertEqual(link.decode(pending.due(seq + step / 4)), request)
                self.assertIsNone(pending.accept(previous))
                reply = link.make_reply(request, sender, evidence)
                previous = link.encode(reply)
                self.assertEqual(pending.accept(previous), reply)
                self.assertIsNone(pending.accept(previous))

    def test_indexed_identity_and_next_plate(self):
        request = dict(REQ, event='TRAY_CLEAR', **link.indexed_fields('Demo', 1, 2))
        evidence = dict(TRAY, board_session='a' * 32, load_accepted=True, index_done=True,
                        next_index_seq=2, next_plate='PLATE_2')
        reply = link.make_reply(request, 'inspection', evidence)
        for change in (dict(zone=4), dict(batch=2), dict(index_seq=True), dict(object_id='NERO_01_4'),
                       dict(trial='bad name'), dict(plate='PLATE_1'), dict(batch=12)):
            self.assertFalse(link.valid_request(dict(request, **change)))
        for key in ('trial', 'index_seq', 'plate'):
            self.assertFalse(link.valid_request({k: v for k, v in request.items() if k != key}))
            self.assertFalse(link.valid_reply(request, {k: v for k, v in reply.items() if k != key}))
        for change in (dict(trial='Other'), dict(index_seq=True), dict(plate='PLATE_1'), dict(sender='panda')):
            self.assertFalse(link.valid_reply(request, dict(reply, **change)))
        for change in (dict(next_index_seq=1), dict(next_index_seq=2.), dict(next_plate='PLATE_3'),
                       dict(board_session=''), dict(board_session=None), dict(index_done=False),
                       dict(load_accepted=1), dict(tray_empty=False), dict(extra=True)):
            self.assertFalse(link.valid_reply(request, dict(reply, evidence=dict(evidence, **change))))
        for key in evidence:
            bad = {k: v for k, v in evidence.items() if k != key}
            self.assertRaises(ValueError, link.make_reply, request, 'inspection', bad)


if __name__ == '__main__':
    unittest.main()
