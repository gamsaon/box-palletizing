"""GUI feedback checks against an invented, stationary seven-joint model."""
from types import SimpleNamespace
import unittest

import numpy as np

from nero_auto import feedback_issue


class HomeChecks(unittest.TestCase):
    def setUp(self):
        target = np.eye(4)
        target[:3, 3] = [.10, .20, .30]
        self.model = SimpleNamespace(cfg={'home_deg': [0.] * 7}, home=np.zeros(7),
                                     forward=lambda joints, stroke: {'tcp_link': target})
        self.sample = dict(arm_deg=[0.] * 7, tcp_mm=[100., 200., 300.], rpy_deg=[0., 0., 0.],
                           stationary=True, moving=False, arm_fresh=True,
                           tf_stamp_ns=101, g2_stamp_ns=102)

    def issue(self, **changes):
        return feedback_issue(dict(self.sample, **changes), self.model, 100)

    def test_new_stopped_feedback(self):
        self.assertEqual(self.issue(), '')
        for key in ('tf_stamp_ns', 'g2_stamp_ns'):
            for stamp in (99, 100, None):
                self.assertTrue(self.issue(**{key: stamp}))
        self.assertTrue(self.issue(stationary=False))
        self.assertTrue(self.issue(arm_fresh=False))
        self.assertTrue(self.issue(moving=True))

    def test_independent_joint_and_tip_comparisons(self):
        self.assertTrue(self.issue(arm_deg=[0.] * 6 + [3.]))
        self.assertTrue(self.issue(tcp_mm=[100., 200., 305.]))
        self.assertTrue(self.issue(rpy_deg=[0., 5., 0.]))

    def test_incomplete_or_invalid_vectors(self):
        for key in ('arm_deg', 'tcp_mm', 'rpy_deg'):
            for vector in ([0., 0.], [float('nan')] * len(self.sample[key])):
                self.assertTrue(self.issue(**{key: vector}))


if __name__ == '__main__':
    unittest.main()
