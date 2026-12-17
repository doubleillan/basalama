import unittest

from basalama.expert_activity import ExpertActivity


class ExpertActivityTest(unittest.TestCase):
    def test_counts_exist_before_gui_opens_and_are_per_expert(self):
        activity = ExpertActivity()
        self.assertTrue(activity.feed("EXPERT_ACTIVITY 2 0123 0:3,3:2"))
        self.assertTrue(activity.feed("EXPERT_ACTIVITY 2 1203 1:4,3:1"))
        self.assertTrue(activity.feed("EXPERT_ACTIVITY 2 1203 -"))
        snapshot = activity.view()
        self.assertEqual(snapshot["layers"], [
            {"layer": 0, "tier": [3, 1], "freq": [3, 4]},
            {"layer": 1, "tier": [0, 2], "freq": [0, 3]},
        ])
        self.assertEqual(snapshot, activity.view())
        self.assertFalse(ExpertActivity().view()["supported"])

    def test_bad_frames_do_not_partially_apply(self):
        activity = ExpertActivity()
        self.assertTrue(activity.feed("EXPERT_ACTIVITY 2 0123 0:2"))
        prior = activity.view()
        for line in (
            "EXPERT_ACTIVITY 2 0123 1:1,4:9",
            "EXPERT_ACTIVITY 2 0123 1:1,1:2",
            "EXPERT_ACTIVITY 2 0123 1:4294967296",
            "EXPERT_ACTIVITY 3 0123 -",
            "EXPERT_ACTIVITY 1 0123 -",
            "EXPERT_ACTIVITY 2 0193 -",
            "XMAP experts 4 0123 1,2,3,4",
        ):
            with self.subTest(line=line):
                self.assertFalse(activity.feed(line))
                self.assertEqual(activity.view(), prior)
