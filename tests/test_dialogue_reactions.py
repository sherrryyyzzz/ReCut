"""A reaction edit must preserve every approved picture and the speech clock."""
import unittest

from algorithms.optimization.dialogue_reactions import refine


def beats(cuts, quiet=False, movement=None):
    rows = []
    for i,cam in enumerate(cuts):
        speaker = None if quiet and cam == "y" else "x"
        rows.append(({}, {"x":1, "y":1}, .4*i, .4*(i+1), {}, speaker, 1.,
                     {"x":0., "y":(movement or {}).get(i,0.)}))
    return rows


class ReactionEditing(unittest.TestCase):
    def test_no_cutaway_for_a_still_listener_during_uncertain_speech(self):
        cuts = list("x"*8+"y"*5+"x"*8)
        self.assertEqual(refine(beats(cuts, quiet=True), cuts), ["x"]*21)
        self.assertEqual(cuts.count("y"), 5)

    def test_combined_hold_includes_previous_merges(self):
        cuts = list("x"*7+"y"*5+"x"*7+"y"*5+"x"*7)
        self.assertEqual(refine(beats(cuts, quiet=True), cuts), ["x"]*19+cuts[19:])

    def test_hold_cannot_override_listener_motion_or_missing_camera(self):
        cuts = list("x"*7+"y"*5+"x"*7)
        unknown = beats(cuts, quiet=True)
        unknown[9][1].pop("x")
        for rows in (unknown, beats(cuts, quiet=True, movement={9:.5})):
            self.assertEqual(refine(rows, cuts), cuts)

    def test_late_gesture_moves_cut_one_beat_and_preserves_duration(self):
        cuts = list("x"*7+"y"*5+"x"*7)
        rows = beats(cuts, movement={10:.65, 11:.7})
        self.assertEqual(refine(rows, cuts), list("x"*8+"y"*5+"x"*6))
        rows[12][1].pop("y")
        self.assertEqual(refine(rows, cuts), cuts)

    def test_no_shift_across_handoff_or_at_expense_of_short_next_view(self):
        for tail in (5, 7):
            cuts = list("x"*7+"y"*5+"x"*tail)
            rows = beats(cuts, movement={10:.65, 11:.7})
            if tail == 7:
                rows[12] = (*rows[12][:5], "y", *rows[12][6:])
            self.assertEqual(refine(rows, cuts), cuts)

    def test_restore_approach_only_with_quiet_tail(self):
        cuts = list("x"*7+"y"*5+"x"*7)
        rows = beats(cuts, movement={6:.25, 9:.35, 10:.35})
        self.assertEqual(refine(rows, cuts), list("x"*6+"y"*5+"x"*8))

    def test_trim_only_still_tail_of_long_insert(self):
        cuts = list("x"*7+"y"*10+"x"*7)
        rows = beats(cuts, movement={13:.6, 14:.5})
        self.assertEqual(refine(rows, cuts), list("x"*7+"y"*8+"x"*9))

    def test_empty_and_single_view_are_unchanged(self):
        for cuts in ([], ["x"]*10):
            self.assertEqual(refine(beats(cuts), cuts), cuts)

    def test_reclaim_idle_opening_to_hold_a_second_motion_through_recovery(self):
        cuts = list("x"*7+"y"*14+"x"*7)
        rows = beats(cuts, movement={12:.2, 13:.2, 16:.6, 17:.5})
        self.assertEqual(refine(rows, cuts), list("x"*11+"y"*10+"x"*7))
        rows[8][1].pop("x")
        self.assertEqual(refine(rows, cuts), cuts)

    def test_preserve_recovery_on_strong_second_movement(self):
        cuts = list("x"*7+"y"*8+"x"*7)
        rows = beats(cuts, movement={7:.55, 8:.45, 12:.5, 13:.5})
        self.assertEqual(refine(rows, cuts), cuts)

    def test_recovery_before_pause_cannot_override_a_handoff(self):
        cuts = list("x"*7+"y"*5+"x"*8)
        rows = beats(cuts, movement={10:.8, 11:.8})
        rows[14] = (*rows[14][:6], .1, rows[14][7])
        self.assertEqual(refine(rows, cuts), list("x"*8+"y"*6+"x"*6))
        rows[14] = (*rows[14][:5], "y", *rows[14][6:])
        self.assertEqual(refine(rows, cuts), list("x"*8+"y"*5+"x"*7))
