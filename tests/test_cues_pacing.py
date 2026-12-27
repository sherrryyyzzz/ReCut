"""Short reply planning only changes rewards within the admitted camera pool."""
import unittest
from algorithms.optimization.dialogue_pacing import cue_replies, anticipate, _Reply
from scripts.cues_metrics import timing


def setup():
    voices = [""] * 40
    voices[12:16] = ["answer"] * 4
    beats = [({}, {"answer": 1, "listener": 2}, 0., .4, {"answer": 0., "listener": 0.},
              cam, .9, {"answer": 0., "listener": .55}) for cam in voices]
    return beats, voices, [i in range(12,16) for i in range(40)]


class CueTests(unittest.TestCase):
    def test_answer_has_lead_and_anticipation_preserves_it(self):
        beats, voices, flags = setup()
        voices[16:19] = ["listener"]*3
        for i in range(16,19):
            beats[i] = (*beats[i][:5], voices[i], *beats[i][6:])
        cue_replies(beats, voices, flags)
        self.assertGreater(beats[11][4]["answer"], 0)
        self.assertEqual(beats[10][4]["answer"], 0)
        cuts = ["answer"]*16 + ["listener"]*24
        self.assertEqual(anticipate(beats, cuts.copy()), cuts)

    def test_missing_camera_or_protected_listener_veto(self):
        for key in ("absent", "response"):
            beats, voices, flags = setup()
            if key == "absent":
                del beats[14][1]["answer"]
            else:
                beats[14] = (*beats[14][:7], _Reply(beats[14][7], "listener"))
            cue_replies(beats, voices, flags)
            self.assertFalse(any(x[4]["answer"] for x in beats))

    def test_two_adjacent_short_replies_need_audio_support(self):
        for silent in (False, True):
            beats, voices, flags = setup()
            voices[16:18] = [None]*2
            voices[18:22] = ["listener"]*4
            if silent:
                beats = [(*x[:6], 0., x[7]) for x in beats]
            cue_replies(beats, voices, [False]*40)
            for i in (12, 18):
                self.assertEqual(beats[i][4][voices[i]] > 0, not silent)

    def test_delay_and_miss_are_different(self):
        event = dict(agent="speaker", start=10.24, end=11.04)
        self.assertEqual(timing(event, [])["status"], "missed")
        for t, delay in ((10., -240), (10.4, 160)):
            observed = timing(event, [dict(event, start=t)])
            self.assertEqual(observed["delay_ms"], delay)
            self.assertEqual(observed["status"], "late" if delay > 0 else "on_time")
