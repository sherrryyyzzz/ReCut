import unittest

from algorithms.optimization.dialogue_pacing import anticipate
from algorithms.optimization.dialogue_reactions import capture, gestures


def shot():
    # Lean to one side, then reverse twice and settle.
    rows = [[i/10, .3 if i<20 else .43, .2, .2, .35] for i in range(45)]
    rows[30][1],rows[32][1] = .42,.44
    return dict(id="clip", tracks={"face":rows}, observed={"face":list(range(9))},
                view=dict(simultaneous=1,cuts=0))


def setup():
    samples,beats = [],[]
    for i in range(30):
        pool = {"x":("other",1), "y":("clip",1), "z":("third",1)}
        samples.append(({},pool,.4*(i-5),.4*(i-4),.4*i,{},()))
        beats.append(({},pool,0.,.4,{"x":3.,"y":0.,"z":0.},"x",1.,{}))
    return samples,beats


class CaptureTests(unittest.TestCase):
    def test_reject_jitter_cuts_and_excluded(self):
        row = shot()
        self.assertTrue(gestures([row]))
        self.assertFalse(gestures([dict(row,exclude=True)]))
        self.assertFalse(gestures([dict(row,view={"simultaneous":1,"cuts":1})]))
        row["tracks"]["face"][32][1] = .43
        self.assertFalse(gestures([row]))

    def test_bonus_and_protection_against_anticipation(self):
        samples,beats = setup()
        capture(samples,beats,gestures([shot()]))
        self.assertEqual([i for i,b in enumerate(beats) if b[4]["y"]],list(range(10,16)))
        beats[13][7]["x"] = .7
        cuts = list("x"*7+"y"*9+"x"*14)
        self.assertEqual(anticipate(beats,cuts.copy()),cuts)

    def test_missing_view_or_interruption_veto(self):
        for missing in (False,True):
            samples,beats = setup()
            if missing:
                beats[11][1].pop("y")
            else:
                beats[11]=(*beats[11][:5],"z",*beats[11][6:])
            capture(samples,beats,gestures([shot()]))
            self.assertFalse(any(b[4]["y"] for b in beats))

    def test_small_gesture_requires_speech_gap(self):
        samples,beats=setup()
        cues={"clip":[(3.,.15,.02)]}
        capture(samples,beats,cues)
        self.assertFalse(any(b[4]["y"] for b in beats))
        for j in range(10,14):
            beats[j]=(*beats[j][:5],None,*beats[j][6:])
        capture(samples,beats,cues)
        self.assertTrue(beats[12][4]["y"])
