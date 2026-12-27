"""Listener coverage uses only legal cameras and existing picture edges."""
import unittest

from algorithms.optimization.dialogue_reactions import capture, refine


def setup():
    samples,beats = [],[]
    for i in range(24):
        pool = {"a":("first",98),"b":("second",98)}
        motion = {"a":.6 if 6<=i<9 else 0., "b":.8 if i==12 else 0.}
        evidence = {k:(0.,m,1.) for k,m in motion.items()}
        samples.append(({},pool,i*.4,(i+1)*.4,i*.4,evidence,()))
        beats.append(({},pool,i*.4,(i+1)*.4,{"a":0.,"b":0.},"",0.,motion))
    return samples,beats


class AdjacentReactions(unittest.TestCase):
    def test_reserve_earlier_response_and_cover_the_next_one(self):
        samples,beats = setup()
        capture(samples,beats,{"second":[(4.95,.4,.03)]})
        self.assertEqual([i for i,b in enumerate(beats) if b[4]["a"]],[6,7,8])
        self.assertEqual([i for i,b in enumerate(beats) if b[4]["b"]],list(range(9,15)))
        self.assertEqual(beats[11][7].protected,"b")

    def test_weak_motion_missing_camera_or_handoff_veto(self):
        for case in ("weak","unavailable","speaking","unknown","ambiguous"):
            samples,beats = setup()
            cues = {"second":[(4.95,.4,.03)]}
            if case=="weak":
                samples[12][-2]["b"]=(0.,.1,1.)
            if case=="unavailable":
                beats[9][1].pop("b")
            if case=="speaking":
                beats[12]=(*beats[12][:5],"a",*beats[12][6:])
                samples[12][-2]["a"]=(.65,0.,1.)
            if case=="unknown":
                beats=[(*b[:5],None,*b[6:]) for b in beats]
            if case=="ambiguous":
                cues["first"]=cues["second"]
                samples[12][-2]["a"]=(0.,.9,1.)
            capture(samples,beats,cues)
            self.assertFalse(any(b[4]["b"] for b in beats),case)

    def test_earlier_quiet_boundary_keeps_both_views_long_enough(self):
        _,beats=setup()
        cuts=list("a"*10+"b"*14)
        self.assertEqual(refine(beats,cuts),list("a"*9+"b"*15))
        self.assertEqual(cuts.count("a"),10)
        self.assertEqual(refine(beats[5:],cuts[5:]),cuts[5:])

    def test_do_not_advance_into_speech_motion_or_an_unavailable_view(self):
        for case in ("voice","mouth","motion","absent","no_response","low_quality"):
            _,beats=setup()
            if case=="voice":
                beats[9]=(*beats[9][:6],.95,beats[9][7])
            if case=="mouth":
                beats[9]=(*beats[9][:5],"a",*beats[9][6:])
            if case=="motion":
                beats[9][7]["a"]=.5
            if case=="absent":
                beats[9][1].pop("b")
            if case=="no_response":
                beats[12][7]["b"]=0.
            if case=="low_quality":
                beats[9][4]["b"]=-1.
            cuts=list("a"*10+"b"*14)
            self.assertEqual(refine(beats,cuts),cuts,case)
