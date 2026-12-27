from unittest import TestCase
import numpy as np
from algorithms.optimization import dialogue_fallback as fb, dialogue_reactions as reactions


def observations():
    samples = [(dict(id="a"),{"B":("b",1),"C":("c",1)},k*.8,k*.8+.8) for k in range(30)]
    lips = [(k*.8+.4,{"":0.,"B":0.,"C":0.}) for k in range(30)]
    sim = np.zeros((30,30))
    sim[:10,:10] = sim[10:,10:] = .7
    np.fill_diagonal(sim,1.)
    motion = {k:(.017 if k<10 else .005,True) for k in range(30)}
    return samples,lips,sim,motion


class VoiceFallback(TestCase):
    def test_recover_only_the_distinct_voice(self):
        rows,lips,sim,motion = observations()
        votes = {2:"C"}
        actual = fb.recover(rows,lips,sim,votes,{"b":motion})
        self.assertEqual(actual,{i:"B" for i in range(10)})
        self.assertEqual(votes,{2:"C"})
        self.assertEqual(fb.recover(rows,lips,sim,{},{"a":motion}),{i:"" for i in range(10)})

    def test_no_assignment_for_tied_activity_silent_audio_or_unclipped_listener(self):
        rows,lips,sim,motion = observations()
        self.assertFalse(fb.recover(rows,lips,sim,{},{"b":motion,"c":motion}))
        self.assertFalse(fb.recover(rows,lips,None,{},{"b":motion}))
        self.assertFalse(fb.recover(rows,lips,np.eye(30),{},{"b":motion}))
        free = {k:(v,False) for k,(v,_) in motion.items()}
        self.assertFalse(fb.recover(rows,lips,sim,{},{"b":free}))

    def test_reliable_mouth_takes_precedence(self):
        rows,lips,sim,motion = observations()
        for _,r in lips[:10]:
            r["C"] = .82
        self.assertFalse(fb.recover(rows,lips,sim,{},{"b":motion}))

    def test_recover_intermittent_loss_from_disjoint_anchors(self):
        rows,lips,sim,motion = observations()
        votes = {0:"B",2:"B",4:"B"}
        for k in votes:
            lips[k][1]["B"]=.85
        lips[7][1].pop("B")
        sim[8,:]=sim[:,8]=0.
        result=fb.recover(rows,lips,sim,votes,{})
        self.assertEqual(result[6],"B")
        self.assertTrue({7,8,10}.isdisjoint(result))

    def test_protect_camera_restrictions_in_a_late_response(self):
        samples = [(None,{"C":(0.,0.,0.)},None)]*24
        beats = [(None,{"B":1,"C":1},0,.4,{"B":0.,"C":1.},"C",1,{"B":.51}) for i in range(24)]
        beats[11][1].pop("B")
        reactions.allow_recovery(samples,beats)
        self.assertEqual(beats[11][4]["B"],0.)
        self.assertEqual(beats[0][4]["B"],0.)
