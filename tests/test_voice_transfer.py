"""Do not let an active listener or a chain of remote links claim a voice."""
from unittest import TestCase
import numpy as np
from algorithms.optimization.dialogue_memory import _unrelated_motion, recover
from algorithms.optimization.dialogue_fallback import _short_returns


class VoiceTransfer(TestCase):
    def test_spontaneous_listener_activity_does_not_spread(self):
        ids = list(range(36))
        sim = np.eye(len(ids))
        sim[:16,:16] = .71
        np.fill_diagonal(sim,1.)
        # A non-discriminating face moves equally often for unrelated speech.
        samples = [(.8*i+.4,{"p":.41,"q":0.}) for i in ids]
        local = {2:"q", 4:"p"}
        self.assertEqual(recover(samples,sim,local),local)
        samples[16:] = [(.8*i+.4,{"p":0.,"q":0.}) for i in ids[16:]]
        self.assertEqual(recover(samples,sim,local)[8],"p")

    def test_distinctive_peer_signal_survives_listener_veto(self):
        ids=list(range(48))
        graph=np.zeros((48,48))
        graph[:20,:20]=.30
        cues=np.ones((48,2))*.22
        cues[:20,1]=.56
        self.assertEqual(_unrelated_motion(graph,cues,ids)[5].tolist(),[True,False])

    def scene(self):
        sim=np.eye(50)
        sim[10:13,10:13]=.72
        np.fill_diagonal(sim,1.)
        sim[10:13,31]=sim[31,10:13]=.47
        data={k:{"alt":0.,"":.49 if k==31 else 0.} for k in range(50)}
        motion={k:{"":(.03 if k in (10,11,12,31) else .007,False),
                   "alt":(.005,False)} for k in data}
        return sim,data,motion,[]

    def test_two_consistent_episodes_can_support_a_withdrawn_voice(self):
        self.assertEqual(_short_returns(*self.scene()),{10:"",11:"",12:"",31:""})

    def test_no_return_from_motion_alone_or_a_chain_of_matches(self):
        sim,data,motion,groups=self.scene()
        data[31][""]=0.
        self.assertFalse(_short_returns(sim,data,motion,groups))
        data[31][""]=.5
        sim[10:12,31]=sim[31,10:12]=0.
        self.assertFalse(_short_returns(sim,data,motion,groups))

    def test_strong_rival_missing_track_and_ambiguous_heads(self):
        sim,data,motion,groups=self.scene()
        data[10]["alt"]=data[11]["alt"]=.83
        self.assertFalse(_short_returns(sim,data,motion,groups))
        sim,data,motion,groups=self.scene()
        motion[10].pop("")
        self.assertFalse(_short_returns(sim,data,motion,groups))
        sim,data,motion,groups=self.scene()
        data[31]["alt"]=.6
        for row in motion.values():
            row["alt"]=row[""]
        self.assertFalse(_short_returns(sim,data,motion,groups))
