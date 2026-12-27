"""Exercise the offline benchmark without reading any recording."""
from unittest import TestCase

from scripts.blind_compare import evaluate, moments


class BlindComparison(TestCase):
    def setUp(self):
        self.labels = dict(duration=40,camera={c:c for c in "ABCD"},
            solo={"A":4.,"B":12.,"C":3.,"D":1.},
            spoken={"A":[[0.,4.]],"B":[[4.,10.],[18.,24.]],"C":[[10.,11.],[12.,14.]],"D":[[16.,17.]]},
            gestures=[dict(agent="D",start=4.2,end=5.4,form="nod")])
        self.labels["exclusive"] = [dict(agent=person,start=a,end=b) for person,a,b in
            (("A",0.,4.),("B",4.,10.),("C",10.,11.),("C",12.,14.),
             ("D",16.,17.),("B",18.,24.))]
        self.info = dict(blocked="A",timeline=[dict(start=0.,end=40.,agent="B")],
                         speakers=self.labels["exclusive"],interrupted=[])

    def test_turn_counts_and_rare_duration_are_separate(self):
        result = evaluate(self.labels,self.info)
        self.assertEqual(result["turns"],dict(A=1,B=2,C=1,D=1))
        self.assertEqual(set(result["fewest_turns"]),set("ACD"))
        self.assertEqual(result["rare_seats"],["C","D"])
        self.assertEqual(result["rare"]["solo_s"],4.)
        self.assertEqual(result["rare"]["pct"],100.)
        self.assertEqual(result["chain"]["total"],0)

    def test_successive_replies_can_be_identified_but_not_shown(self):
        self.labels["exclusive"][2]["agent"] = "B"
        result = evaluate(self.labels,self.info)
        self.assertEqual(result["chain"]["total"],2)
        self.assertEqual(result["chain"]["correct"],2)
        self.assertEqual(result["chain"]["hits"],0)
        self.labels["exclusive"][4]["start"] = 16.02
        self.assertEqual(evaluate(self.labels,self.info)["chain"]["total"],0)

    def test_preview_selection_is_symmetric_and_time_bounded(self):
        a = dict(self.info,scores=evaluate(self.labels,self.info))
        b = dict(a,timeline=[dict(start=0.,end=20.,agent="C"),dict(start=20.,end=40.,agent="B")])
        x = moments(dict(before=a,after=b,labels=self.labels))
        self.assertEqual(x,moments(dict(before=b,after=a,labels=self.labels)))
        spans,diff = x
        self.assertEqual(diff,20.)
        self.assertEqual(len(spans),3)
        self.assertTrue(all(0<=a<b<=40 and b-a==10 for a,b in spans))
        self.assertTrue(all(x[1]<=y[0] for x,y in zip(spans,spans[1:])))
