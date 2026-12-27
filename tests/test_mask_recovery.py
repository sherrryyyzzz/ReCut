"""Tests use synthetic geometry and no actual project, weights or video."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from copy import deepcopy

import numpy as np

from algorithms.optimization import mask_recovery as recovery, mosaic
from scripts.check_four_masks import coverage


def face(t,x=.3,y=.45):
    return [t,x,y,.07,.12]


def camera():
    rows = [face(n/5) for n in range(10)]
    return dict(id='A',video='v1',role='main',start=0,end=2,
                view={'cuts':0},tracking={'frames':50},people=['person'],
                tracks={'person':rows},observed={'person':[row[0] for row in rows]})


class RecoveryTests(TestCase):
    def test_keeps_the_head_when_removing_excess_padding(self):
        s = camera()
        base = [mosaic._follow(s['tracks']['person'],[],2)[0]]
        self.assertIsNone(recovery._separate(s,'person',base))
        s['tracks']['other']=[face(t,.31,.30) for t in s['observed']['person']]
        s['observed']['other']=s['observed']['person']
        revised = recovery._separate(s,'person',base)[0]
        for row,old,new in zip(s['tracks']['person'],base[0],revised):
            self.assertLess(old[2],new[2])
            self.assertLess(new[2],row[2])
            self.assertAlmostEqual(old[2]+old[4],new[2]+new[4])
        self.assertIsNone(recovery._separate(s,'person',[[[0,0.,0.,1.,1.]]]))

    def test_recovery_requires_same_face_in_two_views_and_no_rival(self):
        s = camera()
        peer = dict(deepcopy(s),id='B',start=3,end=5)
        scores = np.zeros((3,180))
        scores[:,80] = .7
        views = SimpleNamespace(raw={'A':s,'B':peer},manual=set())
        with patch.object(recovery,'_signature',return_value=80),patch.object(
                recovery,'_shirt',return_value=scores):
            def match(others):
                return recovery._distinct_track(views,s,'x',{'v1':True},others)
            self.assertIsNone(match([s]))
            self.assertEqual(match([s,peer]),'person')
            peer['tracks']['rival']=peer['tracks']['person']
            peer['observed']['rival']=peer['observed']['person']
            self.assertIsNone(match([s,peer]))

    def test_single_camera_and_neutral_shirts_abstain(self):
        s = camera()
        peer = dict(s,id='B')
        scores = np.zeros((3,180))
        scores[:,75]=.6
        with patch.object(recovery,'_shirt',return_value=scores):
            def hue(raw):
                return recovery._signature(raw,'person',{'v1':True},set())
            self.assertIsNone(hue({'A':s}))
            self.assertEqual(hue({'A':s,'B':peer}),75)
            scores.fill(0.)
            self.assertIsNone(hue({'A':s,'B':peer}))

    def test_same_body_accepts_disjoint_fragments_but_not_simultaneous_faces(self):
        s = camera()
        body = dict(owner='early',path={'points':[[i/5,.21,.38,.26,.59] for i in range(10)]})
        s['bodies']=[body]
        s['tracks']['early']=s['tracks']['person'][:4]
        s['observed']['early']=s['observed']['person'][:4]
        s['observed']['person']=s['observed']['person'][4:]
        self.assertEqual(len(recovery._fragment(s,s,'person','person')),10)
        s['observed']['person'].insert(0,.6)
        self.assertFalse(recovery._fragment(s,s,'person','person'))
        body['manual']=True
        self.assertFalse(recovery._fragment(s,s,'person','person'))

    def test_backward_flow_must_land_on_a_unique_opening_face(self):
        s=camera()
        s['observed']['person']=s['observed']['person'][5:]
        s['tracks']['first']=[face(0)]
        s['observed']['first']=[0]
        with patch.object(recovery,'_trace',return_value=[(0,.335,.51,.07,.12,1)]):
            self.assertEqual(recovery._start_fragment(True,s,'person')[0],face(0))
            s['observed']['extra']=[0]
            s['tracks']['extra']=[face(0)]
            self.assertIsNone(recovery._start_fragment(True,s,'person'))
        with patch.object(recovery,'_trace',return_value=[(0,.78,.1,.07,.12,1)]):
            self.assertIsNone(recovery._start_fragment(True,s,'person'))

    def test_existing_reselection_is_pinned_to_original_path(self):
        s = camera()
        base=[mosaic._follow(s['tracks']['person'],[],2)[0]]
        spec={'retracks':{'A':{mosaic.path_key(base[0]):[{}]}}}
        with patch.object(mosaic,'_original_paths',return_value=(base,True)),patch.object(
                recovery,'recover') as recover:
            self.assertEqual(mosaic._local_paths(None,s,'person',spec)[0],base)
            recover.assert_not_called()

    def test_missing_or_ambiguous_evidence_preserves_original_protection(self):
        raw=camera()
        raw['distant_group']=True
        views=SimpleNamespace(raw={'A':raw},files={'v1':True},manual=set(),
                              groups=[raw],blocked={'x'},conflicts={'x':{'person'}})
        with patch.object(recovery,'_group',return_value='person'),patch.object(
                recovery,'_trace') as trace:
            self.assertIsNone(recovery.recover(views,raw,'x','x',[]))
            views.conflicts={}
            views.manual.add('A')
            self.assertIsNone(recovery.recover(views,raw,'x','x',[]))
            trace.assert_not_called()
            views.manual.clear()
            trace.return_value=None
            self.assertIsNone(recovery.recover(views,raw,'x','x',[]))
            trace.return_value=[(0,.1,.5,.1,.1,0),(.04,.8,.5,.1,.1,0)]
            self.assertIsNone(recovery.recover(views,raw,'x','x',[]))

    def test_area_counts_overlapping_rectangles_once(self):
        self.assertEqual(coverage([0,0,10,10],[(0,0,5,10),(2,0,7,10)]),.7)
        self.assertEqual(coverage([0,0,10,10],[]),0)

