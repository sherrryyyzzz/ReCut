"""Deterministic tests of ranking hints, independent of any project or face model."""
from copy import deepcopy
import json
import unittest

import numpy as np

from algorithms.optimization.reactions import MouthActivity, bonus, explain, signal


def shot(pid='face', x=.3, ys=None):
    ys = ys if ys is not None else [.35]*20
    path = [[i/5, x, y, .20, .25] for i, y in enumerate(ys)]
    return dict(id='one', start=8., end=12., people=[pid], bodies=[],
                tracks={pid:path}, observed={pid:[p[0] for p in path]},
                view=dict(usable=87, stability=98, face=80, cuts=0),
                tracking=dict(frames=100, direct=len(path), body_direct=0))


def measured(item):
    item['reaction'] = signal(item)
    return item


def mouth(moving, count=16, slide=False):
    """Exercise local lower-face motion with a textured control region."""
    probe = MouthActivity()
    frame = np.random.default_rng(73).integers(60, 160, (100, 100, 3), dtype=np.uint8)
    for i in range(count):
        sample = frame.copy()
        if moving and i % 2:
            sample[65:72, 40:60] = 15
        if slide and i % 2:
            sample = np.roll(sample, 2, axis=1)
        probe.add(sample, i*.16, {'person':(.1, .1, .8, .8)})
    return probe.result()


class ReactionTest(unittest.TestCase):
    def test_old_and_weak_evidence_neutral(self):
        main = measured(shot())
        self.assertEqual(bonus(main, shot()), 0)
        self.assertEqual(bonus(shot(), main), 0)
        self.assertIsNone(signal({}))
        candidate = shot()
        candidate['observed']['face'] = [.2, .8]
        self.assertIsNone(signal(candidate))
        self.assertEqual(explain(main, measured(candidate)), dict(delta=0, reasons=[]))

    def test_full_frame_beats_clipping_and_partial_visibility(self):
        main = measured(shot())
        partial = measured(shot(ys=[.35]*5))
        clipped = measured(shot(x=.0))
        self.assertLess(bonus(main, partial), bonus(main, main))
        self.assertLess(bonus(main, clipped), -5)
        self.assertIn('贴边', explain(main, clipped)['reasons'][0])

    def test_empty_requires_both_detectors(self):
        main = measured(shot())
        candidate = shot()
        candidate.update(people=[], bodies=[], observed={}, tracks={})
        candidate['view']['face'] = 0
        candidate['tracking']['direct'] = 0
        self.assertLessEqual(bonus(main, measured(candidate)), -12)
        del candidate['tracking']['body_direct']
        self.assertEqual(bonus(main, measured(candidate)), 0)

    def test_group_requires_concurrent_observations(self):
        master = shot()
        peer = shot('two', x=.6)
        master['tracks'].update(peer['tracks'])
        master['observed'].update(peer['observed'])
        master['people'].append('two')
        measured(master)
        self.assertGreater(bonus(master, master), bonus(master, measured(shot())))
        master['observed']['two'] = master['observed']['two'][10:]
        master['observed']['face'] = master['observed']['face'][:10]
        self.assertEqual(signal(master)['group'], 0)

    def test_vertical_action_time_direction_and_jitter(self):
        upward = [.45]*3 + [.4, .35, .3] + [.20]*14
        main = measured(shot(ys=upward))
        self.assertEqual(main['reaction']['action'], 'up')
        for alternative in ([.35]*20, upward[::-1], [.45]*11+upward[:9]):
            other = measured(shot(ys=alternative))
            self.assertGreater(bonus(main, main), bonus(main, other))
        jitter = shot(ys=[.4]*12+[.12]+[.4]*7)
        self.assertFalse(signal(jitter)['action'])
        main['view']['cuts'] = 1
        self.assertFalse(signal(main)['action'])

    def test_body_motion_and_no_safety_edits(self):
        candidate = shot()
        candidate['bodies'] = [{'path':dict(points=[[i/5,.2,.5-i*.026,.4,.46] for i in range(16)],
                                           observed=[i/5 for i in range(16)])}]
        candidate.update(hold=['track3'], exclude=True, guard=True)
        before = deepcopy(candidate)
        result = signal(candidate)
        self.assertEqual(result['action'], 'up')
        self.assertEqual(candidate, before)
        self.assertEqual(json.loads(json.dumps(result)), result)
        measured(candidate)
        before = deepcopy(candidate)
        self.assertTrue(-18 <= bonus(candidate, candidate) <= 8)
        self.assertEqual(candidate, before)

    def test_mouth_requires_aligned_stable_samples(self):
        self.assertIsNone(mouth(True, count=5))
        self.assertEqual(mouth(False, slide=True)['active'], 0.)
        self.assertGreater(mouth(True)['active'], .5)
        probe = MouthActivity()
        for i in range(14):
            probe.add(np.zeros((100, 100, 3), np.uint8), i*.15, {'p':(.1,.1,.8,.8)})
        self.assertIsNone(probe.result())

    def test_mouth_bonus_requires_sync_and_evidence(self):
        a = shot()
        a['view']['mouth'] = mouth(True)
        b = deepcopy(a)
        b.update(id='two', paired='one', sync={'score':90})
        measured(a)
        measured(b)
        supported = bonus(a, b)
        b['sync']['score'] = 12
        self.assertEqual(bonus(a, b), supported-1)
        b['sync']['score'] = 90
        b['view']['mouth']['pairs'] = 2
        self.assertEqual(bonus(a, measured(b)), supported-1)
        b['view']['mouth'] = dict(pairs=12, active=.25)
        self.assertIsNone(signal(b)['mouth'])
        b['view']['mouth'] = mouth(True)
        b['people'] = ['unrelated']
        self.assertEqual(bonus(a, measured(b)), supported-1)

    def test_listener_bonus_requires_motion_and_synchronous_time(self):
        a = shot()
        a['view']['mouth'] = mouth(True)
        b = shot('listener', ys=[.34]*8 + [.38]*12)
        b['view']['mouth'] = mouth(False)
        b.update(id='listener', paired='one', sync={'score':95})
        measured(a)
        measured(b)
        supported = bonus(a, b)
        self.assertIn('同期可见安静的反应镜头', explain(a, b)['reasons'])
        b['paired'] = 'unmatched'
        self.assertEqual(bonus(a, b), supported-1)


if __name__ == '__main__':
    unittest.main()
