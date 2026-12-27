"""Foreground framing is optional and can never make a restricted shot usable."""
from copy import deepcopy
import unittest

import numpy as np

from algorithms.optimization import foreground
from backend import projects


def wide_sequence(hits=3, *, right=False):
    shots = [
        dict(id=f'w{i}', role='main', video='wide', start=i*4., end=i*4.+4.,
             people=['p2', 'p3'], event=f'e{i}', exclude=False,
             view=dict(simultaneous=2, usable=85, face=55, cuts=0),
             tracks={'p2': [[0., .24, .23, .1, .18]], 'p3': [[0., .62, .25, .1, .18]]})
        for i in range(8)
    ]
    images = np.full((8, 144, 192), 175, dtype=np.uint8)
    corner = slice(-22, None) if right else slice(0, 22)
    images[len(images)-hits:, 122:, corner] = 30
    return shots, images


def fixture():
    doc = projects.make('foreground', 'wide angle')
    doc['videos'] = [dict(id='wide', source='wide.mp4'), dict(id='near', source='near.mp4')]
    doc['people'] = [dict(id=p, name=p) for p in ('p1', 'p2', 'p3')]
    shots, images = wide_sequence()
    foreground._group(shots, images)
    shots[-1]['role'] = 'alt'
    shots.append(dict(id='last', video='near', role='main', start=28., end=32.,
                      people=['p1'], event='e7', exclude=False))
    doc['shots'] = shots
    doc['settings']['blocked'] = ['p1']
    return doc


class ForegroundTests(unittest.TestCase):
    def test_repeated_corners_keep_same_framing_through_clean_shots(self):
        for right in (False, True):
            with self.subTest(right=right):
                shots, images = wide_sequence(right=right)
                foreground._group(shots, images)
                self.assertEqual([s['foreground_margin'] for s in shots], [.22]*8)

    def test_single_shadow_static_border_and_single_portrait_are_ignored(self):
        for count, group in ((1, 2), (8, 2), (3, 1)):
            with self.subTest(count=count, group=group):
                shots, images = wide_sequence(count)
                for s in shots:
                    s['view']['simultaneous'] = group
                foreground._group(shots, images)
                self.assertFalse(any('foreground_margin' in s for s in shots))

    def test_crowded_edges_and_internal_cuts_are_rejected(self):
        shots, images = wide_sequence()
        for s, (x, y) in zip(shots, ((.02, .23), (.86, .23), (.38, .68))):
            s['tracks']['p2'].append([3.8, x, y, .1, .18])
        shots[3]['view']['cuts'] = 1
        self.assertTrue(foreground._safe(shots[4], .78))
        self.assertTrue(all(not foreground._safe(s, .78) for s in shots[:4]))
        foreground._group(shots, images)
        self.assertFalse(any('foreground_margin' in s for s in shots[:4]))
        self.assertTrue(all('foreground_margin' in s for s in shots[4:]))

    def test_kept_and_replaced_picture_use_same_crop_and_original_sound(self):
        doc = fixture()
        before = deepcopy(doc)
        _, plan = projects.decisions(doc)
        clips = projects.clips_for(doc, 'main')
        self.assertEqual([r['action'] for r in plan], ['keep']*7 + ['replace'])
        self.assertEqual(plan[-1]['use'], 'w7')
        self.assertEqual(len(clips), 8)
        expected = dict(size=.78, points=[[0, .11, 0], [4., .11, 0]], foreground=True)
        for row, clip in zip(plan, clips):
            self.assertEqual(row['crop'], expected)
            self.assertEqual(clip['crop'], expected)
            self.assertEqual(clip['duration'], 4.)
        self.assertTrue(clips[-1]['source'].endswith('wide.mp4'))
        self.assertTrue(clips[-1]['audio']['source'].endswith('near.mp4'))
        self.assertEqual(doc, before)

    def test_switch_and_unrestricted_project_do_not_crop(self):
        for blocked, disabled, last in ((['p1'], True, 'replace'), ([], False, 'keep')):
            with self.subTest(blocked=blocked, disabled=disabled):
                doc = fixture()
                doc['settings'].update(blocked=blocked, disable_foreground=disabled)
                _, plan = projects.decisions(doc)
                self.assertEqual(plan[-1]['action'], last)
                self.assertFalse(any('crop' in row for row in plan))
                self.assertFalse(any('crop' in c for c in projects.clips_for(doc)))

    def test_margin_cannot_restore_restricted_alternative(self):
        doc = fixture()
        doc['shots'][-2]['people'].append('p1')
        _, plan = projects.decisions(doc)
        self.assertEqual(plan[-1]['action'], 'skip')
        self.assertNotIn('crop', plan[-1])
        self.assertEqual(len(projects.clips_for(doc)), 7)


if __name__ == '__main__':
    unittest.main()
