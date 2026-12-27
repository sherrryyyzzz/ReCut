"""Identity links select the style owner, never a previous camera's box."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from backend import projects
from algorithms.optimization import mosaic


def shot(sid, cam, pid, x):
    return dict(id=sid, role="main", video=cam, start=0., end=2., event="", exclude=False,
                people=[pid], face_people=[pid], tracking={"frames":60}, incomplete={},
                tracks={pid:[[i/5, x, .4, .1, .16] for i in range(11)]})


def hit(source="first", target="p9"):
    return {"p6":dict(target=target, source=source, score=.81)}


class TestCameraMasks(TestCase):
    def setUp(self):
        self.doc = d = projects.make("fixture", "跨镜头")
        d["videos"] = [dict(id=c, role="main", source=c+".mp4") for c in ("a", "b")]
        d["people"] = [dict(id=p, name=p) for p in ("p6", "p4", "p9")]
        d["shots"] = [shot("first", "a", "p6", .1), shot("other", "a", "p4", .4),
                      shot("second", "b", "p9", .74), shot("again", "b", "p6", .52)]
        self.style = dict(style="coarse", strength=155, size=115)
        self.state = d["settings"]
        self.state.update(blocked=["p6"], mosaic=["p6"], mosaic_styles={"p6":self.style})
        matcher = patch("algorithms.detection.mask_links.match", return_value={"second":hit()})
        self.match = matcher.start()
        self.addCleanup(matcher.stop)

    def test_motion_path_is_private_reviewable_and_adjustable(self):
        shot = self.doc["shots"][0]
        moving = [[0.,.2,.3,.2,.2],[2.,.5,.3,.2,.2]]
        shot["motion_masks"] = {"p6": moving}
        self.style["size"] = 100
        picked = projects.mask_samples(self.doc, "p6")[0]
        self.assertEqual(picked["mosaic"], [moving])
        public = projects.public(self.doc)
        self.assertNotIn("motion_masks", public["shots"][0])
        self.assertTrue(public["plan"][0]["mosaic_review"])
        self.assertEqual(projects.clips_for(self.doc)[0]["mosaic"], [moving])
        key = picked["mosaic_keys"][0]
        self.style["offsets"] = {"first":{key:[[0.,.07,0.]]}}
        adjusted = projects.decisions(self.doc)[1][0]
        self.assertAlmostEqual(adjusted["mosaic"][0][0][1], .27)
        self.assertEqual(moving[0][1], .2)

    def test_motion_does_not_displace_old_corrections_or_create_targets(self):
        self.style["size"] = 100
        base = projects.decisions(self.doc)[1][0]
        self.style["offsets"] = {"first":{base["mosaic_keys"][0]:[[0.,.03,0.]]}}
        corrected = projects.decisions(self.doc)[1]
        for shot in self.doc["shots"][:2]:
            shot["motion_masks"] = {"p6":[[0.,.3,.2,.2,.2]]}
        self.assertEqual(projects.decisions(self.doc)[1], corrected)

    def test_reidentified_face_uses_actual_coordinates_with_one_shared_style(self):
        before = deepcopy(self.doc)
        shots, choices = projects.decisions(self.doc)
        self.assertEqual([c["action"] for c in choices], ["mosaic","keep","mosaic","mosaic"])
        self.assertEqual(shots[2]["people"], ["p9"])
        self.assertEqual(mosaic.targets(shots[2], {"p6"}), {"p6"})
        self.assertEqual(choices[2]["mosaic_owners"], ["p6"])
        link = choices[2]["mosaic_links"]["p6"]
        self.assertEqual((link["kind"],link["target"],link["camera"]), ("face","p9",True))
        self.assertTrue(choices[2]["mosaic_review"])
        self.assertEqual(choices[3]["mosaic_links"]["p6"]["kind"], "same")
        clips = projects.clips_for(self.doc)
        self.assertNotIn("mosaic", clips[1])
        self.assertLess(clips[0]["mosaic"][0][0][1], .15)
        self.assertGreater(clips[2]["mosaic"][0][0][1], .6)
        self.assertEqual(clips[2]["mosaic_styles"], [{"kind":"coarse","strength":155}])
        self.assertEqual(clips[2]["mosaic_styles"], clips[0]["mosaic_styles"])
        self.assertEqual(self.doc,before)

    def test_local_adjustments_do_not_cross_cuts(self):
        old = projects.decisions(self.doc)[1]
        key = old[0]["mosaic_keys"][0]
        self.style.update(sizes={"first":142}, offsets={"first":{key:[[0.,.07,0.]]}})
        new = projects.decisions(self.doc)[1]
        self.assertNotEqual(new[0]["mosaic"],old[0]["mosaic"])
        self.assertEqual(new[2:],old[2:])
        sample = projects.mask_samples(self.doc,"p6")[1]
        self.assertEqual(sample["mosaic_links"],new[2]["mosaic_links"])
        self.assertEqual(sample["mosaic_keys"],new[2]["mosaic_keys"])

    def test_explicit_edits_and_mixed_policies_win(self):
        for edit in ({"cleared":["p6"]},{"people":["p9"]},{"exclude":True}):
            self.state["edits"] = {"second":edit}
            shots, choices = projects.decisions(self.doc)
            self.assertNotIn("mask_links",shots[2])
            self.assertNotIn("mosaic",choices[2])
        self.state["edits"] = {}
        self.state["blocked"].append("p9")
        self.assertEqual(projects.decisions(self.doc)[1][2]["action"], "skip")

    def test_excluding_the_reference_clip_does_not_expose_another_angle(self):
        self.state["edits"] = {"first":{"exclude":True}}
        plan = projects.decisions(self.doc)[1]
        self.assertEqual(plan[0]["action"], "skip")
        self.assertEqual(plan[2]["action"], "mosaic")

    def test_distinct_references_cannot_claim_one_target_or_chain(self):
        self.state.update(blocked=["p6","p4"],mosaic=["p6","p4"])
        self.match.return_value = {"second":{**hit(),"p4":dict(source="other",target="p9",score=.83)}}
        self.assertNotIn("mosaic",projects.decisions(self.doc)[1][2])
        self.match.return_value = {"second":hit(source="other")}
        self.assertNotIn("mosaic",projects.decisions(self.doc)[1][2])

    def test_seed_matches_only_later_cuts_and_survives_reopening_editor(self):
        self.doc["shots"].insert(0,shot("earlier","a","p9",.24))
        boxes = []
        def match(doc, folder, owners, *, seed=None):
            if seed is None:
                return {}
            boxes.append(seed)
            return {"earlier":hit(), "second":hit()}
        self.match.side_effect = match
        before = projects.decisions(self.doc)[1]
        key = before[1]["mosaic_keys"][0]
        box = [.125,.34,.14,.25]
        seg = dict(start=.8, path=[[.8,*box]])
        self.style.update(retracks={"first":{key:[seg]}})
        choices = projects.decisions(self.doc)[1]
        self.assertEqual(choices[0],before[0])
        self.assertTrue(choices[1]["mosaic_retracked"])
        self.assertEqual(choices[3]["mosaic_links"]["p6"]["kind"],"selection")
        samples = projects.mask_samples(self.doc,"p6")
        self.assertEqual([s["id"] for s in samples],["first","second","again"])
        self.assertNotIn("mosaic_retracked",samples[0])
        self.assertEqual(boxes, [dict(id="first",at=.8,box=box)]*2)
        self.style["retracks"]["first"] = {"0"*16:[seg]}
        self.assertEqual(projects.decisions(self.doc)[1],before)

    def test_unavailable_recognition_keeps_existing_protection(self):
        self.match.return_value = {}
        self.doc["shots"][2]["return_risks"] = ["p6"]
        choice = projects.decisions(self.doc)[1][2]
        self.assertTrue(choice["mosaic_full"])
        self.assertNotIn("mosaic_links",choice)

    def test_switching_from_guard_to_match_preserves_existing_selection(self):
        self.match.return_value = {}
        self.doc["shots"][2]["return_risks"] = ["p6"]
        key = projects.decisions(self.doc)[1][2]["mosaic_keys"][0]
        self.style["retracks"] = {"second":{key:[dict(start=.45,path=[[.45,.69,.35,.2,.27]])]}}
        prior = projects.decisions(self.doc)[1][2]
        self.match.return_value = {"second":hit()}
        now = projects.decisions(self.doc)[1][2]
        self.assertEqual(now["mosaic"],prior["mosaic"])
        self.assertTrue(now["mosaic_retracked"])
        self.assertEqual(projects.mask_samples(self.doc,"p6")[1]["mosaic_keys"],[key])
