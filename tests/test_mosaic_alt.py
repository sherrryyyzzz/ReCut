"""Camera-specific masks across matching, editing, playback and export."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from algorithms.optimization import mosaic
from algorithms.video import engine
from algorithms.video.privacy import frame_map
from backend import playback, projects
from scripts import check_screening
from tests.test_mosaic_render import _chart
from tests.test_video import quiet, sample


def face(x):
    return [[i/10, x+i*.008, .3, .11, .18] for i in range(10)]


class AlternateMasks(unittest.TestCase):
    def setUp(self):
        doc = self.doc = projects.make("fixture", "机位打码")
        doc["people"] = [dict(id=p, name=p) for p in ("a", "b", "x", "other")]
        doc["videos"] = [dict(id=role, role=role, source=role+".mp4")
                         for role in ("main", "alt")]
        self.main = dict(id="m", role="main", video="main", people=["x"], event="talk",
                         start=2., end=3.5, exclude=False)
        self.alt = dict(id="t", role="alt", video="alt", people=["b", "a"], event="talk",
                        start=4., end=5., exclude=False, tracking={"frames":30}, incomplete={},
                        tracks={"a":face(.13), "b":face(.68)}, foreground_margin=.12)
        doc["shots"] = [self.main, self.alt]
        self.state = doc["settings"]
        self.state.update(blocked=["x", "b", "a"], mosaic=["b", "a"], mosaic_styles={
            "a":dict(style="blur", strength=150), "b":dict(style="black")})

    def plan(self):
        return projects.public(self.doc)["plan"]

    def test_actual_source_styles_audio_and_audit(self):
        before = deepcopy(self.doc)
        c, = self.plan()
        self.assertEqual((c["id"], c["use"], c["action"]), ("m", "t", "mosaic"))
        self.assertTrue(c["mosaic_replacement"])
        self.assertEqual(c["mosaic_owners"], ["a", "b"])
        self.assertNotIn("crop", c)
        for mode in ("main", "follow", "mute"):
            clip, = projects.clips_for(self.doc, mode)
            self.assertTrue(clip["source"].endswith("alt.mp4"))
            self.assertEqual((clip["start"], clip["end"]), (4., 5.))
            self.assertEqual(clip["mosaic"], c["mosaic"])
            self.assertEqual(clip["mosaic_styles"], [dict(kind="blur", strength=150), dict(kind="black")])
            span, = frame_map([c], [clip])
            self.assertEqual((span["shot"], span["origin"], span["action"]), ("t", "m", "mosaic"))
            self.assertEqual(span["end"], 45 if mode=="main" else 30)
            if mode=="main":
                self.assertEqual((clip["audio"]["start"], clip["audio"]["end"]), (2., 3.5))
                self.assertTrue(clip["audio"]["source"].endswith("main.mp4"))
            elif mode=="mute":
                self.assertIsNone(clip["audio"])
            else:
                self.assertNotIn("audio", clip)
        self.assertEqual(self.doc, before)
        self.alt["mute"] = True
        self.assertIsNone(projects.clips_for(self.doc)[0]["audio"])
        self.assertIsNotNone(projects.clips_for(self.doc, "main")[0]["audio"])
        self.main["exclude"] = True
        self.assertIsNone(projects.clips_for(self.doc, "main")[0]["audio"])

    def test_clean_first_including_synchronized_refinement_and_manual_override(self):
        self.main["end"] = 3.
        self.alt.update(view=dict(usable=100, cuts=0), paired="m", auto_event="talk")
        clean = dict(self.alt, id="clean", people=[], tracks={}, end=4.5,
                     view=dict(usable=0, cuts=0))
        self.doc["shots"].append(clean)
        c, = self.plan()
        self.assertEqual((c["action"], c["use"]), ("replace", "clean"))
        self.assertTrue(c["crop"]["foreground"])
        self.assertEqual(c["candidates"], [{"id":"clean", "score":33},
                                          {"id":"t", "score":100, "mosaic":True}])
        self.assertEqual(projects.mask_samples(self.doc, "a"), [])
        self.state["overrides"] = {"m":"t"}
        c, = self.plan()
        self.assertTrue(c["mosaic_replacement"])
        self.assertIn("手动", c["reason"])
        self.assertNotIn("crop", c)
        self.assertEqual(projects.mask_samples(self.doc, "a")[0]["id"], "t")

    def test_first_style_preview_keeps_a_selected_camera_when_main_is_unusable(self):
        self.state.update(blocked=["x"], mosaic=[], mosaic_styles={}, overrides={"m":"t"})
        self.doc["shots"].append(dict(self.alt,id="clean",people=[],tracks={}))
        before = deepcopy(self.doc)
        sample, = projects.mask_samples(self.doc,"a")
        self.assertEqual((sample["origin"],sample["id"]),("m","t"))
        self.assertEqual(self.doc,before)

    def test_manual_camera_uses_own_geometry_and_unscaled_samples(self):
        self.main.update(people=["a"], tracks={"a":face(.42)}, end=3.)
        self.state["mosaic_styles"]["a"]["sizes"] = {"m":75, "t":150}
        self.assertEqual(self.plan()[0]["use"], "m")
        self.state["overrides"] = {"m":"t"}
        before = deepcopy(self.doc)
        c, = self.plan()
        entry, = projects.mask_samples(self.doc, "a")
        self.assertEqual((entry["id"], entry["origin"]), ("t", "m"))
        self.assertTrue(entry["mosaic_replacement"])
        self.assertEqual(entry["mosaic_links"], c["mosaic_links"])
        self.assertTrue(entry["mosaic_links"]["a"]["camera"])
        self.assertLess(entry["mosaic"][0][0][1], .15)
        self.assertEqual(c["mosaic"][0], mosaic.resize_path(entry["mosaic"][0], 150))
        self.assertEqual(self.doc, before)
        self.state["overrides"] = {"m":"skip"}
        self.assertEqual(projects.mask_samples(self.doc, "a"), [])

    def test_shared_event_allocates_each_camera_at_most_once(self):
        self.main["end"] = 3.
        self.doc["shots"].extend([dict(self.main, id="m2", start=3., end=3.5),
                                   dict(self.main, id="m3", start=3.5, end=6.5),
                                   dict(self.alt, id="clean", people=[], tracks={}, end=4.5)])
        self.assertEqual([c["use"] for c in self.plan()], ["t", "clean", None])
        self.state["overrides"] = {"m3":"t"}
        plan = self.plan()
        self.assertEqual([c["use"] for c in plan], [None, "clean", "t"])
        self.assertTrue(all(c["id"]!="t" for c in plan[0]["candidates"]))
        entry, = projects.mask_samples(self.doc, "a")
        self.assertEqual(entry["origin"], "m3")
        self.state["overrides"]["m"] = "t"
        with self.assertRaisesRegex(ValueError, "重复"):
            self.plan()

    def test_missing_mixed_excluded_partial_and_ambiguous_alternates_are_not_candidates(self):
        for changes in (dict(exclude=True), dict(people=["a", "x"]), dict(tracks={}),
                        dict(tracks={"a":face(.15)}), dict(end=7.), dict(hold=["unknown"]),
                        dict(return_risks=["x"]), dict(guard=True, guard_ids=["a"]),
                        dict(hold=["u"], hold_ids={"other":["a"]})):
            with self.subTest(changes=changes):
                self.doc["shots"][1] = dict(self.alt, **changes)
                self.state["overrides"] = {}
                c, = self.plan()
                self.assertEqual((c["action"], c["candidates"]), ("skip", []))
                self.state["overrides"] = {"m":"t"}
                with self.assertRaises(ValueError):
                    self.plan()

    def test_linked_identity_keeps_pin_and_style_on_observed_person_only(self):
        self.main.update(people=["a"], tracks={"a":face(.4)}, end=3.)
        self.alt.update(people=["other"], tracks={"other":face(.72)},
                        hold=["u"], hold_ids={"other":["a"]})
        self.state["overrides"] = {"m":"t"}
        links = {"t":{"a":dict(source="m", target="other", score=.82)}}
        with patch("algorithms.detection.mask_links.match", return_value=links):
            c, = self.plan()
            entry, = projects.mask_samples(self.doc, "a")
            self.assertEqual(entry["mosaic_links"]["a"]["target"], "other")
            self.assertEqual(c["mosaic_owners"], ["a"])
            self.assertGreater(c["mosaic"][0][0][1], .6)
            self.assertEqual(projects.clips_for(self.doc)[0]["mosaic_styles"],
                             [dict(kind="blur", strength=150)])
            self.alt["hold_ids"] = {"b":["a"]}
            with self.assertRaises(ValueError):
                self.plan()

    def test_new_link_invalidates_only_previously_clean_saved_pin(self):
        self.main.update(people=["a"], tracks={"a":face(.4)}, end=3.)
        self.alt.update(people=["other"], tracks={"other":face(.72)}, end=7.)
        self.state["overrides"] = {"m":"t"}
        self.assertEqual(self.plan()[0]["action"], "replace")
        links = {"t":{"a":dict(source="m", target="other", score=.82)}}
        with patch("algorithms.detection.mask_links.match", return_value=links):
            doc = dict(self.doc, _saved_overrides={"m":"t"})
            current = projects.public(doc)
            self.assertNotIn("_saved_overrides", current)
            row, = current["plan"]
            self.assertEqual((row["action"], row["use"]), ("skip", None))
            self.assertIn("备用镜头", row["reason"])
            with self.assertRaises(ValueError):
                projects.public(dict(self.doc, _saved_overrides={}))
            self.alt["exclude"] = True
            with self.assertRaises(ValueError):
                self.plan()

    def test_reopen_a_retracked_alternate_with_partial_base_path(self):
        self.alt.update(people=["a"], tracks={"a":face(.2)}, end=6.)
        self.assertEqual(self.plan()[0]["action"], "skip")
        raw, _ = mosaic._follow(self.alt["tracks"]["a"], [], 2., allow_partial=True)
        key = mosaic.path_key(raw)
        segment = dict(start=.9, path=[[.9, .4, .2, .2, .25], [1.9, .5, .2, .2, .25]])
        self.state["mosaic_styles"]["a"]["retracks"] = {"t":{key:[segment]}}
        self.state["overrides"] = {"m":"t"}
        c, = self.plan()
        self.assertTrue(c["mosaic_retracked"] and c["mosaic_replacement"])
        self.assertFalse(c["mosaic_partial"])
        entry, = projects.mask_samples(self.doc, "a")
        self.assertEqual(entry["mosaic"], [raw])
        self.assertTrue(entry["mosaic_partial"])
        self.assertEqual(entry["mosaic_keys"], [key])
        self.assertEqual(projects.clips_for(self.doc)[0]["mosaic_widths"], c["mosaic_widths"])

    def test_export_rechecks_source_and_all_owners(self):
        shots, plan = projects.decisions(self.doc)
        good, = plan
        for change in (dict(mosaic_replacement=False), dict(mosaic_owners=["a", "a"]),
                       dict(mosaic_partial=True), dict(crop={"foreground":True}),
                       dict(action="replace")):
            with self.subTest(change=change), patch.object(
                    projects, "decisions", return_value=(shots, [dict(good, **change)])):
                with self.assertRaises(ValueError):
                    projects.clips_for(self.doc)
        with patch.object(projects, "decisions", return_value=(shots, plan*2)):
            with self.assertRaises(ValueError):
                projects.clips_for(self.doc)

    def test_render_and_screen_retimed_alternate(self):
        self.main.update(start=0., end=1.5)
        self.alt.update(start=.5, end=1.5)
        with tempfile.TemporaryDirectory(dir=engine.TEMP) as tmp:
            folder = Path(tmp)
            self.doc["videos"][0]["source"] = str(sample(folder/"main.mp4", [((240,20,60),45)], fps=30))
            self.doc["videos"][1]["source"] = str(_chart(folder/"alt.mp4"))
            dest = folder/"check.mp4"
            clips = projects.clips_for(self.doc, "mute", align=True)
            engine.export_video(clips, dest, quiet, mute=True)
            report = check_screening.check(self.doc, dest, "mute", align=True)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["picture"]["mosaic_checked_frames"], 45)
            self.assertEqual(report["picture"]["frames_by_action"], {"mosaic":45})
        self.assertEqual(playback.location(self.doc).name, "0-recovery.mp4")
