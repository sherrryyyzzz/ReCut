"""Final-frame scanner tests. No network or user media required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms.detection import audit_models as audit


FIRST = np.array([1., 0., 0.], np.float32)
SECOND = np.array([0., 1., 0.], np.float32)
FACE_BOX = [.26,.11,.09,.13]
BODY_BOX = [.2,.1,.25,.8]
FRAME = np.zeros((240,320,3), np.uint8)


def _doc():
    return {
        "people":[dict(id="p1",name="甲",thumb="faces/p1.jpg"),
                  dict(id="p2",name="乙",thumb="faces/p2.jpg")],
        "settings":{"blocked":["p1"], "labels":{}, "bindings":{},
                    "edits":{"s1":{"people":[]}}},
        "shots":[{"id":"s1", "people":[], "bodies":[
            dict(id="track_1",person="p1",thumb="faces/track_1.jpg",samples=4),
            dict(id="track_2",person="p2",thumb="faces/track_2.jpg",samples=5),
        ]}],
    }


class TestAuditModels(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=audit._ROOT / "cache" / "temp")
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        (self.folder/"faces").mkdir()
        self.doc = _doc()
        # The two labels are encoded in pixel values for the stub models only.
        for i in (1,2):
            for name in (f"p{i}.jpg", f"track_{i}.jpg"):
                image=np.full((160,96,3),i*100,np.uint8)
                ok,data=cv2.imencode(".jpg",image)
                self.assertTrue(ok)
                (self.folder/"faces"/name).write_bytes(data.tobytes())

    def stub(self):
        faces = patch.object(audit, "_FaceModel")
        bodies = patch.object(audit, "BodyModels")
        self.face = faces.start().return_value
        self.body = bodies.start().return_value
        self.addCleanup(faces.stop)
        self.addCleanup(bodies.stop)
        self.face.detect.return_value=[]
        self.body.detect.return_value=[]
        self.face.reference.side_effect=lambda im:FIRST if im.mean()<150 else SECOND
        self.body.embed.side_effect=lambda im,box:FIRST if im.mean()<150 else SECOND
        model=audit.AuditModels(self.doc,self.folder)
        self.body.embed.side_effect=None
        self.body.embed.return_value=FIRST
        return model

    def test_fresh_detection_every_frame_despite_removed_tags(self):
        model=self.stub()
        self.assertEqual(model.coverage,{"p1":["face","body"]})
        self.face.detect.return_value=[(FACE_BOX, FIRST)]
        self.body.detect.return_value=[(BODY_BOX, .9)]
        first=model.scan(FRAME)
        self.assertEqual([x["kind"] for x in first],["face","body"])
        self.assertTrue(all(h["pid"]=="p1" and h["reliable"] for h in first))
        self.face.detect.return_value=[]
        self.body.detect.return_value=[]
        self.assertEqual(model.scan(FRAME),[])
        self.assertEqual((self.face.detect.call_count,self.body.detect.call_count),(2,2))
        json.dumps(first,allow_nan=False)
        self.assertEqual(set(first[0]),{"kind","pid","score","box","reason","reliable"})

    def test_matching_outfit_but_other_known_face_is_review_only(self):
        model=self.stub()
        self.face.detect.return_value=[(FACE_BOX, SECOND)]
        self.body.detect.return_value=[(BODY_BOX, .95)]
        hit,=model.scan(FRAME)
        self.assertEqual(hit["kind"],"body")
        self.assertFalse(hit["reliable"])
        self.assertIn("人脸",hit["reason"])

    def test_uniform_and_near_tie_downgrade_body_scores(self):
        self.doc["shots"][0]["bodies"][0]["uniform"]=True
        model=self.stub()
        self.body.detect.return_value=[(BODY_BOX, .95)]
        self.assertFalse(model.scan(FRAME)[0]["reliable"])
        self.body.embed.return_value=(FIRST+SECOND)/np.sqrt(2)
        self.assertFalse(model.scan(FRAME)[0]["reliable"])
        self.body.embed.return_value=.53*FIRST+.848*SECOND
        self.assertEqual(model.scan(FRAME),[])

    def test_one_identity_two_simultaneous_faces_never_both_reliable(self):
        model=self.stub()
        self.face.detect.return_value=[(FACE_BOX,FIRST),([.7,.2,.1,.15],FIRST)]
        self.body.detect.return_value=[(BODY_BOX, .95)]
        hits=model.scan(FRAME)
        self.assertEqual(len(hits),3)
        self.assertFalse(any(h["reliable"] for h in hits))
        self.assertNotIn("人脸与全身",hits[-1]["reason"])

    def test_reassignment_overrides_old_thumbnail_and_no_fabricated_gallery(self):
        self.doc["people"].append(dict(id="b1",name="原编号",thumb="faces/track_1.jpg"))
        self.doc["shots"][0]["bodies"][0]["person"]="b1"
        self.doc["settings"].update(blocked=["b1","m1","m2"],bindings={"track_1":"m1"},
                                    labels={"m1":"新编号","m2":"手工标记"})
        model=self.stub()
        self.assertEqual(model.coverage,{"b1":[],"m1":["body"],"m2":[]})
        self.assertIn("手工标记","".join(model.warnings))
        self.body.detect.return_value=[(BODY_BOX,.9)]
        self.assertEqual([h["pid"] for h in model.scan(FRAME)],["m1"])

    def test_missing_models_and_missing_references_are_visible(self):
        with patch.object(audit,"_FaceModel",side_effect=RuntimeError()), \
             patch.object(audit,"BodyModels",side_effect=FileNotFoundError()):
            model=audit.AuditModels(self.doc,self.folder)
        self.assertEqual(model.coverage,{"p1":[]})
        self.assertEqual(len(model.warnings),3)
        self.assertEqual(model.scan(FRAME),[])
        self.doc["people"][0]["thumb"]="faces/missing.jpg"
        self.doc["shots"][0]["bodies"][0]["samples"]=0
        self.assertEqual(self.stub().coverage,{"p1":[]})

    def test_never_follows_untrusted_thumbnail_paths(self):
        with patch.object(Path,"read_bytes",side_effect=AssertionError("external file read")):
            for path in ("../../a.jpg","faces/../../a.jpg","faces/p1.jpg:ads",
                         "faces/..\\p1.jpg",str(self.folder/"faces"/"p1.jpg"),None):
                self.assertIsNone(audit._thumbnail(self.folder,path))
        with self.assertRaises(ValueError):
            audit.AuditModels(self.doc,audit._ROOT.parent)

    def test_failed_frame_inference_never_returns_empty_clearance(self):
        model=self.stub()
        self.face.detect.side_effect=RuntimeError("model failed")
        with self.assertRaises(RuntimeError):
            model.scan(FRAME)

    def test_actual_model_load_on_textured_crop_and_blank_output(self):
        before = set(self.folder.rglob("*"))
        reference=np.random.default_rng(42).integers(0,256,(160,96,3),np.uint8)
        (self.folder/"faces"/"track_1.jpg").write_bytes(cv2.imencode(".jpg",reference)[1].tobytes())
        model=audit.AuditModels(self.doc,self.folder)
        self.assertEqual(model.coverage,{"p1":["body"]})
        self.assertEqual(model.scan(FRAME),[])
        self.assertEqual(set(self.folder.rglob("*")),before)

    def test_no_restrictions_never_loads_models(self):
        self.doc["settings"]["blocked"]=[]
        model=self.stub()
        self.assertEqual(model.coverage,{})
        self.assertEqual(model.scan(FRAME),[])
        self.face.detect.assert_not_called()
        self.body.detect.assert_not_called()
