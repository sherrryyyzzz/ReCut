"""Synthetic metadata only. No archive or movie is opened by these tests."""
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts import independent_select as sel
from scripts.blind_compare import evaluate


def meeting(root, name, prefix):
    m = ET.SubElement(root,"meeting",observation=name,duration="450")
    for i,p in enumerate("ABCD"):
        ET.SubElement(m,"speaker",nxt_agent=p,global_name=prefix+p,camera="Closeup"+str(4-i))
    return m


def sample(offset=0):
    rows = {"A":[(0,11)],"B":[(12,32),(46,80)],"C":[(33,34)],"D":[(36,38)]}
    spans = {p:[(100*(offset+a),100*(offset+b)) for a,b in r] for p,r in rows.items()}
    events = [(offset+a,offset+a+1,"C","concord_signal","nod") for a in (-.5,16,28,95.5)]
    return spans,events


def files():
    doc = ET.Element("root")
    result = {"corpusResources/meetings.xml":doc}
    for name,delay in (("TS9999a",0),("IS9999a",0),("ES9999b",96),("ES9999a",0)):
        meeting(doc,name,name)
        spans,events = sample(delay)
        for seat,rows in spans.items():
            items = ET.Element("root")
            for a,b in rows:
                ET.SubElement(items,"w",starttime=str(a/100),endtime=str(b/100))
            result[f"words/{name}.{seat}.words.xml"] = items
        heads = ET.Element("root")
        for a,b,p,k,f in events:
            ET.SubElement(heads,"head",starttime=str(a),endtime=str(b),type=k,form=f)
        result[f"headGesture/{name}.C.head.xml"] = heads
    return result


@contextmanager
def experiment(root):
    lock = SimpleNamespace(verify=Mock(return_value="frozen"),WORK=root/"work",OUT=root/"out")
    with patch.dict(sys.modules,{"scripts.independent_lock":lock}):
        yield lock


class SelectionTests(TestCase):
    def setUp(self):
        self.agents = {p:{"camera":f"Closeup{i+1}"} for i,p in enumerate("ABCD")}

    def test_same_people_same_series_and_shared_camera_excluded(self):
        root = ET.Element("root")
        meeting(root,"ES2003a","old")
        meeting(root,"ES2003b","other")
        meeting(root,"ES9999a","old")
        duplicate = meeting(root,"ES9999b","new")
        duplicate[0].set("camera","Closeup3")
        meeting(root,"ES9999c","untouched")
        self.assertEqual(list(sel.meetings(root)),["ES9999c"])

    def test_video_origin_and_reaction_endpoints_rebased_once(self):
        ref = sel.excerpt("synthetic",self.agents,sample(40),40)
        self.assertEqual(ref["spoken"]["B"],[[12,32],[46,80]])
        self.assertEqual(ref["duration"],96)
        self.assertEqual([e["start"] for e in ref["gestures"]],[16,28])
        self.assertEqual(ref["head_known"][0]["start"],0)
        self.assertEqual(ref["head_known"][-1]["end"],96)
        self.assertEqual(sel.eligible(ref),"A")
        stats = evaluate(ref,dict(blocked="A",timeline=[],speakers=[],interrupted=[]))
        self.assertEqual(stats["chain"]["total"],2)
        self.assertEqual(stats["reaction_total"],2)

    def test_missing_turn_breaks_chain(self):
        spans,events = sample()
        spans["D"] = [(3601,3800)]
        self.assertIsNone(sel.eligible(sel.excerpt("test",self.agents,(spans,events),0)))
        spans["D"] = []
        self.assertIsNone(sel.eligible(sel.excerpt("test",self.agents,(spans,events),0)))

    def test_alternate_blocked_seat_and_reaction_minimum(self):
        spans,events = sample()
        spans["A"],spans["C"] = spans["C"],spans["A"]
        ref = sel.excerpt("test",self.agents,(spans,events),0)
        self.assertEqual(sel.eligible(ref),"B")
        ref["gestures"].pop()
        self.assertIsNone(sel.eligible(ref))

    def test_offset_then_site_then_name_and_one_window_each(self):
        rows = list(sel._search(files().get,None,0,120,50))
        self.assertEqual([r["meeting"] for r,b in rows],["ES9999a","IS9999a","TS9999a","ES9999b"])
        self.assertEqual(rows[0][0]["camera"]["A"],"Closeup4")
        self.assertTrue(rows[-1][0]["origin"]>0)
        self.assertEqual(len(list(sel._search(files().get,"ES9999b",0,8,5))),0)

    def test_frozen_before_metadata_and_reference_immutable(self):
        with TemporaryDirectory() as temp, experiment(Path(temp)) as lock:
            source = Path(temp)/"session.zip"
            lock.verify.side_effect = ValueError("not frozen")
            with self.assertRaisesRegex(ValueError,"not frozen"):
                sel.draw(archive=source)
            lock.verify.side_effect = None
            with ZipFile(source,"w") as dst:
                for name,xml in files().items():
                    dst.writestr(name,ET.tostring(xml))
            found = sel.draw(archive=source,limit=2)
            self.assertEqual(len(found),2)
            selection = sel.choose(1)
            self.assertEqual(selection,sel.choose(1))
            with self.assertRaises(ValueError):
                sel.choose(2)
            (lock.WORK/selection["reference"]).write_text("{}",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Reference"):
                sel.choose(1)
