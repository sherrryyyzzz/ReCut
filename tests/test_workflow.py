"""Exercise the real HTTP workbench on an ephemeral socket and a disposable DB."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from itertools import groupby
from unittest.mock import patch
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


class TestWorkflow(unittest.TestCase):
    def test_recut_api(self):
        # backend.app initializes SQLite during import. A separate interpreter
        # ensures pre-existing app state or another test cannot leak into this run.
        test_root = ROOT / "cache" / "temp" / "video"
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as work:
            env = dict(os.environ, TEMP=work, TMP=work, TMPDIR=work,
                       PYTHONDONTWRITEBYTECODE="1", OPENCV_OPENCL_CACHE_ENABLE="0")
            cmd = [sys.executable, "-B", "-c",
                   "from tests.test_workflow import TestWorkflow; TestWorkflow().exercise()"]
            child = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, timeout=120,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertEqual(child.returncode, 0,
                             (child.stdout + child.stderr).decode("utf8", errors="replace"))

    def exercise(self):
        import uvicorn
        from tests.test_video import engine, sample

        work = Path(os.environ["TEMP"]).resolve()
        self.assertEqual(work.parent, (ROOT / "cache" / "temp" / "video").resolve())
        self.assertNotIn("backend.app", sys.modules)
        self.assertNotIn("backend.projects", sys.modules)
        engine.TEMP = work / "ffmpeg"
        with socket.socket() as server_socket:
            server_socket.bind((HOST, 0))
            self.port = server_socket.getsockname()[1]
            self.assertNotEqual(self.port, 8765)
            config = types.ModuleType("configs.local")
            config.ROOT, config.PORT = ROOT, self.port
            config.DATA, config.PROJECTS = work / "data", work / "data/projects"
            config.OUT, config.SAMPLES = work / "data/output", work / "data/samples"
            for path in (config.PROJECTS, config.OUT, config.SAMPLES):
                path.mkdir(parents=True, exist_ok=True)
            sys.modules["configs.local"] = config
            from backend import app

            self.assertTrue(app.projects.DB.is_relative_to(work))
            server = uvicorn.Server(uvicorn.Config(
                app.app, host=HOST, port=self.port, access_log=False, log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [server_socket]},
                                      daemon=True)
            thread.start()
            try:
                until = time.monotonic() + 12
                while thread.is_alive() and not server.started and time.monotonic() < until:
                    time.sleep(0.03)
                self.assertTrue(server.started)
                main = sample(work / "main.mp4", [
                    ((255, 0, 0), 25), ((0, 255, 0), 25), ((0, 0, 255), 25)], silent_track=True)
                alt = sample(work / "alt.mp4", [((255, 255, 0), 20)])
                self._edit(main, alt, work)
            finally:
                server.should_exit = True
                thread.join(10)
                app.pool.shutdown(wait=True)

    def request(self, path, data=None, *, expect=200, headers=None):
        opts = {"X-Recut": "1", "Origin": f"http://{HOST}:{self.port}", **(headers or {})}
        if isinstance(data, dict):
            opts["Content-Type"] = "application/json"
            data = json.dumps(data, ensure_ascii=False).encode()
        con = http.client.HTTPConnection(HOST, self.port, timeout=20)
        try:
            con.request("GET" if data is None else "POST", path, data, opts)
            response = con.getresponse()
            raw = response.read()
            self.assertEqual(response.status, expect, (path, raw[:500]))
            if response.getheader("Content-Type", "").startswith("application/json"):
                return json.loads(raw)
            return raw
        finally:
            con.close()

    def await_job(self, response, *, expect="done"):
        until = time.monotonic() + 55
        while time.monotonic() < until:
            job = self.request("/api/jobs/" + response["job"])
            self.assertIn(job["state"], {"busy", expect}, job)
            if job["state"] == expect:
                return job
            time.sleep(0.08)
        self.fail("视频任务超时")

    def _edit(self, main, alt, work):
        self.assertEqual(self.request("/api/projects"), [])
        boundary = "recut-test-boundary"
        body = bytearray(f'--{boundary}\r\nContent-Disposition: form-data; name="title"\r\n'
                         '\r\n局部重剪\r\n'.encode())
        for role, src in (("main", main), ("alt", alt)):
            body.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="{role}"; '
                         f'filename="{src.name}"\r\nContent-Type: video/mp4\r\n\r\n').encode())
            body.extend(src.read_bytes() + b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode())
        result = self.request("/api/import", bytes(body), headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}"})
        pid = self.await_job(result)["pid"]
        endpoint = "/api/projects/" + pid
        self.assertEqual(self.request("/api/projects")[0]["id"], pid)
        doc = self.request(endpoint)
        self.assertEqual(doc["name"], "局部重剪")
        self.assertEqual([s["role"] for s in doc["shots"]], ["main"] * 3 + ["alt"])
        self.assertNotIn("source", doc["videos"][0])
        self.assertNotIn("feature", doc["shots"][0])
        self.assertFalse({"head","tail","tracks"} & doc["shots"][0].keys())
        self.assertEqual(doc["continuity"]["cuts"][0]["method"], "rgb")
        proxy = "/media/" + pid + "/" + doc["videos"][0]["proxy"]
        part = self.request(proxy, headers={"Range": "bytes=0-15"}, expect=206)
        self.assertEqual(part[4:8], b"ftyp")

        first, denied, last, replacement = [s["id"] for s in doc["shots"]]
        self._mask_frames(endpoint, first, denied, last, replacement)
        positions=self.request(endpoint+"/shots/"+first+"/positions")
        self.assertEqual(positions["tracks"],{})
        self.assertEqual(positions["tracking"]["frames"],25)
        self.request(endpoint+"/shots/missing/positions",expect=404)
        self.assertFalse(doc["sync_reports"][0]["matched"])
        body = dict(doc["settings"], rev=doc["rev"])
        body["edits"] = {denied: {"exclude": True, "event": "进球"},
                         replacement: {"event": "另一次进球"}}
        skipped = self.request(endpoint + "/plan", body)
        self.assertEqual(skipped["plan"][1]["action"], "skip")
        self.assertIsNone(skipped["plan"][1]["use"])
        self.request(endpoint + "/export", {"rev": doc["rev"]}, expect=400)
        body["rev"] = skipped["rev"]
        body["edits"][replacement]["event"] = "进球"
        edited = self.request(endpoint + "/plan", body)
        self.assertEqual([item["use"] for item in edited["plan"]], [first, replacement, last])
        self.assertEqual(self.request(endpoint)["plan"], edited["plan"])
        self.assertEqual(len(edited["continuity"]["cuts"]), 2)
        main_audio={"rev":edited["rev"],"audio_mode":"main","mute":False}
        draft=self.await_job(self.request(endpoint+"/export",dict(main_audio,preview=True)))
        self.assertEqual(draft["audit"]["status"],"no_targets")
        self.assertEqual(draft["audit"]["frames"],90)
        self.assertEqual(draft["audit"]["checked"],0)
        self.assertEqual(self.request(endpoint+"/privacy"),
                         {k:v for k,v in draft.items() if k not in ("state","fraction","message")})
        first_render=self.request(draft["url"])
        saved=self.await_job(self.request(endpoint+"/export",dict(main_audio,draft=draft["draft"])))
        self.assertEqual(self.request("/api/output/"+saved["filename"]),first_render)
        self.assertEqual(self.request(endpoint+"/privacy"),
                         {k:v for k,v in saved.items() if k not in ("state","fraction","message")})
        again=self.await_job(self.request(endpoint+"/privacy",{"rev":edited["rev"],"filename":saved["filename"]}))
        self.assertEqual(again["audit"],saved["audit"])
        self.assertTrue(again["audit"]["audio"])
        from algorithms.video.engine import _probe
        copy = work/"audio-review.mp4"
        copy.write_bytes(first_render)
        self.assertTrue(_probe(copy).audio)
        self._verify_frames(copy)
        self.request(endpoint+"/export",dict(main_audio,draft="../sample"),expect=400)
        self.request(endpoint+"/export",dict(main_audio,audio_mode="unknown"),expect=422)
        result = self.await_job(self.request(endpoint + "/export",
                                             {"rev": edited["rev"], "mute": True, "align": True}))
        video = self.request("/api/output/" + result["filename"])
        self.assertEqual(video[4:8], b"ftyp")
        output = work / "received.mp4"
        output.write_bytes(video)
        self.assertFalse(_probe(output).audio)
        self._verify_frames(output)

        # A manually labeled speaker has no position data in this fixture.
        # The planner must keep the shot with a visible full-frame fallback.
        state = dict(edited["settings"],rev=edited["rev"],blocked=["m1"],mosaic=["m1"],
                     labels={"m1":"发言人"},edits={denied:{"people":["m1"]}})
        masked = self.request(endpoint+"/plan",state)
        self.assertTrue(masked["plan"][1]["mosaic_full"])
        self.assertEqual(masked["plan"][1]["use"],denied)
        self.assertEqual(self.request(endpoint)["settings"]["mosaic"],["m1"])
        state["rev"]=masked["rev"]
        state.pop("mosaic")
        legacy=self.request(endpoint+"/plan",state)
        self.assertEqual(legacy["plan"][1]["action"],"mosaic")
        playback=self.await_job(self.request(endpoint+"/playback",dict(rev=legacy["rev"])))
        self.assertEqual(self.request(playback["url"])[4:8],b"ftyp")
        draft=self.await_job(self.request(endpoint+"/export",dict(rev=legacy["rev"],audio_mode="main")))
        self.assertNotIn("filename",draft)
        self.assertTrue(draft["audit"]["requires_review"])
        self.assertTrue(draft["audit"]["audio"])
        self.assertEqual(draft["audit"]["frames"],90)
        self.assertTrue(any("全画面打码" in msg for msg in draft["audit"]["warnings"]))
        task=self.request(endpoint+"/export",dict(rev=legacy["rev"],audio_mode="main",draft=draft["draft"]))
        self.assertIn("复核",self.await_job(task,expect="error")["message"])
        styled = self._mask_image(endpoint, legacy, denied, work)
        restored = self._mask_offsets(endpoint, styled, denied, work)
        restored = self._mask_retrack(endpoint, restored, denied, replacement, work)
        state.update(rev=restored["rev"],blocked=[])
        cleared=self.request(endpoint+"/plan",state)
        self.assertEqual(cleared["settings"]["mosaic"],[])
        self.assertEqual(cleared["settings"]["mosaic_styles"],{})
        self.assertEqual(cleared["plan"][1]["action"],"keep")
        state.update(rev=cleared["rev"],mosaic=["m1"])
        self.request(endpoint+"/plan",state,expect=400)

    def _mask_frames(self, endpoint, first, middle, last, alt):
        import cv2
        import numpy as np
        route = endpoint + "/mask-frame/"
        for sid, at, channel in [(first, 1, 2), (middle, 0, 1), (middle, .75, 1),
                                 (middle, 1, 1), (last, .5, 0), (first, .2, 2)]:
            jpeg = self.request(route + sid + "?at=" + str(at))
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            self.assertLessEqual(len(jpeg), 512 * 1024)
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertLessEqual(max(frame.shape[:2]), 640)
            self.assertEqual(int(np.argmax(frame[20, 20])), channel)
        for sid in (alt, "missing"):
            self.request(route + sid + "?at=0", expect=404)
        for at, status in [("-0.1", 400), ("1.2", 400), ("NaN", 422), ("inf", 422)]:
            self.request(route + middle + "?at=" + at, expect=status)
        self.request(route + first + "?at=0", headers={"Sec-Fetch-Site": "cross-site"}, expect=403)

    def _mask_image(self, endpoint, doc, sid, work):
        import cv2
        import numpy as np
        from backend import mask_assets

        self.assertTrue(mask_assets.PROJECTS.is_relative_to(work))
        images = endpoint + "/mask-images"
        # Distinct halves make it possible to check orientation and placement
        # in the encoded MP4, even on this fixture's otherwise solid frames.
        art = np.empty((90, 160, 3), np.uint8)
        art[:, :80], art[:, 80:] = (224, 14, 234), (207, 221, 17)
        jpeg = cv2.imencode(".jpg", art)[1].tobytes()
        headers = {"Content-Type": "image/jpeg"}
        self.request(images, b"invalid", headers=headers, expect=400)
        self.request(images, jpeg, headers={"Content-Type": "text/plain"}, expect=400)
        style = self.request(images, jpeg, headers=headers)["style"]
        self.assertRegex(style, "^image:[0-9a-f]{32}$")
        png = self.request(images + "/" + style[6:] + ".png")
        self.assertTrue(png.startswith(b"\x89PNG"))
        decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        # Compare to the decoded JPEG, including its chroma subsampling.
        np.testing.assert_array_equal(decoded, cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
        self._phone_image(endpoint, jpeg, style)

        sample = self.request(endpoint + "/mask-samples/m1")
        self.assertEqual(sample["rev"], doc["rev"])
        self.assertEqual(sample["images"], [style])
        shot, = sample["samples"]
        self.assertEqual((shot["id"], shot["mosaic_owners"]), (sid, ["m1"]))
        self.assertTrue(shot["mosaic_full"])
        self.assertEqual(shot["mosaic"], [[[0, 0, 0, 1, 1]]])
        self.request(endpoint + "/mask-samples/missing", expect=400)
        state = dict(doc["settings"], rev=doc["rev"])
        spec = dict(style=style, size=125, strength=100, sizes={})
        for invalid in ("image:unknown", "image:" + "0"*32):
            state["mosaic_styles"] = {"m1": dict(spec, style=invalid)}
            self.request(endpoint + "/plan", state, expect=400)
        state["mosaic_styles"] = {"m1": spec}
        styled = self.request(endpoint + "/plan", state)
        self.request(endpoint + "/plan", state, expect=400)  # previous revision
        self.request(endpoint + "/export", {"rev": doc["rev"]}, expect=400)
        self.assertEqual(self.request(endpoint)["settings"]["mosaic_styles"], {"m1": spec})
        self.assertEqual(styled["plan"][1]["mosaic"], shot["mosaic"])

        export = {"rev": styled["rev"], "audio_mode": "main"}
        draft = self.await_job(self.request(endpoint + "/export", dict(export, preview=True)))
        self.assertTrue(draft["audit"]["requires_review"])
        reviewed = [event["id"] for event in draft["audit"]["events"]]
        saved = self.await_job(self.request(endpoint + "/export", dict(
            export, draft=draft["draft"], approve=True, reviewed=reviewed)))
        output = work / "image-mask.mp4"
        output.write_bytes(self.request("/api/output/" + saved["filename"]))
        cap = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
        frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                frames.append(frame[h//2, [w//4, 3*w//4]])
        finally:
            cap.release()
        expected = np.empty((90, 2, 3), np.uint8)
        expected[:30], expected[30:60], expected[60:] = (0, 0, 255), art[45, [40, 120]], (255, 0, 0)
        np.testing.assert_allclose(frames, expected, atol=16)
        return styled

    def _mask_offsets(self, endpoint, styled, sid, work):
        import cv2
        import numpy as np
        from backend import projects

        # Add a deterministic moving face to the disposable green shot. The
        # HTTP edit supplies offsets only, never a replacement detection path.
        self.assertTrue(projects.DB.is_relative_to(work))
        raw = projects.get(styled["id"])
        shot = next(s for s in raw["shots"] if s["id"] == sid)
        shot["tracks"]["m1"] = [[i/10, .12 + .022*i, .35, .09, .15] for i in range(11)]
        projects.save(raw)
        baseline = self.request(endpoint)
        route = endpoint + "/mask-samples/m1"
        sample, = self.request(route)["samples"]
        key, = sample["mosaic_keys"]
        self.assertRegex(key, "^[0-9a-f]{16}$")
        self.assertEqual(baseline["plan"][1]["mosaic_keys"], [key])
        self.assertFalse(baseline["plan"][1]["mosaic_adjusted"])
        self.assertNotEqual(baseline["plan"][1]["mosaic"], sample["mosaic"])  # 125% vs raw

        def edit(offsets):
            spec = dict(style="black", size=125, strength=100, sizes={}, offsets=offsets)
            return dict(baseline["settings"], rev=baseline["rev"], mosaic_styles={"m1": spec})

        for points, code in [([[0, True, 0]], 422), ([[0, "0.2", 0]], 422),
                             ([[0, 0]], 422), ([[0, 0, 0]] * 129, 422),
                             ([[1.1, 0, 0]], 400), ([[0, -1.01, 0]], 400),
                             ([[.5, 0, 0], [.4, .1, .2]], 400)]:
            self.request(endpoint + "/plan", edit({sid: {key: points}}), expect=code)
        self.request(endpoint + "/plan", edit({sid: {"A"*16: [[0, 0, 0]]}}), expect=422)
        self.request(endpoint + "/plan", edit({"missing": {key: [[0, 0, 0]]}}), expect=400)
        update = edit({sid: {key: [[.5, .4, .12]]}})
        moved = self.request(endpoint + "/plan", update)
        choice = moved["plan"][1]
        self.assertTrue(choice["mosaic_adjusted"])
        self.assertEqual(choice["mosaic_keys"], [key])
        self.assertEqual(self.request(route)["samples"], [sample])
        self.assertEqual(self.request(endpoint)["settings"]["mosaic_styles"], update["mosaic_styles"])
        self.assertEqual(projects.clips_for(projects.get(raw["id"]))[1]["mosaic"], choice["mosaic"])
        original, = baseline["plan"][1]["mosaic"]
        shifted, = choice["mosaic"]
        np.testing.assert_allclose(np.array(shifted)[:, 1:3], np.array(original)[:, 1:3] + [.4, .12],
                                   atol=1e-5)

        # A legacy client editing unrelated settings must not reset the track.
        legacy = dict(moved["settings"], rev=moved["rev"])
        legacy.pop("mosaic_styles")
        kept = self.request(endpoint + "/plan", legacy)
        self.assertEqual(kept["plan"][1]["mosaic"], choice["mosaic"])
        playback = self.await_job(self.request(endpoint + "/playback", {"rev": kept["rev"]}))
        output = work / "offset-mask.mp4"
        output.write_bytes(self.request(playback["url"]))
        cap = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
        centers = []
        try:
            for i in range(60):
                ok, frame = cap.read()
                self.assertTrue(ok)
                if i >= 30:
                    y, x = np.where(frame.max(axis=2) < 80)
                    self.assertTrue(len(x))
                    centers.append([x.mean()/frame.shape[1], y.mean()/frame.shape[0]])
        finally:
            cap.release()
        self.assertGreater(centers[-1][0] - centers[0][0], .15)
        path = np.array(shifted)
        for axis in (1, 2):
            expected = np.interp(np.arange(30)/30, path[:, 0], path[:, axis] + path[:, axis+2]/2)
            np.testing.assert_allclose(np.array(centers)[:, axis-1], expected, atol=.025)
        undo = dict(baseline["settings"], rev=kept["rev"])
        restored = self.request(endpoint + "/plan", undo)
        self.assertEqual(restored["plan"][1]["mosaic"], baseline["plan"][1]["mosaic"])
        self.assertFalse(restored["plan"][1]["mosaic_adjusted"])
        return restored

    def _mask_retrack(self, endpoint, doc, sid, alt, work):
        import cv2
        import numpy as np
        from backend import projects

        # A second subject moves across the middle second of a disposable
        # proxy. Only this temporary project ever refers to that video.
        self.assertTrue(projects.DB.is_relative_to(work))
        raw = projects.get(doc["id"])
        shot = next(s for s in raw["shots"] if s["id"] == sid)
        video = next(v for v in raw["videos"] if v["id"] == shot["video"])
        video["proxy"] = "proxy/moving.mp4"
        proxy = projects.PROJECTS / raw["id"] / video["proxy"]
        self.assertTrue(proxy.resolve().is_relative_to(work))
        writer = cv2.VideoWriter(str(proxy), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"),
                                 25., (320, 180))
        tile = np.random.default_rng(52).integers(0, 256, (48, 48, 3), dtype=np.uint8)
        try:
            self.assertTrue(writer.isOpened())
            for n in range(75):
                frame = np.full((180, 320, 3), 145, np.uint8)
                if 25 <= n < 50:
                    x = 160 + 2*(n-25)
                    frame[64:112, x:x+48] = tile
                writer.write(frame)
        finally:
            writer.release()
        # Keep another person in view to check ownership and width profiles.
        shot["tracks"]["m2"] = [[i/10, .78, .1, .08, .1] for i in range(11)]
        settings = raw["settings"]
        settings["labels"]["m2"] = "另一人"
        settings["blocked"] = settings["mosaic"] = settings["edits"][sid]["people"] = ["m1", "m2"]
        projects.save(raw)
        before = self.request(endpoint)
        samples = endpoint + "/mask-samples/"
        base, = self.request(samples + "m1")["samples"]
        self.assertEqual(base["mosaic_people"], ["m1", "m2"])
        index = base["mosaic_owners"].index("m1")
        key = base["mosaic_keys"][index]
        route = endpoint + "/mask-retrack/"
        seed = dict(rev=before["rev"], person="m1", key=key, at=.2,
                    box=[170/320, 64/180, 48/320, 48/180])
        self.request(route + alt, seed, expect=404)
        for changes, status in [
                ({"rev": before["rev"]-1}, 400), ({"person": "m2"}, 400),
                ({"key": "0"*16}, 400), ({"key": "invalid"}, 422),
                ({"box": [0, 0, .3, 0]}, 400), ({"box": [.5, .1, .6, .1]}, 400),
                ({"box": [True, 0, .3, .2]}, 422), ({"at": "0.2"}, 422),
                ({"at": -.1}, 400), ({"at": 1}, 400)]:
            self.request(route + sid, dict(seed, **changes), expect=status)
        result = self.await_job(self.request(route + sid, seed))
        self.assertEqual(result["rev"], before["rev"])
        segment = result["segment"]
        self.assertEqual(segment["start"], .2)
        self.assertIsNone(segment["lost"])
        for field in ("absent", "resumed"):
            self.assertEqual(segment.pop(field, []), [])
        path = segment["path"]
        np.testing.assert_allclose(path[0][1:], seed["box"], atol=.005)
        self.assertGreater(path[-1][1] - path[0][1], .075)
        self.assertEqual(self.request(endpoint), before)

        def proposed(segments):
            spec = dict(style="black", retracks={sid: {key: segments}})
            return dict(before["settings"], rev=before["rev"], mosaic_styles={"m1": spec})

        for invalid in [dict(segment, size=True), dict(segment, size=181),
                        dict(segment, points=[[.2, True, 0]]), dict(segment, lost=False),
                        dict(segment, absent=[[.4]]), dict(segment, absent=[[.4, True]]),
                        dict(segment, resumed=["0.64"]), dict(segment, resumed=[False]),
                        dict(segment, path=[[.2, .1, .2, "0.5", .2]])]:
            self.request(endpoint + "/plan", proposed([invalid]), expect=422)
        self.request(endpoint + "/plan", proposed([segment]*33), expect=422)
        self.request(endpoint + "/plan", proposed([dict(segment, start=.1)]), expect=400)
        for intervals in ([[.1, .3]], [[.4, .3]], [[.4, .8], [.6, .9]], [[.4, 1.2]]):
            self.request(endpoint + "/plan", proposed([dict(segment, absent=intervals)]), expect=400)
        applied = self.request(endpoint + "/plan", proposed([dict(segment, absent=[], resumed=[])]))
        reopened = self.request(endpoint)
        saved = reopened["settings"]["mosaic_styles"]["m1"]["retracks"][sid][key]
        self.assertEqual(saved, [dict(segment, size=100, points=[])])
        choice = reopened["plan"][1]
        self.assertTrue(choice["mosaic_retracked"])
        self.assertEqual(choice["mosaic_keys"], base["mosaic_keys"])
        self.assertEqual(choice["mosaic"][index][0], base["mosaic"][index][0])
        self.assertEqual(choice["mosaic"][index][-1], path[-1])
        clip = projects.clips_for(projects.get(raw["id"]))[1]
        self.assertEqual(clip["mosaic"], choice["mosaic"])
        self.assertEqual(clip["mosaic_widths"], choice["mosaic_widths"])
        self.assertEqual(self.request(samples + "m1")["samples"], [base])
        other, = self.request(samples + "m2")["samples"]
        self.assertEqual(other["mosaic_widths"], choice["mosaic_widths"])
        self.assertEqual(other["mosaic"][index], choice["mosaic"][index])
        # Check the actual screening on either side of the handoff. Before the
        # seed the original track remains dark. Afterwards the tile is covered.
        playback = self.await_job(self.request(endpoint + "/playback", {"rev": applied["rev"]}))
        output = work / "reselected-mask.mp4"
        output.write_bytes(self.request(playback["url"]))
        cap = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
        try:
            for i in range(49):
                ok, frame = cap.read()
                self.assertTrue(ok)
                if i == 33:
                    self.assertLess(frame[72, 60].max(), 75)
                if i == 48:
                    self.assertGreater(frame[72, 90].min(), 100)
                    self.assertLess(frame[88, 214].max(), 75)
        finally:
            cap.release()
        another = self.request(route + sid, dict(seed, rev=applied["rev"]))
        self.assertEqual(self.await_job(another)["rev"], applied["rev"])
        self.assertEqual(self.request(endpoint), reopened)

        # Supply deterministic visibility intervals independently of the
        # tracker. The synthetic texture makes any overlaid mask measurable.
        marked = dict(segment, absent=[[.4, .64]], resumed=[.64])
        proposal = proposed([marked])
        proposal["mosaic_styles"]["m2"] = {"style": "black"}
        proposal["rev"] = applied["rev"]
        updated = self.request(endpoint + "/plan", proposal)
        current = self.request(endpoint)
        kept, = current["settings"]["mosaic_styles"]["m1"]["retracks"][sid][key]
        self.assertEqual(kept, dict(marked, size=100, points=[]))
        step = current["plan"][1]
        self.assertEqual(step["mosaic_absent"][index], marked["absent"])
        self.assertEqual(step["mosaic_resumed"][index], marked["resumed"])
        self.assertEqual(step["mosaic_absent"][1-index], [])
        clip = projects.clips_for(projects.get(raw["id"]))[1]
        self.assertEqual(clip["mosaic_absent"], step["mosaic_absent"])
        other, = self.request(samples + "m2")["samples"]
        for field in ("mosaic_absent", "mosaic_resumed"):
            self.assertEqual(other[field], step[field])
        playback = self.await_job(self.request(endpoint + "/playback", {"rev": updated["rev"]}))
        output = work / "interrupted-mask.mp4"
        output.write_bytes(self.request(playback["url"]))
        cap = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
        try:
            for i in range(55):
                ok, frame = cap.read()
                self.assertTrue(ok)
                if i in (40, 45, 54):
                    self.assertLess(frame[24, 262].max(), 75)  # m2 remains hidden
                    x = 184 + round((i - 30)*50/30)
                    value = frame[80:96, x-8:x+8].mean()
                    if i == 45:
                        self.assertGreater(value, 90)
                    else:
                        self.assertLess(value, 65)
        finally:
            cap.release()
        undo = dict(before["settings"], rev=updated["rev"])
        restored = self.request(endpoint + "/plan", undo)
        self.assertEqual(restored["plan"], before["plan"])
        return restored

    def _phone_image(self, endpoint, jpeg, style):
        from backend import phone
        route = endpoint + "/phone"
        with patch.object(phone, "_local_ip", return_value=HOST):
            self.request(route, {}, headers={"X-Recut": "0"}, expect=403)
            ticket = self.request(route, {})
            status = route + "/" + ticket["token"]
            self.assertEqual(self.request(status), {"state": "waiting"})
            self.assertEqual(self.request(status + "/cancel", {}), {"state": "expired"})
            ticket = self.request(route, {})
        status = route + "/" + ticket["token"]
        target = urlsplit(ticket["url"])
        self.assertEqual(target.hostname, HOST)
        self.assertNotEqual(target.port, self.port)
        conn = http.client.HTTPConnection(HOST, target.port, timeout=5)
        try:
            conn.request("POST", target.path, jpeg, {
                "Origin": "http://" + target.netloc, "Content-Type": "image/jpeg"})
            self.assertEqual(conn.getresponse().status, 204)
            self.assertEqual(self.request(status), {"state": "received", "style": style})
        finally:
            conn.close()
            self.request(status + "/cancel", {})

    def _verify_frames(self, path):
        import cv2
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        sequence = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                sequence.append(tuple(int(v > 127) for v in frame[20, 30, ::-1]))
        finally:
            cap.release()
        self.assertEqual(len(sequence), 90)
        self.assertEqual([key for key, _ in groupby(sequence)],
                         [(1, 0, 0), (1, 1, 0), (0, 0, 1)])


if __name__ == "__main__":
    unittest.main()
