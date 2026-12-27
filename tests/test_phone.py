"""Exercise the one-photo receiver exclusively on a loopback interface."""
from configs import local
from backend import phone, mask_assets
from base64 import b64decode
import http.client
import socket
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import cv2
import numpy as np


class TestPhone(unittest.TestCase):
    def setUp(self):
        projects = Path(self.enterContext(tempfile.TemporaryDirectory(dir=local.CACHE / "temp")))
        self.enterContext(patch.object(mask_assets, "PROJECTS", projects))
        (projects / "demo").mkdir()
        self.store = self.enterContext(patch.object(phone, "store_image", wraps=mask_assets.store_image))

    def begin(self, pid="demo"):
        with patch.object(phone, "_local_ip", return_value="127.0.0.1"):
            data = phone.start(pid)
        self.addCleanup(phone.cancel, pid, data["token"])
        self.url = urlsplit(data["url"])
        self.assertEqual(self.url.hostname, "127.0.0.1")
        self.assertNotEqual(self.url.port, local.PORT)
        self.receiver = phone._current
        self.pid, self.token = pid, data["token"]
        return data

    def request(self, path=None, body=None, headers=None):
        conn = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=3)
        try:
            opts = {"Origin": "http://" + self.url.netloc, "Content-Type": "image/png"}
            opts.update(headers or {})
            conn.request("GET" if body is None else "POST", path or self.url.path, body, opts)
            response = conn.getresponse()
            return response.status, response.read(), response.headers
        finally:
            conn.close()

    def closed(self, receiver):
        receiver.worker.join(2)
        self.assertFalse(receiver.worker.is_alive())
        self.assertEqual(receiver.socket.fileno(), -1)

    def test_only_private_interfaces(self):
        def addr(ip):
            return (socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))
        addrs = [addr(ip) for ip in ("0.0.0.0", "127.0.0.1", "169.254.1.2", "203.0.113.1")]
        with patch.object(socket, "getaddrinfo", return_value=addrs):
            with self.assertRaises(ValueError):
                phone._local_ip()
            addrs.append(addr("192.168.8.55"))
            self.assertEqual(phone._local_ip(), "192.168.8.55")
        self.assertFalse(phone._private("172.32.0.1"))
        self.assertTrue(phone._private("172.17.0.1"))
        self.assertTrue(phone._private("10.8.0.1"))

    def test_qr_and_page(self):
        data = self.begin()
        self.assertEqual(data["expires_in"], 180)
        self.assertEqual(self.url.path, "/" + self.token)
        mime, base64 = data["qr"].split(",")
        self.assertEqual(mime, "data:image/png;base64")
        image = cv2.imdecode(np.frombuffer(b64decode(base64), np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(cv2.QRCodeDetector().detectAndDecode(image)[0], data["url"])
        code, html, headers = self.request()
        self.assertEqual(code, 200)
        self.assertIn("从相册选择", html.decode())
        self.assertNotIn(b"__NONCE__", html)
        self.assertNotIn(b"__SECONDS__", html)
        self.assertNotIn(self.token.encode(), html)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertFalse(self.receiver.verify_request(None, ("203.0.113.3", 8000)))
        self.assertEqual(phone.status(self.pid, self.token), {"state": "waiting"})
        self.store.assert_not_called()

    def test_other_routes_tokens_origins_and_body_limits(self):
        self.begin()
        for path in ("/", "/api/projects", "/phone.html", self.url.path + "/other"):
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.request("/wrong", b"")[0], 404)
        for headers, code in [
            ({"Host": "localhost"}, 404),
            ({"Origin": "https://example.invalid"}, 403),
            ({"Content-Type": "text/plain"}, 415),
            ({"Transfer-Encoding": "chunked"}, 400),
            ({"Content-Encoding": "gzip"}, 400),
            ({"Content-Length": "-1"}, 411),
            ({"Content-Length": str(4*1024*1024+1)}, 413),
        ]:
            with self.subTest(headers=headers):
                self.assertEqual(self.request(body=b"", headers=headers)[0], code)
        self.assertEqual(self.request(body=b"")[0], 400)
        self.assertEqual(phone.cancel("other", self.token), {"state": "expired"})
        self.assertEqual(phone.cancel(self.pid, "wrong"), {"state": "expired"})
        self.assertEqual(phone.status(self.pid, self.token), {"state": "waiting"})
        self.store.assert_not_called()

    def test_retry_and_receive_once(self):
        self.begin()
        self.assertEqual(self.request(body=b"bad")[0], 400)
        self.assertEqual(phone.status(self.pid, self.token), {"state": "waiting"})
        self.assertEqual(mask_assets.recent(self.pid), [])
        raw = cv2.imencode(".jpg", np.zeros((16, 18, 3), np.uint8))[1].tobytes()
        code, body, _ = self.request(body=raw, headers={"Content-Type": "image/jpeg"})
        self.assertEqual((code, body), (204, b""))
        self.store.assert_called_with(self.pid, raw)
        self.closed(self.receiver)
        style, = mask_assets.recent(self.pid)
        path = mask_assets.image_path(self.pid, style)
        self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(phone.status(self.pid, self.token), {"state": "received", "style": style})
        self.assertEqual(phone.status("other", self.token), {"state": "expired"})

    def test_replace_cancel_and_expiry(self):
        data = self.begin()
        first = self.receiver
        self.begin("next")
        self.assertNotEqual(data["token"], self.token)
        self.closed(first)
        self.assertEqual(phone.status("demo", data["token"]), {"state": "expired"})
        self.assertEqual(phone.cancel(self.pid, self.token), {"state": "expired"})
        self.closed(self.receiver)
        with patch.object(phone, "_TTL", .25):
            self.begin()
        self.closed(self.receiver)
        self.assertEqual(phone.status(self.pid, self.token), {"state": "expired"})
        self.store.assert_not_called()

    def test_cancel_disconnects_partial_upload(self):
        self.begin()
        # Registration of the TCP socket precedes parsing the HTTP request.
        # Cancelling that early can legitimately return 404 for an expired
        # token. This case exercises a POST the handler has already accepted.
        accepted = threading.Event()
        allowed = phone._Handler._allowed

        def observe_request(handler):
            result = allowed(handler)
            if result:
                accepted.set()
            return result

        self.enterContext(patch.object(phone._Handler, "_allowed", observe_request))
        conn = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=2)
        try:
            conn.request("POST", self.url.path, b"unfinished", {
                "Origin": "http://" + self.url.netloc,
                "Content-Length": "2048", "Content-Type": "image/jpeg"})
            self.assertTrue(accepted.wait(2), "upload request was not accepted")
            self.assertTrue(self.receiver.pending)
            self.assertEqual(phone.cancel(self.pid, self.token), {"state": "expired"})
            self.closed(self.receiver)
            with self.assertRaises(ConnectionError):
                conn.getresponse()
            self.store.assert_not_called()
        finally:
            conn.close()
