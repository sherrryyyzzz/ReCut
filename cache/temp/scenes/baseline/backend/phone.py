"""One short-lived, upload-only LAN endpoint, separate from the editor."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
import secrets
import socket
from socketserver import TCPServer
import threading
import time

import cv2
from .mask_assets import MAX_BYTES, store_image


_TTL = 180
_PAGE = Path(__file__).resolve().parents[1] / "frontend" / "phone.html"
_LAN = tuple(IPv4Network(cidr) for cidr in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12"))
_lock = threading.Lock()
_current = None


def _private(ip):
    addr = IPv4Address(ip)
    return any(addr in network for network in _LAN)


def _local_ip():
    # Only inspect local interface addresses. No public IP or discovery service.
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM):
        ip = info[4][0]
        if _private(ip):
            return ip
    raise ValueError("未找到可用的局域网地址，请连接可信 Wi-Fi 或改用本地图片。")


def _qr(url):
    cells = cv2.QRCodeEncoder_create().encode(url)
    cells = cv2.copyMakeBorder(cells, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    image = cv2.resize(cells, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    if cv2.QRCodeDetector().detectAndDecode(image)[0] != url:
        return None
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("二维码生成失败，请重试。")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class _Receiver(ThreadingHTTPServer):
    allow_reuse_address = False
    # No reverse DNS lookup or hostname alias for the bound interface.
    server_bind = TCPServer.server_bind
    timeout = .15

    def __init__(self, pid, ip):
        self.pid = pid
        self.style = None
        self.done = threading.Event()
        self.pending = set()
        self.slots = threading.BoundedSemaphore(4)
        self.worker = threading.Thread(target=self.listen_once, daemon=True, name="recut-phone")
        super().__init__((ip, 0), _Handler)
        self.host = f"{ip}:{self.server_address[1]}"

    def waiting(self):
        return not self.done.is_set() and time.monotonic() < self.deadline

    def listen_once(self):
        try:
            while self.waiting():
                self.handle_request()
        finally:
            self.done.set()
            self.server_close()
            # A client may still be sending a partial request at cancellation.
            with _lock:
                for sock in self.pending:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

    def verify_request(self, request, client_address):
        ip = client_address[0]
        return self.waiting() and (_private(ip) or ip == self.server_address[0])

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(8)
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            with _lock:
                if not self.waiting():
                    self.shutdown_request(request)
                    return
                self.pending.add(request)
            super().process_request_thread(request, client_address)
        finally:
            with _lock:
                self.pending.discard(request)
            self.slots.release()


class _Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except OSError:
            pass  # Disconnected phone or cancelled transfer.

    def log_message(self, *args):
        pass  # Even access logs must never contain the single-use URL.

    def _reply(self, code, body=b"", nonce=None):
        self.close_connection = True
        self.send_response_only(code)
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        if nonce is not None:
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                "img-src data: blob:; connect-src 'self'; base-uri 'none'; "
                "form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def send_error(self, code, *args, **kwargs):
        self._reply(code)

    def _allowed(self):
        return (self.server.waiting() and self.path == "/" + self.server.token
                and self.headers.get_all("Host") == [self.server.host])

    def do_GET(self):
        if not self._allowed():
            return self._reply(404)
        nonce = secrets.token_urlsafe(18)
        body = _PAGE.read_bytes().replace(b"__NONCE__", nonce.encode("ascii"))
        remaining = max(0, int(self.server.deadline - time.monotonic()))
        self._reply(200, body.replace(b"__SECONDS__", str(remaining).encode("ascii")), nonce)

    def do_POST(self):
        if not self._allowed():
            return self._reply(404)
        if self.headers.get_all("Origin") != ["http://" + self.server.host]:
            return self._reply(403)
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers:
            return self._reply(400)
        if self.headers.get_all("Content-Type") not in (["image/jpeg"], ["image/png"]):
            return self._reply(415)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isdecimal() or len(lengths[0]) > 10:
            return self._reply(411)
        size = int(lengths[0])
        if size > MAX_BYTES:
            return self._reply(413)
        raw = self.rfile.read(size)
        if not size or len(raw) != size:
            return self._reply(400)
        # A second tab, cancellation or expiry can race the upload. Only a
        # successful validation consumes the ticket. Never persist the request.
        with _lock:
            if not self.server.waiting():
                code = 410
            else:
                try:
                    self.server.style = store_image(self.server.pid, raw)
                except ValueError:
                    code = 400
                except OSError:
                    code = 500
                else:
                    self.server.pending.discard(self.connection)
                    self.server.done.set()
                    code = 204
        self._reply(code)


def start(pid: str) -> dict:
    """Called only by the editor's explicit start action."""
    receiver = None
    try:
        receiver = _Receiver(pid, _local_ip())
        # Vary the QR pattern if a local decode cannot reproduce the exact URL.
        for _ in range(4):
            receiver.token = secrets.token_urlsafe(24)
            url = f"http://{receiver.host}/{receiver.token}"
            qr = _qr(url)
            if qr:
                break
        else:
            raise ValueError("二维码生成失败，请重试。")
    except (OSError, cv2.error, ValueError) as exc:
        if receiver is not None:
            receiver.server_close()
        if isinstance(exc, ValueError):
            raise
        raise ValueError("无法开启手机接收，请检查网络或改用本地图片。") from exc
    global _current
    with _lock:
        if _current is not None:
            _current.done.set()
        _current = receiver
        receiver.deadline = time.monotonic() + _TTL
        receiver.worker.start()
    return dict(token=receiver.token, qr=qr, url=url, expires_in=_TTL)


def _ticket(pid, token):
    if _current is not None and _current.pid == pid and _current.token == token:
        return _current


def status(pid: str, token: str) -> dict:
    with _lock:
        receiver = _ticket(pid, token)
        if receiver is not None:
            if receiver.style:
                return dict(state="received", style=receiver.style)
            if receiver.waiting():
                return dict(state="waiting")
    return dict(state="expired")


def cancel(pid: str, token: str) -> dict:
    with _lock:
        receiver = _ticket(pid, token)
        if receiver is not None:
            receiver.done.set()
    if receiver is not None:
        receiver.worker.join(timeout=1)
    return status(pid, token)
