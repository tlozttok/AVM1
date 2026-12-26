"""One HTTP/1.1 request per TLS connection, exclusively on IPv4 loopback."""

import socket
import socketserver
import ssl
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import h11

from . import collectors, rpc
from .policy import authorize, load_policy


REQUEST_LIMIT = 4096
TIMEOUT = 3.0
MAX_SAMPLES = 4


class Sampler:
    """The worker owns its slot even after the caller stops waiting."""

    def __init__(self, collect):
        self.collect = collect
        self.slots = threading.BoundedSemaphore(MAX_SAMPLES)

    def read(self, name, deadline):
        if time.monotonic() >= deadline:
            raise rpc.RpcError("timeout")
        if not self.slots.acquire(blocking=False):
            raise rpc.RpcError("busy")
        result = Future()

        def work():
            try:
                if time.monotonic() >= deadline:
                    raise rpc.RpcError("timeout")
                result.set_result(self.collect(name))
            except Exception as exc:
                result.set_exception(exc)
            finally:
                self.slots.release()

        try:
            threading.Thread(target=work, daemon=True).start()
        except RuntimeError:
            self.slots.release()
            raise rpc.RpcError("busy") from None
        try:
            value = result.result(timeout=deadline - time.monotonic())
        except TimeoutError:
            raise rpc.RpcError("timeout") from None
        if time.monotonic() >= deadline:
            raise rpc.RpcError("timeout")
        return value


class HostInfoServer(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, port: int, cert: Path, key: Path, policy: Path):
        load_policy(policy)
        self.policy = policy
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.load_cert_chain(cert, key, password=b"")
        self.sampler = Sampler(collectors.collect)
        # Bound slow TLS clients separately from actual collection work.
        self.connections = threading.BoundedSemaphore(32)
        super().__init__(("127.0.0.1", port), _Request)

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except RuntimeError:
            self.connections.release()
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request, client_address):
        # Default socketserver tracebacks can include raw request material.
        pass


class _Request(socketserver.BaseRequestHandler):
    def handle(self):
        deadline = time.monotonic() + TIMEOUT
        self.request.settimeout(TIMEOUT)
        with self.server.context.wrap_socket(self.request, server_side=True) as sock:
            http = h11.Connection(h11.SERVER)
            try:
                status, body = self.receive(sock, http, deadline)
            except h11.RemoteProtocolError:
                status, body = 400, b""
            except TimeoutError:
                status, body = 408, b""
            headers = [
                (b"Connection", b"close"),
                (b"Cache-Control", b"no-store"),
                (b"Content-Length", str(len(body)).encode()),
            ]
            if status == 401:
                headers.append((b"WWW-Authenticate", b"Bearer"))
            if body:
                headers.append((b"Content-Type", b"application/json"))
            sock.settimeout(1.0)
            sock.sendall(http.send(h11.Response(status_code=status, headers=headers))
                         + http.send(h11.Data(data=body)) + http.send(h11.EndOfMessage()))
            if status != 200:
                # Closing with unread input can reset TCP before the client sees
                # the rejection. Half-close and discard a bounded tail.
                sock.shutdown(socket.SHUT_WR)
                sock.settimeout(0.1)
                sock.recv(16384)

    def receive(self, sock, http, deadline):
        body = bytearray()
        auth = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            event = http.next_event()
            if event is h11.NEED_DATA:
                sock.settimeout(remaining)
                http.receive_data(sock.recv(4096))
            elif isinstance(event, h11.Request):
                if event.http_version != b"1.1" or event.target != b"/rpc":
                    return 404, b""
                if event.method != b"POST":
                    return 405, b""
                headers = dict(event.headers)
                if b"expect" in headers:
                    return 417, b""
                if b"content-length" in headers and b"transfer-encoding" in headers:
                    return 400, b""
                if int(headers.get(b"content-length", b"0")) > REQUEST_LIMIT:
                    return 413, b""
                mime = headers.get(b"content-type", b"").split(b";")[0].strip().lower()
                if mime != b"application/json" or b"content-encoding" in headers:
                    return 415, b""
                auth = [v for k, v in event.headers if k == b"authorization"]
            elif isinstance(event, h11.Data):
                if len(body) + len(event.data) > REQUEST_LIMIT:
                    return 413, b""
                body.extend(event.data)
            elif isinstance(event, h11.EndOfMessage):
                if event.headers:
                    return 400, b""
                break
            else:
                return 400, b""
        try:
            allowed = authorize(self.server.policy, auth)
        except ValueError:
            return 503, b""
        if allowed is None:
            return 401, b""
        if time.monotonic() >= deadline:
            raise TimeoutError
        return 200, rpc.handle(
            bytes(body), allowed, lambda name: self.server.sampler.read(name, deadline)
        )
