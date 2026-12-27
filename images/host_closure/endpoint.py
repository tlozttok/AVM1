"""Temporary local HTTPS host-info endpoint for the host-closure image.

Each context creates a fresh private directory containing a temporary
certificate, a random service token, a server policy restricted to ``allow``,
and a client config whose allow list contains both v1 collectors. The service
runs in a separate process bound to 127.0.0.1 port 0. No secret is placed in
the child command line or written to output. On exit or failure, the child is
stopped, ``AVM_HOST_INFO_CONFIG`` is restored, and temporary files are removed.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator


CONFIG_ENV = "AVM_HOST_INFO_CONFIG"
MOUNT_PATH = "devices.host"
_CLIENT_ALLOW = ("system.info.v1", "process.count.v1")
_KNOWN_ALLOW = frozenset(_CLIENT_ALLOW)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_TEMP_PREFIX = "avm-host-closure-"
_STARTUP_TIMEOUT = 10.0
_STOP_TIMEOUT = 5.0
_OPENSSL_TIMEOUT = 15.0

_SERVICE_BOOTSTRAP = """
import os
import sys
from pathlib import Path

from host_info_service.server import HostInfoServer

server = HostInfoServer(
    0, Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
)
port_file = Path(sys.argv[4])
pending = port_file.with_name(port_file.name + ".tmp")
pending.write_text(str(server.server_address[1]), encoding="ascii")
os.replace(pending, port_file)
with server:
    server.serve_forever()
"""


def _validate_allow(allow: Iterable[str]) -> tuple[str, ...]:
    if isinstance(allow, (str, bytes)):
        raise TypeError("allow must be an iterable of collector names")
    try:
        values = tuple(allow)
    except TypeError:
        raise TypeError("allow must be an iterable of collector names") from None
    for value in values:
        if not isinstance(value, str) or value not in _KNOWN_ALLOW:
            raise ValueError(f"unknown collector in allow: {value!r}")
    return tuple(dict.fromkeys(values))


def _write_private(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _generate_certificate(openssl: str, directory: Path) -> tuple[Path, Path]:
    cert = directory / "cert.pem"
    key = directory / "key.pem"
    config = directory / "openssl.cnf"
    _write_private(config, "[req]\ndistinguished_name=dn\n[dn]\n")
    command = [
        openssl,
        "req",
        "-config",
        str(config),
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-days",
        "1",
        "-subj",
        "/CN=localhost",
        "-addext",
        "subjectAltName=IP:127.0.0.1",
        "-out",
        str(cert),
        "-keyout",
        str(key),
    ]
    try:
        subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=_OPENSSL_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("temporary TLS certificate generation failed") from None
    try:
        os.chmod(key, 0o600)
    except OSError:
        pass
    return cert, key


def _await_port(
    process: subprocess.Popen, port_file: Path, timeout: float
) -> int:
    deadline = time.monotonic() + timeout
    while True:
        raw = ""
        try:
            raw = port_file.read_text(encoding="ascii").strip()
        except OSError:
            pass
        if raw:
            try:
                port = int(raw)
            except ValueError:
                port = 0
            if 1 <= port <= 65535:
                return port
        if process.poll() is not None:
            raise RuntimeError("host info service exited during startup")
        if time.monotonic() >= deadline:
            raise RuntimeError("host info service did not start in time")
        time.sleep(0.02)


def _stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=_STOP_TIMEOUT)


@contextmanager
def endpoint(
    image: Path,
    *,
    python: str = sys.executable,
    allow: Iterable[str] = ("system.info.v1", "process.count.v1"),
) -> Iterator[int]:
    """Run a temporary read-only loopback HTTPS endpoint for ``image``.

    Yield the loopback port. The image mounts its own device. The client
    config always allows both v1 collectors; the server policy grants only
    ``allow`` so callers can exercise policy denial through the real device.
    """

    image_path = Path(image).resolve()
    allow_values = _validate_allow(allow)
    openssl = shutil.which("openssl")
    if openssl is None:
        raise RuntimeError("openssl CLI is required for the temporary endpoint")

    with tempfile.TemporaryDirectory(prefix=_TEMP_PREFIX) as tmp:
        directory = Path(tmp)
        cert, key = _generate_certificate(openssl, directory)
        token = secrets.token_urlsafe(32)
        policy = directory / "policy.json"
        _write_private(
            policy,
            json.dumps(
                {token: list(allow_values)},
                ensure_ascii=True,
                separators=(",", ":"),
            )
            + "\n",
        )
        port_file = directory / "port.txt"
        process = subprocess.Popen(
            [
                str(python),
                "-B",
                "-c",
                _SERVICE_BOOTSTRAP,
                str(cert),
                str(key),
                str(policy),
                str(port_file),
            ],
            cwd=str(_REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            port = _await_port(process, port_file, _STARTUP_TIMEOUT)
            client_config = directory / "client.json"
            client = {"port": port, "ca_file": str(cert), "token": token, "allow": list(_CLIENT_ALLOW)}
            _write_private(client_config, json.dumps({
                "image": str(image_path), "devices": {MOUNT_PATH: client},
            }))
            previous = os.environ.get(CONFIG_ENV)
            os.environ[CONFIG_ENV] = str(client_config)
            try:
                yield port
            finally:
                if previous is None:
                    os.environ.pop(CONFIG_ENV, None)
                else:
                    os.environ[CONFIG_ENV] = previous
        finally:
            _stop_process(process)
