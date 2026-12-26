"""Offline HTTPS tests with a temporary certificate and controlled samples."""

import http.client
import json
import shutil
import ssl
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from host_info_service import rpc, server
from host_info_service.policy import authorize, load_policy


TOKEN = "a" * 43
OTHER = "b" * 43
DESCRIBE = {"jsonrpc": "2.0", "method": "service.describe", "id": "d", "params": {"protocol": 1}}
READ = {
    "jsonrpc": "2.0", "method": "collector.read", "id": "r",
    "params": {"protocol": 1, "collector": "process.count", "version": 1, "args": {}},
}


def test_policy_rejects_ambiguous_or_misconfigured_access(tmp_path):
    path = tmp_path / "policy.json"
    for data in [
        "[]", '{"bad":[]}', '{"%s":[],"%s":[]}' % (TOKEN, TOKEN),
        json.dumps({TOKEN: ["system.info"]}), json.dumps({TOKEN: ["process.count.v2"]}),
        json.dumps({TOKEN: [None]}), json.dumps({TOKEN: "system.info.v1"}),
    ]:
        path.write_text(data, encoding="utf-8")
        with pytest.raises(ValueError) as exc:
            load_policy(path)
        assert TOKEN not in str(exc.value)
    path.write_text(json.dumps({TOKEN: []}), encoding="utf-8")
    auth = b"Bearer " + TOKEN.encode()
    assert authorize(path, [auth]) == frozenset()
    assert authorize(path, [auth, auth]) is None
    assert authorize(path, []) is None
    assert authorize(path, [b"Basic " + TOKEN.encode()]) is None


@pytest.fixture(scope="module")
def tls(tmp_path_factory):
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl CLI required for ephemeral HTTPS test certificate")
    folder = tmp_path_factory.mktemp("host-info")
    cert, key = folder / "cert.pem", folder / "key.pem"
    config = folder / "openssl.cnf"
    config.write_text("[req]\ndistinguished_name=dn\n[dn]\n", encoding="ascii")
    subprocess.run([
        openssl, "req", "-config", str(config), "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
        "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
        "-out", str(cert), "-keyout", str(key),
    ], check=True, capture_output=True)
    return cert, key


@pytest.fixture
def endpoint(tmp_path, tls, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({TOKEN: ["process.count.v1"], OTHER: ["system.info.v1"]}))
    calls = []

    def collect(name):
        calls.append(name)
        return {"count": 137}

    monkeypatch.setattr(server.collectors, "collect", collect)
    cert, key = tls
    context = ssl.create_default_context(cafile=str(cert))
    with server.HostInfoServer(0, cert, key, policy) as service:
        host, port = service.server_address
        assert host == "127.0.0.1"
        thread = threading.Thread(target=service.serve_forever, args=(0.02,), daemon=True)
        thread.start()

        def post(body=DESCRIBE, token=TOKEN, path="/rpc", trust=context):
            client = http.client.HTTPSConnection(host, port, timeout=5, context=trust)
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = "Bearer " + token
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            try:
                client.request("POST", path, body, headers)
                response = client.getresponse()
                data = response.read()
                assert token is None or token.encode() not in data
                return response.status, json.loads(data) if data else None
            finally:
                client.close()

        try:
            yield post, policy, calls, service
        finally:
            service.shutdown()
            thread.join()


def test_https_grants_rechecked_for_each_read(endpoint):
    post, policy, calls, _ = endpoint
    for token, expected in [(TOKEN, "process.count"), (OTHER, "system.info")]:
        status, reply = post(token=token)
        assert status == 200
        assert [c["id"] for c in reply["result"]["collectors"]] == [expected]
    assert post(READ, OTHER)[1]["error"]["code"] == -32001
    assert post(READ)[1]["result"]["value"] == {"count": 137}
    policy.write_text(json.dumps({TOKEN: []}))
    status, reply = post(READ)
    assert status == 200 and reply["error"]["data"]["code"] == "policy_denied"
    policy.write_text("{}")
    assert post(READ) == (401, None)
    policy.write_text("{")
    assert post(READ) == (503, None)
    assert calls == ["process.count"]


def test_https_rejects_before_sampling(endpoint):
    post, _, calls, _ = endpoint
    with pytest.raises(ssl.SSLCertVerificationError):
        post(READ, trust=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
    assert post(READ, None) == (401, None)
    assert post(READ, "z" * 43) == (401, None)
    assert post(READ, path="/rpc?anything") == (404, None)
    body = json.dumps(READ).encode().ljust(4096)
    assert post(body + b" ") == (413, None)
    assert post(iter([body, b" "])) == (413, None)
    assert not calls
    assert post(body)[1]["result"]["value"] == {"count": 137}


def test_timeout_retains_all_four_slots_until_workers_finish(endpoint, monkeypatch):
    post, _, _, service = endpoint
    release = threading.Event()
    entered = threading.Barrier(5, timeout=5)

    def blocked(name):
        entered.wait()
        release.wait(5)
        return {"count": 99}

    monkeypatch.setattr(service.sampler, "collect", blocked)
    monkeypatch.setattr(server, "TIMEOUT", 0.6)
    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            pending = [pool.submit(post, READ) for _ in range(4)]
            entered.wait()
            for request in pending:
                status, reply = request.result(timeout=3)
                assert status == 200 and reply["error"]["code"] == -32008
            assert post(READ)[1]["error"]["code"] == -32007
            assert "result" in post()[1]
        finally:
            release.set()
    monkeypatch.setattr(service.sampler, "collect", lambda _: {"count": 142})
    limit = time.monotonic() + 3
    while time.monotonic() < limit:
        reply = post(READ)[1]
        if "result" in reply:
            assert reply["result"]["value"] == {"count": 142}
            break
        assert reply["error"]["code"] == -32007
    else:
        pytest.fail("sampler did not release slots")


def test_expired_read_never_starts():
    calls = []
    sampler = server.Sampler(calls.append)
    with pytest.raises(rpc.RpcError):
        sampler.read("process.count", time.monotonic() - 1)
    assert not calls
