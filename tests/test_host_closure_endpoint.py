"""Offline tests for the temporary loopback host-info endpoint."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import images.host_closure.endpoint as endpoint_module
from avm.memory_device import DeviceContext
from images.host_closure.endpoint import endpoint
from images.devices.host_info import HostInfoDevice


CTX = DeviceContext(caller_uid="endpoint-test", for_llm=True)


pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl CLI required")


def _device(image):
    host = HostInfoDevice()
    host.mount_path = "devices.host"
    host.attach_core(SimpleNamespace(image_dir=str(image.parent), image_name=image.stem))
    return host


def _has_host_deps(python: Path) -> bool:
    try:
        result = subprocess.run(
            [str(python), "-B", "-c", "import h11, psutil"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _host_python() -> str:
    candidates = [Path(sys.executable)]
    if os.name == "nt":
        candidates.append(Path(sys.executable).resolve().parents[2] / "python.exe")
    else:
        candidates.append(Path(sys.executable).resolve().parents[2] / "bin" / "python")
    for candidate in candidates:
        if candidate.exists() and _has_host_deps(candidate):
            return str(candidate)
    pytest.skip("host_info_service requires a Python with h11 and psutil")


def _submit(device, *path):
    return device.resolve_path_with_context(list(path), CTX)


def _result(device, handle):
    assert handle.startswith("result.")
    token = handle.split(".", 1)[1]
    deadline = time.monotonic() + 8
    while True:
        status = _submit(device, "result", token, "status")
        if status != "pending":
            break
        if time.monotonic() >= deadline:
            pytest.fail(f"request did not finish: {status}")
        time.sleep(0.01)
    if status == "ready":
        return status, json.loads(_submit(device, "result", token, "data"))
    assert status == "failed"
    return status, json.loads(_submit(device, "result", token, "error"))


def _assert_port_closed(port: int) -> None:
    probe = socket.socket()
    probe.settimeout(1)
    try:
        with pytest.raises(OSError):
            probe.connect(("127.0.0.1", port))
    finally:
        probe.close()


def test_loopback_endpoint_reads_both_collectors_and_restores_env(
    tmp_path, monkeypatch
):
    image = tmp_path / "world.json"
    image.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AVM_HOST_INFO_CONFIG", "previous-config")
    with endpoint(image, python=_host_python()) as port:
        host = _device(image)
        private = Path(os.environ["AVM_HOST_INFO_CONFIG"]).parent
        assert port > 0
        assert os.environ["AVM_HOST_INFO_CONFIG"] != "previous-config"
        assert Path(os.environ["AVM_HOST_INFO_CONFIG"]).is_absolute()
        status, directory = _result(host, _submit(host, "describe"))
        assert status == "ready"
        assert {item["command"] for item in directory["collectors"]} == {
            "read.system.info.v1",
            "read.process.count.v1",
        }
        status, system = _result(host, _submit(host, "read", "system", "info", "v1"))
        assert status == "ready"
        assert system["value"]["os"] in {"windows", "linux", "macos"}
        status, count = _result(host, _submit(host, "read", "process", "count", "v1"))
        assert status == "ready"
        assert type(count["value"]["count"]) is int
        assert count["value"]["count"] >= 0
    assert os.environ["AVM_HOST_INFO_CONFIG"] == "previous-config"
    assert not private.exists()
    _assert_port_closed(port)


def test_server_policy_narrows_allow_while_client_allows_both(
    tmp_path, monkeypatch
):
    image = tmp_path / "world.json"
    image.write_text("{}", encoding="utf-8")
    monkeypatch.delenv("AVM_HOST_INFO_CONFIG", raising=False)
    with endpoint(image, python=_host_python(), allow=("system.info.v1",)):
        host = _device(image)
        private = Path(os.environ["AVM_HOST_INFO_CONFIG"]).parent
        status, directory = _result(host, _submit(host, "describe"))
        assert status == "ready"
        assert [item["command"] for item in directory["collectors"]] == [
            "read.system.info.v1"
        ]
        status, error = _result(host, _submit(host, "read", "process", "count", "v1"))
        assert status == "failed"
        assert error == {"code": "policy_denied", "stage": "service"}
    assert "AVM_HOST_INFO_CONFIG" not in os.environ
    assert not private.exists()


def test_failure_restores_env_cleans_temp_and_keeps_token_private(
    tmp_path, monkeypatch, capsys
):
    image = tmp_path / "world.json"
    image.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AVM_HOST_INFO_CONFIG", "previous-config")
    token = "TOKEN_SENTINEL_" + "x" * 28
    monkeypatch.setattr(endpoint_module.secrets, "token_urlsafe", lambda _n: token)
    seen_argv = []
    real_popen = endpoint_module.subprocess.Popen

    def record_popen(args, *positional, **keyword):
        seen_argv.append([str(item) for item in args])
        return real_popen(args, *positional, **keyword)

    monkeypatch.setattr(endpoint_module.subprocess, "Popen", record_popen)
    port = 0
    with pytest.raises(RuntimeError, match="body failure"):
        with endpoint(image, python=_host_python()) as port:
            config_path = Path(os.environ["AVM_HOST_INFO_CONFIG"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            entry = config["devices"]["devices.host"]
            assert config["image"] == str(image.resolve())
            assert entry["token"] == token
            assert entry["allow"] == ["system.info.v1", "process.count.v1"]
            assert entry["port"] == port
            private = config_path.parent
            raise RuntimeError("body failure")
    assert os.environ["AVM_HOST_INFO_CONFIG"] == "previous-config"
    assert not private.exists()
    assert seen_argv and all(token not in " ".join(argv) for argv in seen_argv)
    captured = capsys.readouterr()
    assert token not in captured.out and token not in captured.err
    _assert_port_closed(port)


def test_startup_failure_cleans_temp_and_preserves_env(
    tmp_path, monkeypatch
):
    image = tmp_path / "world.json"
    image.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AVM_HOST_INFO_CONFIG", "previous-config")
    monkeypatch.setattr(endpoint_module.tempfile, "tempdir", str(tmp_path))
    with pytest.raises((OSError, RuntimeError)):
        with endpoint(image, python=str(tmp_path / "missing-python.exe")):
            pytest.fail("endpoint must not start without a service process")
    assert os.environ["AVM_HOST_INFO_CONFIG"] == "previous-config"
    assert list(tmp_path.iterdir()) == [image]
    with pytest.raises(ValueError):
        with endpoint(image, allow=("system.invalid.v1",)):
            pytest.fail("invalid allow must be rejected")


def test_startup_timeout_stops_child_and_cleans_temp(
    tmp_path, monkeypatch
):
    image = tmp_path / "world.json"
    image.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(endpoint_module, "_STARTUP_TIMEOUT", 0.3)
    monkeypatch.setattr(
        endpoint_module,
        "_SERVICE_BOOTSTRAP",
        "import time\ntime.sleep(60)\n",
    )
    monkeypatch.setattr(endpoint_module.tempfile, "tempdir", str(tmp_path))
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="start"):
        with endpoint(image, python=_host_python()):
            pytest.fail("timed out service must not enter the context")
    assert time.monotonic() - started < 5
    assert list(tmp_path.iterdir()) == [image]
