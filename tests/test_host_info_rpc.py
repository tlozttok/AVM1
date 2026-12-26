"""宿主信息服务 RPC 领域与采集器的离线测试。

测试不连接网络，不调用真实 psutil；进程计数通过注入伪造的 psutil 模块验证。
"""

from __future__ import annotations

import builtins
import json
import re
import sys
import types

import pytest

from host_info_service import collectors, rpc


ALLOWED_PROCESS = frozenset({("process.count", 1)})
ALLOWED_BOTH = frozenset({("process.count", 1), ("system.info", 1)})
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")


def _encode_request(
    method: str = "collector.read",
    params: object = None,
    request_id: object = "q1",
    **extra: object,
) -> bytes:
    message: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": params,
    }
    message.update(extra)
    return json.dumps(message, ensure_ascii=False).encode("utf-8")


def _read_request(
    collector_id: str = "process.count",
    version: object = 1,
    args: object = None,
) -> bytes:
    if args is None:
        args = {}
    return _encode_request(
        "collector.read",
        {
            "protocol": 1,
            "collector": collector_id,
            "version": version,
            "args": args,
        },
    )


def _call(
    body: bytes,
    allowed: frozenset[tuple[str, int]] = ALLOWED_PROCESS,
    sample=None,
) -> tuple[dict, list[str]]:
    calls: list[str] = []

    def record(collector_id: str) -> dict:
        calls.append(collector_id)
        return {"count": 137} if sample is None else sample(collector_id)

    response = rpc.handle(body, allowed, record)
    return json.loads(response.decode("utf-8")), calls


def _error_category(response: dict) -> str:
    return response["error"]["data"]["code"]


def test_describe_filters_catalog_by_allowed_and_does_not_sample() -> None:
    body = _encode_request("service.describe", {"protocol": 1})
    response, calls = _call(body, ALLOWED_PROCESS, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    assert response["jsonrpc"] == "2.0"
    assert response["id"] == "q1"
    result = response["result"]
    assert result["protocol"] == 1
    assert result["service_version"] == "1.0.0"
    assert result["collectors"] == [
        {
            "id": "process.count",
            "version": 1,
            "read_only": True,
            "description": "本次枚举中服务账户可见的不同进程标识数",
            "input": {"type": "object", "additionalProperties": False},
            "output": {
                "type": "object",
                "required": ["count"],
                "properties": {"count": {"type": "integer", "minimum": 0}},
                "additionalProperties": False,
            },
        }
    ]


def test_describe_intersects_allowed_with_registered_collectors() -> None:
    body = _encode_request("service.describe", {"protocol": 1})
    response, _ = _call(body, ALLOWED_BOTH)
    ids = [entry["id"] for entry in response["result"]["collectors"]]
    assert ids == ["process.count", "system.info"]
    system_info = response["result"]["collectors"][1]
    assert system_info["read_only"] is True
    assert system_info["output"]["properties"]["os"]["enum"] == [
        "windows",
        "linux",
        "macos",
    ]

    response, _ = _call(
        body,
        frozenset({("process.count", 2), ("future.collector", 1)}),
    )
    assert response["result"]["collectors"] == []

    response, _ = _call(body, frozenset())
    assert response["result"]["collectors"] == []


@pytest.mark.parametrize(
    "params",
    [
        {"protocol": 2},
        {"protocol": 0},
        {"protocol": "1"},
        {"protocol": True},
        {"protocol": 1.0},
        {},
        {"protocol": 1, "extra": True},
        [],
        "bad",
    ],
)
def test_describe_rejects_protocol_and_params(params: object) -> None:
    body = _encode_request("service.describe", params)
    response, calls = _call(body, ALLOWED_BOTH, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    if params == {"protocol": 2} or params == {"protocol": 0}:
        assert response["error"]["code"] == -32004
        assert _error_category(response) == "protocol_mismatch"
    else:
        assert response["error"]["code"] == -32602
        assert _error_category(response) == "invalid_params"
    assert response["id"] == "q1"


def test_collector_read_success_and_time_fields() -> None:
    response, calls = _call(_read_request())
    assert calls == ["process.count"]
    assert response["jsonrpc"] == "2.0"
    assert response["id"] == "q1"
    result = response["result"]
    assert result["protocol"] == 1
    assert result["collector"] == "process.count"
    assert result["version"] == 1
    assert result["value"] == {"count": 137}
    assert TIMESTAMP_RE.match(result["started_at"])
    assert TIMESTAMP_RE.match(result["finished_at"])
    assert result["started_at"] <= result["finished_at"]


def test_collector_read_system_info() -> None:
    response, calls = _call(
        _read_request("system.info"),
        ALLOWED_BOTH,
        sample=lambda collector_id: {"os": "linux"},
    )
    assert response["result"]["collector"] == "system.info"
    assert response["result"]["value"] == {"os": "linux"}


def test_collector_read_requires_authorization_before_sampling() -> None:
    response, calls = _call(
        _read_request(),
        frozenset(),
        sample=lambda _: pytest.fail("sampled"),
    )
    assert calls == []
    assert response["error"]["code"] == -32001
    assert _error_category(response) == "policy_denied"

    response, calls = _call(
        _read_request("system.info"),
        ALLOWED_PROCESS,
        sample=lambda _: pytest.fail("sampled"),
    )
    assert calls == []
    assert response["error"]["code"] == -32001
    assert _error_category(response) == "policy_denied"


def test_collector_read_unknown_collector_and_version_errors() -> None:
    response, calls = _call(
        _read_request("process.list"),
        ALLOWED_BOTH,
        sample=lambda _: pytest.fail("sampled"),
    )
    assert calls == []
    assert response["error"]["code"] == -32005
    assert _error_category(response) == "unavailable_collector"

    response, calls = _call(
        _read_request(version=2),
        frozenset({("process.count", 2)}),
        sample=lambda _: pytest.fail("sampled"),
    )
    assert calls == []
    assert response["error"]["code"] == -32006
    assert _error_category(response) == "version_mismatch"

    response, calls = _call(
        _read_request("system.info", version=9),
        ALLOWED_BOTH,
        sample=lambda _: pytest.fail("sampled"),
    )
    assert calls == []
    assert response["error"]["code"] == -32006
    assert _error_category(response) == "version_mismatch"


@pytest.mark.parametrize(
    "params",
    [
        {"protocol": 2, "collector": "process.count", "version": 1, "args": {}},
        {"protocol": 1, "collector": "process.count", "version": 1, "args": {"x": 1}},
        {"protocol": 1, "collector": "process.count", "version": 1},
        {"protocol": 1, "collector": "process.count", "version": 1, "args": {}, "x": 1},
        {"protocol": 1, "collector": 1, "version": 1, "args": {}},
        {"protocol": 1, "collector": "process.count", "version": True, "args": {}},
        {"protocol": 1, "collector": "process.count", "version": "1", "args": {}},
        {"protocol": 1, "collector": "process.count", "version": 0, "args": {}},
        {"protocol": 1, "collector": "process.count", "version": -1, "args": {}},
        {"protocol": 1, "collector": "process.count", "version": 1.0, "args": {}},
        {"protocol": 1, "collector": "process.count", "version": 1, "args": []},
        {"protocol": True, "collector": "process.count", "version": 1, "args": {}},
        {"collector": "process.count", "version": 1, "args": {}},
        [],
        None,
    ],
)
def test_collector_read_rejects_invalid_params_without_sampling(params: object) -> None:
    body = _encode_request("collector.read", params)
    response, calls = _call(body, ALLOWED_BOTH, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    if params == {
        "protocol": 2,
        "collector": "process.count",
        "version": 1,
        "args": {},
    }:
        assert response["error"]["code"] == -32004
        assert _error_category(response) == "protocol_mismatch"
    else:
        assert response["error"]["code"] == -32602
        assert _error_category(response) == "invalid_params"


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"\xff",
        b'{"jsonrpc":"2.0","id":"q1","id":"q2","method":"service.describe","params":{"protocol":1}}',
        b'{"jsonrpc":"2.0","id":"q1","method":"service.describe","params":{"protocol":NaN}}',
        b"not json",
    ],
)
def test_handle_parse_errors(raw: bytes) -> None:
    response, calls = _call(raw, ALLOWED_BOTH, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    assert response["jsonrpc"] == "2.0"
    assert response["id"] is None
    assert response["error"]["code"] == -32700


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"null",
        b"1",
        b'"text"',
        b"{}",
        b'{"jsonrpc":"2.0","id":1,"method":"service.describe","params":{"protocol":1}}',
        b'{"jsonrpc":"2.0","method":"service.describe","params":{"protocol":1}}',
        b'{"jsonrpc":"1.0","id":"q1","method":"service.describe","params":{"protocol":1}}',
        b'{"id":"q1","method":"service.describe","params":{"protocol":1}}',
        b'{"jsonrpc":"2.0","id":"q1","params":{"protocol":1}}',
        b'{"jsonrpc":"2.0","id":"q1","method":1,"params":{"protocol":1}}',
        b'{"jsonrpc":"2.0","id":"q1","method":"service.describe","params":{"protocol":1},"extra":true}',
    ],
)
def test_handle_invalid_requests(raw: bytes) -> None:
    response, calls = _call(raw, ALLOWED_BOTH, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    assert response["error"]["code"] == -32600
    assert _error_category(response) == "invalid_request"


def test_handle_invalid_request_echoes_valid_string_id() -> None:
    raw = b'{"jsonrpc":"1.0","id":"q9","method":"service.describe","params":{"protocol":1}}'
    response, calls = _call(raw, ALLOWED_BOTH)
    assert calls == []
    assert response["error"]["code"] == -32600
    assert response["id"] == "q9"


def test_handle_missing_params_and_unknown_method() -> None:
    raw = b'{"jsonrpc":"2.0","id":"q1","method":"collector.read"}'
    response, calls = _call(raw, ALLOWED_BOTH, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    assert response["error"]["code"] == -32602
    assert _error_category(response) == "invalid_params"

    raw = b'{"jsonrpc":"2.0","id":"q1","method":"resources/read","params":{}}'
    response, calls = _call(raw, ALLOWED_BOTH, sample=lambda _: pytest.fail("sampled"))
    assert calls == []
    assert response["error"]["code"] == -32601
    assert _error_category(response) == "method_not_found"
    assert response["id"] == "q1"


@pytest.mark.parametrize(
    ("sample_error", "expected_rpc", "expected_category"),
    [
        (rpc.RpcError("busy"), -32007, "busy"),
        (rpc.RpcError("timeout"), -32008, "timeout"),
        (rpc.RpcError("collection_failed"), -32009, "collection_failed"),
        (rpc.RpcError("unknown_code"), -32009, "collection_failed"),
        (collectors.CollectorError("unavailable_collector"), -32005, "unavailable_collector"),
        (RuntimeError("boom"), -32009, "collection_failed"),
        (OSError("enumeration failed"), -32009, "collection_failed"),
        (PermissionError("denied"), -32003, "permission_denied"),
    ],
)
def test_collector_read_maps_sampler_failures(
    sample_error: Exception,
    expected_rpc: int,
    expected_category: str,
) -> None:
    calls: list[str] = []

    def sample(collector_id: str) -> dict:
        calls.append(collector_id)
        raise sample_error

    response, _ = _call(_read_request(), ALLOWED_PROCESS, sample=sample)
    assert calls == ["process.count"]
    assert response["id"] == "q1"
    assert response["error"]["code"] == expected_rpc
    assert _error_category(response) == expected_category


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "count",
        {},
        {"count": -1},
        {"count": True},
        {"count": "137"},
        {"count": 1.5},
        {"count": 1, "extra": 2},
        {"other": 1},
    ],
)
def test_collector_read_rejects_invalid_collector_output(value: object) -> None:
    response, _ = _call(
        _read_request(),
        ALLOWED_PROCESS,
        sample=lambda _: value,
    )
    assert response["id"] == "q1"
    assert response["error"]["code"] == -32009
    assert _error_category(response) == "collection_failed"


def test_collector_read_rejects_system_info_unknown_os_output() -> None:
    response, _ = _call(
        _read_request("system.info"),
        ALLOWED_BOTH,
        sample=lambda _: {"os": "freebsd"},
    )
    assert response["error"]["code"] == -32009
    assert _error_category(response) == "collection_failed"


def test_result_size_limit_maps_to_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rpc, "MAX_RESULT_BYTES", 128)
    response, calls = _call(_read_request())
    assert calls == ["process.count"]
    assert response["id"] == "q1"
    assert response["error"]["code"] == -32010
    assert _error_category(response) == "too_large"


def test_describe_limit_includes_rpc_envelope(monkeypatch):
    body = _encode_request("service.describe", {"protocol": 1})
    result = rpc.handle(body, ALLOWED_BOTH, pytest.fail)
    monkeypatch.setattr(rpc, "MAX_RESULT_BYTES", len(result) - 1)
    response, _ = _call(body, ALLOWED_BOTH, pytest.fail)
    assert _error_category(response) == "too_large"


def test_result_size_limit_checks_wire_payload_before_schema() -> None:
    huge = {"count": 1, "extra": "x" * (17 * 1024)}
    response, _ = _call(_read_request(), sample=lambda _: huge)
    assert response["error"]["code"] == -32010
    assert _error_category(response) == "too_large"


class FakeAccessDenied(Exception):
    pass


def _fake_psutil(monkeypatch: pytest.MonkeyPatch, result):
    calls: list[str] = []
    module = types.ModuleType("psutil")

    def pids():
        calls.append("pids")
        if isinstance(result, BaseException):
            raise result
        return result

    module.pids = pids
    module.AccessDenied = FakeAccessDenied
    monkeypatch.setitem(sys.modules, "psutil", module)
    return calls


def test_collect_process_count_uses_lazy_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_psutil(monkeypatch, [101, 202, 101, 303])
    assert collectors.collect("process.count") == {"count": 3}
    assert calls == ["pids"]


def test_process_permission_error_and_partial_enumeration(monkeypatch):
    def partial():
        yield 101
        raise OSError("partial enumeration")

    _fake_psutil(monkeypatch, partial())
    response, _ = _call(_read_request(), sample=collectors.collect)
    assert _error_category(response) == "collection_failed"
    _fake_psutil(monkeypatch, FakeAccessDenied())
    response, _ = _call(_read_request(), sample=collectors.collect)
    assert response["error"]["code"] == -32003
    assert _error_category(response) == "permission_denied"


def test_collectors_import_does_not_require_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "psutil":
            raise AssertionError("psutil imported eagerly")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(sys, "platform", "linux")
    assert collectors.collect("system.info") == {"os": "linux"}


def test_collect_process_count_propagates_enumeration_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_psutil(monkeypatch, OSError("listing failed"))
    with pytest.raises(OSError):
        collectors.collect("process.count")
    response, _ = _call(
        _read_request(),
        sample=collectors.collect,
    )
    assert response["error"]["code"] == -32009
    assert _error_category(response) == "collection_failed"


def test_collect_process_count_without_psutil_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(collectors.CollectorError) as error:
        collectors.collect("process.count")
    assert error.value.code == "unavailable_collector"
    response, _ = _call(_read_request(), sample=collectors.collect)
    assert response["error"]["code"] == -32005
    assert _error_category(response) == "unavailable_collector"


@pytest.mark.parametrize(
    ("platform_name", "expected"),
    [
        ("win32", "windows"),
        ("linux", "linux"),
        ("linux2", "linux"),
        ("darwin", "macos"),
    ],
)
def test_collect_system_info_maps_platform(
    monkeypatch: pytest.MonkeyPatch,
    platform_name: str,
    expected: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    assert collectors.collect("system.info") == {"os": expected}


def test_collect_system_info_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "freebsd")
    with pytest.raises(collectors.CollectorError) as error:
        collectors.collect("system.info")
    assert error.value.code == "unavailable_collector"


def test_collect_unknown_collector() -> None:
    with pytest.raises(collectors.CollectorError) as error:
        collectors.collect("process.list")
    assert error.value.code == "unavailable_collector"
