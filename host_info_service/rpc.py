"""宿主信息服务的同步 JSON-RPC 领域层。

本模块只处理单个 HTTP 请求体的 JSON-RPC 解析、协议与参数校验、授权判断、
采样调度和响应编码。传输、认证、策略配置、并发与超时由外层宿主服务负责。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable

from . import collectors


PROTOCOL_VERSION = 1
SERVICE_VERSION = "1.0.0"
MAX_RESULT_BYTES = 16 * 1024


class RpcError(Exception):
    """有界采样器向 RPC 领域层报告的失败类别。"""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


_ERRORS: dict[str, tuple[int, str]] = {
    "policy_denied": (-32001, "Collection denied"),
    "user_denied": (-32002, "User denied"),
    "permission_denied": (-32003, "Permission denied"),
    "protocol_mismatch": (-32004, "Protocol mismatch"),
    "unavailable_collector": (-32005, "Unavailable collector"),
    "version_mismatch": (-32006, "Version mismatch"),
    "invalid_params": (-32602, "Invalid params"),
    "busy": (-32007, "Service busy"),
    "timeout": (-32008, "Collection timeout"),
    "collection_failed": (-32009, "Collection failed"),
    "too_large": (-32010, "Result too large"),
}


def _encode(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _utf8_string(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _error_response(
    request_id: str | None,
    code: int,
    message: str,
    data_code: str,
) -> bytes:
    return _encode(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": code,
                "message": message,
                "data": {"code": data_code},
            },
        }
    )


def _category_error(request_id: str | None, category: str) -> bytes:
    if category not in _ERRORS:
        category = "collection_failed"
    code, message = _ERRORS[category]
    return _error_response(request_id, code, message, category)


def _validate_output(schema: dict, value: dict) -> bool:
    # Both v1 schemas have only required fields and reject additional keys.
    if value.keys() != schema["properties"].keys():
        return False
    for key, field in schema["properties"].items():
        item = value[key]
        if field["type"] == "integer":
            if type(item) is not int or item < field["minimum"]:
                return False
        elif field["type"] == "string":
            if item not in field["enum"]:
                return False
        else:
            return False
    return True


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _success(request_id: str, result: dict) -> bytes:
    encoded = _encode({"jsonrpc": "2.0", "id": request_id, "result": result})
    if len(encoded) > MAX_RESULT_BYTES:
        raise RpcError("too_large")
    return encoded


def _handle_read(
    request_id: str,
    params: dict,
    allowed: frozenset[tuple[str, int]],
    sample: Callable[[str], dict],
) -> bytes:
    collector_id = params["collector"]
    version = params["version"]
    args = params["args"]
    if not isinstance(collector_id, str):
        return _category_error(request_id, "invalid_params")
    if type(version) is not int or version <= 0:
        return _category_error(request_id, "invalid_params")
    if not isinstance(args, dict) or args:
        return _category_error(request_id, "invalid_params")

    known_ids = {collector_key[0] for collector_key in collectors.COLLECTORS}
    if collector_id not in known_ids:
        return _category_error(request_id, "unavailable_collector")
    collector_key = (collector_id, version)
    if collector_key not in collectors.COLLECTORS:
        return _category_error(request_id, "version_mismatch")
    if collector_key not in allowed:
        return _category_error(request_id, "policy_denied")

    started_at = _utc_timestamp()
    value = sample(collector_id)
    result = {
        "protocol": PROTOCOL_VERSION,
        "collector": collector_id,
        "version": version,
        "started_at": started_at,
        "finished_at": _utc_timestamp(),
        "value": value,
    }
    encoded = _success(request_id, result)
    schema = collectors.COLLECTORS[collector_key]["output"]
    if not isinstance(value, dict) or not _validate_output(schema, value):
        raise RpcError("collection_failed")
    return encoded


def handle(
    body: bytes,
    allowed: frozenset[tuple[str, int]],
    sample: Callable[[str], dict],
) -> bytes:
    """处理一个 UTF-8 JSON-RPC 请求体并返回编码后的响应体。"""

    try:
        payload = json.loads(
            body.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        return _error_response(None, -32700, "Parse error", "parse_error")
    if not isinstance(payload, dict):
        return _error_response(None, -32600, "Invalid Request", "invalid_request")

    request_id = payload.get("id")
    if not _utf8_string(request_id):
        return _error_response(None, -32600, "Invalid Request", "invalid_request")
    method = payload.get("method")
    if (payload.get("jsonrpc") != "2.0" or not isinstance(method, str)
            or payload.keys() - {"jsonrpc", "id", "method", "params"}):
        return _error_response(request_id, -32600, "Invalid Request", "invalid_request")

    if method == "service.describe":
        keys = {"protocol"}
    elif method == "collector.read":
        keys = {"protocol", "collector", "version", "args"}
    else:
        return _error_response(request_id, -32601, "Method not found", "method_not_found")
    params = payload.get("params")
    if not isinstance(params, dict) or params.keys() != keys or type(params["protocol"]) is not int:
        return _category_error(request_id, "invalid_params")
    if params["protocol"] != PROTOCOL_VERSION:
        return _category_error(request_id, "protocol_mismatch")

    try:
        if method == "service.describe":
            return _success(request_id, {
                "protocol": PROTOCOL_VERSION,
                "service_version": SERVICE_VERSION,
                "collectors": [entry for key, entry in collectors.COLLECTORS.items() if key in allowed],
            })
        return _handle_read(request_id, params, allowed, sample)
    except (RpcError, collectors.CollectorError) as exc:
        return _category_error(request_id, exc.code)
    except PermissionError:
        return _category_error(request_id, "permission_denied")
    except Exception:
        return _category_error(request_id, "collection_failed")
