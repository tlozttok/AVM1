"""HostInfoDevice：把宿主信息服务的只读 RPC 接入 AVM 设备空间。

设备相对路径语法：

    <设备前缀>                                离线用法
    <设备前缀>.describe                       提交目录读取，返回 result.<token>
    <设备前缀>.read.<族>.<名称>.v<版本>       提交指定版本采集，返回 result.<token>
    <设备前缀>.result.<token>                 读取状态：pending / ready / failed
    <设备前缀>.result.<token>.status          同上
    <设备前缀>.result.<token>.data            ready 时读取 UTF-8 JSON 对象文本
    <设备前缀>.result.<token>.error           failed 时读取 {"code":...,"stage":...}

只有带调用者 `caller_uid` 且 `for_llm=True` 的工具读取才接受子路径。普通
`resolve_path`、无调用者的查看和程序节点解引用不读取客户端配置、不发请求，
也不返回结果槽内容。设备所有写入入口都拒绝。

构造参数：
    allow：None 表示本地已知的全部 v1 采集项；名称列表（如
        ["system.info.v1"]）只收窄本地允许表。宿主配置中的 allow 与服务
        凭据授权还会在后台请求时进一步限制实际可读范围。

客户端配置不从镜像参数进入设备，而在后台执行请求时从宿主环境变量
`AVM_HOST_INFO_CONFIG` 指向的绝对路径 JSON 文件读取：

    {"image": "/absolute/host.json", "devices": {
        "devices.host": {"port": 8743, "ca_file": "/absolute/ca.pem",
                         "token": "...", "allow": ["system.info.v1"]}}}

按本设备的 `mount_path` 精确匹配配置项。连接仅使用回环 IPv4 HTTPS，验证
服务证书与主机名后才发送 Bearer 凭据；不跟随代理或重定向，也不回退明文。
凭据与信任材料不写进设备参数、结果、异常文本或用法说明。

后台每个设备实例使用 2 个守护线程、8 个排队位置和 32 个结果槽。任务从受理
起计 5 秒总期限（含排队与传输），结果槽满时淘汰最早完成项，不淘汰
pending。完成时不产生 AVM 事件，也不唤醒休眠对话。
"""

import collections
import datetime
import http.client
import json
import os
import re
import secrets
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, FrozenSet, List, Optional, Tuple

from avm.exceptions import IllegalOperationError, MemoryTypeError, VMMemoryError
from avm.memory_device import MemoryDevice


PROTOCOL_VERSION = 1
WORKER_THREADS = 2
QUEUE_LIMIT = 8
RESULT_SLOT_LIMIT = 32
DEVICE_DEADLINE_SECONDS = 5.0
MAX_REQUEST_BYTES = 4096
MAX_RESPONSE_BYTES = 16 * 1024
CONFIG_ENV = "AVM_HOST_INFO_CONFIG"

_HOST = "127.0.0.1"
_RPC_PATH = "/rpc"
_FAMILY_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
_VERSION_RE = re.compile(r"v([1-9][0-9]*)")
_ALLOW_NAME_RE = re.compile(
    r"([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)\.v([1-9][0-9]*)"
)
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")

_EMPTY_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
}
_PROCESS_COUNT_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["count"],
    "properties": {
        "count": {"type": "integer", "minimum": 0},
    },
    "additionalProperties": False,
}
_SYSTEM_INFO_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["os"],
    "properties": {
        "os": {
            "type": "string",
            "enum": ["windows", "linux", "macos"],
        },
    },
    "additionalProperties": False,
}

# 本地已知采集项及字段约定。字典内容不来自服务的自由文本。
_KNOWN_COLLECTORS: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("system.info", 1): {
        "meaning": "服务所在系统的类别",
        "fields": {"os": "windows、linux 或 macos"},
        "input": _EMPTY_INPUT_SCHEMA,
        "output": _SYSTEM_INFO_OUTPUT_SCHEMA,
    },
    ("process.count", 1): {
        "meaning": "本次枚举中服务账户可见的不同进程标识数",
        "fields": {"count": "非负整数"},
        "input": _EMPTY_INPUT_SCHEMA,
        "output": _PROCESS_COUNT_OUTPUT_SCHEMA,
    },
}

_SERVICE_ERROR_CODES: Dict[str, int] = {
    "policy_denied": -32001,
    "user_denied": -32002,
    "permission_denied": -32003,
    "protocol_mismatch": -32004,
    "unavailable_collector": -32005,
    "version_mismatch": -32006,
    "invalid_params": -32602,
    "busy": -32007,
    "timeout": -32008,
    "collection_failed": -32009,
    "too_large": -32010,
}

_DESCRIBE_RESULT_KEYS = frozenset({"protocol", "service_version", "collectors"})
_DESCRIBE_ENTRY_KEYS = frozenset(
    {"id", "version", "read_only", "description", "input", "output"}
)
_READ_RESULT_KEYS = frozenset(
    {"protocol", "collector", "version", "started_at", "finished_at", "value"}
)


class _ConfigError(Exception):
    """客户端连接配置缺失或无效；只用于转换成稳定结果码。"""


class _Failure(Exception):
    """后台任务的可投影失败：阶段 + 稳定字符串码。"""

    def __init__(self, stage: str, code: str):
        self.stage = stage
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class _ClientConfig:
    port: int
    ca_file: str
    token: str = field(repr=False)
    allow: FrozenSet[Tuple[str, int]]


@dataclass
class _Slot:
    token: str
    kind: str
    collector: Optional[str]
    version: Optional[int]
    deadline: float
    status: str = "pending"
    data: Optional[str] = None
    error: Optional[Dict[str, str]] = None
    completed_seq: int = -1


def _monotonic() -> float:
    return time.monotonic()


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError("invalid constant")


def _parse_allow_names(value: Any) -> FrozenSet[Tuple[str, int]]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("allow must be a list")
    parsed = set()
    for item in value:
        if not isinstance(item, str):
            raise ValueError("allow item must be a string")
        match = _ALLOW_NAME_RE.fullmatch(item)
        if match is None:
            raise ValueError("invalid allow item")
        key = (f"{match.group(1)}.{match.group(2)}", int(match.group(3)))
        if key not in _KNOWN_COLLECTORS:
            raise ValueError("unknown allow item")
        parsed.add(key)
    return frozenset(parsed)


def _load_client_config(mount_path: str, image: Optional[str]) -> _ClientConfig:
    if not isinstance(mount_path, str) or not mount_path:
        raise _ConfigError
    path = os.environ.get(CONFIG_ENV)
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        raise _ConfigError
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            text = handle.read(65537)
        if len(text) > 65536:
            raise ValueError("config too large")
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except Exception:
        raise _ConfigError from None
    if not isinstance(payload, dict):
        raise _ConfigError
    approved = payload.get("image")
    devices = payload.get("devices")
    if (not image or not isinstance(approved, str) or not os.path.isabs(approved)
            or os.path.normcase(os.path.normpath(approved)) != image
            or not isinstance(devices, dict)):
        raise _ConfigError
    entry = devices.get(mount_path)
    if not isinstance(entry, dict):
        raise _ConfigError
    port = entry.get("port")
    if type(port) is not int or not (1 <= port <= 65535):
        raise _ConfigError
    ca_file = entry.get("ca_file")
    if not isinstance(ca_file, str) or not ca_file or not os.path.isabs(ca_file):
        raise _ConfigError
    token = entry.get("token")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise _ConfigError
    try:
        allow = _parse_allow_names(entry.get("allow"))
    except ValueError:
        raise _ConfigError from None
    return _ClientConfig(port=port, ca_file=ca_file, token=token, allow=allow)


def _build_ssl_context(ca_file: str) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cafile=ca_file)
    return context


def _strict_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        return all(_strict_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _valid_output_value(value: Any, schema: Dict[str, Any]) -> bool:
    if not isinstance(value, dict):
        return False
    properties = schema.get("properties")
    required = schema.get("required")
    if not isinstance(properties, dict) or not isinstance(required, list):
        return False
    if schema.get("additionalProperties") is False:
        if any(key not in properties for key in value):
            return False
    if any(name not in value for name in required):
        return False
    for key, item in value.items():
        spec = properties.get(key)
        if not isinstance(spec, dict):
            return False
        kind = spec.get("type")
        if kind == "integer":
            if type(item) is not int:
                return False
            minimum = spec.get("minimum")
            if type(minimum) is int and item < minimum:
                return False
        elif kind == "string":
            if not isinstance(item, str):
                return False
            enum = spec.get("enum")
            if isinstance(enum, list) and item not in enum:
                return False
        else:
            return False
    return True


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or _TIMESTAMP_RE.fullmatch(value) is None:
        return False
    try:
        datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        return False
    return True


def _parse_rpc_response(raw: bytes, expected_id: str) -> Tuple[str, Any]:
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except Exception:
        raise _Failure("device", "invalid_response") from None
    if not isinstance(payload, dict):
        raise _Failure("device", "invalid_response")
    if type(payload.get("jsonrpc")) is not str or payload.get("jsonrpc") != "2.0":
        raise _Failure("device", "invalid_response")
    if type(payload.get("id")) is not str or payload.get("id") != expected_id:
        raise _Failure("device", "invalid_response")
    keys = frozenset(payload)
    if keys == {"jsonrpc", "id", "error"}:
        error = payload["error"]
        if not isinstance(error, dict) or frozenset(error) != {
            "code",
            "message",
            "data",
        }:
            raise _Failure("device", "invalid_response")
        code = error.get("code")
        message = error.get("message")
        data = error.get("data")
        if type(code) is not int or not isinstance(message, str):
            raise _Failure("device", "invalid_response")
        if not isinstance(data, dict) or frozenset(data) != {"code"}:
            raise _Failure("device", "invalid_response")
        category = data.get("code")
        if (
            not isinstance(category, str)
            or _SERVICE_ERROR_CODES.get(category) != code
        ):
            raise _Failure("device", "invalid_response")
        return ("error", category)
    if keys == {"jsonrpc", "id", "result"}:
        return ("result", payload["result"])
    raise _Failure("device", "invalid_response")


def _project_describe(
    result: Any,
    allowed: FrozenSet[Tuple[str, int]],
) -> str:
    if not isinstance(result, dict) or frozenset(result) != _DESCRIBE_RESULT_KEYS:
        raise _Failure("device", "invalid_response")
    if type(result.get("protocol")) is not int or result["protocol"] != PROTOCOL_VERSION:
        raise _Failure("device", "invalid_response")
    if not isinstance(result.get("service_version"), str):
        raise _Failure("device", "invalid_response")
    collectors = result.get("collectors")
    if not isinstance(collectors, list):
        raise _Failure("device", "invalid_response")
    projected = []
    seen = set()
    for entry in collectors:
        if not isinstance(entry, dict):
            raise _Failure("device", "invalid_response")
        collector_id = entry.get("id")
        version = entry.get("version")
        if not isinstance(collector_id, str) or type(version) is not int:
            raise _Failure("device", "invalid_response")
        key = (collector_id, version)
        if key not in _KNOWN_COLLECTORS:
            continue
        if key in seen:
            raise _Failure("device", "invalid_response")
        seen.add(key)
        known = _KNOWN_COLLECTORS[key]
        if frozenset(entry) != _DESCRIBE_ENTRY_KEYS:
            raise _Failure("device", "schema_mismatch")
        if entry.get("read_only") is not True:
            raise _Failure("device", "schema_mismatch")
        if not isinstance(entry.get("description"), str):
            raise _Failure("device", "schema_mismatch")
        if not _strict_equal(entry.get("input"), known["input"]):
            raise _Failure("device", "schema_mismatch")
        if not _strict_equal(entry.get("output"), known["output"]):
            raise _Failure("device", "schema_mismatch")
        if key not in allowed:
            continue
        projected.append(
            {
                "command": f"read.{collector_id}.v{version}",
                "meaning": known["meaning"],
                "fields": dict(known["fields"]),
            }
        )
    directory = {"protocol": PROTOCOL_VERSION, "collectors": projected}
    return json.dumps(directory, ensure_ascii=False, separators=(",", ":"))


def _project_read(
    result: Any,
    collector: str,
    version: int,
) -> str:
    if not isinstance(result, dict) or frozenset(result) != _READ_RESULT_KEYS:
        raise _Failure("device", "invalid_response")
    if type(result.get("protocol")) is not int or result["protocol"] != PROTOCOL_VERSION:
        raise _Failure("device", "invalid_response")
    if result.get("collector") != collector:
        raise _Failure("device", "invalid_response")
    if type(result.get("version")) is not int or result["version"] != version:
        raise _Failure("device", "invalid_response")
    if not _valid_timestamp(result.get("started_at")):
        raise _Failure("device", "invalid_response")
    if not _valid_timestamp(result.get("finished_at")):
        raise _Failure("device", "invalid_response")
    known = _KNOWN_COLLECTORS[(collector, version)]
    value = result.get("value")
    if not _valid_output_value(value, known["output"]):
        raise _Failure("device", "invalid_response")
    projected = {
        "collector": collector,
        "version": version,
        "started_at": result["started_at"],
        "finished_at": result["finished_at"],
        "value": value,
    }
    return json.dumps(projected, ensure_ascii=False, separators=(",", ":"))


class HostInfoDevice(MemoryDevice):
    """异步只读宿主信息设备；详见模块文档与设计稿。"""

    def __init__(self, allow: Optional[List[str]] = None):
        if allow is None:
            self._allow = frozenset(_KNOWN_COLLECTORS)
        else:
            try:
                self._allow = _parse_allow_names(allow)
            except ValueError:
                raise VMMemoryError(
                    "HostInfoDevice 的 allow 必须是已知采集项版本名列表，"
                    '例如 ["system.info.v1"]'
                ) from None
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._slots: Dict[str, _Slot] = {}
        self._queue: Deque[str] = collections.deque()
        self._workers = 0
        self._image = None
        self._next_completion = 0

    # ------------------------------------------------------------------
    # 后台队列、期限与结果槽
    # ------------------------------------------------------------------

    def attach_core(self, core):
        # 只取镜像装载器提供的目录与镜像名。后台执行不持有 Core。
        if core.image_dir and core.image_name:
            path = os.path.join(core.image_dir, core.image_name + ".json")
            self._image = os.path.normcase(os.path.normpath(path))

    def _new_token_locked(self) -> str:
        for _ in range(32):
            token = secrets.token_hex(8)
            if token not in self._slots:
                return token
        raise VMMemoryError("result_token_exhausted")

    def _evict_oldest_completed_locked(self) -> None:
        completed = [
            slot for slot in self._slots.values() if slot.status != "pending"
        ]
        if not completed:
            raise VMMemoryError("result_slots_full")
        victim = min(completed, key=lambda slot: slot.completed_seq)
        del self._slots[victim.token]

    def _submit(
        self,
        kind: str,
        collector: Optional[str] = None,
        version: Optional[int] = None,
    ) -> str:
        now = _monotonic()
        with self._cond:
            # 队列容量不应被已经过期但尚未出队的任务长期占用。
            while self._queue:
                queued = self._slots.get(self._queue[0])
                if queued and queued.status == "pending":
                    if queued.deadline > now:
                        break
                    self._publish(queued.token, failure=_Failure("device", "timeout"))
                self._queue.popleft()
            if len(self._queue) >= QUEUE_LIMIT:
                raise VMMemoryError("queue_full")
            if len(self._slots) >= RESULT_SLOT_LIMIT:
                self._evict_oldest_completed_locked()
            token = self._new_token_locked()
            slot = _Slot(
                token=token,
                kind=kind,
                collector=collector,
                version=version,
                deadline=now + DEVICE_DEADLINE_SECONDS,
            )
            self._slots[token] = slot
            self._queue.append(token)
            if self._workers < WORKER_THREADS:
                try:
                    threading.Thread(target=self._worker_loop, name="host-info-device",
                                     daemon=True).start()
                    self._workers += 1
                except RuntimeError:
                    self._queue.pop()
                    del self._slots[token]
                    raise VMMemoryError("worker_unavailable") from None
            self._cond.notify()
        return f"result.{token}"

    def _publish(
        self,
        token: str,
        *,
        data: Optional[str] = None,
        failure: Optional[_Failure] = None,
    ) -> None:
        with self._cond:
            slot = self._slots.get(token)
            if slot is None or slot.status != "pending":
                return
            if _monotonic() >= slot.deadline:
                slot.status = "failed"
                slot.error = {"code": "timeout", "stage": "device"}
            elif failure is not None:
                slot.status = "failed"
                slot.error = {"code": failure.code, "stage": failure.stage}
            else:
                slot.status = "ready"
                slot.data = data
            slot.completed_seq = self._next_completion
            self._next_completion += 1

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                # 无工作时退出，避免卸载或恢复后线程永久持有旧实例与采样。
                if not self._cond.wait_for(lambda: self._queue, timeout=1.0):
                    self._workers -= 1
                    return
                token = self._queue.popleft()
                slot = self._slots.get(token)
                if slot is None or slot.status != "pending":
                    continue
                kind = slot.kind
                collector = slot.collector
                version = slot.version
                deadline = slot.deadline
            if _monotonic() >= deadline:
                self._publish(
                    token,
                    failure=_Failure("device", "timeout"),
                )
                continue
            try:
                data = self._perform(kind, collector, version, deadline)
            except _Failure as failure:
                self._publish(token, failure=failure)
            except Exception:
                self._publish(
                    token,
                    failure=_Failure("device", "invalid_response"),
                )
            else:
                self._publish(token, data=data)

    def _perform(
        self,
        kind: str,
        collector: Optional[str],
        version: Optional[int],
        deadline: float,
    ) -> str:
        if _monotonic() >= deadline:
            raise _Failure("device", "timeout")
        try:
            config = _load_client_config(self.mount_path, self._image)
        except _ConfigError:
            raise _Failure("device", "unconfigured") from None
        if kind == "read":
            if (collector, version) not in config.allow:
                raise _Failure("device", "policy_denied")
        if _monotonic() >= deadline:
            raise _Failure("device", "timeout")
        try:
            context = _build_ssl_context(config.ca_file)
        except Exception:
            raise _Failure("device", "unconfigured") from None
        if _monotonic() >= deadline:
            raise _Failure("device", "timeout")
        request_id = secrets.token_hex(8)
        if kind == "describe":
            payload = {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "service.describe",
                "params": {"protocol": PROTOCOL_VERSION},
            }
        else:
            payload = {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "collector.read",
                "params": {
                    "protocol": PROTOCOL_VERSION,
                    "collector": collector,
                    "version": version,
                    "args": {},
                },
            }
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise _Failure("device", "invalid_response")
        raw = self._post(config, body, deadline, context)
        kind_name, value = _parse_rpc_response(raw, request_id)
        if kind_name == "error":
            raise _Failure("service", value)
        if kind == "describe":
            return _project_describe(value, config.allow & self._allow)
        return _project_read(value, collector, version)

    def _post(
        self,
        config: _ClientConfig,
        body: bytes,
        deadline: float,
        context: ssl.SSLContext,
    ) -> bytes:
        def remaining():
            seconds = deadline - _monotonic()
            if seconds <= 0:
                raise _Failure("device", "timeout")
            return seconds

        conn = http.client.HTTPSConnection(_HOST, config.port, timeout=remaining(), context=context)
        try:
            conn.request("POST", _RPC_PATH, body=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.token}",
                "Connection": "close",
            })
            if conn.sock is not None:
                conn.sock.settimeout(remaining())
            response = conn.getresponse()
            if response.status != 200:
                failures = {401: "auth_failed", 408: "timeout", 503: "unavailable"}
                raise _Failure("device", failures.get(response.status, "invalid_response"))
            # 按实际字节限长。声明了长度的应答也必须完整到达。
            declared = getattr(response, "length", None)
            if declared is not None and declared > MAX_RESPONSE_BYTES:
                raise _Failure("device", "too_large")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise _Failure("device", "too_large")
            if declared is not None and declared != len(raw):
                raise _Failure("device", "disconnected")
            return raw
        except ssl.SSLError:
            raise _Failure("device", "identity_failed") from None
        except ConnectionRefusedError:
            raise _Failure("device", "unavailable") from None
        except TimeoutError:
            raise _Failure("device", "timeout") from None
        except (http.client.HTTPException, OSError):
            raise _Failure("device", "disconnected") from None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 结果槽读取
    # ------------------------------------------------------------------

    def _slot_view(
        self, token: str
    ) -> Tuple[str, Optional[str], Optional[Dict[str, str]]]:
        with self._cond:
            slot = self._slots.get(token)
            if slot is None:
                raise VMMemoryError("unknown_result")
            if slot.status == "pending" and _monotonic() >= slot.deadline:
                slot.status = "failed"
                slot.error = {"code": "timeout", "stage": "device"}
                slot.completed_seq = self._next_completion
                self._next_completion += 1
            status = slot.status
            data = slot.data
            error = dict(slot.error) if slot.error is not None else None
            return status, data, error

    # ------------------------------------------------------------------
    # 相对路径解析
    # ------------------------------------------------------------------

    def _dispatch(self, path: List[str]) -> str:
        if not path or any(not isinstance(segment, str) for segment in path):
            raise IllegalOperationError("HostInfoDevice 路径段必须是字符串")
        head = path[0]
        if head == "describe":
            if len(path) != 1:
                raise IllegalOperationError("describe 不接受额外路径段")
            return self._submit("describe")
        if head == "read":
            if len(path) != 4:
                raise IllegalOperationError(
                    "read 命令语法：read.<族>.<名称>.v<版本>"
                )
            family, name, version_segment = path[1], path[2], path[3]
            if (
                _FAMILY_NAME_RE.fullmatch(family) is None
                or _FAMILY_NAME_RE.fullmatch(name) is None
            ):
                raise IllegalOperationError(
                    "采集器族与名称必须匹配 [a-z][a-z0-9_]*"
                )
            match = _VERSION_RE.fullmatch(version_segment)
            if match is None:
                raise IllegalOperationError(
                    "采集器版本必须是无前导零的正整数，写成 v<版本>"
                )
            collector = f"{family}.{name}"
            if len(match.group(1)) > 9:
                raise VMMemoryError("collector_not_allowed")
            version = int(match.group(1))
            if (collector, version) not in _KNOWN_COLLECTORS:
                raise VMMemoryError("collector_not_allowed")
            if (collector, version) not in self._allow:
                raise VMMemoryError("collector_not_allowed")
            return self._submit("read", collector, version)
        if head == "result":
            if len(path) not in (2, 3):
                raise IllegalOperationError(
                    "result 路径语法：result.<token>[.status|.data|.error]"
                )
            token = path[1]
            if not isinstance(token, str) or not token:
                raise VMMemoryError("unknown_result")
            status, data, error = self._slot_view(token)
            if len(path) == 2 or path[2] == "status":
                return status
            field = path[2]
            if field == "data":
                if status != "ready" or data is None:
                    raise VMMemoryError(
                        f"result_not_ready: status={status}"
                    )
                return data
            if field == "error":
                if status != "failed" or error is None:
                    raise VMMemoryError(
                        f"result_not_failed: status={status}"
                    )
                return json.dumps(
                    error, ensure_ascii=False, separators=(",", ":")
                )
            raise IllegalOperationError(
                "result 只支持 status、data、error 子路径"
            )
        raise IllegalOperationError(
            "HostInfoDevice 只支持 describe、read.<族>.<名称>.v<版本>、result.<token>..."
        )

    def resolve_path(self, path: List[str]) -> Any:
        if not path:
            return self.to_llm_string()
        raise VMMemoryError(
            "HostInfoDevice 的子路径读取需要对话调用者上下文与 for_llm=True"
        )

    def resolve_path_with_context(self, path: List[str], context) -> Any:
        if not path:
            return self.to_llm_string()
        if (
            context is None
            or getattr(context, "caller_uid", None) is None
            or not getattr(context, "for_llm", False)
        ):
            raise VMMemoryError(
                "HostInfoDevice 的子路径读取需要对话调用者上下文与 for_llm=True"
            )
        return self._dispatch(list(path))

    def __getitem__(self, key: str) -> Any:
        raise VMMemoryError(
            "HostInfoDevice 的子路径读取需要对话调用者上下文与 for_llm=True"
        )

    # ------------------------------------------------------------------
    # 只读与说明
    # ------------------------------------------------------------------

    def write_path(self, path: List[str], value: Any, context) -> None:
        raise MemoryTypeError("HostInfoDevice 是只读设备，不允许写入")

    def set_value(self, value: Any) -> None:
        raise MemoryTypeError("HostInfoDevice 是只读设备，不允许写入")

    def __setitem__(self, key: str, value: Any) -> None:
        raise MemoryTypeError("HostInfoDevice 是只读设备，不允许写入")

    def pretend_as_type(self) -> str:
        return "str"

    def to_llm_string(self) -> str:
        allowed = sorted(
            f"read.{collector}.v{version}"
            for collector, version in self._allow
        )
        allowed_text = "、".join(allowed) if allowed else "（无）"
        return (
            "host_info 只读宿主采集设备（以下路径均相对于设备挂载点）\n"
            "  describe                       提交一次服务目录读取，返回 result.<token>\n"
            "  read.<族>.<名称>.v<版本>       提交一次指定版本采集，返回 result.<token>\n"
            "  result.<token> 或 .status      读取状态：pending / ready / failed\n"
            "  result.<token>.data            ready 时读取 UTF-8 JSON 对象文本\n"
            '  result.<token>.error           failed 时读取 {"code":"...","stage":"device|service"}\n'
            f"本实例构造允许的命令：{allowed_text}\n"
            "实际目录与直接读取还受宿主配置和服务凭据授权限制；"
            "结果槽只在当前设备实例内有效，不持久化；写入一律拒绝。"
        )
