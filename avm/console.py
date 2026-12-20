"""AVM 调试控制台后端。

它不是 AVM 的一部分，是宿主侧的调试工具：看正在跑的 Core，并在需要时介入。

三条边界：
- **观测端点直接读状态**：调度、对话、内存树、监听器、设备、事件；
- **有副作用的端点经面板对话**：先中断、再提交一次工具调用，因此走正常指令路径、
  产生事件、发起者是面板对话。控制台不另开写内存的路径；
- **设备调试动作是例外**：直接调用设备自己声明的 `run`，不入核心、不产生事件。

输入通道：`POST /api/io/input` 只发布到宿主侧 IO 总线，是调试通道；不进日志、
不产生事件、不重放。正式输入由 UI 设备承担（UI 是设备，格式待作者定义），
控制台不提供绕开设备的写世界输入端点。

面板对话是 AVM 里的一条宿主对话：保留魔数 cid（-1），对普通对话不可见、不可寻址
（conversations/scheduler 列表过滤，send/close 报不存在），由中断向量表激活、
结束交互即让出执行权。面板本身不主动抢占。

空闲态由面板承担：控制台绑定面板对话后把 `idle` 中断向量注册为面板 cid，系统没有
其它对话可跑时执行权交给面板；面板在自己的推理里阻塞等操作员动作，这正是系统的
空闲态（Core 不轮询、不读任何 OS 约定的空闲节点）。关机则由宿主直接挂 `shutdown`
中断通知软件（`POST /api/system/shutdown`），不再借保留对话写世界节点。

用法：
    python -m avm.console <image.json> [--port 8700] [--checkpoint-in cp.json]

只绑定回环地址。前端可以跨端口访问：端点带 CORS 头，并应答 OPTIONS 预检。
"""

import argparse
import json
import os
import queue
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, parse_qs

from .instructions import build_tools as _build_tools, instruction_registry as _instruction_registry
from .exceptions import VMMemoryError, RunnerStop
from .host.io_bus import IOBus
from .host.io_devices import IOInputDevice, IOOutputDevice
from .memory_device import MemoryDevice, MetaListDevice
from .types import MetaDict, MetaList, LinkNode, StrNode


# ----------------------------------------------------------------------
# 前端产物
# ----------------------------------------------------------------------

# web/ 是 Vite 工程，构建产物 web/dist 不入库。没构建过时 / 给一段构建提示，
# 而不是一个 404——面板是调试工具，缺产物要说清怎么补。
_WEB_DIST = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "dist"
)

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".map": "application/json; charset=utf-8",
}


# ----------------------------------------------------------------------
# JSON 化
# ----------------------------------------------------------------------

def _describe_device(device: MemoryDevice) -> dict:
    """设备的运行者视图：类型、挂载键、LLM 表示。取不到就报错，不抛。"""
    out = {"kind": "device", "type": type(device).__name__, "mount": device.mount_path}
    try:
        out["pretend_as_type"] = device.pretend_as_type()
    except Exception as e:
        out["pretend_as_type"] = None
        out["error"] = f"pretend_as_type: {type(e).__name__}: {e}"
    try:
        out["preview"] = device.to_llm_string()
    except Exception as e:
        out["preview"] = None
        out["error"] = f"{out.get('error', '')} to_llm_string: {type(e).__name__}: {e}".strip()
    return out


def _jsonable(value: Any, node_view: bool = False) -> Any:
    """把内存节点与运行时对象转成可 JSON 化的结构。

    node_view=True 用于 `/api/memory`：str 叶子也按节点导出（kind/value/ctrl），
    ctrl 因此可见；其它用途（事件、动作结果）保持 str 的普通 JSON 语义。
    """
    if isinstance(value, str):
        if node_view:
            ctrl = value.get_ctrl() if isinstance(value, StrNode) else None
            return {"kind": "str", "metadata": None, "ctrl": ctrl, "value": str(value)}
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, MetaDict):
        return {
            "kind": "dict",
            "metadata": value.get_metadata(),
            "ctrl": value.get_ctrl(),
            "children": {str(k): _jsonable(v, node_view) for k, v in value.items()},
        }
    if isinstance(value, MetaList):
        return {
            "kind": "list",
            "metadata": value.get_metadata(),
            "ctrl": value.get_ctrl(),
            "children": [_jsonable(v, node_view) for v in value],
        }
    if isinstance(value, LinkNode):
        # 链接节点：只报 target 与元数据，不跟随（面板展示的是树本身）
        return {
            "kind": "link",
            "target": value.target,
            "metadata": value.get_metadata(),
            "ctrl": value.get_ctrl(),
        }
    if isinstance(value, MemoryDevice):
        return _describe_device(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v, node_view) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, node_view) for v in value]
    return repr(value)


def _walk(node: Any, path: str = "", out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把内存树摊平成 路径 → 摘要，供快照与 diff 使用。"""
    if out is None:
        out = {}
    if isinstance(node, MetaDict):
        out[path or "$MEM"] = {"kind": "dict", "ctrl": node.get_ctrl(), "count": len(node.keys())}
        for k, v in node.items():
            _walk(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(node, MetaList):
        out[path or "$MEM"] = {"kind": "list", "ctrl": node.get_ctrl(), "count": len(node)}
        for i in range(len(node)):
            _walk(node[i], f"{path}.{i}", out)
    elif isinstance(node, LinkNode):
        out[path] = {"kind": "link", "target": node.target}
    elif isinstance(node, MemoryDevice):
        out[path] = {"kind": "device", "type": type(node).__name__}
    else:
        out[path] = {"kind": "str", "preview": str(node)[:120]}
    return out


# ----------------------------------------------------------------------
# 通道
# ----------------------------------------------------------------------

class OperatorChannel:
    """面板对话与控制台之间的双向通道。

    - 控制台 → 面板：`submit_action` 投一个动作，面板执行器的 `wait_action` 取走；
    - 面板 → 控制台：`publish` 记一条输出，控制台按 seq 增量读取。

    输出是有界环形缓冲：面板长期开着也不会把内存吃光，丢了多少条记在 status 里。
    """

    def __init__(self, capacity: int = 4000):
        self._actions: "queue.Queue[dict]" = queue.Queue()
        self._action_lock = threading.Lock()  # 一次提交多条动作时保持顺序原子性
        self._lock = threading.Lock()
        self._output: List[dict] = []
        self._capacity = capacity
        self._next_seq = 1
        self._dropped = 0

    # -- 面板执行器侧 --------------------------------------------------

    def wait_action(self) -> dict:
        return self._actions.get()

    def publish(self, kind: str, data: Any) -> None:
        with self._lock:
            if len(self._output) >= self._capacity:
                del self._output[: len(self._output) - self._capacity + 1]
                self._dropped += 1
            self._output.append({
                "seq": self._next_seq,
                "kind": kind,
                "data": data,
                "time": time.time(),
            })
            self._next_seq += 1

    # -- 控制台侧 ------------------------------------------------------

    def submit_action(self, action: dict) -> None:
        self.submit_actions([action])

    def submit_actions(self, actions: List[dict]) -> None:
        """按给定顺序一次投多条动作；同一批之间不允许其它提交插进来。

        面板执行器按队列顺序取动作，一批动作中间被另一条 `end` 插进去会
        把前一回合提前截断，所以多动作提交要作为一个整体入队。
        """
        if not isinstance(actions, list) or not actions:
            raise ValueError("actions 必须是非空动作列表")
        with self._action_lock:
            for action in actions:
                self._actions.put(action)

    def drain(self, since: int = 0) -> List[dict]:
        with self._lock:
            return [e for e in self._output if e["seq"] > since]

    def status(self) -> dict:
        with self._lock:
            return {
                "next_seq": self._next_seq,
                "buffered": len(self._output),
                "dropped": self._dropped,
                "pending_actions": self._actions.qsize(),
            }


# ----------------------------------------------------------------------
# 控制台
# ----------------------------------------------------------------------

class ConsoleConflict(RuntimeError):
    """宿主策略冲突（生命周期或客户端席位）：HTTP 层映射为 409。"""


class ClientLease:
    """单客户端准入：同一时刻只让一个面板客户端占住席位。

    真实宿主开启（第二个标签页即使知道 token 也进不来），单测与 e2e mock 关闭。
    判过期用单调时钟——租约是宿主策略，不该受系统墙钟校正影响。

    自带一把锁，只保护租约本身；Console 另有一把锁管生命周期/暂停状态。
    两把锁从不嵌套，所以不会互相等。
    """

    def __init__(self, single_client: bool = False, lease_seconds: float = 15.0):
        self.single_client = bool(single_client)
        self.lease_seconds = float(lease_seconds)
        self._lock = threading.Lock()
        self._lease: Optional[dict] = None  # {client_id, since, last_seen, last_seen_mono}

    def _expired(self, lease: dict) -> bool:
        return (time.monotonic() - lease["last_seen_mono"]) > self.lease_seconds

    def status(self) -> dict:
        with self._lock:
            lease = self._lease
            if lease is not None and self._expired(lease):
                self._lease = None
                lease = None
            return {
                "single_client": self.single_client,
                "held": lease is not None,
                "client_id": lease["client_id"] if lease else None,
                "since": lease["since"] if lease else None,
                "lease_seconds": self.lease_seconds,
            }

    def acquire(self, client_id: Optional[str]) -> dict:
        """占住唯一席位；已声明身份的其它客户端在租约有效期内一律被挡。"""
        if not isinstance(client_id, str) or not client_id:
            raise ValueError("client_id 必须是非空字符串")
        if not self.single_client:
            return {"client_id": client_id, "single_client": False}
        now = time.time()
        with self._lock:
            lease = self._lease
            if (lease is not None and lease["client_id"] != client_id
                    and not self._expired(lease)):
                raise ConsoleConflict(
                    f"已有客户端连接（{lease['client_id']}，"
                    f"自 {time.strftime('%H:%M:%S', time.localtime(lease['since']))} 起）；"
                    f"关闭它或等待租约 {self.lease_seconds:g} 秒过期"
                )
            since = lease["since"] if (lease and lease["client_id"] == client_id
                                       and not self._expired(lease)) else now
            self._lease = {"client_id": client_id, "since": since,
                           "last_seen": now, "last_seen_mono": time.monotonic()}
        return {"client_id": client_id, "single_client": True, "since": since}

    def release(self, client_id: Optional[str]) -> dict:
        with self._lock:
            lease = self._lease
            released = bool(lease and client_id and lease["client_id"] == client_id)
            if released:
                self._lease = None
        return {"released": released}

    def check(self, client_id: Optional[str]) -> bool:
        """普通 API 请求：带身份的必须就是席位持有者；不带身份的按宿主本地调用放行。

        面板前端所有请求都带 `X-AVM-Client`（SSE 靠 cookie），所以第二个浏览器
        标签页即使知道 token 也会被挡在 `/api/` 之外。
        """
        if not self.single_client or client_id is None:
            return True
        now = time.time()
        with self._lock:
            lease = self._lease
            if lease is None or self._expired(lease):
                self._lease = {"client_id": client_id, "since": now,
                               "last_seen": now,
                               "last_seen_mono": time.monotonic()}
                return True
            if lease["client_id"] != client_id:
                return False
            lease["last_seen"] = now
            lease["last_seen_mono"] = time.monotonic()
            return True


class MaskLedger:
    """屏蔽账本：把内存节点/设备从内核里摘下来寄存，随时能原样装回去。

    与内核的交互只有四件事：mem.detach / attach / unmount / mount。账本只负责
    记着"摘了什么"——所以摘/装失败时账本一律不动，否则会出现"记录说还屏蔽着、
    实际已经装回去了"的假象。
    """

    def __init__(self, core):
        self.core = core
        self._memory: Dict[str, Any] = {}   # ref → 摘下来的节点
        self._devices: Dict[str, Any] = {}  # 挂载键 → 设备实例

    def masked(self) -> dict:
        """当前被屏蔽的地址与设备（state 里给面板看）。"""
        return {"memory": sorted(self._memory), "devices": sorted(self._devices)}

    def mask_memory(self, ref: str) -> dict:
        if ref in self._memory:
            raise ValueError(f"{ref} 已经被屏蔽")
        node = self.core.mem.detach(ref)  # 失败时抛 VMMemoryError，不改账本
        self._memory[ref] = node
        return {"masked": ref, "kind": type(node).__name__}

    def unmask_memory(self, ref: str) -> dict:
        if ref not in self._memory:
            raise KeyError(f"{ref} 没有被屏蔽")
        self.core.mem.attach(ref, self._memory[ref])  # 冲突时抛 VMMemoryError，账本保持不变
        del self._memory[ref]
        return {"unmasked": ref}

    def mask_device(self, mount: str) -> dict:
        if mount in self._devices:
            raise ValueError(f"设备 {mount} 已经被屏蔽")
        devices = self.core.mem.mounted_devices()
        if mount not in devices:
            raise KeyError(f"路径 {mount} 没有挂载设备")
        device = devices[mount]
        self.core.mem.unmount(mount)
        self._devices[mount] = device
        return {"masked": mount, "type": type(device).__name__}

    def unmask_device(self, mount: str) -> dict:
        if mount not in self._devices:
            raise KeyError(f"设备 {mount} 没有被屏蔽")
        self.core.mem.mount(mount, self._devices[mount])
        del self._devices[mount]
        return {"unmasked": mount}


class MemorySnapshots:
    """内存快照：把当前 $MEM 摊平成 {地址: 值} 存一份，用来做前后比对。

    只读内核、不改任何东西。构造时先取一份——相当于"刚装载完的初始态"，
    所以第一个编号 0 总是可用的。
    """

    def __init__(self, core):
        self.core = core
        self._frames: List[Dict[str, Any]] = [self._current()]

    def _current(self) -> Dict[str, Any]:
        return _walk(self.core.unwrap("$MEM", for_llm=False))

    def count(self) -> int:
        return len(self._frames)

    def take(self) -> int:
        """存一份当前状态，返回它的编号。"""
        self._frames.append(self._current())
        return len(self._frames) - 1

    def diff(self, frm: int, to: Optional[int] = None) -> dict:
        """两个快照之间新增/删除/改动过的地址；to 缺省表示"现在"。"""
        if frm < 0 or frm >= len(self._frames):
            raise KeyError(f"快照 {frm} 不存在（现有 0..{len(self._frames) - 1}）")
        before = self._frames[frm]
        after = self._frames[to] if to is not None else self._current()
        return {
            "from": frm,
            "to": to,
            "added": sorted(set(after) - set(before)),
            "removed": sorted(set(before) - set(after)),
            "changed": sorted(
                p for p in set(before) & set(after) if before[p] != after[p]
            ),
        }


class ConsoleView:
    """控制台的只读投影：把内核状态整理成面板要看的形状。

    这一层只读——它不调用任何写接口，也不改任何状态；"改世界"的动作全在
    Console 的介入方法里。单独成类就是为了让这条界限看得出来。
    """

    def __init__(self, core, panel, action_log: List[dict]):
        self.core = core
        self.panel = panel
        self._action_log = action_log  # 与 Console 共用同一个列表，这里只读切片

    def schedule(self) -> dict:
        core = self.core
        sched = core.schedule_state()
        return {
            "active_cid": sched["active"],
            "ready": sched["ready"],
            "dormant": sched["dormant"],
            "finished": core.finished_ids(),
            "instruction_budget": core.instruction_budget,
            "activation_instructions": core.activation_instructions,
            "panel_cid": self.panel.cid,
        }

    def brief(self, cid: int, conv) -> dict:
        """列表用的对话摘要：身份 + 状态 + 能力摘要。"""
        core = self.core
        if core.is_finished(cid):
            status = "finished"
        elif core.active_conversation_id() == cid:
            status = "active"
        elif core.is_ready(cid):
            status = "ready"
        elif core.is_dormant(cid):
            status = "dormant"
        else:
            status = "unknown"
        return {
            "cid": cid,
            "uid": conv.uid or "",
            "identity": conv.identity,
            "name": conv.name,
            "status": status,
            "is_python": conv.is_python,
            "is_sub": conv.is_sub,
            "is_root": conv.is_root,
            "parent": conv.parent.cid if conv.parent is not None else None,
            "messages": len(conv.messages),
            # 宿主观测面：只展示能力摘要（根名/工具名），不展开根目标的真实地址
            "caps": {
                "mode": conv.caps.mode,
                "groups": list(conv.caps.groups),
                "roots": sorted(conv.caps.roots),
                "tools": sorted(conv.caps.tools),
            },
        }

    def conversation(self, cid: int) -> dict:
        """单个对话的完整视图：摘要 + 历史 + 待发批次 + 元信息。"""
        conv = self.core.get_conversation(cid)
        if conv is None:
            raise KeyError(f"对话 {cid} 不存在")
        brief = self.brief(cid, conv)
        brief["history"] = [
            {
                "role": m.role,
                "content": m.content,
                "tool_calls": getattr(m, "tool_calls", None),
                "tool_call_id": getattr(m, "tool_call_id", None),
            }
            for m in conv.messages
        ]
        brief["user_batch"] = {
            "user_contents": list(conv.user_batch.user_contents),
            "tool_responses": [
                {"content": r.content, "tool_call_id": r.tool_call_id}
                for r in conv.user_batch.tool_responses
            ],
        }
        brief["metadata"] = dict(conv.metadata)
        brief["para_ref"] = conv.para_ref
        return brief

    def memory(self, ref: Optional[str] = None) -> dict:
        # 这里走的是普通读取路径，如果 ref 落在设备上，设备的读会被真的执行。
        # 对 InputsListDevice 来说 `$MEM.inputs.next` 就是"请求一次操作员输入"：控制台托管下
        # （host_flags["console"]）这一读等在面板输入队列上，所以这个端点会挂起，
        # 直到有人在面板里喂一行（POST /api/device-action）——不再是挂起在终端上等敲键盘。
        target = ref if ref else "$MEM"
        return {"ref": target, "node": _jsonable(self.core.unwrap(target, for_llm=False), node_view=True)}

    def listeners(self) -> dict:
        # 事件树只读投影；编辑通过 listen_event 工具动作完成，控制台不再提供写字段。
        data = self.core.events.query(self.panel)
        return {
            "listeners": data.get("nodes", []),
            "roots": data.get("roots", []),
            "ports": data.get("ports", {}),
            "policies": data.get("policies", {}),
            "editable_fields": [],
        }

    def devices(self) -> dict:
        """已挂载设备，现取一次各自的调试动作。"""
        out = []
        for mount, device in sorted(self.core.mem.mounted_devices().items()):
            actions = []
            error = None
            try:
                raw = device.debug_actions() or []
            except Exception as e:
                raw, error = [], f"debug_actions: {type(e).__name__}: {e}"
            for index, action in enumerate(raw):
                if not isinstance(action, dict):
                    continue
                actions.append({
                    "index": index,
                    "name": action.get("name"),
                    "description": action.get("description"),
                    "parameters": action.get("parameters"),
                    "callable": callable(action.get("run")),
                })
            out.append({
                "mount": mount,
                "type": type(device).__name__,
                "description": _describe_device(device),
                "actions": actions,
                "error": error,
            })
        return {"devices": out, "action_log": list(self._action_log[-50:])}


class DeviceActions:
    """设备调试动作：调用设备自己声明的动作，并记一条调用记录。

    不入内核、不产生事件——这是宿主侧的调试通道，动作写什么、返回什么都由设备决定。
    记录里保留异常（不往外抛）：面板要能看到"这一次失败了"而不是整个请求挂掉。
    """

    def __init__(self, core):
        self.core = core
        self.log: List[dict] = []   # 调用记录（面板只展示最近 50 条）

    def invoke(self, mount: str, index: Optional[int] = None,
               arguments: Optional[dict] = None,
               name: Optional[str] = None) -> dict:
        """优先按动作名查找（动态动作表的稳定性由名字保证）；没给名字时按 index。"""
        device = self.core.mem.mounted_devices().get(mount)
        if device is None:
            raise KeyError(f"设备 {mount} 未挂载（可能被屏蔽了）")
        actions = device.debug_actions() or []
        if name is not None:
            resolved_index, action = self._pick_by_name(mount, name, actions)
        else:
            resolved_index, action = self._pick_by_index(mount, index, actions)
        if not isinstance(action, dict) or not callable(action.get("run")):
            raise ValueError(f"设备 {mount} 的调试动作 {resolved_index} 没有可调用的 run")
        return self._run(mount, resolved_index, action, arguments)

    @staticmethod
    def _pick_by_name(mount: str, name: str, actions: list) -> tuple:
        """按名字找唯一一个可调用动作；没有、或有多个同名都报错。"""
        if not isinstance(name, str) or not name:
            raise ValueError("动作 name 必须是非空字符串")
        matches = [
            (i, action) for i, action in enumerate(actions)
            if isinstance(action, dict) and action.get("name") == name
            and callable(action.get("run"))
        ]
        if not matches:
            raise KeyError(f"设备 {mount} 没有名为 {name!r} 的可调用调试动作")
        if len(matches) > 1:
            raise ValueError(
                f"设备 {mount} 有多个名为 {name!r} 的调试动作；请用 index 指定")
        return matches[0]

    @staticmethod
    def _pick_by_index(mount: str, index, actions: list) -> tuple:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("调用设备动作需要 name 或整数 index")
        if index < 0 or index >= len(actions):
            raise KeyError(f"设备 {mount} 没有编号 {index} 的调试动作")
        return index, actions[index]

    def _run(self, mount: str, resolved_index: int, action: dict,
             arguments: Optional[dict]) -> dict:
        """执行一次并记账。动作自己抛的异常记进记录，不往外传。"""
        args = arguments if isinstance(arguments, dict) else {}
        started = time.time()
        try:
            result = action["run"](args)
            error = None
        except Exception as e:
            result, error = None, f"{type(e).__name__}: {e}"
        record = {
            "mount": mount,
            "index": resolved_index,
            "name": action.get("name"),
            "arguments": args,
            "result": _jsonable(result) if error is None else None,
            "error": error,
            "time": started,
        }
        self.log.append(record)
        return record


class OperatorActions:
    """操作员动作：暂停 / 提交一次工具调用 / 让出执行权。

    动作本身不进内核——它们只是往操作员通道里投递给面板对话，由面板在自己的
    回合里执行。未暂停时先挂 operator 中断，让面板拿到执行权再说。
    """

    def __init__(self, core, panel, channel):
        self.core = core
        self.panel = panel
        self.channel = channel

    def request_pause(self) -> dict:
        """请求暂停。中断在下一个安全点生效；系统空转结束时不会生效。

        中断会向面板对话投一条 payload 为「已暂停」的消息，操作员在对话流里看得到。
        """
        self.core.interrupts.raise_("operator", payload="已暂停")
        return {
            "requested": True,
            "pending": self.core.interrupts.pending_types(),
            "panel_cid": self.panel.cid,
            "already_active": self.core.active_conversation_id() == self.panel.cid,
        }

    def submit_action(self, tool: str, arguments: Optional[dict] = None) -> dict:
        """提交一次操作员动作。未暂停时先自动中断。"""
        if not isinstance(tool, str) or not tool:
            raise ValueError("tool 必须是非空字符串")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments 必须是对象")
        paused = self.enqueue([{"tool": tool, "arguments": arguments}])
        known = set(_instruction_registry())
        return {
            "submitted": True,
            "tool": tool,
            "auto_paused": not paused,
            "known_tool": tool in known,
            "warning": None if tool in known else (
                f"未知工具 {tool!r}：Core 会在 stderr 报错，且不回工具响应"
            ),
        }

    def enqueue(self, actions: List[dict],
                interrupt_payload: Optional[str] = "已暂停") -> bool:
        """投一批动作；返回提交前面板是否已经持有执行权。

        动作批一次入队（`OperatorChannel.submit_actions`），避免其它端点的
        `end` 动作插到批中间。未暂停时先请求中断，和单动作提交同一语义。
        """
        paused = self.core.active_conversation_id() == self.panel.cid
        if not paused:
            self.core.interrupts.raise_("operator", payload=interrupt_payload)
        self.channel.submit_actions(actions)
        return paused

    def resume(self) -> dict:
        """让面板结束本轮交互，把执行权让回就绪队列。"""
        self.channel.submit_action({"end": True})
        return {"submitted": True}


class Lifecycle:
    """控制台生命周期：running / paused / stopping / stopped，以及关机流程。

    状态机、唤醒信号、强制退出闸门放在同一个对象里，因为它们互相牵制：关机要
    唤醒正停在暂停里的主线程，强制退出要等满 force_stop_delay 才放行。分散在
    Console 里就变成"三处各自盯着两个字段"。

    自带的锁只保护这三个字段（与 ClientLease 的锁互不嵌套）。外部直接改状态
    （`console.lifecycle = "paused"`）走的是单字段赋值，和以前一样不加锁。
    """

    RUNNING, PAUSED, STOPPING, STOPPED = "running", "paused", "stopping", "stopped"

    def __init__(self, core, panel, channel, force_stop_hook=None,
                 force_stop_delay: float = 10.0):
        self.core = core
        self.panel = panel
        self.channel = channel
        self.state = self.RUNNING
        self.stopping_since: Optional[float] = None
        self.force_stop_hook = force_stop_hook
        self.force_stop_delay = float(force_stop_delay)
        self.api_resume_event = threading.Event()
        self._lock = threading.Lock()

    def remaining(self) -> float:
        """还要等几秒才允许强制退出；尚未请求关机时给满额，已停止时给 0。"""
        with self._lock:
            since = self.stopping_since
            state = self.state
        if state == self.STOPPED:
            return 0.0
        if since is None:
            return self.force_stop_delay
        return max(0.0, self.force_stop_delay - (time.time() - since))

    def resume_api_pause(self) -> dict:
        """清除内核的 API 暂停，并唤醒等待恢复的主线程。

        只有真正处于暂停时才接受：没有暂停时调它说明操作员按错了，回 409 比假装
        成功更诚实。清除暂停后主线程重新进入 core.run()。

        恢复默认回到被暂停的对话继续跑；但如果 -1 面板对话攒了待处理的行为
        （排队的操作员动作 / 待派发的 operator 中断 / 已投给它还没消费的输入），
        就先挂一次 operator 中断让面板跑一轮处理掉，再回到原对话（作者 2026-11-26 定）。
        """
        core = self.core
        with self._lock:
            if not getattr(core, "paused", False):
                raise ConsoleConflict("系统没有处于 API 暂停")
            if self._panel_has_work():
                # 已挂起的 operator 中断由 raise_ 去重；这里只保证「-1 有活干」时
                # 恢复后的第一个安全点把它交给面板，而不是原对话。
                core.interrupts.raise_("operator")
            core.clear_api_pause()
            self.state = self.RUNNING
            self.api_resume_event.set()
        return {"status": "resumed", "paused": False}

    def _panel_has_work(self) -> bool:
        """-1 对话是否有待处理的行为。

        三种来源：控制台通道里排队的操作员动作、已挂起还没派发的 operator 中断、
        面板对话待发批次里已经投给它但还没消费的消息。
        """
        if self.channel.status()["pending_actions"] > 0:
            return True
        if "operator" in self.core.interrupts.pending_types():
            return True
        batch = self.panel.user_batch
        return bool(batch.user_contents or batch.tool_responses)

    def wait_for_api_resume(self) -> None:
        """主线程在 API 暂停后等待操作员恢复；关机请求也会置位（见 request_shutdown）。"""
        self.api_resume_event.wait()
        self.api_resume_event.clear()

    def request_shutdown(self) -> dict:
        """挂 `shutdown` 中断通知系统关机（中断是 VM 通知软件的通道）。

        镜像声明了 `meta.guest_programs.shutdown` 时，把该角色程序的入口正文作为
        payload 挂中断：Core 在下一个安全点把执行权交给监督程序，由它收尾并写
        `$MEM.sys.power.state = "off"`；宿主在安全点看到 off 才写快照/persist 并退出。
        没有声明 shutdown 角色时中断没有接收方：只返回 warning 并保持 stopping，
        不自行断电，操作员可在 force_stop_delay 之后强制退出。

        面板对话空闲时正阻塞在自己的推理里等操作员动作，中断要等它回到安全点才能
        派发；所以面板关机按钮在挂中断的同时向操作员通道提交一次 `{"end": True}`，
        让阻塞的面板回合回到安全点（作者 2026-11-11 定）。面板没有占执行权时中断
        在下一个安全点自然派发，不提交动作，避免在通道里留下一枚过早的 end。
        这不是"经保留对话写世界"：只是让阻塞的面板让出执行权。新输入从这一刻起被拦住。

        API 暂停中也可以请求关机：关机优先于暂停，先清暂停并唤醒主线程，让 shutdown
        中断在下一个安全点能够派发；否则主线程停在暂停等待里，中断永远到不了接收方。
        没有 shutdown 处理程序时回到正常运行（warning 不变），force-stop 仍按秒数放行。
        """
        with self._lock:
            if self.state not in (self.RUNNING, self.PAUSED):
                raise ConsoleConflict(f"面板处于 {self.state} 状态，不再接收关机请求")
            was_paused = self.state == self.PAUSED
            self.state = self.STOPPING
            self.stopping_since = time.time()
        info = self.core.guest_roles.get("shutdown")
        warning = None
        if info is None:
            warning = (
                "镜像没有声明 shutdown 处理程序（meta.guest_programs.shutdown）："
                "关机中断没有接收方，系统不会自行断电；等待 force_stop_after 秒后"
                "可走 force-stop 强制退出"
            )
        else:
            self.core.interrupts.raise_("shutdown", payload=info.get("entry"))
            # 关机预算：非 shutdown 对话共享一份 instruction_budget，用尽即在
            # 安全点补一枚 shutdown 中断；处理程序自己的指令不扣。
            self.core.begin_shutdown_budget()
            if self.core.active_conversation_id() == self.panel.cid:
                # 面板关机按钮同时向操作员通道提交一次：结束面板这一轮，Core 回到
                # 安全点才能派发 shutdown 中断（作者 2026-11-11 定）。
                self.channel.submit_action({"end": True})
        if was_paused:
            # 中断已挂起；清暂停让主线程重新进入 run()，在安全点派发它。
            self.core.clear_api_pause()
            self.api_resume_event.set()
        return {
            "status": "stopping",
            "request": "shutdown",
            "interrupt": "shutdown" if info is not None else None,
            "payload": info.get("entry") if info is not None else None,
            "force_stop_after": self.force_stop_delay,
            "warning": warning,
        }

    def force_stop(self) -> dict:
        """强制退出：不写快照。只有注入了回调的真实宿主才真的结束进程。

        只在「已请求关机且等满 force_stop_delay 秒」之后放行，防止顺手把还在
        正常收尾的宿主杀掉；回调由 main() 注入，单测与 mock 不结束进程。
        """
        remaining = self.remaining()
        if remaining > 0:
            raise ConsoleConflict(
                f"关机还在收尾：{remaining:.0f} 秒后才可强制退出（不写快照）"
            )
        with self._lock:
            self.state = self.STOPPED
        self.core.end_shutdown_budget()
        hook = self.force_stop_hook
        if callable(hook):
            threading.Thread(target=hook, daemon=True).start()
        return {"status": "force-stopped", "snapshot_written": False}


class Console:
    """调试控制台：面板对话 + 观测 + 介入 + 屏蔽账本。"""

    def __init__(self, core, web_root: Optional[str] = None,
                 auth_token: Optional[str] = None, force_stop_hook=None,
                 single_client: bool = False, client_lease_seconds: float = 15.0,
                 force_stop_delay: float = 10.0, mount_io_devices: bool = True):
        self.core = core
        # 前端构建产物目录（web/dist）。传 None 用仓库默认位置；测试传临时目录。
        self.web_root = web_root if web_root is not None else _WEB_DIST

        # 操作面板：宿主侧 IO 总线与生命周期。auth_token 为 None 时不启用认证
        # （单测与 e2e mock 走这条路），真实宿主由 main() 生成 token 后启用。
        if getattr(core, "io_bus", None) is None:
            core.io_bus = IOBus()
        self.io_bus = core.io_bus
        # 把镜像声明的 inputs / outputs 换成只认总线的两台 IO 设备。标准设备留在
        # avm/memory_device.py 供终端宿主使用，本宿主不碰终端、不打印。
        self.io_input_devices: List[IOInputDevice] = []
        self.io_output_devices: List[IOOutputDevice] = []
        if mount_io_devices:
            self._install_io_devices()

        self.channel = OperatorChannel()
        # 保留对话（cid -1）在装载时/重放时已经存在；这里只把操作员通道绑上去。
        # 没有（例如测试直接构造 Core）时 bind 会创建一条。
        self.panel = core.bind_console_conversation(self.channel)
        core.interrupts.register("operator", self.panel.cid)
        # 空闲态就是面板：系统没有可运行的对话时，Core 把执行权交给 `idle` 向量，
        # 面板在自己的推理里阻塞等操作员动作。镜像声明的 guest idle 程序在
        # console 宿主下被这个向量覆盖（面板即 OS 空闲处理程序）。
        core.interrupts.register("idle", self.panel.cid)
        # 操作员动作（暂停 / 提交工具调用 / 让出执行权）走通道，不进内核
        self.actions = OperatorActions(core, self.panel, self.channel)

        self.auth_token = auth_token
        # 生命周期（running / paused / stopping / stopped）、关机闸门与唤醒信号整块
        # 交给 Lifecycle；对外仍按 `console.lifecycle` 这个老名字读写，见下面的属性。
        self.lifecycle_state = Lifecycle(core, self.panel, self.channel,
                                         force_stop_hook=force_stop_hook,
                                         force_stop_delay=force_stop_delay)
        # 单客户端准入（宿主策略）单独一个对象管，见 ClientLease。
        self.clients = ClientLease(single_client=single_client,
                                   lease_seconds=client_lease_seconds)

        self.running = False                       # Core.run 是否在跑，由 runner 设置
        self.masks = MaskLedger(core)              # 屏蔽账本（摘下来的节点/设备）
        self.snapshots = MemorySnapshots(core)     # 内存快照（diff 用）
        self.device_actions = DeviceActions(core)   # 设备调试动作 + 调用记录
        # 只读投影（对话/内存/监听器/设备的展示形状），与动作记录共用同一个列表
        self.view = ConsoleView(core, self.panel, self.device_actions.log)
        core.events.add_observer(self._on_event)

    # -- 生命周期 ------------------------------------------------------
    #
    # 状态与关机流程都在 Lifecycle 里；Console 只留 `lifecycle` 这一个老名字。

    @property
    def lifecycle(self) -> str:
        """宿主视角的生命周期：running / paused / stopping / stopped。

        状态住在 Lifecycle 里，这里只是保住 Console 上的旧名字——面板端点、关机
        流程和测试都按 `console.lifecycle` 读写，换名字会把调用点全扯进来。
        """
        return self.lifecycle_state.state

    @lifecycle.setter
    def lifecycle(self, value: str) -> None:
        self.lifecycle_state.state = value

    # -- 操作面板 IO 设备挂载 ------------------------------------------

    def _install_io_devices(self) -> None:
        """在 `inputs` / `outputs` 上换成总线前端；镜像没声明的路径不新增。

        数据和元数据从镜像装出来的标准设备原样搬过去（快照恢复后的历史不能丢），
        设备标识符与挂载键也照抄。已经挂了 IO 设备的宿主（e2e mock）只登记引用。
        """
        core = self.core
        for mount, cls, bucket in (
            ("inputs", IOInputDevice, self.io_input_devices),
            ("outputs", IOOutputDevice, self.io_output_devices),
        ):
            old = core.mem.mounted_devices().get(mount)
            if old is None:
                continue
            if isinstance(old, cls):
                dev = old
            elif isinstance(old, MetaListDevice):
                dev = cls(data=list(old._data),
                          metadata=old.get_metadata())
                dev.device_id = getattr(old, "device_id", None)
                core.mem.unmount(mount)
                core.mem.mount(mount, dev)
            else:
                # 镜像在 inputs / outputs 上挂了别的设备：不猜它的语义，保持原样
                continue
            dev.mount_path = mount
            dev.attach_core(core)
            bucket.append(dev)

    # -- 单客户端准入 --------------------------------------------------
    #
    # 规则全在 ClientLease 里，这里只保留对外的方法名（HTTP 层与测试都用这几个）。

    @property
    def single_client(self) -> bool:
        return self.clients.single_client

    @property
    def client_lease_seconds(self) -> float:
        return self.clients.lease_seconds

    def client_status(self) -> dict:
        return self.clients.status()

    def acquire_client(self, client_id: Optional[str]) -> dict:
        """占住唯一席位；已声明身份的其它客户端在租约有效期内一律被挡。"""
        return self.clients.acquire(client_id)

    def release_client(self, client_id: Optional[str]) -> dict:
        return self.clients.release(client_id)

    def check_client(self, client_id: Optional[str]) -> bool:
        """普通 API 请求：带身份的必须就是席位持有者；不带身份的按宿主本地调用放行。"""
        return self.clients.check(client_id)

    # -- 事件观察 ------------------------------------------------------

    def _on_event(self, event: dict) -> None:
        self.channel.publish("event", _jsonable(event))

    # -- 观测 ----------------------------------------------------------

    def schedule(self) -> dict:
        """就绪 / 休眠 / 已结束队列与步数账本；实现在 ConsoleView。"""
        return self.view.schedule()

    def state(self) -> dict:
        core = self.core
        return {
            "running": self.running,
            "schedule": self.schedule(),
            "conversations": [
                self.view.brief(cid, conv)
                for cid, conv in sorted(core.conversations.items())
            ],
            "panel": {
                "cid": self.panel.cid,
                "active": core.active_conversation_id() == self.panel.cid,
                "messages": len(self.panel.messages),
                "channel": self.channel.status(),
            },
            "interrupts": {
                "vectors": core.interrupts.vectors,
                "pending": core.interrupts.pending_types(),
                "last_dispatch": core.interrupts.last_dispatch,
            },
            "mask": self.masks.masked(),
            "snapshots": self.snapshots.count(),
            # 操作面板首屏：生命周期、本次恢复摘要、IO 两条流的 seq 与丢弃计数
            "lifecycle": self.lifecycle,
            # API 暂停是内核状态（core.paused），生命周期是宿主视角，两者一起给面板。
            "paused": bool(getattr(core, "paused", False)),
            "pause_reason": getattr(core, "pause_reason", None),
            "pause_category": getattr(core, "pause_category", None),
            "recovery": getattr(core, "recovery", {}),
            "io": self.io_bus.status(),
            "force_stop_after": self.lifecycle_state.force_stop_delay,
            "force_stop_remaining": self.force_stop_remaining(),
            "client": self.client_status(),
        }

    def force_stop_remaining(self) -> float:
        """还要等几秒才允许强制退出；尚未请求关机时给满额，已停止时给 0。"""
        return self.lifecycle_state.remaining()

    def conversation(self, cid: int) -> dict:
        return self.view.conversation(cid)

    def memory(self, ref: Optional[str] = None) -> dict:
        return self.view.memory(ref)

    def listeners(self) -> dict:
        return self.view.listeners()

    def devices(self) -> dict:
        return self.view.devices()

    # -- 快照与 diff ---------------------------------------------------
    #
    # 帧的存法与比对在 MemorySnapshots 里，这里只保留对外方法名。

    def snapshot(self) -> int:
        return self.snapshots.take()

    def diff(self, frm: int, to: Optional[int] = None) -> dict:
        return self.snapshots.diff(frm, to)

    # -- 介入：中断与动作 ----------------------------------------------
    #
    # 三个动作的实际实现在 OperatorActions 里，这里只保留对外方法名。

    def request_pause(self) -> dict:
        return self.actions.request_pause()

    def submit_action(self, tool: str, arguments: Optional[dict] = None) -> dict:
        return self.actions.submit_action(tool, arguments)

    def resume(self) -> dict:
        return self.actions.resume()

    # -- API 暂停与恢复 ------------------------------------------------
    #
    # 暂停位是内核状态，生命周期与唤醒信号在 Lifecycle 里，这里只保留对外方法名。

    def resume_api_pause(self) -> dict:
        """清除内核的 API 暂停，并唤醒等待恢复的主线程（实现见 Lifecycle）。"""
        return self.lifecycle_state.resume_api_pause()

    def wait_for_api_resume(self) -> None:
        """主线程在 API 暂停后等待操作员恢复；关机请求也会置位。"""
        self.lifecycle_state.wait_for_api_resume()

    def invoke_device_action(self, mount: str, index: Optional[int] = None,
                             arguments: Optional[dict] = None,
                             name: Optional[str] = None) -> dict:
        """调用设备自己声明的调试动作（实现见 DeviceActions）。"""
        return self.device_actions.invoke(mount, index=index,
                                         arguments=arguments, name=name)

    # -- 操作面板：IO 与生命周期 ---------------------------------------

    def io_input(self, target, text) -> dict:
        """调试输入：发布到宿主侧 IO 总线，唤醒可能正等在读上的 IO 设备。

        target 为 None / 空 / '*' 表示无目标输入（入口对话可取）。
        输入只进宿主侧总线，不经面板对话、不产生事件、不进日志，因此不重放。
        正式输入由 UI 设备承担；本端点只是调试通道。
        """
        if self.lifecycle != "running":
            raise ConsoleConflict(f"面板处于 {self.lifecycle} 状态，不再接收新输入")
        if not isinstance(text, str) or not text:
            raise ValueError("text 必须是非空字符串")
        entry = self.io_bus.publish_input(target, text)
        for device in self.io_input_devices:
            device.notify_input()
        return {"debug": True, "seq": entry["seq"],
                "target": entry["target"], "text": entry["text"]}

    def request_shutdown(self) -> dict:
        """挂 `shutdown` 中断通知系统关机（实现与设计说明见 Lifecycle.request_shutdown）。"""
        return self.lifecycle_state.request_shutdown()

    def force_stop(self) -> dict:
        """强制退出，不写快照（实现与放行条件见 Lifecycle.force_stop）。"""
        return self.lifecycle_state.force_stop()

    # -- 屏蔽与还原 ----------------------------------------------------
    #
    # 账本逻辑在 MaskLedger 里，这里只保留对外方法名（HTTP 层与测试用这几个）。

    def mask_memory(self, ref: str) -> dict:
        return self.masks.mask_memory(ref)

    def unmask_memory(self, ref: str) -> dict:
        return self.masks.unmask_memory(ref)

    def mask_device(self, mount: str) -> dict:
        return self.masks.mask_device(mount)

    def unmask_device(self, mount: str) -> dict:
        return self.masks.unmask_device(mount)

    # -- 监听器管线 ----------------------------------------------------

    def patch_listener(self, listener_id: int, fields: dict) -> dict:
        raise ValueError("事件树节点编辑请通过 listen_event action=apply；控制台只提供只读查询")


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------

_INDEX_HTML = """<!doctype html>
<meta charset="utf-8"><title>AVM 调试控制台</title>
<h1>AVM 调试控制台后端</h1>
<p>前端还没构建，这里先是后端说明。构建面板：</p>
<pre>cd web &amp;&amp; npm install &amp;&amp; npm run build</pre>
<p>构建后刷新本页即可看到面板（源码在 <code>web/</code>，产物 <code>web/dist</code> 不入库）。
开发期也可以不走构建：<code>cd web &amp;&amp; npm run dev</code>，由 Vite 代理 <code>/api</code>。</p>
<p>端点：</p>
<ul>
<li><code>GET /api/state</code> · <code>GET /api/tools</code></li>
<li><code>GET /api/conversations/&lt;cid&gt;</code></li>
<li><code>GET /api/memory?ref=$MEM.a.b</code></li>
<li><code>GET /api/memory/diff?from=0&amp;to=1</code></li>
<li><code>POST /api/memory/snapshot</code></li>
<li><code>GET /api/listeners</code> · <code>PATCH /api/listeners/&lt;id&gt;</code></li>
<li><code>GET /api/devices</code> · <code>POST /api/device-action</code></li>
<li><code>GET /api/events</code> · <code>GET /api/io/stream?after=&lt;seq&gt;</code>（SSE）</li>
<li><code>POST /api/interrupt</code> · <code>POST /api/resume</code> · <code>POST /api/action</code></li>
<li><code>POST /api/io/input</code>（调试输入：只进宿主 IO 总线，不进日志、不重放）</li>
<li><code>POST /api/session/acquire</code> · <code>POST /api/session/release</code></li>
<li><code>POST /api/system/shutdown</code>（挂 shutdown 中断）· <code>POST /api/system/force-stop</code></li>
<li><code>POST|DELETE /api/mask/memory</code> · <code>POST|DELETE /api/mask/device</code></li>
</ul>
"""


class _ConsoleHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    console: Console = None  # 由 serve() 注入

    # -- 基础设施 ------------------------------------------------------

    def log_message(self, fmt, *args):
        pass  # 静音访问日志

    def _cors(self):
        if self.console.auth_token:
            # 认证宿主不放宽跨源：同源请求本就不需要 CORS 头，只回显同源 Origin。
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and urlparse(origin).netloc == host:
                self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        else:
            # 测试与 e2e mock 不启用认证，保持旧的开发期跨源头
            self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, Authorization, X-AVM-Client")

    def _authorized(self) -> bool:
        token = self.console.auth_token
        if not token:
            return True
        if self.headers.get("Authorization", "") == f"Bearer {token}":
            return True
        return f"avm_token={token}" in self.headers.get("Cookie", "")

    def _same_origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True  # 无 Origin 的请求（curl、同源表单）不算跨源
        return urlparse(origin).netloc == self.headers.get("Host", "")

    def _client_id(self) -> Optional[str]:
        """取客户端身份：普通请求走头，SSE（EventSource 不能带自定义头）走 cookie。"""
        header = self.headers.get("X-AVM-Client")
        if header:
            return header
        for part in self.headers.get("Cookie", "").split(";"):
            key, _, value = part.strip().partition("=")
            if key == "avm_client":
                return value or None
        return None

    def _guard(self, path: str) -> bool:
        """返回 True 表示已自行响应，调用方应直接 return。

        认证与单客户端准入都是宿主策略：前者由 auth_token 决定，后者由
        single_client 决定。/api/session/* 自己处理身份，不走这里的席位校验。
        """
        if not path.startswith("/api/"):
            return False
        if self.console.auth_token:
            if not self._same_origin_ok():
                self._error(403, "跨源请求被拒绝")
                return True
            if not self._authorized():
                self._error(401, "需要面板凭证")
                return True
        if self.console.single_client and not path.startswith("/api/session/"):
            if not self.console.check_client(self._client_id()):
                holder = self.console.client_status()["client_id"]
                self._error(409, f"已有客户端连接（{holder}）；本宿主一次只允许一个面板客户端")
                return True
        return False

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Any):
        body = json.dumps(obj, ensure_ascii=False, default=repr).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _error(self, code: int, message: str):
        self._send_json(code, {"error": message})

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except ValueError as e:
            raise ValueError(f"请求体不是合法 JSON：{e}")
        if not isinstance(parsed, dict):
            raise ValueError("请求体必须是对象")
        return parsed

    def _query(self) -> dict:
        return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

    # -- 前端产物 ------------------------------------------------------

    def _static_path(self, url_path: str) -> Optional[str]:
        """把 URL 路径映射到 web_root 下的真实文件；目录穿越与不存在都返回 None。"""
        root = os.path.realpath(self.console.web_root)
        rel = url_path.lstrip("/") or "index.html"
        target = os.path.realpath(os.path.join(root, rel))
        if target != root and not target.startswith(root + os.sep):
            return None
        return target if os.path.isfile(target) else None

    def _send_file(self, fs_path: str):
        try:
            with open(fs_path, "rb") as f:
                body = f.read()
        except OSError as e:
            self._error(500, f"读取静态文件失败：{e}")
            return
        ctype = _MIME.get(os.path.splitext(fs_path)[1].lower(), "application/octet-stream")
        self._send(200, body, ctype)

    def _send_static(self, path: str):
        """非 /api/ 的 GET 都在产物目录里找。构建过就是面板，没构建就在 / 给构建提示。"""
        target = self._static_path(path)
        if target is not None:
            self._send_file(target)
        elif path == "/":
            self._send(200, _INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._error(404, f"没有这个文件：{path}")

    # -- 方法 ----------------------------------------------------------

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        query = self._query()
        console = self.console
        if self._guard(path):
            return
        try:
            if not path.startswith("/api/"):
                # 非 API 的 GET 都是前端产物：/ 给面板（或构建提示），/assets/… 给静态文件
                self._send_static(path)
            elif path == "/api/tools":
                self._send_json(200, {"tools": _build_tools()})
            elif path == "/api/state":
                self._send_json(200, console.state())
            elif path == "/api/listeners":
                self._send_json(200, console.listeners())
            elif path == "/api/devices":
                self._send_json(200, console.devices())
            elif path == "/api/memory":
                self._send_json(200, console.memory(query.get("ref")))
            elif path == "/api/memory/diff":
                self._send_json(200, console.diff(
                    int(query.get("from", 0)),
                    int(query["to"]) if "to" in query else None,
                ))
            elif path == "/api/events":
                self._stream_events()
            elif path == "/api/io/stream":
                self._stream_io(int(query.get("after", 0)))
            elif path.startswith("/api/conversations/"):
                self._send_json(200, console.conversation(int(path.rsplit("/", 1)[1])))
            else:
                self._error(404, f"没有这个端点：{path}")
        except KeyError as e:
            self._error(404, str(e.args[0] if e.args else e))
        except VMMemoryError as e:
            # 读不到就是读不到：屏蔽期间键不存在、路径被改掉，都是可预期的结果
            self._error(404, f"{type(e).__name__}: {e}")
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:
            self._error(500, f"{type(e).__name__}: {e}")

    def do_POST(self):
        path = urlparse(self.path).path
        console = self.console
        if self._guard(path):
            return
        try:
            body = self._body()
            if path == "/api/interrupt":
                self._send_json(200, console.request_pause())
            elif path == "/api/resume":
                self._send_json(200, console.resume())
            elif path == "/api/action":
                self._send_json(200, console.submit_action(
                    body.get("tool"), body.get("arguments")))
            elif path == "/api/device-action":
                self._send_json(200, console.invoke_device_action(
                    body.get("mount"), index=body.get("index"),
                    arguments=body.get("arguments"), name=body.get("name")))
            elif path == "/api/memory/snapshot":
                self._send_json(200, {"snapshot": console.snapshot()})
            elif path == "/api/mask/memory":
                self._send_json(200, console.mask_memory(body.get("ref")))
            elif path == "/api/mask/device":
                self._send_json(200, console.mask_device(body.get("mount")))
            elif path == "/api/io/input":
                self._send_json(200, console.io_input(
                    body.get("target"), body.get("text")))
            elif path == "/api/session/acquire":
                self._send_json(200, console.acquire_client(body.get("client_id")))
            elif path == "/api/session/release":
                self._send_json(200, console.release_client(
                    body.get("client_id") or self._client_id()))
            elif path == "/api/system/shutdown":
                self._send_json(202, console.request_shutdown())
            elif path == "/api/system/resume":
                self._send_json(200, console.resume_api_pause())
            elif path == "/api/system/force-stop":
                self._send_json(202, console.force_stop())
            else:
                self._error(404, f"没有这个端点：{path}")
        except KeyError as e:
            self._error(404, str(e.args[0] if e.args else e))
        except VMMemoryError as e:
            self._error(400, f"{type(e).__name__}: {e}")
        except ConsoleConflict as e:
            # 生命周期冲突：关机中拒收输入、强制退出还没到时间、席位被占
            self._error(409, str(e))
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:
            self._error(500, f"{type(e).__name__}: {e}")

    def do_PATCH(self):
        path = urlparse(self.path).path
        console = self.console
        if self._guard(path):
            return
        try:
            if path.startswith("/api/listeners/"):
                listener_id = int(path.rsplit("/", 1)[1])
                self._send_json(200, console.patch_listener(listener_id, self._body()))
            else:
                self._error(404, f"没有这个端点：{path}")
        except KeyError as e:
            self._error(404, str(e.args[0] if e.args else e))
        except VMMemoryError as e:
            self._error(400, f"{type(e).__name__}: {e}")
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:
            self._error(500, f"{type(e).__name__}: {e}")

    def do_DELETE(self):
        path = urlparse(self.path).path
        query = self._query()
        console = self.console
        if self._guard(path):
            return
        try:
            if path == "/api/mask/memory":
                self._send_json(200, console.unmask_memory(query.get("ref")))
            elif path == "/api/mask/device":
                self._send_json(200, console.unmask_device(query.get("mount")))
            else:
                self._error(404, f"没有这个端点：{path}")
        except KeyError as e:
            self._error(404, str(e.args[0] if e.args else e))
        except VMMemoryError as e:
            self._error(409, f"{type(e).__name__}: {e}")  # 还原冲突
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:
            self._error(500, f"{type(e).__name__}: {e}")

    # -- SSE -----------------------------------------------------------

    def _stream_events(self):
        """一条有序流：面板输出（动作、工具响应、事件）+ 调度变化。"""
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        cursor = 0
        last_sched = None
        try:
            while True:
                payloads = []
                for entry in self.console.channel.drain(cursor):
                    cursor = entry["seq"]
                    payloads.append({"type": entry["kind"], "entry": entry})
                sched = self.console.schedule()
                if sched != last_sched:
                    last_sched = sched
                    payloads.append({"type": "schedule", "data": sched})
                for payload in payloads:
                    line = json.dumps(payload, ensure_ascii=False, default=repr)
                    self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                if payloads:
                    self.wfile.flush()
                time.sleep(0.2)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _stream_io(self, after: int = 0):
        """输出流增量 SSE：面板重连用 after=<seq> 续读，不消费总线记录。

        与 /api/events 是两条独立的流：那条是面板对话与 Core 事件，这条是
        $MEM.outputs 的宿主侧输出。真实宿主一次只允许一个面板客户端（见
        single_client），游标按面板重连续读，不消费总线记录。
        """
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        cursor = after
        try:
            while True:
                entries = self.console.io_bus.drain_io(cursor)
                for entry in entries:
                    cursor = entry["seq"]
                    line = json.dumps({"type": "io", "entry": entry},
                                      ensure_ascii=False, default=repr)
                    self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                if entries:
                    self.wfile.flush()
                time.sleep(0.2)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def serve(console: Console, host: str = "127.0.0.1", port: int = 8700) -> ThreadingHTTPServer:
    """起 HTTP 服务（后台线程），返回服务器实例。只绑定回环地址。"""
    handler = type("_BoundConsoleHandler", (_ConsoleHandler,), {"console": console})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """控制台的命令行参数：端口、绑定地址、面板准入、启动模式。"""
    parser = argparse.ArgumentParser(description="AVM 调试控制台后端")
    parser.add_argument("image", nargs="?", help="系统镜像 JSON 文件路径")
    parser.add_argument("--port", type=int, default=8700, help="监听端口（默认 8700）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认只绑回环）")
    parser.add_argument("--allow-multiple-clients", action="store_true",
                        help="关闭单客户端准入（默认一次只允许一个面板客户端）")
    parser.add_argument("--checkpoint-in", metavar="PATH",
                        help="调试用：启动时加载单对话检查点（跳过 init）")
    from .persistence.boot import add_core_dump_args, add_mode_arg
    from .execution.llm_config import add_llm_config_arg
    add_core_dump_args(parser)
    add_mode_arg(parser)
    add_llm_config_arg(parser)
    return parser


def _boot_core(args):
    """按启动模式装载并启动内核；镜像类错误只报到 stderr 并返回 None。

    返回 None 而不是抛：镜像错误是运行者的输入问题，控制台该给一行提示、
    退出码 1，不给 traceback。
    """
    from .persistence.boot import boot
    from .execution.llm_config import LLMConfigError
    from .execution.services import services_from_host
    from .exceptions import VMMemoryError
    from .image import ImageError

    try:
        services = services_from_host(getattr(args, "llm_config", None))
    except LLMConfigError as e:
        print(f"[console] LLM 配置错误: {e}", file=sys.stderr)
        return None
    try:
        return boot(args.image, mode=args.mode,
                    checkpoint_in=args.checkpoint_in,
                    host_flags={"console": True},
                    services=services)
    except (ImageError, VMMemoryError, OSError, ValueError) as e:
        print(f"[console] 镜像错误: {e}", file=sys.stderr)
        return None


def _start_panel(core, token: str, args):
    """绑定面板对话并起 HTTP 服务；返回 (console, server)。"""
    def force_exit():
        time.sleep(0.3)  # 让 202 响应先写回浏览器
        os._exit(1)

    console = Console(core, auth_token=token, force_stop_hook=force_exit,
                      single_client=not args.allow_multiple_clients)
    return console, serve(console, args.host, args.port)


def _announce(console, server, token: str, host: str) -> None:
    """把连上之前必须知道的东西打到 stderr：面板 cid、准入开关、地址、凭证。"""
    print(f"[console] 面板对话 cid={console.panel.cid}，"
          f"中断向量 operator → {console.panel.cid}", file=sys.stderr)
    print(f"[console] 单客户端准入：{'开启' if console.single_client else '关闭（--allow-multiple-clients）'}",
          file=sys.stderr)
    print(f"[console] http://{host}:{server.server_port}/", file=sys.stderr)
    print(f"[console] 面板凭证：{token}", file=sys.stderr)


def _write_token_file(image_path: str, token: str) -> None:
    """把一次性凭证写到镜像目录 out/console.token（权限 0o600）。

    写不成不拦启动：凭证同时打在终端上，运行者照着输就行。
    """
    token_path = os.path.join(os.path.dirname(os.path.abspath(image_path)), "out", "console.token")
    try:
        os.makedirs(os.path.dirname(token_path) or ".", exist_ok=True)
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(token)
        try:
            os.chmod(token_path, 0o600)
        except OSError:
            pass  # Windows 上 chmod 语义有限，尽力而为
        print(f"[console] 凭证已写入 {token_path}", file=sys.stderr)
    except OSError as e:
        print(f"[console] 凭证文件写入失败（以终端显示为准）：{e}", file=sys.stderr)


def _warn_if_web_unbuilt(console) -> None:
    """前端没构建过时说清怎么补，而不是让 / 变成 404。"""
    if not os.path.isfile(os.path.join(console.web_root, "index.html")):
        print(f"[console] 前端未构建（{console.web_root} 里没有 index.html）："
              f"cd web && npm install && npm run build；/ 会给出同样的提示", file=sys.stderr)


def _wait_while_paused(core, console) -> None:
    """API 暂停：HTTP 服务保持存活，等面板发 resume（关机请求会置位后继续）。

    暂停不写快照、不关对话，主线程就停在这里。
    """
    # 已请求关机时保留 stopping，避免暂停覆盖掉宿主生命周期。
    if console.lifecycle != "stopping":
        console.lifecycle = "paused"
    print(
        f"[console] API 暂停（{core.pause_category}）：{core.pause_reason}",
        file=sys.stderr,
    )
    print(
        "[console] 等待 POST /api/system/resume 恢复；force-stop 仍可用",
        file=sys.stderr,
    )
    console.wait_for_api_resume()
    if console.lifecycle == "paused":
        console.lifecycle = "running"


def _serve_until_stop(core, console) -> int:
    """把内核跑到停下：正常停下返回 0，操作员中断返回 130。

    内核异常死亡不在这里处理——那是 main 的活（先落现场快照再原样上抛），
    所以只捕获"停止"这一类，其余 BaseException 让它穿过去。
    """
    try:
        while True:
            core.run()
            if not core.paused:
                # 恢复/关机端点可能抢在主线程读到暂停之前清掉 core.paused 并置位
                # 事件；事件已置位说明这是暂停后的继续，不是正常退出。
                resume_event = console.lifecycle_state.api_resume_event
                if resume_event.is_set():
                    resume_event.clear()
                    continue
                break
            _wait_while_paused(core, console)
    except RunnerStop as e:
        print(f"[console] {e}", file=sys.stderr)
    except KeyboardInterrupt:
        print("[console] 收到中断，写回后退出", file=sys.stderr)
        return 130
    return 0


def _shutdown(core, console, server, clean_exit: bool) -> None:
    """收尾：摘状态、写重启快照、写回内存、关服务。

    正常退出（含 OS 写 power.state=off 后的安全点返回、运行者停止）才写重启快照；
    异常死亡与强制退出不拍——半截回合/未收尾的世界不能当恢复输入。
    """
    console.running = False
    console.lifecycle = "stopped"
    if clean_exit:
        from .persistence.boot import write_snapshot
        write_snapshot(core)
    persist_to = getattr(core, "persist_to", None)
    if persist_to:
        try:
            os.makedirs(os.path.dirname(persist_to) or ".", exist_ok=True)
            core.mem.save(persist_to)
            print(f"[console] 内存已写回 {persist_to}", file=sys.stderr)
        except OSError as e:
            print(f"[console] 写回失败: {e}", file=sys.stderr)
    server.shutdown()


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.image:
        print("[console] 需要一个镜像路径", file=sys.stderr)
        return 1

    core = _boot_core(args)
    if core is None:
        return 1

    # 紧耦合登录：一次性 token 只在本次进程有效，登录本身即凭证。
    # 单测与 e2e mock 直接构造 Console（auth_token=None），不启用这一层。
    token = secrets.token_urlsafe(24)
    console, server = _start_panel(core, token, args)
    _announce(console, server, token, args.host)
    _write_token_file(args.image, token)
    _warn_if_web_unbuilt(console)

    console.running = True
    if args.no_core_dump:
        core.core_dump_enabled = False
    status = 0
    clean_exit = True
    try:
        status = _serve_until_stop(core, console)
    except BaseException as e:
        # 内核死亡：先落现场快照，再保留原始 traceback 往上抛
        clean_exit = False
        from .persistence.boot import dump_on_death
        dump_on_death(core, e, args.core_dump)
        raise
    finally:
        _shutdown(core, console, server, clean_exit)
    return status



if __name__ == "__main__":
    sys.exit(main())
