"""回合级效果日志（journal）：持久运行的第一块地基。

一轮 = 一次推理 + 该轮产生的全部指令。指令执行完回到
`Core.advance_conversation` 的安全点（`monitor.record` 之后）记一条记录；异常路径
（API 失败重试、未捕获异常）不追加，该回合视为未提交。例外：上下文超限会用内核级
关闭结束对话，关闭是真实状态变化，单独提交一条只含关闭效果与调度增量的记录
（记录挂在还活着的对话上；亚对话删除时挂到父对话）。

记录是**有序变化序列**（v5），不是按字段分组的快照：

```json
{"v": 5, "generation": 1, "seq": 3, "cid": 0, "at": "2026-11-09T21:00:00+0800",
 "changes": [
   {"kind": "message", "message": {"role": "tool", "content": "...", "tool_call_id": "c1"}},
   {"kind": "message", "message": {"role": "assistant", "content": "", "tool_calls": [...]}},
   {"kind": "effect", "effect": {"kind": "memory_set", "ref": "$MEM.x", "value": "v"}},
   {"kind": "batch", "batch": {"tool_responses": [], "user_contents": []}},
   {"kind": "scheduler", "active": null, "ready_add": [1], "dormant_remove": [0],
    "activation_instructions": 0, "next_cid": 2}
 ]}
```

- `message`：本轮真正追加进历史的实际消息（tool 响应、投递进来的 user 内容、
  assistant 消息）。按实际追加记，不按生成它的效果推导——before 事件处理器可以
  改写 payload。
- `effect`：语义效果（内存写、对话生命周期、投递、监听器、设备装卸）。重放期间
  不调模型、不派发事件、不访问设备；设备写只记审计条目，重放时跳过。
- `batch`：回合结束时的待发批次；只在相对上次提交有变化时写。
- `scheduler`：调度增量（active、就绪/休眠的增删、finished、预算计数、next_cid）；
  只在有变化时写。调度迁移散在指令、亚对话完成、预算中断等多处，增量由回合前后
  的状态差算出，保证不漏。

旧格式（带 `history` / `call` / `batch` / `scheduler` / `effects` 字段、没有 `v`）
以及任何 `v != 5` 的记录都不读取：`apply` / `apply_world_record` 直接报错，提示用
`boot(mode="reset")` 重建世界。格式不迁移。

设备写审计（计划"待定夺"第 3 项的默认选择）以 `device_write` 效果出现，重放时跳过。

**代际**：每条记录带 `generation`（本次启动所处的日志代际，见 `Core.journal_generation`）。
`resume` 续代际；`reboot`/`reset` 由宿主调 `archive_file` 把当前代际日志归档为
`<base>.<generation>.journal`，再从 seq 0 开始新代际。记录缺少代际按格式错误拒绝。

Journal 是纯追加的 JSONL：临时想丢弃日志尾部用 `truncate(seq)`（v1 不自动压缩）。
"""

import json
import os
import sys
from array import array
from typing import List, Optional

from ..capabilities import AddressSpace
from ..exceptions import VMMemoryError, IllegalOperationError
from ..memory.tree import Memory
from ..types import (
    Conversation, MetaDict, MetaList, PANEL_CID,
    batch_from_dict, message_from_dict,
)


class JournalError(ValueError):
    """日志格式错误或重放与当前状态不一致：面向运行者，应停下而不是继续。"""


# ----------------------------------------------------------------------
# 日志文件
# ----------------------------------------------------------------------

class Journal:
    """一条 JSONL 日志。seq 是单调递增的提交序号，由本类分配。

    append 写一行并 flush；sync="each" 时每行 fsync，sync="batch" 时每
    sync_turns 行 fsync 一次。崩溃最多丢最后半行；批同步还会丢最近一次同步
    之后的完整记录。读回时遇到解析失败的行就停在那里，损坏的后缀保留给宿主
    处理，禁止在它后面续写。
    """

    def __init__(self, path: str, *, sync: str = "each", sync_turns: int = 1,
                 writable: bool = True):
        if not isinstance(path, str) or not path:
            raise ValueError("日志路径必须是非空字符串")
        if sync not in ("each", "batch"):
            raise ValueError(f"日志同步策略必须是 'each' 或 'batch'，得到 {sync!r}")
        if (not isinstance(sync_turns, int) or isinstance(sync_turns, bool)
                or sync_turns < 1):
            raise ValueError("日志 sync_turns 必须是正整数")
        self.path = path
        self.sync_mode = sync
        self.sync_turns = sync_turns
        self._writable = bool(writable)
        self._version = 0
        self._last_seq = 0
        self._durable_seq = 0
        self._pending_sync = 0
        self._offsets = array("Q")
        self._size = 0
        self._rescan()

    @staticmethod
    def _parse_record(line: bytes):
        """解码一行 JSON 记录；解析失败或不是对象返回 None。"""
        try:
            record = json.loads(line.decode("utf-8"))
        except ValueError:
            return None
        return record if isinstance(record, dict) else None

    def _read_records(self):
        """逐行返回 (记录, 是否有换行符, 字节偏移)。坏行产出一次 None 作为损坏标记。

        这条读取契约同时服务 `_rescan`（建立最后序号与偏移表）和 `iter_records`
        （重放）。一条解析不了的行意味着半截记录或旧代残留，它后面的内容不属于
        本次恢复。偏移是记录在文件中的字节起点，供按 seq 定位尾部使用。
        """
        if not os.path.isfile(self.path):
            return
        with open(self.path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                record = self._parse_record(line)
                if record is None:
                    yield None, False, offset
                    return
                yield record, line.endswith(b"\n"), offset

    def _rescan(self) -> None:
        """记录可读前缀、物理文件尾与每条记录偏移。"""
        last = 0
        self._append_error = None
        self._needs_newline = False
        self._offsets = array("Q")
        for record, terminated, offset in self._read_records():
            seq = record.get("seq") if isinstance(record, dict) else None
            if type(seq) is not int or seq != last + 1:
                self._append_error = "后续内容损坏或序号不连续，请保留原件并检查后续内容"
                break
            last = seq
            self._offsets.append(offset)
            self._needs_newline = not terminated
        self._last_seq = last
        self._durable_seq = 0
        self._pending_sync = 0
        if last > 0:
            if self._writable:
                # 可写恢复先同步文件里可读的完整前缀，再把它确认为已同步；
                # 失败时不推进确认位置，随后的续写与快照会遇到这个错误。
                try:
                    with open(self.path, "ab") as handle:
                        handle.flush()
                        os.fsync(handle.fileno())
                except OSError:
                    self._append_error = "同步已有日志前缀失败，请检查日志文件"
                else:
                    self._durable_seq = last
            else:
                # 只读打开不写文件；可读前缀只作为读取参照。
                self._durable_seq = last
        try:
            self._size = os.path.getsize(self.path)
        except OSError:
            self._size = 0

    def require_appendable(self) -> None:
        """在恢复执行和追加之前检查，防止确认将来无法读到的提交。"""
        if self._append_error:
            raise JournalError(
                f"日志 {self.path} 不能续写（seq={self._last_seq}）。{self._append_error}。"
            )

    def append(self, record: dict) -> int:
        """追加一条记录并分配 seq，返回 seq。"""
        if not isinstance(record, dict):
            raise JournalError("日志记录必须是对象")
        self.require_appendable()
        record = dict(record)
        seq = self._last_seq + 1
        record["seq"] = seq
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        line_bytes = line.encode("utf-8")
        prefix = b"\n" if self._needs_newline else b""
        # 写入中途失败时不能继续使用旧序号，必须重新打开并扫描。
        self._append_error = "上一次写入未确认，请重新打开日志检查提交位置"
        with open(self.path, "ab") as f:
            offset = f.tell() + len(prefix)
            f.write(prefix + line_bytes + b"\n")
            f.flush()
            self._pending_sync += 1
            if self.sync_mode == "each" or self._pending_sync >= self.sync_turns:
                os.fsync(f.fileno())
                self._durable_seq = seq
                self._pending_sync = 0
        self._last_seq = seq
        self._offsets.append(offset)
        self._size = offset + len(line_bytes) + 1
        self._needs_newline = False
        self._append_error = None
        return seq

    def sync(self) -> None:
        """把已写入但尚未 fsync 的记录落盘；批同步在快照和正常退出前调用。"""
        if self._append_error:
            raise JournalError(
                f"日志 {self.path} 不能同步（seq={self._last_seq}）。{self._append_error}。"
            )
        if self._pending_sync <= 0:
            return
        try:
            with open(self.path, "ab") as f:
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            self._append_error = "同步失败，请重新打开日志检查提交位置"
            raise
        self._durable_seq = self._last_seq
        self._pending_sync = 0

    def iter_records(self, after_seq: int = 0):
        """逐条读回 seq > after_seq 的记录；坏行处停止（半截日志的恢复语义）。

        重放用这个接口：内存里只留一条记录，不把整段尾部读成列表。记录偏移表
        让 after_seq 之后的读取从对应字节开始，不再解析并跳过前面的全部记录。
        """
        if type(after_seq) is not int or after_seq < 0:
            after_seq = 0
        if not os.path.isfile(self.path):
            return
        try:
            file_size = os.path.getsize(self.path)
        except OSError:
            file_size = 0
        if file_size == self._size:
            if after_seq >= self._last_seq:
                return
            start = 0 if after_seq == 0 else self._offsets[after_seq]
        else:
            # 文件在 Journal 对象之外被追加或改写：偏移表不再可信，退回顺序扫描。
            start = 0
        with open(self.path, "rb") as f:
            f.seek(start)
            while True:
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                record = self._parse_record(line)
                if record is None:
                    return
                seq = record.get("seq")
                if type(seq) is not int:
                    return
                if seq <= after_seq:
                    continue
                yield record

    def record_at(self, seq: int) -> Optional[dict]:
        """按序号读取单条记录；偏移表不可用或文件被外部改写时退化为顺序扫描。"""
        if type(seq) is not int or seq < 1 or seq > self._last_seq:
            return None
        try:
            file_size = os.path.getsize(self.path)
        except OSError:
            return None
        if file_size != self._size:
            for record in self.iter_records(seq - 1):
                if record.get("seq") == seq:
                    return record
            return None
        try:
            with open(self.path, "rb") as f:
                f.seek(self._offsets[seq - 1])
                line = f.readline()
        except OSError:
            return None
        if not line.strip():
            return None
        record = self._parse_record(line)
        return record if record is not None and record.get("seq") == seq else None

    def generation(self) -> Optional[int]:
        """日志所属的代际 id（首条记录的 `generation` 字段）；空日志返回 None。"""
        for record in self.iter_records(0):
            generation = record.get("generation")
            return generation if isinstance(generation, int) else None
        return None

    def read(self, after_seq: int = 0) -> List[dict]:
        """读回 seq > after_seq 的记录（小规模/测试用；重放走 iter_records）。"""
        return list(self.iter_records(after_seq))

    def last_seq(self) -> int:
        return self._last_seq

    def durable_seq(self) -> int:
        """本进程最后一次确认 fsync 的位置；批同步下可能小于 last_seq()。

        可写重新打开会先同步文件里可读的完整前缀再确认；同步失败保持 0。
        只读打开不写文件，把可读前缀作为参照。
        """
        return self._durable_seq

    def version(self) -> int:
        """本对象看到的日志版本；truncate 改写既有前缀时递增，索引据此重建。"""
        return self._version

    def truncate(self, seq: int) -> None:
        """物理丢弃 seq 之后的记录（只保留 seq <= seq）。v1 由宿主手动调用。"""
        if not isinstance(seq, int) or seq < 0:
            raise ValueError("truncate 的 seq 必须是非负整数")
        records = [r for r in self.read(0) if r["seq"] <= seq]
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        self._rescan()
        self._version += 1


# ----------------------------------------------------------------------
# 代际切换（reboot / reset 归档当前代际日志）
# ----------------------------------------------------------------------

def archive_destination(path: Optional[str], generation: int):
    """只计算 (归档路径, 实际代际)，让冷启动在创建对话前确定新代际。

    文件不存在时返回 (None, generation)——调用方据此判断"没有旧代际可归档"。
    目标重名（同一个代际被归档两次）时递增代际直到找到空位，避免覆盖旧档案；
    返回值里的代际是实际使用的那个，新代际应当取它 + 1。
    """
    if not isinstance(generation, int) or generation < 1:
        generation = 1
    if not path or not os.path.isfile(path):
        return None, generation
    try:
        if os.path.getsize(path) == 0:
            # 空文件没有记录可归档，首次 reset 不虚增代际。
            return None, generation
    except OSError:
        pass
    base, ext = os.path.splitext(path)
    while True:
        target = f"{base}.{generation}{ext}"
        if not os.path.exists(target):
            return target, generation
        generation += 1


def archive_file(path: Optional[str], generation: int):
    """启动检查通过后再移动旧文件。空日志没有需要归档的记录。"""
    target, generation = archive_destination(path, generation)
    if target is None:
        if path and os.path.isfile(path) and os.path.getsize(path) == 0:
            os.remove(path)
        return None, generation
    directory = os.path.dirname(os.path.abspath(target))
    os.makedirs(directory, exist_ok=True)
    os.replace(path, target)
    return target, generation


# ----------------------------------------------------------------------
# 快照形状的辅助（回合记录里的 conversation / scheduler / batch 用）
# ----------------------------------------------------------------------

def scheduler_to_snapshot(core) -> dict:
    """回合结束时的调度状态（日志记录与重启快照共用同一形状）。"""
    sched = core.schedule_state()
    return {
        "active": sched["active"],
        "ready": sched["ready"],
        "dormant": sched["dormant"],
        "finished": core.finished_ids(),
        "activation_instructions": core.activation_instructions,
        "next_cid": core.next_cid,
    }


def conversation_create_payload(core, conv) -> dict:
    """新建对话的效果载荷：对话全部字段。

    工作目录不再由内核分配：软件用 memory_make 建目录、再写
    `$MEM.conversations.<cid>.roots`（`conversation_roots` 效果）动态加根。
    """
    doc = conv.to_snapshot()
    doc.pop("batch", None)  # 新建对话没有待发批次
    return {"conversation": doc}


def _space_from_roots(roots: Optional[dict]):
    if roots is None:
        return None
    return AddressSpace({name: tuple(segments) for name, segments in roots.items()})


# ----------------------------------------------------------------------
# 重放
# ----------------------------------------------------------------------

JOURNAL_RECORD_VERSION = 5


def _version_error(seq, version) -> str:
    return (
        f"日志 seq={seq}: 不支持的记录版本 {version!r}（当前 v{JOURNAL_RECORD_VERSION}）；"
        "日志格式显式版本化，不读取也不迁移旧记录。"
        "请用 boot(mode='reset') 重建世界。"
    )


def apply(core, record: dict) -> None:
    """把一条回合记录应用到 Core 上（重放）。

    调用方保证记录顺序；本函数不调模型、不派发事件、不访问设备。应用失败抛
    JournalError——日志与镜像/快照不一致时继续跑只会把状态带得更歪。
    幂等由 `Core.replay_journal` 的 seq 游标保证（已应用过的记录不再进入这里）。

    记录形状（v4）：`{"v": 3, "generation", "seq", "cid", "at", "changes": [...]}`，
    逐个应用 changes 里的变化：消息追加、效果、待发批次、调度增量。顺序就是执行顺序。
    """
    if not isinstance(record, dict):
        raise JournalError("日志记录必须是对象")
    seq = record.get("seq")
    if record.get("v") != JOURNAL_RECORD_VERSION:
        raise JournalError(_version_error(seq, record.get("v")))
    cid = record.get("cid")
    conv = core.get_conversation(cid)
    if conv is None:
        if cid == PANEL_CID:
            # 保留对话是世界的固定成员，身份固定且可恢复：日志里先出现、快照里
            # 还没有它时（只靠日志恢复），在这里补建。
            conv = core.ensure_operator_conversation()
        else:
            raise JournalError(f"日志 seq={seq}: 目标对话 cid={cid} 不存在，日志与镜像/快照不匹配")
    changes = record.get("changes")
    if not isinstance(changes, list):
        raise JournalError(f"日志 seq={seq}: changes 必须是数组")
    with core.replaying():
        for change in changes:
            _apply_change(core, change, cid, seq)
        # 这段历史来自日志（不是本进程跑出来的）：Python 对话的执行器需要预热
        core.mark_warmup_needed(cid)


def _apply_change(core, change, cid: int, seq) -> None:
    if not isinstance(change, dict) or not isinstance(change.get("kind"), str):
        raise JournalError(f"日志 seq={seq}: 变化条目形状不合法：{change!r}")
    kind = change["kind"]
    if kind == "message":
        conv = core.get_conversation(cid)
        if conv is None:
            raise JournalError(f"日志 seq={seq}: 消息的目标对话 cid={cid} 不存在")
        message = change.get("message")
        if not isinstance(message, dict):
            raise JournalError(f"日志 seq={seq}: message 载荷必须是对象")
        conv.append_message(message_from_dict(message))
        return
    if kind == "effect":
        _apply_effect(core, change.get("effect"), seq)
        return
    if kind == "batch":
        target_cid = change.get("cid", cid)
        conv = core.get_conversation(target_cid)
        if conv is not None:
            conv.user_batch = batch_from_dict(change.get("batch"))
        return
    if kind == "scheduler":
        _apply_scheduler_delta(core, change, seq)
        return
    raise JournalError(f"日志 seq={seq}: 未知变化种类 {kind!r}")


def scheduler_delta(before: dict, after: dict):
    """把回合前后的调度状态压成一条增量变化；没有变化返回 None。

    产出的是日志里 `kind=scheduler` 的 change，字段名与下面 _apply_scheduler_delta
    一一对应：两份必须一起改。放在同一个文件里，就是为了让这件事一眼看得见——
    以前产出端在 core.py、消费端在这里，改一个字段名靠记忆。

    before / after 都是 _scheduler_state() 的形状：active / ready / dormant /
    finished / activation_instructions / next_cid。
    """
    delta = {}
    if before["active"] != after["active"]:
        delta["active"] = after["active"]
    for key in ("ready", "dormant"):
        before_list = before[key]
        after_list = after[key]
        before_set = set(before_list)
        after_set = set(after_list)
        added = [cid for cid in after_list if cid not in before_set]
        removed = [cid for cid in before_list if cid not in after_set]
        if added:
            delta[key + "_add"] = added
        if removed:
            delta[key + "_remove"] = removed
    added_finished = sorted(after["finished"] - before["finished"])
    removed_finished = sorted(before["finished"] - after["finished"])
    if added_finished:
        delta["finished_add"] = added_finished
    if removed_finished:
        delta["finished_remove"] = removed_finished
    if before["activation_instructions"] != after["activation_instructions"]:
        delta["activation_instructions"] = after["activation_instructions"]
    if before["next_cid"] != after["next_cid"]:
        delta["next_cid"] = after["next_cid"]
    if not delta:
        return None
    return {"kind": "scheduler", **delta}



def _apply_scheduler_delta(core, change, seq) -> None:
    """应用一条调度增量；引用不存在对话时警告并跳过（与快照恢复同一策略）。"""

    def _known(cid):
        if cid in core.conversations:
            return True
        print(
            f"[AVM] 日志 seq={seq}: 调度增量引用不存在的对话 cid={cid}，跳过",
            file=sys.stderr,
        )
        return False

    if "active" in change:
        active = change.get("active")
        core.set_active(active if active is not None and _known(active) else None)
    for key, add, remove in (
        ("ready", core.add_ready, core.remove_ready),
        ("dormant", core.add_dormant, core.remove_dormant),
    ):
        for cid in change.get(key + "_remove") or []:
            remove(cid)
        for cid in change.get(key + "_add") or []:
            if _known(cid):
                add(cid)
    for cid in change.get("finished_remove") or []:
        core.remove_finished(cid)
    for cid in change.get("finished_add") or []:
        if _known(cid):
            core.add_finished(cid)
    if isinstance(change.get("activation_instructions"), int):
        core.set_activation_instructions(change["activation_instructions"])
    if isinstance(change.get("next_cid"), int):
        core.restore_next_cid(change["next_cid"])


def _apply_effect(core, effect, seq) -> None:
    if not isinstance(effect, dict) or not isinstance(effect.get("kind"), str):
        raise JournalError(f"日志 seq={seq}: 效果条目形状不合法：{effect!r}")
    kind = effect["kind"]
    try:
        handler = _EFFECTS.get(kind)
        if handler is None:
            raise JournalError(f"日志 seq={seq}: 未知效果种类 {kind!r}")
        handler(core, effect)
    except JournalError:
        raise
    except (VMMemoryError, IllegalOperationError, KeyError, IndexError, TypeError, ValueError) as e:
        raise JournalError(f"日志 seq={seq}: 应用效果 {kind} 失败：{e}") from e


def apply_scheduler(core, scheduler, source: str = "日志") -> None:
    if not isinstance(scheduler, dict):
        return

    def _known(cid):
        if cid in core.conversations:
            return True
        print(
            f"[AVM] {source}: 调度状态引用不存在的对话 cid={cid}（宿主侧对话不随恢复）",
            file=sys.stderr,
        )
        return False

    active = scheduler.get("active")
    core.restore_schedule(
        active if active is not None and _known(active) else None,
        [cid for cid in scheduler.get("ready") or [] if _known(cid)],
        [cid for cid in scheduler.get("dormant") or [] if _known(cid)],
    )
    core.restore_finished({cid for cid in scheduler.get("finished") or [] if _known(cid)})
    if isinstance(scheduler.get("activation_instructions"), int):
        core.set_activation_instructions(scheduler["activation_instructions"])
    if isinstance(scheduler.get("next_cid"), int):
        core.restore_next_cid(scheduler["next_cid"])


# ----------------------------------------------------------------------
# 单条效果的恢复
# ----------------------------------------------------------------------

def _effect_memory_set(core, effect) -> None:
    core.mem.set(
        effect["ref"], effect["value"],
        space=_space_from_roots(effect.get("space")),
    )


def _effect_memory_make(core, effect) -> None:
    core.mem.make(
        effect["ref"], effect["key"], effect["mem_type"],
        space=_space_from_roots(effect.get("space")),
    )


def _effect_memory_delete(core, effect) -> None:
    core.mem.delete(effect["ref"], space=_space_from_roots(effect.get("space")))


def _effect_memory_attach(core, effect) -> None:
    """把一段子树挂到真实段路径（内核态整体替换，不建中间节点元数据）。"""
    path = effect.get("path")
    if not isinstance(path, list) or not path:
        raise VMMemoryError("memory_attach 的 path 必须是非空段列表")
    node = Memory.deserialize_node(effect.get("node"))
    parent = core.mem.root
    for key in path[:-1]:
        if isinstance(parent, (dict, MetaDict)):
            child = parent.get(key)
            if child is None:
                child = Memory.deserialize_node({"kind": "dict", "value": {}})
                parent[key] = child
            parent = child
        else:
            raise VMMemoryError(f"memory_attach 的父段不是容器：{'/'.join(str(x) for x in path)}")
    last = path[-1]
    if isinstance(parent, (dict, MetaDict)):
        parent[last] = node
    elif isinstance(parent, (list, MetaList)):
        idx = int(last)
        if idx >= len(parent):
            parent.append(node)
        else:
            parent[idx] = node
    else:
        raise VMMemoryError(f"memory_attach 的父段不是容器：{'/'.join(str(x) for x in path)}")


def _effect_memory_detach(core, effect) -> None:
    """摘除真实段路径上的子树（整棵子树回收留给内存管理计划）。"""
    path = effect.get("path")
    if not isinstance(path, list) or not path:
        raise VMMemoryError("memory_detach 的 path 必须是非空段列表")
    parent = core.mem.root
    for key in path[:-1]:
        if not isinstance(parent, (dict, MetaDict)) or key not in parent:
            raise VMMemoryError(f"memory_detach 的路径不存在：{'/'.join(str(x) for x in path)}")
        parent = parent[key]
    last = path[-1]
    if isinstance(parent, (dict, MetaDict)) and last in parent:
        del parent[last]
    elif isinstance(parent, (list, MetaList)) and int(last) < len(parent):
        del parent[int(last)]
    else:
        raise VMMemoryError(f"memory_detach 的路径不存在：{'/'.join(str(x) for x in path)}")


def _effect_edit_metadata(core, effect) -> None:
    op = effect.get("type")
    key = effect.get("key")
    node = core.unwrap(effect["ref"], for_llm=False, space=_space_from_roots(effect.get("space")))
    if op not in ("set", "del"):
        raise VMMemoryError(f"edit_metadata 日志只记录 set/del，得到 {op!r}")
    ctrl = dict(node.get_ctrl() or {})
    if op == "set":
        ctrl[key] = effect.get("value")
    else:
        ctrl.pop(key, None)
    node.set_ctrl(ctrl)


def _effect_device_write(core, effect) -> None:
    """设备写审计：真实执行发生在设备自己身上，重放不访问设备。"""
    return


def _effect_conversation_create(core, effect) -> None:
    payload = effect.get("conversation")
    if not isinstance(payload, dict):
        raise VMMemoryError("conversation_create 缺少 conversation 载荷")
    conv = Conversation.from_snapshot(payload)
    parent_cid = payload.get("parent_cid")
    if parent_cid is not None:
        parent = core.get_conversation(parent_cid)
        if parent is None:
            raise VMMemoryError(f"conversation_create 的父对话 cid={parent_cid} 不存在")
        conv.parent = parent
    core.register(conv, cid=payload["cid"])
    core.note_uid(conv.uid)
    # 日志里创建出来的对话在续跑时同样需要 Python 执行器预热
    core.mark_warmup_needed(conv.cid)


def _effect_conversation_roots(core, effect) -> None:
    """还原一次动态授予根：整体替换对话的非 core 根表（core 自述根保留）。"""
    cid = effect.get("cid")
    conv = core.get_conversation(cid)
    if conv is None:
        print(
            f"[AVM] 日志 conversation_roots 效果：对话 {cid} 不存在（可能已关闭），跳过",
            file=sys.stderr,
        )
        return
    roots = effect.get("roots")
    if not isinstance(roots, dict):
        raise VMMemoryError("conversation_roots 缺少 roots 映射")
    new_roots = core.core_roots(conv)
    for name, segments in roots.items():
        new_roots[name] = tuple(segments)
    conv.caps = conv.caps.copy(roots=new_roots)


def _effect_conversation_groups(core, effect) -> None:
    """还原一次对话组替换（控制面 $MEM.control）。"""
    cid = effect.get("cid")
    conv = core.get_conversation(cid)
    if conv is None:
        print(
            f"[AVM] 日志 conversation_groups 效果：对话 {cid} 不存在（可能已关闭），跳过",
            file=sys.stderr,
        )
        return
    groups = effect.get("groups")
    if not isinstance(groups, list):
        raise VMMemoryError("conversation_groups 缺少 groups 数组")
    conv.caps = conv.caps.copy(groups=tuple(groups))


def _effect_conversation_attrs(core, effect) -> None:
    """还原一次对话自由元数据替换（控制面 $MEM.control）。"""
    cid = effect.get("cid")
    conv = core.get_conversation(cid)
    if conv is None:
        print(
            f"[AVM] 日志 conversation_attrs 效果：对话 {cid} 不存在（可能已关闭），跳过",
            file=sys.stderr,
        )
        return
    attrs = effect.get("attrs")
    if not isinstance(attrs, dict):
        raise VMMemoryError("conversation_attrs 缺少 attrs 对象")
    conv.attrs = dict(attrs)


def _effect_root_registry(core, effect) -> None:
    """还原一次根注册表替换（世界类效果，reboot 也要应用）。"""
    roots = effect.get("roots")
    if not isinstance(roots, dict):
        raise VMMemoryError("root_registry 缺少 roots 映射")
    core.install_security_config({name: tuple(segments) for name, segments in roots.items()})


def _effect_conversation_close(core, effect) -> None:
    cid = effect["cid"]
    conv = core.get_conversation(cid)
    if conv is None:
        return
    if conv.is_sub:
        # 亚对话的 close 后面紧跟 conversation_delete，由删除效果收尾。
        return
    uid = effect.get("uid") or conv.uid
    core.add_finished(cid)
    core.drop_from_schedule(cid)
    core.drop_executor(cid)
    core.remove_conversation(cid)
    core.note_closed_uid(cid, uid)


def _effect_conversation_delete(core, effect) -> None:
    cid = effect["cid"]

    def _delete(target_cid):
        for child in list(core.conversations.values()):
            if child.is_sub and child.parent is not None and child.parent.cid == target_cid:
                _delete(child.cid)
        conv = core.remove_conversation(target_cid)
        if conv is None:
            return
        core.drop_from_schedule(target_cid)
        core.remove_finished(target_cid)
        core.drop_executor(target_cid)
        core.forget_closed_uid(target_cid)

    _delete(cid)


def _effect_delivery(core, effect) -> None:
    cid = effect.get("to_cid")
    target = core.get_conversation(cid)
    if target is None or core.is_finished(cid):
        print(f"[AVM] 日志投递效果：对话 {cid} 不存在或已关闭，跳过", file=sys.stderr)
        return
    for item in effect.get("tool_responses") or []:
        target.user_batch.add_tool_response(item.get("content", ""), item.get("tool_call_id", ""))
    for content in effect.get("user_contents") or []:
        target.user_batch.add_user_content(content)


def _effect_listener_register(core, effect) -> None:
    from ..events.engine import listener_from_snapshot

    data = effect.get("listener")
    if not isinstance(data, dict):
        raise VMMemoryError("listener_register 缺少 listener 载荷")
    listener = listener_from_snapshot(data)
    core.events.listeners.append(listener)
    listener_id = listener.get("listener_id")
    core.events.reserve_listener_id(listener_id)


def _effect_listener_modify(core, effect) -> None:
    from ..events.engine import listener_from_snapshot

    listener_id = effect.get("listener_id")
    replacement = listener_from_snapshot(effect["listener"])
    for index, listener in enumerate(core.events.listeners):
        if listener.get("listener_id") == listener_id:
            core.events.listeners[index] = replacement
            return
    raise VMMemoryError(
        f"listener_modify 的目标监听器 {listener_id} 不存在：日志与镜像/快照不匹配"
    )


def _effect_listener_cancel(core, effect) -> None:
    listener_id = effect.get("listener_id")
    core.events.listeners = [
        listener for listener in core.events.listeners
        if listener.get("listener_id") != listener_id
    ]


def _effect_listener_cancel_all(core, effect) -> None:
    owner_cid = effect.get("owner_cid")
    core.events.listeners = [
        listener for listener in core.events.listeners
        if listener.get("owner_cid") != owner_cid
    ]


def _effect_device_mount(core, effect) -> None:
    from ..image import mount_device_entry

    mount = effect.get("mount")
    spec = effect.get("spec")
    if not isinstance(spec, dict):
        raise VMMemoryError("device_mount 缺少 spec 载荷")
    sha256 = spec.get("sha256")
    if not isinstance(sha256, str) or not sha256:
        raise VMMemoryError(
            f"device_mount {mount!r} 的记录缺少 sha256：当前日志格式必须记录设备内容哈希，"
            "重放不重新计算"
        )
    dev = {
        "path": mount,
        "file": spec.get("path"),
        "class": spec.get("class"),
        "args": spec.get("args") or {},
        "id": spec.get("id"),
        "sha256": sha256,
    }
    mount_device_entry(core, dev, base=None)
    # 来源表以日志记录为准（重放时重新解析的路径可能与记录形态不同）。
    core.device_specs[mount] = dict(spec)


def _effect_device_unmount(core, effect) -> None:
    core.unmount_device(effect.get("mount"))


def _effect_module_register(core, effect) -> None:
    """重放运行期模块注册；模块已在目录里（快照/init 已注册）时幂等跳过。"""
    from ..modules import MODULE_CATALOG

    spec = effect.get("spec")
    if not isinstance(spec, dict):
        raise VMMemoryError("module_register 缺少 spec 载荷")
    name = spec.get("name")
    if not isinstance(name, str) or not name:
        raise VMMemoryError("module_register 的 spec 缺少模块名")
    if name in MODULE_CATALOG:
        return
    core.register_module(
        name,
        source_kind=spec.get("source_kind"),
        source=spec.get("source"),
        export_names=tuple(spec.get("exports") or ()),
        note=spec.get("note") or "",
        journal=False,
    )


_EFFECTS = {
    "memory_set": _effect_memory_set,
    "memory_make": _effect_memory_make,
    "memory_delete": _effect_memory_delete,
    "memory_attach": _effect_memory_attach,
    "memory_detach": _effect_memory_detach,
    "edit_metadata": _effect_edit_metadata,
    "device_write": _effect_device_write,
    "conversation_create": _effect_conversation_create,
    "conversation_roots": _effect_conversation_roots,
    "conversation_groups": _effect_conversation_groups,
    "conversation_attrs": _effect_conversation_attrs,
    "root_registry": _effect_root_registry,
    "conversation_close": _effect_conversation_close,
    "conversation_delete": _effect_conversation_delete,
    "delivery": _effect_delivery,
    "listener_register": _effect_listener_register,
    "listener_modify": _effect_listener_modify,
    "listener_cancel": _effect_listener_cancel,
    "listener_cancel_all": _effect_listener_cancel_all,
    "device_mount": _effect_device_mount,
    "device_unmount": _effect_device_unmount,
    "module_register": _effect_module_register,
}

# 世界类效果 vs 对话态效果：reboot 只用世界类效果重建世界（对话/监听器/调度全部丢弃）。
# 分类是显式白名单：新增效果必须在这里归类，下面的一致性断言会拦住漏项。
WORLD_EFFECTS = frozenset({
    "memory_set", "memory_make", "memory_delete", "memory_attach",
    "memory_detach", "edit_metadata", "device_mount", "device_unmount",
    "module_register", "root_registry",
})
CONVERSATION_EFFECTS = frozenset({
    "device_write",           # 设备写审计：只记录，重放不访问设备
    "conversation_create", "conversation_roots", "conversation_groups",
    "conversation_attrs", "conversation_close", "conversation_delete",
    "delivery",
    "listener_register", "listener_modify", "listener_cancel",
    "listener_cancel_all",
})
if set(_EFFECTS) != (WORLD_EFFECTS | CONVERSATION_EFFECTS):  # pragma: no cover - 开发期自检
    raise RuntimeError(
        "效果分类表与 _EFFECTS 不一致："
        f"{sorted(set(_EFFECTS) ^ (WORLD_EFFECTS | CONVERSATION_EFFECTS))}"
    )


def is_world_effect(kind: str) -> bool:
    """效果种类是否属于世界类（reboot 的世界来源过滤用）。"""
    return kind in WORLD_EFFECTS


def world_effects_of(record: dict) -> List[dict]:
    """取一条回合记录里的世界类效果（保持记录内顺序）。"""
    changes = record.get("changes")
    if not isinstance(changes, list):
        return []
    out = []
    for change in changes:
        if not isinstance(change, dict) or change.get("kind") != "effect":
            continue
        effect = change.get("effect")
        if isinstance(effect, dict) and is_world_effect(effect.get("kind")):
            out.append(effect)
    return out


def apply_world_record(core, record: dict) -> int:
    """reboot 重放：只应用一条记录里的世界类效果，返回应用条数。

    消息、待发批次、调度增量与对话态效果全部跳过（对话/监听器/调度已丢弃）。
    与 `apply` 一样不调模型、不派发事件、不访问设备；形状非法抛 JournalError。
    """
    if not isinstance(record, dict):
        raise JournalError("日志记录必须是对象")
    seq = record.get("seq")
    if record.get("v") != JOURNAL_RECORD_VERSION:
        raise JournalError(_version_error(seq, record.get("v")))
    effects = world_effects_of(record)
    with core.replaying():
        for effect in effects:
            _apply_effect(core, effect, seq)
    return len(effects)
