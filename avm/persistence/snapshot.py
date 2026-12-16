"""重启快照：持久运行的加速缓存。

日志是持久化依据，快照是它的缓存。快照记录"某一安全点上的状态"，日志记录之后
提交的回合；恢复顺序是：装载镜像（跳过 init）→ 恢复快照 → 按 `journal_to` 重放
seq 之后的日志。快照缺失或损坏时没有可恢复的对话状态：启动模式必须选 `reset`
（`auto` 在快照不可读时自动等价 `reset`）。

快照格式由 `format` + `version` 显式版本化（当前 `version=5`）；`generation`
必须存在且为正整数。旧版本快照不读取也不迁移，`SnapshotError` 提示用 `reset`
重建世界。

快照形状与内核转储（诊断用）同源但目标不同：

- 转储会截断、只作诊断；快照不截断，用于加速重启。
- 转储只有 mount/type/id 的设备表；快照还带 `device_specs`（设备来源表），
  否则运行期热装的设备重启后无法复原。
- 快照带 `seq`（已提交的日志位置），恢复时用来定位日志尾部。

承诺的边界（见 docs/runtime.md 的「持久运行」）：`$MEM` 与对话历史/身份/待发批次
是硬承诺；监听器、调度、设备实例是重建结果；设备内部状态、未提交回合的副作用、
宿主特权操作不在承诺内；Python 对话的跨轮状态必须落在 `$MEM`。
"""

import json
import os
import time

from ..events.engine import listener_from_snapshot, listener_to_snapshot
from .journal import apply_scheduler, scheduler_to_snapshot
from ..modules import (
    MODULE_CATALOG, SecurityError as ModuleSecurityError,
    register_module_from_source, registered_module_descriptors,
)
from ..exceptions import IllegalOperationError, VMMemoryError
from ..memory.tree import Memory
from ..types import MetaDict

SNAPSHOT_FORMAT = "avm.snapshot"
SNAPSHOT_VERSION = 5


class SnapshotError(ValueError):
    """快照格式错误或与当前镜像/设备文件不匹配：面向运行者，应修复而不是吞掉。"""


# ----------------------------------------------------------------------
# 生成 / 读写
# ----------------------------------------------------------------------

def snapshot(core) -> dict:
    """把当前 Core 拍成重启快照（JSON 安全）。

    安全点约束：只在没有半截回合的位置调用（宿主退出路径、测试）。快照的 seq 取
    `_journal_seq`——已提交的日志位置，不是日志文件长度：文件里可能存在尚未重放
    的尾部记录，它们不属于当前状态。`generation` 记录快照所处的日志代际：
    resume 续代际，reboot/reset 归档当前代际日志后开新代际。
    """
    scheduler = scheduler_to_snapshot(core)
    # 宿主侧对话（面板，负 cid）不写进快照：新宿主启动时自己重建一条。调度项里
    # 留着它们只会让恢复侧 apply_scheduler 当成"引用不存在的对话"丢弃并告警；
    # 生成侧和恢复侧保持同一口径——快照不含宿主对话，也不含指向它们的调度项。
    if scheduler["active"] is not None and scheduler["active"] < 0:
        scheduler["active"] = None
    for key in ("ready", "dormant", "finished"):
        scheduler[key] = [cid for cid in scheduler[key] if cid >= 0]
    return {
        "format": SNAPSHOT_FORMAT,
        "version": SNAPSHOT_VERSION,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seq": int(getattr(core, "journal_seq", 0) or 0),
        "generation": int(getattr(core, "journal_generation", 1) or 1),
        "image": os.path.join(core.image_dir or "", core.image_name or "") or None,
        "host_flags": dict(core.host_flags or {}),
        "para_ref": core.para_ref,
        "note": "重启快照（加速缓存）；memory 段与 persist_to 同格式",
        "scheduler": scheduler,
        "next_cid": core.next_cid,
        "next_uid": core.next_uid,
        "memory": core.mem.to_image_dict(),
        "security": {
            "roots": {name: list(target) for name, target in core.root_registry.items()},
        },
        "conversations": [
            core.get_conversation(cid).to_snapshot()
            for cid in sorted(core.conversations) if cid >= 0
        ],
        "listeners": [listener_to_snapshot(listener) for listener in core.events.listeners],
        "devices": [
            {"mount": mount, "type": type(device).__name__,
             "id": getattr(device, "device_id", None)}
            for mount, device in list(core.mem.devices.items())
        ],
        "device_specs": {
            mount: dict(spec) for mount, spec in core.device_specs.items()
        },
        "module_specs": registered_module_descriptors(),
        "interrupts": {"last_dispatch": list(core.interrupts.last_dispatch)},
    }


def write_atomic(path: str, doc: dict) -> str:
    """原子写快照：同目录临时文件 + os.replace（半截快照不会覆盖已有快照）。"""
    if not isinstance(path, str) or not path:
        raise SnapshotError("快照路径必须是非空字符串")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def read_snapshot(path: str) -> dict:
    """读快照并校验格式与版本；格式不对抛 SnapshotError。"""
    if not isinstance(path, str) or not path:
        raise SnapshotError("快照路径必须是非空字符串")
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise SnapshotError(f"快照不存在或不可读：{path}: {e}") from e
    except ValueError as e:
        raise SnapshotError(f"快照不是合法 JSON：{path}: {e}") from e
    if not isinstance(doc, dict):
        raise SnapshotError(f"快照根节点必须是对象：{path}")
    if doc.get("format") != SNAPSHOT_FORMAT:
        raise SnapshotError(
            f"不是 AVM 重启快照（format={doc.get('format')!r}）：{path}"
            "——单对话检查点请用 --checkpoint-in / restore_conversation"
        )
    version = doc.get("version")
    if version != SNAPSHOT_VERSION:
        raise SnapshotError(
            f"不支持的快照版本 {version}（当前支持 {SNAPSHOT_VERSION}）：{path}"
            "——旧版本快照不再支持，请用 reset 重建世界"
        )
    _validate_generation(doc, path)
    for key in ("scheduler", "memory", "conversations", "device_specs"):
        if key not in doc:
            raise SnapshotError(f"快照缺少 {key} 段：{path}")
    return doc


# ----------------------------------------------------------------------
# 恢复
# ----------------------------------------------------------------------

def restore(core, doc: dict) -> None:
    """把快照恢复到 Core（重启恢复：调度、对话、内存、监听器、设备表、安全配置）。

    顺序有依赖：先换内存树（其中含设备挂载点的链接节点），再按 `device_specs`
    重建设备并重新物化挂载点；最后恢复对话/监听器/调度。
    """
    doc = _validate_doc(doc)
    _rebuild_memory_and_devices(core, doc)
    # 旧快照可能没有后加的宿主内建设备（device_specs 里没有）：补齐，保证恢复后可用。
    core.install_host_devices()
    _rebuild_modules(core, doc)
    host_children = _rebuild_conversations(core, doc)
    _rebuild_listeners(core, doc)
    _restore_security_and_pointer(core, doc)
    core.journal_generation = _generation_of(doc)
    apply_scheduler(core, doc.get("scheduler"), source="重启快照")
    # 宿主侧保留对话（面板，负 cid）不写进快照：有子对话以它为父时，在调度状态
    # 恢复完之后补建它并把子对话挂回去；没有这种子对话就不建（与冷启动一致）。
    _reattach_host_children(core, host_children)
    # -1 面板对话是完整权限：目录恢复后按当前目录刷新它的导入白名单（不存在则无操作）。
    core.refresh_panel_caps()
    core.restore_journal_seq(doc.get("seq", 0))
    core.refresh_journal_batch()
    core.check_invariants()


def restore_world(core, doc: dict) -> None:
    """reboot 的世界段恢复：内存/设备来源表/安全配置/para/next_cid，不碰对话态。

    对话、监听器、调度全部丢弃（init 稍后重跑）；日志尾部里的世界类效果由
    `avm.persistence.boot` 在这之后重放。`_next_cid` 取快照记录，保证重启后 cid 继续增长。
    """
    doc = _validate_doc(doc)
    _rebuild_memory_and_devices(core, doc)
    core.install_host_devices()
    _rebuild_modules(core, doc)
    _restore_security_and_pointer(core, doc)
    core.journal_generation = _generation_of(doc)
    core.restore_journal_seq(doc.get("seq", 0))


def _generation_of(doc: dict) -> int:
    """快照记录的日志代际（`_validate_doc` 已校验存在且为正整数）。"""
    return doc["generation"]


def _validate_generation(doc: dict, where: str) -> None:
    generation = doc.get("generation")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
        raise SnapshotError(
            f"快照缺少合法的 generation 字段（应为正整数）：{where}"
            "——旧版本快照不再支持，请用 reset 重建世界"
        )


def _validate_doc(doc: dict) -> dict:
    if not isinstance(doc, dict):
        raise SnapshotError("快照必须是对象")
    if doc.get("format") != SNAPSHOT_FORMAT or doc.get("version") != SNAPSHOT_VERSION:
        raise SnapshotError(
            f"不是可恢复的重启快照（format/version 不对）："
            f"{doc.get('format')!r}/{doc.get('version')!r}"
            "——旧版本快照不再支持，请用 reset 重建世界"
        )
    _validate_generation(doc, "快照")
    return doc


def _rebuild_memory_and_devices(core, doc: dict) -> None:
    from ..image import mount_device_entry

    old_devices = dict(core.mem.devices)
    specs = doc.get("device_specs") or {}
    # 设备表与来源表按快照重建：镜像已挂载的镜像设备也重新实例化（设备状态不序列化）
    core.mem.clear_devices()
    core.device_specs = {}
    memory_doc = doc.get("memory")
    if not isinstance(memory_doc, dict):
        raise SnapshotError("快照 memory 段必须是对象")
    core.mem.replace_root(Memory.deserialize_node(memory_doc))
    if not isinstance(core.mem.root, MetaDict):
        raise SnapshotError("快照 memory 段的根必须是 dict 节点")
    for mount, spec in specs.items():
        if not isinstance(spec, dict):
            raise SnapshotError(f"device_specs.{mount} 必须是对象")
        if spec.get("builtin"):
            device = old_devices.get(mount)
            if device is None:
                raise SnapshotError(f"内建设备 {mount} 不在当前内核里，无法恢复")
            device.mount_path = mount
            core.mem.mount(mount, device)
            device.attach_core(core)
            core.device_specs[mount] = dict(spec)
            continue
        file_path = spec.get("path")
        if not isinstance(file_path, str) or not os.path.isfile(file_path):
            raise SnapshotError(
                f"设备 {mount} 的文件不存在：{file_path!r}——快照依赖设备文件留在原路径，"
                "恢复前请把设备文件放回"
            )
        recorded_sha256 = spec.get("sha256")
        if not isinstance(recorded_sha256, str) or not recorded_sha256:
            # 恢复只信任快照记录的内容哈希；缺失说明快照不完整，拒绝而不是按当前文件补记。
            raise SnapshotError(
                f"设备 {mount} 的快照记录缺少 sha256："
                "拒绝恢复，请重新审批并装载该设备后再保存快照"
            )
        try:
            mount_device_entry(core, {
                "path": mount,
                "file": file_path,
                "class": spec.get("class"),
                "args": spec.get("args") or {},
                "id": spec.get("id"),
                # 恢复只带记录哈希；快照里的 approved_sha256 是历史审批事实，
                # 不参与本次核对。
                "sha256": recorded_sha256,
            }, base=None)
        except ValueError as e:  # ImageError：报错里已有设备名、路径与期望/实际哈希
            raise SnapshotError(f"设备 {mount} 恢复失败：{e}") from e
        # 来源表以快照记录为准（挂载路径可能被规范化，比较/重启要求逐字段一致）
        core.device_specs[mount] = dict(spec)
    # 设备挂载点重新物化（mount 已建链接；这里兜底快照树里没带的挂载点）
    for mount in list(core.mem.devices):
        node = core.mem.root
        for segment in mount.split(".")[:-1]:
            if not isinstance(node, (dict, MetaDict)):
                break
            node = node.get(segment)
        if isinstance(node, (dict, MetaDict)) and mount.split(".")[-1] not in node:
            core.mem.plant_mount_link(
                mount, getattr(core.mem.devices[mount], "device_id", None) or mount,
                type(core.mem.devices[mount]).__name__,
            )


def _rebuild_modules(core, doc: dict) -> None:
    """恢复运行期注册的模块：按快照里的描述重新加载宿主文件/模块。

    快照生成时还没有运行期模块（旧快照）→ `module_specs` 缺失，跳过。
    文件缺失/导出名不再存在时拒绝恢复（与设备恢复同样严格，避免半恢复状态）。
    """
    specs = doc.get("module_specs") or {}
    if not isinstance(specs, dict):
        raise SnapshotError("快照 module_specs 必须是对象")
    for name, spec in specs.items():
        if not isinstance(spec, dict):
            raise SnapshotError(f"module_specs.{name} 必须是对象")
        if name in MODULE_CATALOG:
            continue
        try:
            register_module_from_source(
                name,
                spec.get("source_kind"),
                spec.get("source"),
                tuple(spec.get("exports") or ()),
                spec.get("note") or "",
            )
        except (ModuleSecurityError, OSError, ValueError, TypeError) as e:
            raise SnapshotError(f"模块 {name} 恢复失败：{e}") from e
    core.refresh_panel_caps()


def _rebuild_conversations(core, doc: dict) -> list:
    """重建快照里的对话并接父链接。

    返回父对话是宿主保留对话（负 cid，如面板 cid=-1）的子对话列表：宿主对话不写进
    快照（见 `snapshot()`），它们的子对话不能按"父对话缺失"处理，要等调度状态恢复
    完再挂到重建出的宿主对话上（见 `_reattach_host_children`）。普通父对话缺失仍是
    快照损坏，报 `SnapshotError`。
    """
    from ..types import Conversation, PANEL_CID

    core.clear_conversations()
    core.restore_schedule(None, [], [])
    core.restore_finished(set())
    core.clear_executors()
    briefs = doc.get("conversations") or []
    if not isinstance(briefs, list):
        raise SnapshotError("快照 conversations 段必须是数组")
    for brief in briefs:
        if not isinstance(brief, dict) or not isinstance(brief.get("cid"), int):
            raise SnapshotError(f"快照里的对话条目形状不合法：{brief!r}")
        if brief["cid"] in core.conversations:
            raise SnapshotError(f"快照里对话 cid 重复：{brief['cid']}")
        try:
            conv = Conversation.from_snapshot(brief)
        except (TypeError, ValueError) as e:
            raise SnapshotError(f"快照里对话 cid={brief['cid']} 的记录不合法：{e}") from e
        try:
            core.register(conv, cid=brief["cid"])
        except (IllegalOperationError, VMMemoryError) as e:
            raise SnapshotError(
                f"快照里对话 cid={brief['cid']} 的归属路径或成员名不合法：{e}"
            ) from e
        core.mark_warmup_needed(conv.cid)  # 恢复出来的对话：Python 执行器首次创建时预热
    host_children = []
    for brief in briefs:
        parent_cid = brief.get("parent_cid")
        if parent_cid is None:
            continue
        conv = core.get_conversation(brief["cid"])
        if parent_cid == PANEL_CID:
            host_children.append(conv)
            continue
        parent = core.get_conversation(parent_cid)
        if parent is None:
            raise SnapshotError(
                f"对话 {brief['cid']} 的父对话 cid={parent_cid} 不在快照里"
            )
        conv.parent = parent
    return host_children


def _reattach_host_children(core, children: list) -> None:
    """把父对话是宿主保留对话（负 cid）的子对话挂回重建出的父对话。

    `Core.ensure_operator_conversation()` 是宿主保留对话的唯一建入口（日志重放补建、
    控制台绑定都走它）；这里提前 ensure 一次，之后控制台绑定拿到的就是同一个对象。
    """
    if not children:
        return
    parent = core.ensure_operator_conversation()
    for conv in children:
        conv.parent = parent


def _rebuild_listeners(core, doc: dict) -> None:
    listeners = doc.get("listeners") or []
    if not isinstance(listeners, list):
        raise SnapshotError("快照 listeners 段必须是数组")
    core.events.listeners = []
    core.events.reset_listener_ids()
    core.events.reset_event_ids()
    for data in listeners:
        try:
            listener = listener_from_snapshot(data)
        except (TypeError, ValueError) as e:
            raise SnapshotError(f"快照里的监听器记录不合法：{e}") from e
        core.events.listeners.append(listener)
        listener_id = listener.get("listener_id")
        core.events.reserve_listener_id(listener_id)


def _restore_security_and_pointer(core, doc: dict) -> None:
    security = doc.get("security") or {}
    roots = security.get("roots") or {}
    core.root_registry = {
        name: tuple(segments) for name, segments in roots.items()
    }
    para_ref = doc.get("para_ref")
    if isinstance(para_ref, str) and para_ref:
        core.para_ref = para_ref
    next_cid = doc.get("next_cid")
    if not isinstance(next_cid, int):
        next_cid = (max(core.conversations) + 1) if core.conversations else 0
    core.restore_next_cid(next_cid)
    next_uid = doc.get("next_uid")
    if isinstance(next_uid, int) and next_uid >= 1:
        core.restore_next_uid(next_uid)
