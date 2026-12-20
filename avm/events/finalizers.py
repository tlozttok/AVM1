"""每事件流唯一最终处理器槽位；未配置即 original。"""

import copy

from . import contracts, schema


def slot_key(stage: str, op: str, target_uid=None):
    if stage not in schema.STAGES:
        raise ValueError(f"事件阶段不合法：{stage!r}")
    if op not in schema.OPERATIONS:
        raise ValueError(f"事件操作不合法：{op!r}")
    if op == "send_instruction":
        if not isinstance(target_uid, str) or not target_uid:
            raise ValueError("send_instruction 最终处理器需要收件人")
        return (stage, op, target_uid)
    if target_uid is not None:
        raise ValueError("只有 send_instruction 按收件人区分最终处理器")
    return (stage, op, None)


class FinalizerTable:
    def __init__(self):
        # key -> 槽位记录（handler 快照 + params + slot_id）
        self.slots = {}
        self.next_slot_id = 1

    def find(self, stage: str, op: str, target_uid=None):
        try:
            key = slot_key(stage, op, target_uid)
        except ValueError:
            return None
        entry = self.slots.get(key)
        return copy.deepcopy(entry) if entry is not None else None

    def ref_for(self, key):
        entry = self.slots.get(key)
        return f"final:{entry['slot_id']}" if entry is not None else None

    def by_ref(self, ref: str):
        if not isinstance(ref, str) or not ref.startswith("final:"):
            return None, None
        try:
            slot_id = int(ref.split(":", 1)[1])
        except ValueError:
            return None, None
        for key, entry in self.slots.items():
            if entry.get("slot_id") == slot_id:
                return key, copy.deepcopy(entry)
        return None, None

    def set_slot(self, key, snapshot_record: dict, params):
        if not isinstance(key, tuple) or len(key) != 3:
            raise ValueError("最终处理器槽位键不合法")
        stage, op, target_uid = key
        slot_key(stage, op, target_uid)  # 校验
        if not isinstance(snapshot_record, dict):
            raise ValueError("处理器快照不合法")
        existing = self.slots.get(key)
        slot_id = existing["slot_id"] if existing is not None else self.next_slot_id
        if existing is None:
            self.next_slot_id += 1
        entry = {
            "slot_id": slot_id,
            "handler_ref": snapshot_record.get("handler_ref"),
            "handler_code": snapshot_record.get("handler_code"),
            "imports": list(snapshot_record.get("imports") or []),
            "params": copy.deepcopy(params or {}),
        }
        self.slots[key] = entry
        return copy.deepcopy(entry)

    def clear_slot(self, key):
        return self.slots.pop(key, None)

    def remove_target(self, target_uid: str):
        keys = [k for k in self.slots if k[2] == target_uid]
        for key in keys:
            self.slots.pop(key, None)
        return keys

    def clear_all(self):
        self.slots.clear()
        self.next_slot_id = 1

    def clone(self):
        return copy.deepcopy(self)

    def items(self):
        return [(key, copy.deepcopy(entry)) for key, entry in self.slots.items()]

    def serialize(self):
        slots = []
        for key, entry in self.slots.items():
            slots.append({
                "key": list(key),
                "entry": copy.deepcopy(entry),
            })
        return {"version": 1, "next_slot_id": self.next_slot_id, "slots": slots}

    def load(self, data):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("最终处理器配置版本不受支持")
        slots = data.get("slots")
        next_id = data.get("next_slot_id", 1)
        if not isinstance(slots, list):
            raise ValueError("最终处理器 slots 必须是数组")
        if not isinstance(next_id, int) or isinstance(next_id, bool) or next_id < 1:
            raise ValueError("最终处理器 next_slot_id 不合法")
        out = {}
        seen_ids = set()
        for item in slots:
            if not isinstance(item, dict):
                raise ValueError("最终处理器槽位记录不合法")
            raw_key = item.get("key")
            entry = item.get("entry")
            if (not isinstance(raw_key, list) or len(raw_key) != 3
                    or not all(isinstance(x, str) or x is None for x in raw_key)):
                raise ValueError("最终处理器槽位键不合法")
            stage, op, target_uid = raw_key
            key = slot_key(stage, op, target_uid)
            if key in out:
                raise ValueError("最终处理器槽位重复")
            if not isinstance(entry, dict):
                raise ValueError("最终处理器槽位内容不合法")
            slot_id = entry.get("slot_id")
            if (not isinstance(slot_id, int) or isinstance(slot_id, bool)
                    or slot_id < 1 or slot_id in seen_ids):
                raise ValueError("最终处理器 slot_id 不合法")
            seen_ids.add(slot_id)
            if (not isinstance(entry.get("handler_ref"), str)
                    or not isinstance(entry.get("handler_code"), str)
                    or not isinstance(entry.get("imports"), list)
                    or not isinstance(entry.get("params"), dict)):
                raise ValueError("最终处理器快照不合法")
            out[key] = copy.deepcopy(entry)
        self.slots = out
        self.next_slot_id = max(next_id, 1 + max(seen_ids, default=0))
