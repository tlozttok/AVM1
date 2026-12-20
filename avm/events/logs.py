"""处理器行为日志：按处理器实例保存最近若干次调用事实，不序列化。"""

from collections import deque

LOG_CAPACITY = 50
MAX_QUERY = 50


class BehaviorLogs:
    def __init__(self, capacity: int = LOG_CAPACITY):
        self._capacity = int(capacity)
        self._entries = {}

    def record(self, processor_ref: str, entry: dict) -> dict:
        seq = (self._entries.get(processor_ref) or {}).get("seq", 0) + 1
        item = {"seq": seq}
        item.update(entry)
        bucket = self._entries.setdefault(processor_ref, {"seq": 0, "entries": deque(maxlen=self._capacity)})
        bucket["seq"] = seq
        bucket["entries"].append(item)
        return dict(item)

    def query(self, processor_ref: str, limit: int = 0) -> list:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            return []
        limit = min(limit, MAX_QUERY)
        bucket = self._entries.get(processor_ref)
        if bucket is None:
            return []
        return [dict(x) for x in list(bucket["entries"])[-limit:]]

    def clear(self, processor_ref: str) -> None:
        self._entries.pop(processor_ref, None)

    def clear_many(self, processor_refs) -> None:
        for ref in processor_refs:
            self._entries.pop(ref, None)

    def refs(self) -> list:
        return list(self._entries)
