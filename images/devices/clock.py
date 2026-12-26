"""只读宿主 UTC 时间。没有定时、等待或调度作用。"""

from datetime import datetime, timezone

from avm.exceptions import VMMemoryError
from avm.memory_device import MemoryDevice


class SystemClockDevice(MemoryDevice):
    def pretend_as_type(self):
        return "dict"

    def to_llm_string(self):
        return "只读系统时钟。读 .utc 取得宿主当前 UTC 时间（毫秒，Z）。"

    def resolve_path(self, path):
        if path != ["utc"]:
            raise VMMemoryError("系统时钟只支持 .utc")
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def write_path(self, path, value, context):
        raise VMMemoryError("系统时钟只读")
