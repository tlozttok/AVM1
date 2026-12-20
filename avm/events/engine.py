"""事件系统门面：对外只导出 EventSystem、操作类型和处理器错误。

具体实现分布在 schema/tree/relations/handlers/runtime；旧可变监听链和
event phase/priority/condition 不再存在。
"""

from .contracts import EVENT_TYPES, KERNEL_TIER, NORMAL_TIER, LISTENER_TIERS, MAX_ANCESTORS_DEPTH, actor_cid
from .handlers import HandlerError as EventHandlerError
from .runtime import EventSystem

__all__ = ["EVENT_TYPES", "EventSystem", "EventHandlerError", "KERNEL_TIER", "NORMAL_TIER", "LISTENER_TIERS", "MAX_ANCESTORS_DEPTH", "actor_cid"]
