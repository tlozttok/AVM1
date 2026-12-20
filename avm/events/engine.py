"""事件系统对外门面：仅导出运行时与事件类型。"""

from .contracts import EVENT_TYPES
from .handlers import HandlerError as EventHandlerError
from .runtime import EventSystem

__all__ = ["EVENT_TYPES", "EventSystem", "EventHandlerError"]
