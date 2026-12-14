"""事件层的最小契约：事件类型、监听器层级、载荷深度与发起者取值。

条件匹配与事件分发共享这些定义，目标探针也能使用常量而无需导入分发模块。

改这里的值等于改所有监听器的默认行为，别顺手调。
"""

EVENT_TYPES = [
    "memory_read",
    "memory_write",
    "memory_make",
    "memory_delete",
    "edit_metadata",
    "send_instruction",
    "create_cmd",
    "create_sub",
    "close_conversation",
    "listen_event",
]

NORMAL_TIER = "normal"
KERNEL_TIER = "kernel"
LISTENER_TIERS = (NORMAL_TIER, KERNEL_TIER)

# normal 载荷祖先链的深度上限（只保留最近 MAX_ANCESTORS_DEPTH 个祖先）
MAX_ANCESTORS_DEPTH = 32


def actor_cid(event: dict) -> int | None:
    """请求取发起者，事实取执行者。0 也是有效的对话编号。"""
    source = event.get("source") or {}
    for cid in (source.get("initiator_cid"), (event.get("payload") or {}).get("actor_cid")):
        if isinstance(cid, int):
            return cid
    return None
