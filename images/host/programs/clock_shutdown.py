"""先结束时钟，再由母板监督程序判断普通应用是否收尾。"""

_base_shutdown = shutdown


def shutdown():
    members = json.loads((yield from memory_read("$MEM.spaces")))["members"]
    for item in members:
        if (item["path"] in ("clock_a", "clock_b") and item["name"] == item["path"]
                and item["para_ref"] == "$MEM.sys.para.clock"):
            yield from close_conversation(item["path"])
    yield from _base_shutdown()
