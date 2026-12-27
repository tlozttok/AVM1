"""No user writes to the program roster. Only the desk can ask for loading."""


def handle(view):
    who = view["source"]
    if who["mode"] == "kernel":
        return {}
    if view["op"] == "send_instruction":
        if view["params"]["target"] == "loader" and who["path"] == "desk":
            return {}
    else:
        ref = view["facts"]["ref"]
        if ref == "$work" or ref.startswith("$work."):
            return {}
        if ref == "$form" and who["path"] == "desk" and view["op"] == "memory_write":
            return {}
    return {"decision": "reject", "reason": "无权操作此目标"}
