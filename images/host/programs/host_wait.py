"""每个内核态检查程序对应一个同名观察分支。登记由有权接入结果树的调用者完成。"""


def handle(cmd):
    if cmd != "check":
        return "等待时钟通知 check"
    name = yield from memory_read("$whoami.identity")
    if not re.fullmatch(r"wait_[a-zA-Z0-9_]+", name):
        return "请在根空间使用 wait_ 开头的独立成员名"
    raw = yield from listen_event(action="query", ref="send_instruction.result." + name)
    if raw.startswith(("Error:", "Illegal:")):
        return raw
    node = json.loads(raw)["node"]
    if node.get("notify") != name or node.get("handler_ref") != "$MEM.sys.handlers.on_tick":
        return "观察分支不匹配"
    args = node["params"]
    handle_ref = args.get("handle", "")
    target = args.get("target")
    request = args.get("id")
    if (not isinstance(handle_ref, str) or not re.fullmatch(r"result\.[A-Za-z0-9_-]+", handle_ref)
            or not isinstance(target, str) or not target or not isinstance(request, str) or not request):
        state = "invalid_watch"
    else:
        state = yield from memory_read("$MEM.devices.host." + handle_ref + ".status")
        if state == "pending":
            return ""
        if state not in ("ready", "failed"):
            state = "unknown_result" if "unknown_result" in state else "read_error"

    removed = yield from listen_event(action="apply", changes=[{"op": "remove", "ref": node["ref"]}])
    if removed != "事件树已更新":
        return "未撤下观察分支 " + str(removed)
    if state == "invalid_watch":
        return "invalid_watch"
    notice = json.dumps({"id": request, "handle": handle_ref, "status": state})
    receipt = yield from send_instruction(target, notice)
    if receipt != "已投递到 " + target:
        return "未送达 " + notice + " " + str(receipt)
    yield from close_conversation(name)
