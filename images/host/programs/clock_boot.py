"""由镜像生成器追加到 init 和 resume。面板继续不走这里。"""


def start_clock():
    # 正常关机撤销两个对话。恢复异常退出的镜像时，保留尚未消费的去程或回程。
    members = json.loads((yield from memory_read("$MEM.spaces")))["members"]
    paths = {item["path"]: item for item in members}
    pending = []
    for name in ("clock_a", "clock_b"):
        if name in paths:
            row = paths[name]
            if row["para_ref"] != "$MEM.sys.para.clock" or row["name"] != name:
                return "时钟路径被占用 " + name
            raw = yield from memory_read("$MEM.conversations." + name + ".batch")
            pending.extend(json.loads(raw)["user_contents"])
        else:
            created = yield from create_cmd(
                system_ref="$MEM.sys.programs." + name,
                para_ref="$MEM.sys.para.clock", member_name=name,
            )
            if created != "Success created: " + name:
                return "时钟创建失败 " + str(created)

    starter = yield from memory_read("$whoami.identity")
    for target, peer in (("clock_a", "clock_b"), ("clock_b", "clock_a")):
        installed = yield from listen_event(
            action="final", op="send_instruction", target=target,
            handler_ref="$MEM.sys.handlers.clock_gate", params={"peer": peer, "starter": starter},
        )
        if installed != "最终处理器已更新":
            return "时钟收件策略失败 " + str(installed)
    if pending:
        return "保留在途节拍"
    return (yield from send_instruction("clock_a", "start"))


def boot_clock():
    result = yield from start_clock()
    yield from memory_write("$MEM.outputs.out", "clock: " + str(result))
