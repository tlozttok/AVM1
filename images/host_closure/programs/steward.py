def open_desk(stage):
    brief = yield from memory_read("$MEM.brief")
    if stage == "one":
        brief += (yield from memory_read("$MEM.extra"))
    yield from write("desk.content", brief)
    check((yield from create_cmd(system_ref="$MEM.desk", para_ref="$MEM.model",
                                 member_name="desk")), "Success created: desk")


def assign(stage):
    yield from write("form", "")
    yield from write("state.phase", stage)
    yield from send("desk", (yield from memory_read("$MEM.jobs." + stage)))


def handle(cmd):
    stage = yield from memory_read("$MEM.state.phase")
    try:
        if stage == "boot" and cmd == "start":
            for op in ("memory_write", "memory_make"):
                check((yield from listen_event(action="final", op=op, handler_ref="$MEM.guard")),
                      "最终处理器已更新")
            if (yield from memory_read("$MEM.state.loader")) == "yes":
                check((yield from create_cmd(system_ref="$MEM.loader", para_ref="$MEM.command",
                                             member_name="loader")), "Success created: loader")
            members = json.loads((yield from memory_read("$MEM.spaces")))["members"]
            for member in members:
                target = member["path"]
                check((yield from listen_event(action="final", op="send_instruction", target=target,
                                                handler_ref="$MEM.guard", params={"target": target})),
                      "最终处理器已更新")
            first = yield from memory_read("$MEM.state.first")
            for name in json.loads((yield from memory_read("$MEM.state.active"))):
                yield from load(name)
            yield from open_desk(first)
            yield from assign(first)
        elif cmd == "yield from idle()" and stage in ("one", "two", "three"):
            yield from write("archive." + stage, (yield from memory_read("$MEM.form")))
            if stage == "one":
                yield from assign("two")
            else:
                yield from close("desk")
                if stage == "three" or (yield from memory_read("$MEM.state.keep")) != "yes":
                    for name in json.loads((yield from memory_read("$MEM.board"))):
                        yield from close(name)
                    yield from write("board", "[]")
                if stage == "two":
                    yield from open_desk("three")
                    yield from assign("three")
                else:
                    yield from write("state.phase", "done")
                    yield from write("sys.power.state", "off")
    except Exception as err:
        yield from memory_write("$MEM.state.fault", str(err)[:400])
        yield from memory_write("$MEM.sys.power.state", "off")
    return "ok"
