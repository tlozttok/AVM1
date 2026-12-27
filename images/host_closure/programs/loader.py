def handle(cmd):
    name = cmd.strip()
    try:
        yield from load(name)
        reply = "已装载 " + name + "，尚未执行或验证。"
    except Exception as err:
        reply = "装载失败 " + str(err)[:200]
    yield from send("desk", reply)
