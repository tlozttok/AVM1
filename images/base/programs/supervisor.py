"""base 镜像的 OS 监督程序（guest `shutdown` 角色，`plm.python`）。

宿主用 `shutdown` 中断把执行权交给它（入口 `yield from shutdown()`）：中断就是 VM
通知软件的通道，程序不读任何关机请求节点。它判断"应用是否全部收尾"：

- 收尾 = 对话结束本轮、不再排工作、进入休眠。运行期视图 `$MEM.conversations`
  里状态为 active / ready 的**非 OS 对话**都算未收尾；OS 自己的对话（init、
  guest-shutdown）不是应用，不阻塞关机。面板对话对普通对话隐藏，不出现在这个
  视图里。
- 有未收尾对话：往 outputs 写一条等待记录，然后结束本轮；**不写 off**。
- 全部收尾：往 outputs 写一条总结，最后写 `$MEM.sys.power.state = "off"`，
  结束本轮。宿主看到 off 后写快照并退出。

正常关机由这里的 off 边沿表达；init/resume 在各自启动路径设置 power.state。
重查不需要 guest 钟：宿主进入
stopping 后，VM 的关机预算把非 shutdown 对话共享的一份 instruction_budget 用尽时，
会在安全点补一枚 `shutdown` 中断；系统先进入空闲时，空闲也交给本程序。

注意：plm.python 的沙箱禁止 import；`json` / `re` / `math` 由运行时注入。
"""

_OS_NAMES = (
    "init", "guest-resume", "guest-shutdown",
)


def _is_os(path):
    raw = yield from memory_read("$MEM.conversations." + path + ".meta")
    try:
        attrs = json.loads(str(raw))
    except Exception:
        attrs = {}
    if attrs.get("os_role") == "init":
        return True
    return attrs.get("guest_role") in ("resume", "idle", "shutdown")


def _conversations():
    listing = yield from memory_read("$MEM.conversations")
    rows = []
    state = ""
    for line in str(listing).splitlines():
        text = line.strip()
        if text in ("active:", "ready:", "dormant:", "finished:"):
            state = text[:-1]
            continue
        match = re.search(r"path=(\S+)\s+name=(\S*)", text)
        if match is not None:
            rows.append((match.group(1), match.group(2), state))
    return rows


def shutdown():
    rows = yield from _conversations()
    waiting = []
    for path, name, state in rows:
        if name in _OS_NAMES and (yield from _is_os(path)):
            continue
        if state in ("active", "ready"):
            waiting.append(path)

    if waiting:
        notice = ("shutdown: 等待 " + str(len(waiting)) + " 个对话收尾: "
                  + ",".join(waiting))
        yield from memory_write("$MEM.outputs.out", notice)
        return

    summary = "shutdown: 全部对话已收尾，断电"
    yield from memory_write("$MEM.outputs.out", summary)
    yield from memory_write("$MEM.sys.power.state", "off")
