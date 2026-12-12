"""base 镜像的 OS 监督程序（guest `shutdown` 角色，`plm.python`）。

宿主用 `shutdown` 中断把执行权交给它（入口 `yield from shutdown()`）：中断就是 VM
通知软件的通道，程序不读任何关机请求节点。它判断"应用是否全部收尾"：

- 收尾 = 对话结束本轮、不再排工作、进入休眠。运行期视图 `$MEM.conversations`
  里状态为 active / ready 的**非 OS 对话**都算未收尾；OS 自己的对话（init、
  guest-boot、guest-shutdown）不是应用，不阻塞关机。面板对话对普通对话隐藏，
  不出现在这个视图里。
- 有未收尾对话：往 outbox/outputs 写一条等待记录，然后结束本轮；**不写 off**。
- 全部收尾：写 `$MEM.sys.boot.state = "clean"` → 写 `$MEM.sys.power.state = "off"`
  → 结束本轮。宿主看到 off 后写快照并退出。`power.state` 是 VM 在安全点唯一读取
  的约定节点（断电寄存器）。

重查不需要 guest 钟：宿主进入 stopping 后，VM 的关机预算把非 shutdown 对话共享的
一份 instruction_budget 用尽时，会在安全点补一枚 `shutdown` 中断；本程序自己的
指令不扣预算。系统先进入空闲时，空闲也交给本程序（而不是面板）。所以应用先忙后
收尾、或迟迟不收尾，本程序都会再次拿到执行权。发多少次等待记录都不会自动断电，
只有这里写 off 才会；顽固应用由宿主的 force-stop 兜底。

注意：plm.python 的沙箱禁止 import；`json` / `re` / `math` 由运行时注入。
"""

_OS_NAMES = (
    "init", "guest-boot", "guest-shutdown",
)


def _conversations():
    listing = yield from memory_read("$MEM.conversations")
    rows = []
    state = ""
    for line in str(listing).splitlines():
        text = line.strip()
        if text in ("active:", "ready:", "dormant:", "finished:"):
            state = text[:-1]
            continue
        match = re.search(r"cid=(\d+)\s+(\S+)", text)
        if match is not None:
            rows.append((int(match.group(1)), match.group(2), state))
    return rows


def shutdown():
    rows = yield from _conversations()
    waiting = []
    for cid, identity, state in rows:
        if identity in _OS_NAMES:
            continue
        if state in ("active", "ready"):
            waiting.append(identity + "(cid=" + str(cid) + ")")

    if waiting:
        notice = ("shutdown: 等待 " + str(len(waiting)) + " 个对话收尾: "
                  + ",".join(waiting))
        yield from memory_write("$MEM.sys.outbox.-1", notice)
        yield from memory_write("$MEM.outputs.out", notice)
        return

    # 全部收尾：先写 clean，再记录一条总结，最后写断电标记。off 必须最后写：
    # 宿主在下一个安全点看到 off 就退出，这之后的指令不会再有执行机会。
    yield from memory_write("$MEM.sys.boot.state", "clean")
    summary = "shutdown: 全部对话已收尾，写 clean 并断电"
    yield from memory_write("$MEM.sys.outbox.-1", summary)
    yield from memory_write("$MEM.outputs.out", summary)
    yield from memory_write("$MEM.sys.power.state", "off")
