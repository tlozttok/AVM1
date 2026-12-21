"""base 镜像的 init 程序（`plm.python`）。

镜像 `init` 入口是 `yield from init()`。init 在“不带对话的启动”（冷启动 / reboot）
运行：拉起系统服务与对话、查看并设置关机状态、安装 AVMRepo 访问策略。resume 模式
不跑 init，由 guest `resume` 角色检查并设置关机状态、处理异常关机留下的缺口。

注意：plm.python 的沙箱禁止 import；`json` / `re` / `math` 由运行时注入。
"""


def _has_maintainer():
    listing = yield from memory_read("$MEM.conversations")
    for line in str(listing).splitlines():
        match = re.search(r"path=(\S+)\s+name=(\S*)", line)
        if match is not None and match.group(1) == "maintainer":
            return True
    return False


def init():
    prior = yield from memory_read("$MEM.sys.power.state")
    yield from memory_write("$MEM.sys.power.state", "on")

    if not (yield from _has_maintainer()):
        yield from create_cmd(
            system_ref="$MEM.sys.programs.maintainer",
            para_ref="$MEM.sys.para.maintainer",
            member_name="maintainer",
        )

    yield from listen_event(action="final", op="memory_read", handler_ref="$MEM.sys.handlers.avmrepo_policy")
    yield from memory_write(
        "$MEM.outputs.out",
        "init: prior_power=" + str(prior) + " power=on；服务与访问策略已拉起",
    )
