"""base 镜像的 resume 程序（guest `resume` 角色，`plm.python`）。

resume 模式由宿主用 `resume` 中断唤醒（入口 `yield from resume(<last_exit>)`）：
它处理不正常关机留下的异常——查看并设置关机状态，补齐缺失的常驻服务。reboot 的
同名职责由 init 承担；init 在“不带对话的启动”运行，resume 只在恢复路径运行。

注意：plm.python 的沙箱禁止 import；`json` / `re` / `math` 由运行时注入。
"""


def _has_maintainer():
    listing = yield from memory_read("$MEM.conversations")
    for line in str(listing).splitlines():
        match = re.search(r"path=(\S+)\s+name=(\S*)", line)
        if match is not None and match.group(1) == "maintainer":
            return True
    return False


def resume(last_exit="unknown"):
    prior = yield from memory_read("$MEM.sys.power.state")
    yield from memory_write("$MEM.sys.power.state", "on")

    repaired = ""
    if not (yield from _has_maintainer()):
        response = yield from create_cmd(
            system_ref="$MEM.sys.programs.maintainer",
            para_ref="$MEM.sys.para.maintainer",
            member_name="maintainer",
        )
        repaired = "；maintainer=" + str(response)

    yield from memory_write(
        "$MEM.outputs.out",
        "resume: last_exit=" + str(last_exit) + " prior_power=" + str(prior)
        + " power=on" + repaired,
    )
