"""生成 base 镜像：`python images/base/build_image.py`。

base 只放：持久化三件套、设备（装载入口 / 仓库 / 包仓库 / 标准 IO）、
init 与 shutdown 两个 guest 角色程序、构造器命令程序（`plm.command`：一个程序节点
`$MEM.sys.programs.builder` + 一个 para 档 `$MEM.sys.para.builder`，作者可直接
create_cmd 出来用）、示例 settingup 助手（`$MEM.sys.programs.assistant` +
`$MEM.sys.para.assistant`）、maintainer 维护助手（AVMRepo 只对它开放）、
AI 说明手册（`manual.md` → `$MEM.sys.manual`，技术手册设备 `$MEM.manual`）。`para` 在 `$MEM.sys.para` 下，
不单独占根。

init 在“不带对话的启动”（冷启动 / reboot）拉起系统服务、查看并设置关机状态、
登记 AVMRepo 监听；guest `resume` 只在 resume 模式运行，处理异常关机留下的缺口。

空闲由宿主 console 的面板对话承担（内核把 `idle` 中断向量指向面板），镜像不再
声明 idle 角色、不预置 inbox/面板服务；关机由宿主挂 `shutdown` 中断唤醒
supervisor。关机等待不使用 guest 钟：VM 的关机预算（非 shutdown 对话共享一份
instruction_budget）用尽即在安全点补一枚 `shutdown` 中断，处理程序自己的指令
不扣预算。其余基础由作者在系统内手动搭建，见 README.md。

设备文件按相对路径引用（`../devices/*`），因此镜像可以直接放在仓库里运行；
运行期装载设备走 `$MEM.device_loader` 的申请/批准/挂载三步：写
`.request.<名字>` 登记申请、面板设备动作批准、写 `.resume.<名字>` 完成挂载，
请求方不提供审批值（软件包怎么分发与安装是 OS 的事，见 docs/porting-contract.md）。

base.json 由本脚本首次生成后就是种子：仓库里的 base.json 已提交，作者在系统内
改它；只有需要从程序源重建镜像时才重新运行本脚本。
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM_DIR = os.path.join(HERE, "programs")
TARGET = os.path.join(HERE, "base.json")

# 程序节点：镜像内键名 → (源文件, 显示名)。guest 角色由 meta.guest_programs 引用。
OS_PROGRAMS = (
    ("init", "init.py", None),
    ("resume", "resume.py", None),
    ("supervisor", "supervisor.py", None),
)

# 构造器命令程序：system 消息是 programs/builder.py 的正文，用户消息是 JSON 规格。
BUILDER_PROGRAM_FILE = "builder.py"

# 作者前言：构建时读入镜像，直接放在 sys.manual；技术手册是 $MEM.manual 设备。
MANUAL_FILE = "manual.md"


def _str(value):
    # 字符串叶子只有 ctrl、没有 meta（描述写在父容器上）
    return {"kind": "str", "value": value}


def _dict(value, meta=None, ctrl=None):
    node = {"kind": "dict", "value": value}
    if meta:
        node["meta"] = meta
    if ctrl:
        node["ctrl"] = ctrl
    return node


def _para(model):
    return _dict(
        {"model": _str(model)},
        meta="模型调用参数",
        ctrl={"type": "para"},
    )


def _program_python(source, meta, name=None, para_ref="$MEM.sys.para.python"):
    value = {
        "content": _str(source),
        "para_ref": _str(para_ref),
    }
    if name is not None:
        value["name"] = _str(name)
    return _dict(value, meta=meta, ctrl={"type": "python"})


def _program_settingup(content, meta, name):
    """settingup 程序节点：ctrl.type="settingup"，value 里是 name + 提示词正文。"""
    return _dict(
        {"name": _str(name), "content": _str(content)},
        meta=meta,
        ctrl={"type": "settingup"},
    )


def _read_program(filename):
    with open(os.path.join(PROGRAM_DIR, filename), "r", encoding="utf-8") as f:
        return f.read()


def _read_manual():
    """读作者前言原文（逐字进镜像，不做 Markdown 解析）。"""
    with open(os.path.join(HERE, MANUAL_FILE), "r", encoding="utf-8") as f:
        return f.read()


# assistant 的提示词由作者在系统内重写，base 只留空节点占位。
ASSISTANT_PROMPT = ""

# maintainer：解决系统中需要底层原理的问题。句式沿用 assistant 原文。
MAINTAINER_PROMPT = (
    "你是一个维护AVM系统的助手，目的是解决系统中需要底层原理的问题，"
    "你可以访问$MEM.AVMRepo获取系统的代码、文档。"
    "由于你的权限极高，请只执行用户通过cid为-1的对话发送的指令，只做执行指令必须做的事情，"
    "不要自行设计方案实现目标，对于AVM仓库中未明确定义的设计，必须从用户那里获取相关信息。"
    "可以在$MEM.sys.impl_info里存放用户的非指令信息，以供以后参考"
)

# init 冷启动登记：只允许名为 maintainer 的对话读 AVMRepo。
AVMREPO_HANDLER = (
    "def handle(event):\n"
    "    source = event.get('source') or {}\n"
    "    conv = source.get('conversation') or {}\n"
    "    if conv.get('name') == 'maintainer':\n"
    "        return {'action': 'execute'}\n"
    "    return {'action': 'replace',\n"
    "            'response': 'Error: AVMRepo 只允许 maintainer 访问'}\n"
)
AVMREPO_CONDITION = (
    '{"events": ["memory_read"], "phase": ["before"], '
    '"target": {"kind": "subtree", "ref": "$MEM.AVMRepo"}}'
)


def build():
    manual = _read_manual()
    programs = {}
    for key, filename, name in OS_PROGRAMS:
        programs[key] = _program_python(
            _read_program(filename),
            "OS 程序节点（可编辑）",
            name=name,
        )
    programs["builder"] = _program_python(
        _read_program(BUILDER_PROGRAM_FILE),
        "构造器命令程序（plm.command）；system 是程序正文，用户消息是 JSON 构造规格",
        name="builder",
        para_ref="$MEM.sys.para.builder",
    )
    programs["assistant"] = _program_settingup(
        ASSISTANT_PROMPT,
        "示例 settingup：提示词待作者重写（当前为空）",
        name="assistant",
    )
    programs["maintainer"] = _program_settingup(
        MAINTAINER_PROMPT,
        "维护助手：解决系统中需要底层原理的问题；只允许它读 AVMRepo",
        name="maintainer",
    )

    image = {
        "meta": {
            "name": "base",
            "version": 1,
            "description": (
                "母板镜像：持久化三件套 + 设备（装载入口 / 仓库 / 包仓库 / 标准 IO）"
                "+ init / resume / shutdown 三个 guest 角色 + 构造器命令程序"
                "（plm.command）+ maintainer 维护助手（AVMRepo 只对它开放）+ AI 说明"
                "手册（manual.md → sys.manual；技术手册设备 $MEM.manual）。init 拉起服务与监听器，resume 处理"
                "异常关机。para 在 sys.para；不带业务；空闲由宿主面板对话承担；关机"
                "等待由 VM 的关机预算与 shutdown 中断驱动。"
            ),
            "instruction_budget": 100,
            "snapshot_every": 200,
            "guest_programs": {
                "resume": "$MEM.sys.programs.resume",
                "shutdown": "$MEM.sys.programs.supervisor",
            },
        },
        "para_ref": "$MEM.sys.para.python",
        "mem": {
            "sys": _dict(
                {
                    "para": _dict(
                        {
                            "python": _para("plm.python"),
                            "builder": _para("plm.command"),
                            "assistant": _dict(
                                {
                                    "model": _str("gpt-4o-mini"),
                                    "provider": _str("default"),
                                },
                                meta="示例 settingup 的模型档位：把 model 改成你的上游模型名后再 create_cmd",
                                ctrl={"type": "para"},
                            ),
                            "maintainer": _dict(
                                {
                                    "model": _str("deepseek-flash"),
                                    "provider": _str("default"),
                                },
                                meta="maintainer 的上游模型档位",
                                ctrl={"type": "para"},
                            ),
                        },
                        meta="模型档位；新的 para 由作者在系统内添加",
                    ),
                    "power": _dict(
                        {
                            "state": _str("on"),
                        },
                        meta="OS 电源约定节点（VM 在安全点读取的断电寄存器）",
                    ),
                    "handlers": _dict(
                        {
                            "avmrepo": _dict(
                                {"content": _str(AVMREPO_HANDLER),
                                 "condition": _str(AVMREPO_CONDITION)},
                                meta="AVMRepo 访问监听：只放行 maintainer",
                                ctrl={"type": "handler"},
                            ),
                        },
                        meta="事件处理器节点（init 冷启动注册）",
                    ),
                    "programs": _dict(programs, meta="系统程序节点（OS 程序 + 作者程序）"),
                    "manual": _str(manual),
                    "handbook": _str(
                        "base 约定：sys.para 是模型档位；"
                        "sys.power.state 是断电寄存器（OS 写 off，VM 在安全点读取）；"
                        "空闲由宿主面板对话承担（idle 中断向量指向面板），关机由宿主挂 "
                        "shutdown 中断唤醒 supervisor；stopping 期间非 shutdown 对话共享"
                        "一份 instruction_budget，用尽即在安全点补 shutdown 中断，"
                        "处理程序自己的指令不扣；"
                        "init 冷启动登记 sys.handlers.avmrepo，只允许 maintainer 读 AVMRepo；"
                        "init 在冷启动/reboot 拉起服务并设置 power.state；"
                        "resume 只在 resume 模式运行，处理异常关机；"
                        "sys.manual 是作者前言；$MEM.manual 是技术手册设备（索引/章节/搜索）；"
                        "pkgrepo 是 OS 的包接入设备（只读接入，装载/安装归 OS）；"
                        "sys.programs.assistant 是空提示词占位，待作者重写。"
                    ),
                },
                meta="系统分区",
            ),
            "device_loader": {"kind": "device"},
            "AVMRepo": {"kind": "device"},
            "pkgrepo": {"kind": "device"},
            "inputs": {"kind": "device"},
            "outputs": {"kind": "device"},
            "manual": {"kind": "device"},
        },
        "devices": [
            {
                "path": "device_loader",
                "file": "../devices/device_loader.py",
                "class": "DeviceLoader",
                "args": {},
            },
            {
                "path": "AVMRepo",
                "file": "../devices/avm_repo.py",
                "class": "RepoDevice",
                "args": {},
            },
            {
                "path": "pkgrepo",
                "file": "../devices/pkg_repo.py",
                "class": "PackageRepoDevice",
                "args": {},
            },
            {
                "path": "inputs",
                "file": "../devices/io.py",
                "class": "InputsListDevice",
                "args": {},
            },
            {
                "path": "outputs",
                "file": "../devices/io.py",
                "class": "OutputsListDevice",
                "args": {},
            },
            {
                "path": "manual",
                "file": "../devices/manual.py",
                "class": "ManualDevice",
                "args": {},
            },
        ],
        "init": {
            "name": "init",
            "system_ref": "$MEM.sys.programs.init",
            "user": "yield from init()",
            "para_ref": "$MEM.sys.para.python",
        },
        "journal_to": "out/base.journal",
        "snapshot_to": "out/base.snapshot.json",
        "persist_to": "out/base_mem.json",
    }

    os.makedirs(HERE, exist_ok=True)
    with open(TARGET, "w", encoding="utf-8") as f:
        json.dump(image, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    build()
