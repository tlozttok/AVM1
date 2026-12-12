"""生成 base 镜像：`python images/base/build_image.py`。

base 只放：持久化三件套、设备装载入口 + 只读仓库设备、OS 包仓库设备、
OS 程序节点（boot/shutdown 两个 guest 角色程序）、可编辑的常驻服务清单、
空分区骨架、标准 IO 设备、构造器命令程序（`plm.command`：一个程序节点
`$MEM.sys.programs.builder` + 一个 para 档 `$MEM.sys.para.builder`，作者可直接
create_cmd 出来用）、示例 settingup 助手（`$MEM.sys.programs.assistant` +
`$MEM.sys.para.assistant`，提示词按作者原文；模型档位与提示词由作者在系统内改）、
AI 说明手册（`manual.md` → `$MEM.sys.boot.manual`，冷启动 init 复制到
`$MEM.sys.manual`）。`para` 在 `$MEM.sys.para` 下，不单独占根。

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
    ("boot", "boot.py", None),
    ("supervisor", "supervisor.py", None),
)

# 构造器命令程序：system 消息是 programs/builder.py 的正文，用户消息是 JSON 规格。
BUILDER_PROGRAM_FILE = "builder.py"

# AI 说明手册：构建时读入镜像，放在 sys.boot.manual；init 冷启动复制到 sys.manual。
MANUAL_FILE = "manual.md"


def _str(value, meta=None):
    # 字符串叶子只有 ctrl、没有 meta（描述写在父容器上）
    return {"kind": "str", "value": value}


def _dict(value, meta=None, ctrl=None):
    node = {"kind": "dict", "value": value}
    if meta:
        node["meta"] = meta
    if ctrl:
        node["ctrl"] = ctrl
    return node


def _list(value, meta=None):
    node = {"kind": "list", "value": value}
    if meta:
        node["meta"] = meta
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
    """读 AI 说明手册原文（逐字进镜像，不做 Markdown 解析）。"""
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
    "可以在$MEM.home.impl_info里存放用户的非指令信息，以供以后参考"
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
                "母板镜像：持久化三件套 + 设备装载入口 + 包仓库设备（只读，OS 的包接入"
                "示例）+ OS 程序（boot/shutdown 两个 guest 角色）+ 可编辑的常驻服务清单"
                "+ 空分区骨架 + 构造器命令程序（plm.command）+ maintainer 维护助手"
                "（AVMRepo 只对它开放）+ AI 说明手册（manual.md → sys.manual）。"
                "para 在 sys.para；不带业务；空闲由宿主"
                "面板对话承担；关机等待由 VM 的关机预算与 shutdown 中断驱动。其余基础由"
                "作者在系统内手动搭建。"
            ),
            "instruction_budget": 100,
            "snapshot_every": 200,
            "guest_programs": {
                "boot": "$MEM.sys.programs.boot",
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
                            "command": _para("plm.command"),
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
                                meta="maintainer 的上游模型档位（boot 按它建对话）",
                                ctrl={"type": "para"},
                            ),
                        },
                        meta="模型档位；新的 para 由作者在系统内添加",
                    ),
                    "power": _dict(
                        {
                            "state": _str("on", "on / off；只有 OS 写 off，宿主才正常断电退出"),
                        },
                        meta="OS 电源约定节点（VM 在安全点读取的断电寄存器）",
                    ),
                    "boot": _dict(
                        {
                            "state": _str("clean", "running / clean；启动程序写 running，正常收尾写 clean"),
                            "prior": _str("", "本次启动时读到的旧状态"),
                            "id": _str("", "上电序号；每次 boot 程序递增"),
                            "report": _str("", "最近一次启动的恢复报告摘要"),
                            "manifest": _str(
                                '[{"name": "maintainer", "program": "$MEM.sys.programs.maintainer", '
                                '"para": "$MEM.sys.para.maintainer"}]',
                                '常驻服务清单（JSON 字符串）：[{"name","program","para"}]',
                            ),
                            "manual": _str(manual, "AI 说明手册源；init 冷启动复制到 sys.manual"),
                        },
                        meta="启动状态、名单、手册源与恢复报告（作者可编辑）",
                    ),
                    "registry": _dict({}, meta="名字 → cid；每次启动由 boot 程序重写（仅 manifest 服务）"),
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
                    "outbox": _list([], "持久输出（作者约定怎么用）"),
                    "manual": _str("", "AI 说明手册；init 冷启动从 sys.boot.manual 复制"),
                    "handbook": _str(
                        "base 约定：sys.boot.manifest 是常驻服务清单（JSON 字符串）；"
                        "sys.registry 是 manifest 服务名字→cid；"
                        "sys.para 是模型档位；"
                        "sys.power.state 是断电寄存器（OS 写 off，VM 在安全点读取）；"
                        "空闲由宿主面板对话承担（idle 中断向量指向面板），关机由宿主挂 "
                        "shutdown 中断唤醒 supervisor；stopping 期间非 shutdown 对话共享"
                        "一份 instruction_budget，用尽即在安全点补 shutdown 中断，"
                        "处理程序自己的指令不扣；"
                        "sys.manifest 里的 maintainer 由 boot 建出，init 在冷启动登记 "
                        "sys.handlers.avmrepo，只允许 maintainer 读 AVMRepo；"
                        "sys.boot.manual 是 AI 说明手册源（manual.md），init 冷启动复制到 "
                        "sys.manual；"
                        "pkgrepo 是 OS 的包接入设备（只读接入，装载/安装归 OS）；"
                        "sys.programs.assistant 是空提示词占位，待作者重写；"
                        "改 sys.programs.boot 的内容就是改下一次启动运行的引导程序。",
                        "分区与自举约定；作者可编辑",
                    ),
                },
                meta="系统分区",
            ),
            "home": _dict({}, meta="个人持久数据区"),
            "device_loader": {"kind": "device"},
            "AVMRepo": {"kind": "device"},
            "pkgrepo": {"kind": "device"},
            "inputs": {"kind": "device"},
            "outputs": {"kind": "device"},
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
        ],
        "init": {
            "name": "init",
            "system_ref": "$MEM.sys.programs.boot",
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
