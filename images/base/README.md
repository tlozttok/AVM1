# base 母板镜像

第一块长期运行的镜像：持久化、设备（装载入口 / 仓库 / 包仓库 / 标准 IO）、
init / resume / shutdown 三个 guest 角色、构造器命令程序、maintainer 维护助手、
AI 说明手册与设备。init 在无对话启动时拉起服务，resume 在恢复时处理异常关机。
其余基础由作者在系统内手动搭建。

```bash
python images/base/build_image.py          # 重新生成 base.json（首次生成后 base.json 是种子）
python -m avm.console images/base/base.json
```

## 镜像里有什么

| 路径 | 内容 |
|---|---|
| `$MEM.sys.power.state` | 断电寄存器（`on` / `off`）；只有 OS 写 `off`，宿主才正常断电退出 |
| `$MEM.sys.manual` | 作者前言（`manual.md` 原文，构建时写入） |
| `$MEM.manual` | 技术手册设备：索引、`<章节>`、`find."<词>"`；内容在 `images/devices/manual/` |
| `$MEM.sys.para.*` | 模型档位：`python`、`builder`、`assistant`、`maintainer` |
| `$MEM.sys.handlers.avmrepo_policy` | init 冷启动安装的 `memory_read` 最终处理器：目标是 `$MEM.AVMRepo` 子树时，只放行路径为 `maintainer` 的对话 |
| `$MEM.sys.programs.*` | `init`、`resume`、`supervisor`、`builder`、`assistant`（空提示词占位）、`maintainer` |
| `$MEM.sys.handbook` | 分区/自举约定（简短的当前状态说明） |
| `$MEM.device_loader` / `AVMRepo` / `pkgrepo` / `inputs` / `outputs` / `manual` | 设备装载入口、只读仓库、OS 包仓库、标准 IO、技术手册 |
| `$MEM.home` | 已删除；需要时由软件用 `memory_make` 建 |

没有 `boot` 角色、`manifest`、`registry`、`outbox`：启动账目与常驻服务清单不在
base 里预置；无对话启动由 init 拉起 maintainer，恢复由 resume 处理。

## init 与 shutdown

`meta.guest_programs` 声明 `resume`（`$MEM.sys.programs.resume`）与 `shutdown`
（`$MEM.sys.programs.supervisor`）。

- **init**（`$MEM.sys.programs.init`）：冷启动 / reboot 跑 `init()`：查看并设置
  `power.state=on`，拉起缺失的 maintainer，安装 `memory_read` 最终处理器
  `$MEM.sys.handlers.avmrepo_policy`。AVMRepo 只对路径 `maintainer` 开放；要放行别的路径，
  改处理器内容后重新执行 `listen_event action=final op=memory_read handler_ref=...`。
- **resume**（`$MEM.sys.programs.resume`）：只在 resume 模式由宿主 `resume` 中断唤醒；
  入口 `yield from resume(<last_exit>)`。它查看并设置 `power.state=on`，补齐缺失的
  maintainer，并写一条恢复记录。冷启动/reboot 时它休眠，由 init 承担同样的启动职责。
- **shutdown（supervisor）**：宿主挂 `shutdown` 中断时检查 `$MEM.conversations`；
  非 OS 对话仍有 active/ready 就写等待记录并返回；全部收尾才写
  `power.state="off"`。base 没有 `sys.boot.*` 恢复标记。关机等待由 VM 的关机预算
  驱动：非 shutdown 对话共享一份 `instruction_budget`，用尽即在安全点补
  `shutdown` 中断；系统先空闲时空闲也交给 supervisor。

## maintainer 与 assistant

`$MEM.sys.programs.maintainer` 是 `ctrl.type="settingup"` 的节点，提示词的目的
是解决系统中需要底层原理的问题，并声明只能访问 `$MEM.AVMRepo`、只执行操作员
对话的指令。init 在无对话启动时自动创建它；作者也可以手动：

```python
yield from create_cmd(
    system_ref="$MEM.sys.programs.maintainer",
    para_ref="$MEM.sys.para.maintainer",
    member_name="maintainer",
)
```

`$MEM.sys.programs.assistant` 是空提示词占位，待作者重写；同样用 `create_cmd`
建对话。

## 构造器命令程序（plm.command）

`$MEM.sys.programs.builder` 是普通 `plm.command` 程序节点，`para` 为
`$MEM.sys.para.builder`。用法：

```python
# 显式成员名后，目标路径可从创建回执或 $MEM.spaces 取得
yield from create_cmd("$MEM.sys.programs.builder", "$MEM.sys.para.builder",
                      member_name="builder")
yield from send_instruction("builder", json.dumps(spec, ensure_ascii=False))
```

规格、`create`/`update` 语义、`calls` 直通与返回摘要见程序正文本身（`content`）。

## 关机

`POST /api/system/shutdown` 由宿主挂 `shutdown` 中断。没有声明 `shutdown` 角色时
请求停在挂起；没收尾时进程保持运行，操作员可在 `force_stop_after` 秒后
`POST /api/system/force-stop`（不写快照、不写 clean）。resume 模式由 guest `resume` 复位
`power.state=on`，所以重复关机仍能产生 off 边沿；reboot/冷启动由 init 做同样的复位。

## 测试

```bash
python -m pytest tests/test_base_image.py tests/test_manual_device.py \
    tests/test_os_shutdown.py tests/test_builder_command.py -q
```
