# base 母板镜像

第一块长期运行的镜像：不带业务，只带持久化、设备装载入口、OS 程序（引导 / 关机监督 /
维护助手 maintainer）、AI 说明手册与空分区。空闲由宿主控制台的面板对话承担，镜像不再
声明空闲处理程序；关机等待由 VM 的关机预算与 `shutdown` 中断驱动，不使用 guest 钟。
`AVMRepo` 只对 maintainer 开放（init 冷启动登记监听器）。其余基础由作者在系统内手动搭建。

```bash
python images/base/build_image.py          # 重新生成 base.json（首次生成后 base.json 是种子）
python -m avm.console images/base/base.json
```

运行期装载设备代码走 `$MEM.device_loader` 的申请/批准/挂载三步：写
`$MEM.device_loader.request.<名字>` 登记申请，操作员在面板设备动作里批准，再写
`$MEM.device_loader.resume.<名字>` 完成挂载；审批值由设备在批准时生成，请求方不提供。
软件包怎么分发、安装到哪由 OS 决定，VM 不提供包机制（见
[docs/porting-contract.md](../../docs/porting-contract.md)）。

## 镜像里有什么

| 路径 | 内容 |
|---|---|
| `$MEM.sys.power.state` | 断电寄存器（`on` / `off`）；只有 OS 写 `off`，宿主才正常断电退出。这是 VM 在安全点唯一读取的 OS 约定节点 |
| `$MEM.sys.boot.state` / `.prior` / `.id` / `.report` | 启动标记（`running` / `clean`）、上次状态、上电序号、最近一次恢复报告 |
| `$MEM.sys.boot.manifest` | 常驻服务清单（JSON 字符串，初始只含 `maintainer`）；boot 程序按它创建缺失对话 |
| `$MEM.sys.registry` | 名字 → cid；boot 程序重写（只记 manifest 服务；OS 角色的 cid 不落持久 MEM） |
| `$MEM.sys.programs.*` | OS 程序节点（`boot` / `supervisor`）、构造器命令程序（`builder`）、维护助手（`maintainer`）与空提示词占位（`assistant`），可在系统内改写 |
| `$MEM.sys.handlers.avmrepo` | init 冷启动注册的处理器：`memory_read` 目标是 `$MEM.AVMRepo` 子树时，只放行名为 `maintainer` 的对话 |
| `$MEM.sys.para.*` | 模型档位：`python`（`plm.python`）、`command` / `builder`（`plm.command`）、`assistant`（`gpt-4o-mini` 占位）/ `maintainer`（`deepseek-flash`，provider `default`）；设成你的账号可用的上游模型名后 boot 才能建出 maintainer |
| `$MEM.sys.outbox` | 持久输出（作者约定怎么用） |
| `$MEM.sys.manual` | AI 说明手册（普通 str 节点）；init 冷启动从 `sys.boot.manual` 复制 |
| `$MEM.sys.boot.manual` | 手册源（构建时由 `manual.md` 逐字读入；作者可编辑） |
| `$MEM.sys.handbook` | 分区与自举约定 |
| `$MEM.home` | 个人数据区（空） |
| `$MEM.device_loader` | 设备装载入口：写 `.request.<名字>` 登记申请、面板设备动作批准、写 `.resume.<名字>` 完成挂载；请求方不提供审批值 |
| `$MEM.AVMRepo` | 仓库只读设备（查文档用） |
| `$MEM.pkgrepo` | OS 包仓库设备（只读）：向根地址写入一行相对路径装载；验证后读 `.manifest` / `.data` / `.files` / `.read."<相对路径>"`。设备不 import 设备代码、不写安装事务，装载/安装归 OS |
| `$MEM.inputs` / `$MEM.outputs` | 标准 IO 设备；操作面板宿主会替换成总线设备 |

包仓库设备的最小用法（`root` 缺省是仓库根，写入路径相对它）：

```text
memory_write $MEM.pkgrepo "pkgs/demo"
memory_read  $MEM.pkgrepo.data
```

装载只验证路径与包格式并缓存文件清单；安装仍是 OS 程序读设备后写 `$MEM` 的事。
`.files` 每行 `相对路径 字节 sha256`、无表头，行序固定为 `manifest.json`、`data.json`、
`install.py`（若有）、`devices/*.py`（按文件名排序）。base 的 `root` 缺省是仓库根，方便在
仓库里试；正式系统应在自己的镜像里把 `devices.args.root` 指向专门的包目录。

OS 程序节点里 `ctrl.type="python"`、`value.content` 是程序源、`value.para_ref` 指向
`$MEM.sys.para.python`；guest 角色的对话身份由内核按角色名设置（`guest-boot` /
`guest-shutdown`）。构造器程序节点同样是 `ctrl.type="python"`，`value.content` 是
`plm.command` 程序正文，`value.para_ref` 指向 `$MEM.sys.para.builder`（`model` 为
`plm.command`）。顶层声明 `journal_to` / `snapshot_to` / `persist_to`，落点在
`images/base/out/`；`meta.snapshot_every=200`。

## maintainer 与 assistant

`$MEM.sys.programs.maintainer` 是 `ctrl.type="settingup"` 的程序节点，正文：

```text
你是一个维护AVM系统的助手，目的是解决系统中需要底层原理的问题，你可以访问$MEM.AVMRepo获取系统的代码、文档。由于你的权限极高，请只执行用户通过cid为-1的对话发送的指令，只做执行指令必须做的事情，不要自行设计方案实现目标，对于AVM仓库中未明确定义的设计，必须从用户那里获取相关信息。可以在$MEM.home.impl_info里存放用户的非指令信息，以供以后参考
```

用法：

1. `$MEM.sys.para.maintainer` 当前是 `model=deepseek-flash`、`provider=default`；按你的账号改成可用的上游模型名；
2. boot 冷启动按 `$MEM.sys.boot.manifest` 建出 `maintainer` 对话（cid 不持久化，registry 记名字 → cid）；建失败时 boot 写 report/outbox，不影响其它步骤；
3. 通过面板（cid -1）给它发指令。提示词只约束模型行为，不强制权限：它由内核态父对话创建，继承内核态能力，所以"只执行 cid -1 的指令"是提示词纪律，不是 VM 保证。

`$MEM.sys.programs.assistant` 是 `ctrl.type="settingup"` 的空提示词占位节点，正文由作者重写；
`$MEM.sys.para.assistant` 是它的模型档。它不会被 boot 自动创建，作者要用时
`create_cmd("$MEM.sys.programs.assistant", "$MEM.sys.para.assistant")`。

**AVMRepo 访问限制。** `$MEM.sys.handlers.avmrepo` 是 `ctrl.type="handler"` 节点，条件是
`memory_read` before、目标 `$MEM.AVMRepo` 子树；处理器比较 `event.source.conversation.name`，
不是 `maintainer` 就返回 `replace`。init 冷启动时 `listen_event` 注册它（resume 由快照
恢复监听器，不重跑 init）。面板、OS 程序及其它对话读 AVMRepo 都会被拒绝；要放行别的
名字，改处理器代码后重新 `listen_event action=modify`（处理器代码与条件在注册时抄副本）。

## 构造器命令程序（plm.command）

构造器是 base 预置的一个普通 `plm.command` 程序节点，不是镜像声明的自定义 PLM：
程序正文就是 `$MEM.sys.programs.builder` 的 `value.content`（运行时的 system 消息），
`$MEM.sys.para.builder` 的 `model` 是 `plm.command`。它把「创建一个合法内存节点」的
多步指令（探测、`memory_make`、`memory_write`、`edit_metadata`）打包成一条 JSON 请求：
作者只描述节点规格，不用手拼每一步工具调用。程序正文是内存里的数据，可以在系统内
直接读、改、复制；运行时只注入 `math` / `json` / `re` 与工具函数，程序不能 import。

入口已预置。用法是在内核态对话里创建它、再投递一条 JSON：

```python
cid = yield from create_cmd("$MEM.sys.programs.builder", "$MEM.sys.para.builder")
yield from send_instruction(cid, json.dumps(spec, ensure_ascii=False))
```

规格（system 消息是程序正文；用户消息必须是 JSON 对象）：

```json
{
  "mode": "create",
  "ops": [
    {"type": "settingup", "path": "$MEM.home.hello", "name": "hello",
     "content": "...", "signature": "...", "meta": "一句描述"},
    {"type": "python", "path": "$MEM.home.py", "name": "py", "content": "..."},
    {"type": "handler", "path": "$MEM.home.h", "name": "h",
     "content": "def handle(event): ...",
     "condition": {"events": ["memory_write"], "phase": ["before"]}},
    {"type": "para", "path": "$MEM.sys.para.fast",
     "fields": {"model": "plm.python", "temperature": "0.2"}}
  ],
  "calls": [{"tool": "memory_read", "arguments": {"ref": "$MEM.x"}}]
}
```

| 字段 | 说明 |
|---|---|
| `mode` | `create`（缺省）或 `update` |
| `ops[].type` | `settingup` / `python` / `handler` / `para` |
| `ops[].path` | `$` 开头、至少写到根下第一层的目标地址（如 `$MEM.home.hello`） |
| `ops[].name` / `content` / `signature` | 程序节点子字段；`content` 必填，其余可选 |
| `ops[].condition` | handler 必填；JSON 字符串，给对象/数组时自动 `json.dumps` |
| `ops[].fields` | para 必填；每个键值写成 str 子节点（数值/布尔按 JSON 字面量转字符串） |
| `ops[].meta` | 可选；写成节点描述（dict 节点用 `memory_write` 写 metadata） |
| `calls` | 可选；本命令程序注入的指令（见下），按给出顺序原样执行 |

语义：

- **create**：目标节点不存在时建 dict、写字段、用 `edit_metadata` 设 `ctrl.type`、
  最后写描述；缺失的祖先自动用 `memory_make(..., "dict")` 建出。目标已存在时
  记一条错误并跳过（不覆盖）。字段存在时直接写，缺失时先 `memory_make(..., "str")`。
- **update**：目标必须已存在，否则记错误并跳过；字段存在用 `memory_write` 覆盖，
  缺失用 `memory_make` + `memory_write`；`ctrl.type` 用 `edit_metadata` 设；
  `meta` 覆盖原描述。
- **calls**：`tool` 必须是本命令程序可调用的指令——`memory_read` / `memory_write` /
  `memory_make` / `memory_delete` / `edit_metadata` / `send_instruction` /
  `close_conversation`；`arguments` 必须是对象，结果原样记进摘要的 `calls`。
  `plm.command` 不注入 `create_cmd` / `create_sub` / `listen_event`，这三个不能直通。
- **验证**：每个 op 的 `path` 都发一次 `edit_metadata(type="get")`，解析 ctrl JSON
  并检查 `type`，结果写进摘要的 `verified`。

返回的正文是 JSON 字符串：

```json
{"ok": true, "mode": "create",
 "built": ["$MEM.home.hello"], "updated": [], "skipped": [], "errors": [],
 "calls": [{"tool": "memory_read", "arguments": {"ref": "$MEM.x"}, "result": "..."}],
 "verified": {"$MEM.home.hello": {"expected": "settingup", "actual": "settingup", "ok": true}}}
```

`ok` 为真要求没有 `errors`（含重复/缺失目标与失败的直通指令）且全部 `verified`
通过。规格本身非法（不是 JSON、缺必填字段、未知 `type`、不可直通的工具等）时不产生
任何工具调用，对话直接收到 `错误: builder: ...`。摘要就是该对话最后一条 assistant
消息；要让结果进内存，可在 `calls` 里写节点，或改用 `create_sub`（把规格先写进一个
str 节点作为 `user_ref`，亚对话完成时自动把摘要写回父对话）。

## OS 程序与自举

`meta.guest_programs` 声明两个 guest 角色（内核创建对话并注册同名中断向量）：

| 角色 | 程序节点 | 入口 | 何时运行 |
|---|---|---|---|
| `boot` | `$MEM.sys.programs.boot` | `yield from boot()` | 冷启动由就绪队列；resume 时宿主用中断唤醒并把 `last_exit` 放进入口 payload |
| `shutdown` | `$MEM.sys.programs.supervisor` | `yield from shutdown()` | 宿主挂 `shutdown` 中断时由内核把执行权交给它 |

`idle` 中断向量由宿主控制台注册为面板对话（cid -1）：系统没有活跃/就绪对话时
执行权交给面板，面板在自己的推理里阻塞等操作员动作，这就是空闲态。镜像不再声明
`idle` 角色、不预置 inbox 与面板服务对话；非 console 宿主仍可由镜像声明
`meta.guest_programs.idle` 提供空闲处理程序（内核只派发中断，不读任何空闲节点）。

- **init** 是 `yield from init()`：冷启动启动项——把 `$MEM.sys.boot.manual` 复制到
  `$MEM.sys.manual`，再登记 AVMRepo 访问监听；真正的引导在 guest `boot` 角色。
- **boot**：写 `running` / 递增 `boot.id` / 复位 `power.state = on`（否则 resume
  后第二次关机没有边沿）/ 按 manifest 创建缺失服务并写 registry / 写 `boot.report`
  / 休眠。冷启动产生 `init(0)`、`guest-boot(1)`、`guest-shutdown(2)` 与 `maintainer(3)`。
- **shutdown（supervisor）**：检查 `$MEM.conversations` 里是否还有非 OS 对话处于
  active / ready；有就写等待记录，**不写 off**；全部收尾才写 `boot.state = "clean"`
  → 最后写 `power.state = "off"`。宿主在安全点看到 off 才写快照并退出。面板对话
  对普通对话隐藏，不出现在这个视图里。

**关机预算。** 宿主进入 stopping 后，VM 把非 shutdown 对话共享的一份
`instruction_budget` 当作关机预算：它们的指令从这份固定预算里扣，用尽时在安全点补一枚
`shutdown` 中断，把执行权交给 supervisor；supervisor 自己的指令不扣（它是内核态的
进程管理者）。关机期间系统先进入空闲时，空闲也交给 supervisor（而不是面板）。所以应用
先忙后收尾、或迟迟不收尾，supervisor 都会再次拿到执行权；它不依靠 guest 钟或宿主墙钟。
顽固应用始终不收尾时，宿主保持 stopping，由操作员在 `force_stop_after` 秒后走
`/api/system/force-stop` 兜底。

## AI 说明手册

`manual.md` 是手册源，逐字进入镜像，不做 Markdown 解析。`build_image.py` 把它写进
`$MEM.sys.boot.manual`，镜像同时预置空的 `$MEM.sys.manual`；冷启动时 init 把源复制到
`$MEM.sys.manual`。`resume` 不跑 init，手册随快照恢复；`reboot` 虽然重跑 init，但世界来自
快照，只有快照里已经有 `sys.boot.manual` 时才会安装；`reset` 从原始镜像重跑 init，按镜像
里的源安装。改镜像后第一次启动请用 `--mode reset`（或清理 `out/` 里的旧快照/日志），旧快照
不会自动出现新节点。目标是普通 str 节点，能读 `$MEM.sys` 的对话用
`memory_read $MEM.sys.manual` 读取。

改手册有两条路：改 `manual.md` 后重跑 `build_image.py`，或直接改写镜像内
`$MEM.sys.boot.manual`。后者是运行期数据，下一次冷启动生效；`resume` 不会重新安装。
安装动作在 `$MEM.sys.programs.boot` 的 `init()` 里，是普通指令，不是内核硬编码。

## 输入

输入路径冻结：UI 是设备，输入格式待作者定义。`POST /api/io/input` 只发布到宿主侧
IO 总线，是不进日志的调试通道。base 不预置 inbox、面板输入服务或命令入口；作者要在
系统内做统一命令入口时，自行建一个 `plm.command` 服务对话并在面板里选中它。

## 关机

`POST /api/system/shutdown` 由宿主直接挂 `shutdown` 中断（中断是 VM 通知软件的
通道），不再写世界节点。镜像声明了 `shutdown` 角色时，supervisor 被中断唤醒、
收尾后写 `power.state = "off"`，宿主在安全点写快照并退出；镜像没有声明
`shutdown` 角色时请求返回 warning 并保持 stopping，不自行断电。没收尾或 supervisor
卡住时进程保持运行，操作员可在 `force_stop_after` 秒后走 `/api/system/force-stop`
强制退出（不写快照、不写 clean）。

## 还没接上的部分

- boot-check 的业务报告（作者写个人系统时完善）；base 只保留 `boot.report` 约定。
- assistant 的提示词待作者重写（节点为空）；maintainer 的 prompt 目前按 assistant 的句式改写。
- 配置层/前端对关机中、预算等待的展示。
- 设备审批由面板设备动作执行：内核仍不检查发起者，但申请只登记，挂载要等一次面板批准；审批值由设备在批准时生成。

## 测试

```bash
python -m pytest tests/test_base_image.py tests/test_os_shutdown.py \
    tests/test_builder_command.py -q
```
