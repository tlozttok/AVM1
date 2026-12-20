# 如何设计 AVM 程序

本文是设计 AVM 程序的导引。术语以 [CONTEXT.md](../CONTEXT.md) 为准；运行时的机制细节见 [docs/runtime.md](runtime.md)。

## 程序放在内存里

一个程序由两部分组成：

- **Settingup 节点**：`content` 是程序文本（提示词，或 type=`python` 的代码）。节点的 `name` 字段是对话的身份。
- **para 节点**：`model`、`temperature`、`use_tool` 等调用参数。`model` 有两种命名：配 settingup 程序时是 LLM 模型名，配 python 程序时是 PLM 注册名（`plm.simple` 等）。两种命名由 `create_cmd` / `create_sub` 在建对话前按 `$MEM.model_catalog` 交叉校验，配错会得到 Error 工具响应而不是等第一次推理报错。

对话由 `system_ref` 指向的程序节点（或入口对话的字面量）和一条用户消息启动。`create_cmd` / `create_sub` 的 `system_ref` 必须指向 `ctrl.type="settingup"` 或 `"python"` 的程序节点，指向 str 节点或无类型节点会报错。程序文本在内存中，对话可以读取、检查、修改其他节点——AVM 的元编程基础在这里。

手工用 `memory_make` + `memory_write` + `edit_metadata` 逐个拼出合法节点容易漏字段或写错 `ctrl.type`。base 镜像预置了构造器命令程序（`plm.command`，入口 `$MEM.sys.programs.builder`，para `$MEM.sys.para.builder`）：把一组节点规格包成一条 JSON 交给它，它按「探测 → 构造/更新 → 直通指令 → 验证」发完工具调用并返回 JSON 摘要。它不是自定义 PLM 类型——程序正文就是 `$MEM.sys.programs.builder.content`，可以在系统内直接读改；`settingup` / `python` / `handler` / `para` 四类节点的字段形状、`create` 与 `update` 语义、`calls` 直通与摘要格式见 [images/base/README.md](../images/base/README.md) 的「构造器命令程序（plm.command）」一节。

base 不再预置统一命令入口 shell：命令台/命令分发由作者在系统内按需搭建（建一个 `plm.command` 服务对话，用 `create_sub` 同步分发；构造器本身仍可直接 `create_cmd` 使用）。

## 声明对话能力（内核态 / 用户态）

程序节点用数据 `value.caps`（一个 dict 数据节点）声明由它创建的对话的能力：

```json
{"kind": "dict", "ctrl": {"type": "settingup"},
 "value": {"content": {"kind": "str", "value": "..."},
           "caps": {"kind": "dict", "value": {
             "mode": {"kind": "str", "value": "user"},
             "groups": {"kind": "list", "value": [{"kind": "str", "value": "worker"}]},
             "roots": {"kind": "list", "value": [{"kind": "str", "value": "lib"}]},
             "tools": {"kind": "list", "value": [{"kind": "str", "value": "memory_read"}]},
             "whoami_fields": {"kind": "list", "value": [{"kind": "str", "value": "identity"}]},
             "event_scopes": {"kind": "list", "value": [{"kind": "str", "value": "own_requests"}]}}}}}
```

`ctrl.caps` 不再支持；能力属于数据，`ctrl` 只描述节点类型与数据组织。

- `mode` 缺省继承父对话。内核态父对话可以创建内核态或用户态子对话；用户态父对话只能创建用户态子对话，亚对话不能跨模式。
- `roots` 是镜像 `security.roots` 注册表里的名字列表，只由内核态父对话授予；用户态对话拿到的是根名到真实子树/设备的绑定，自己看不到真实路径。
- `tools` 缺省继承父工具集；显式声明时只能是父工具集的子集。模型看到的工具表、PLM 注入的函数与 Core 实际接受三处一致。
- `whoami_fields` 是 `$whoami` 可读字段名的列表；省略继承父对话允许的集合，显式声明必须是父集合的子集。它只限制自述入口，不改变实际授予的根、工具或导入。
- `event_scopes` 是普通对话默认可操作的事件入口范围（`inbound_send`、`own_requests`）；省略继承父对话，显式只能收窄。内核态不受限。
- `workspace` 已移除：内核不分配工作目录。程序创建出用户态对话后，由软件用 `memory_make` 建目录，再用 `$MEM.control` 的 `set_conversation_roots` 授予根（`roots` 是「根名 → `$MEM` 路径」的完整映射，整体替换，省略即撤销；Core 的 `caps` 与固定的 `whoami` 自述根不可覆盖）。
- 没有 `caps` 的程序继承父能力（旧镜像行为不变）。

写用户态程序时：提示词只使用软件授予的根名（例如 `$lib`），不要写 `$MEM`；工具集按需要声明得尽量小；需要长期个体时由内核态对话创建（用户态是否能用 `create_cmd` 取决于工具集）。写内核态程序时：它持有 `$MEM` 与默认全部工具，负责建立权限层、建目录并授予根、注册程序。

能力在创建时声明；创建之后，组与根经 `$MEM.control` 的对应动作运行期改写（`.mode` / `.tools` 仍只读）。

## 把对话组织进空间

每次创建都可以顺便给出落点：`create_cmd` / `create_sub` 的 `space_path` 是相对创建者归属空间的空间路径（点号分隔），`member_name` 是目标空间中的局部名。省略两者时，新对话进入创建者的归属空间，局部名由内核生成（`~member` 形式，冲突时追加后缀）。空间没有单独的创建命令：路径上的空间随第一个成员出现，最后一个成员离开后路径消失；内核不保存空空间。

```text
# 没有指定落点：进入创建者的当前空间，省略 member_name 时自动生成
create_cmd(system_ref="$MEM.programs.worker", para_ref="$MEM.para.worker")
# 在当前空间下创建组；T 的空间随这个成员出现
create_cmd(..., space_path="T", member_name="worker")
# 进入当前空间 T 下的 U
create_cmd(..., space_path="T.U", member_name="worker")
```

空间名和成员名都是不含点号的单段名字，并且在同一个空间里共用一个命名空间：已有成员 `worker` 时，不能再建同名的子空间 `worker`；反过来也不能在已有子空间 `worker` 的同一空间建同名成员。冲突会让创建返回 `Error:`，不产生对话和空间。`space_path` 按空间名序列解析，不作为 `$` 引用；相对路径不能指向父空间、兄弟空间或根的另一条路径；要在这些位置建成员，由那里的成员调用创建指令。内核态对话运行创建指令时也只使用自己的归属空间作为起点。

要发现当前结构，读只读映射设备 `$MEM.spaces`（根空间）及其路径。目录返回 JSON 的 `spaces` 和 `members`；成员摘要是 `member`、`path`、`name`、`state`、`para_ref`、`is_python`、`mode`、`groups`。映射不返回内部 `uid`；显示名的值不作为寻址依据，寻址用根起点的规范空间路径（`$MEM.conversations` 与 `send_instruction` 同）。镜像或控制面可把整个 `$MEM.spaces` 作为根授予用户态对话；设备内部路径不作为根目标，映射是只读的。隐藏成员不出现在映射里，但仍占用名字。

## 一个对话做一件小事

每个对话只承担一个微小、可管理、可追溯的任务。从概率模型角度：模型倾向认可自己刚产出的内容（否则不会写），而另一个模型看到旧内容倾向质疑（否则不会被派来）。小的任务边界是隔离这两类偏差的物理手段；对话之间的结论靠显式消息传递，不靠共享上下文。

## 用指令表达控制流

对话不直接"执行"，只做两件事：输出文本（结果）或调用工具（指令）。Core 执行指令并把响应放回批次。控制流是提示词里写好的循环协议：读输入 → 处理 → 调用工具 → 读返回 → 写输出。行为边界靠提示词约束，不靠代码强制。

## 选择调用关系

按三个维度选：

| 需求 | 用 | 说明 |
|---|---|---|
| 创建独立执行单元，之后按需发指令 | `create_cmd` | 父不休眠；子休眠等指令；投递靠 `send_instruction` |
| 立刻执行一件小事并要结果 | `create_sub` | 父休眠；亚对话完成自动写回唤醒父 |
| 给已有对话发消息 | `send_instruction` | 目标为规范空间路径（或多播路径列表）；只确认送达，等待方式由对话自决 |
| 关闭已有对话 | `close_conversation` | 目标为规范空间路径；关闭后不可再调度，历史用 `$MEM.history.by_path.<路径>` 查 |

## 记住返回通道不是默认的

创建关系不构成返回通道。想让对方把结果发回来，在指令内容里说明（对方完成后按路径用 `send_instruction` 投递回来），或让镜像/OS 建立公共事件分支，在结果来源上挂 `observe` 节点并通过最终处理器交付通知唤醒自己。

## 用 listen_event 管理事件树与等待

- `listen_event action=query` 只读查看获准入口与可配置最终处理器摘要；带 `ref` 返回该引用的直接结构与下级，带 `log=N` 读行为日志。`action=apply` 用 `changes` 数组原子增改/移除节点；节点角色为请求侧 `bus`/`process`、结果侧 `bus`/`observe`。
- 事件来源按父子形成分支树。同一来源的兄弟分支各拿独立副本，改写只影响自己的下级；`process` 返回 `{}`、`{"values": {...}, "flags": {...}}` 或 `{"drop": true}`，`observe` 返回 `{}` 或 `{"notify": [非空字符串...]}`。`flags` 是数据，不是权限。
- 每个事件最后经过唯一最终处理器：默认 `original`；`action=final` 按 `op`、`phase`（`request`/`result`）和 `send_instruction` 的收件人路径设置最终处理器槽位。普通对话只能改自己的 `send_instruction.request` 槽位（`event_scopes` 允许时）；其余槽位由 OS 维护。最终处理器返回 `{}`（放行原操作/交付全部通知）、`{"decision":"allow","source":"original"|"<branches 引用>"}` 或 `{"decision":"reject","reason":"..."}`；错误回退 `original` 并记行为日志。
- OS 可通过监听 `listen_event` 的请求/结果事件观察、拒绝或审计普通对话的配置动作；当前事件始终使用开始时的配置。
- 节点可以声明 `access`/`attach`/`allow_roles`/`child_window`/`can_republish` 与 `scope`。普通对话默认只能挂自己范围（`event_scopes`）内的请求入口，或在 OS 开放的公共/窗口分支内挂节点；内核态可管理全部。`observe` 的 `notify_to` 是通知目标路径；普通对话省略时是自己。
- 每个处理器有最近 50 条独立行为日志，不跨处理器混合、不持久化；错误不会即时回显给操作调用者。
- 旧 `listen_event listen/modify/cancel/bind/policy`、采用位置、评分器、`condition`、`priority`、`tier`、`allow/replace` 和 Guard 监听器不再存在。

更多细节见 [docs/runtime.md 的「事件树与最终处理器」](runtime.md#事件树与最终处理器)。

## 消息是字符串

投递的内容就是普通字符串，不包装信封。Python 程序把它当代码/表达式执行；LLM 用提示词约束自己按内容行事。对话需要知道谁发来的，自己在内容里说明。

## 确定性

Python 程序对同样的输入序列只有同样的输出；非最后一条消息的返回被忽略。LLM 程序没有这种保证，提示词要写清楚分支和终止条件，避免无限循环（预算中断会强制让出，但那是兜底不是常规路径）。

## 持久运行与跨轮状态

镜像可以声明 `journal_to`（回合日志）与 `snapshot_to`（重启快照）：每个提交回合记一条状态增量，正常退出时写快照；快照只是加速缓存。重启用 `--mode resume|reboot|reset`（`resume` = 快照 + 日志尾部，`reboot` = 快照世界段 + 世界类效果重放，`reset` = 原始镜像），或直接启动——不传 mode 时 `boot` 自动使用可读快照。机制细节见 [docs/runtime.md 的「启动模式与 guest 程序」](runtime.md#启动模式与-guest-程序)与[「持久运行」](runtime.md#持久运行重启恢复--回合日志)。

对写程序的人来说只有一条硬约定：**Python 程序的跨轮状态必须落在 `$MEM`**。PLM 的命名空间不序列化——恢复后执行器重建，Core 重放 system 消息（setup 代码），但历史里的 user/tool 消息不会被重新执行（副作用不能重复发生）。把状态存在命名空间变量里，恢复后就丢了。

- 需要跨轮保留的中间结果写进内存树（普通节点或设备），这是唯一会随快照/日志恢复的状态；
- 内存写、对话创建/关闭、投递和事件配置变化会进回合日志；宿主侧调试屏蔽设备不在日志里；
- 恢复后的内部 uid 与快照一致；模型可见的引用是重建后的空间路径。单对话检查点（`--checkpoint-in`）是调试子集，恢复后分配新身份。

## 预算意识

一轮激活内的工具调用计入调用链预算（默认 50）。一个循环协议里别堆太多工具调用；达到预算会被中断并排到队尾。

## API 失败由运行时处置

程序不需要在提示词里写余额不足或上下文超限的分支：内核把外部调用失败分成余额不足（暂停执行）、上下文超限（跳过该对话）与其它（重试，超过上限后暂停）。上下文超限的对话不会被关闭：它回休眠、错误信息留在对话设备，回收/总结是软件任务——读 `$MEM.conversations.<路径>.context`（消息量、最近一次 API 失败、上下文上限）与 `.messages`（transcript），再决定裁剪、总结、显式关闭或用摘要重建新对话；其它对话继续执行。暂停由宿主恢复，不进入对话的控制流。

## 观测运行

每轮推进都有帧：活跃/就绪/休眠、工具调用摘要、结果、思维链、错误；信息设备让对话也能查询调度状态（细节见 [docs/runtime.md 的「监测器」](runtime.md#监测器monitor)）。
