# 对话

对话是最小可调度执行单元。它由「程序节点 + para + 一条消息历史 + 待发批次」组成；LLM 与 Python 程序在调度上是同类。

## 坐标与身份

模型可见、可寻址的对话身份是**根起点的规范空间路径**（如 `helper`、`team.worker`）；内部标识不出现在工具参数、工具返回、事件视图或观测设备里。

| 概念 | 含义 |
|---|---|
| 规范空间路径 | 归属路径的空间段 + 局部成员名，用点号连接；`send_instruction` / `close_conversation` / 观测设备都用它 |
| 显示名 `name` | 来自程序节点的 `value.name`（可选）；不唯一、不用于寻址；有 name 时 `identity` 常显示它，否则等于路径 |
| 局部名 `member_name` | 同一空间内的单段名字（不能含点）；省略时由内核生成 `~member` 形式，冲突时追加后缀 |

- 创建对话的落点由 `space_path`（相对创建者归属空间的空间路径）与 `member_name`（目标空间中的局部名）决定；两者都省略时进入创建者当前空间，名字自动生成。
- 空间由活对话的归属路径投影出来，内核不保存空间节点；没有单独的建空间/删空间/迁空间指令。最后一个以某路径为前缀的成员离开后，空间消失。
- 同一个空间里，成员名与子空间名共用一个命名空间；冲突（已有同名成员、同名子空间、或路径中间段是成员名）在创建时以 `Error:` 拒绝，不产生对话与空间。
- `$MEM.conversations` 与 `$MEM.spaces` 列出存活且可见的对话/成员；隐藏的宿主对话不出现，但仍占用名字。
- 显示名可以重复；按路径访问总是指向当前持有该路径的成员。对话关闭后路径可以再次被新对话使用，旧历史以路径在本代际日志中查询。

## 状态与调度

| 状态 | 含义 |
|---|---|
| active | 正在推理；全局唯一 |
| ready | 在就绪队列等待 |
| dormant | 休眠，等投递或事件唤醒 |
| finished | 概念态：被 `close_conversation` 关闭；不在调度状态机里，也不在运行期对话表中 |

进入规则：

- 创建：`create_cmd` 子对话进 dormant；`create_sub` 亚对话插到就绪队首立即执行；init/guest 按启动流程。
- 唤醒：`send_instruction`、事件通知把休眠目标送进就绪队列**末尾**；已在就绪队列中则保留队位。
- 中断：被抢占的活跃对话插回**队首**；中断目标直接成为活跃。
- 预算用尽：当前对话放回就绪队列末尾，计数归零。
- 回合结束（无工具调用）：进 dormant。
- 等待亚对话返回：父进 dormant，且**不参与调度**；投递给它的内容只进批次，不唤醒。
- 上下文超限跳过：进 dormant，不关闭。
- 关闭：离开运行期表，事件节点与最终处理器槽位清除，批次丢弃。

`$MEM.scheduler` 的 `active` / `ready` / `dormant` / `budget` / `shutdown_budget` 按路径显示；`ready`/`dormant` 是**集合**（按路径排序），**顺序没有意义**；不要推断下一个执行谁。

## 消息、批次与上下文

| 路径 | 内容 |
|---|---|
| `$MEM.conversations.<路径>` | JSON 摘要：`path`、`identity`、`name`、`mode`、`groups`、`roots`、`tools`、`event_scopes`、`python`、`is_sub`、`para`、`state`、`messages`（条数）、`meta` |
| `$MEM.conversations.<路径>.messages` | 已进入历史的 transcript（`role`/`content`；assistant 带 `tool_calls`/`reasoning_content`，tool 带 `tool_call_id`） |
| `$MEM.conversations.<路径>.batch` | 未消费的待发批次：`{"user_contents": [...], "tool_responses": [{"content","tool_call_id"}]}`，不截断 |
| `$MEM.conversations.<路径>.context` | `{"messages","chars","tool_messages","last_error","context_limit"}` |
| `$MEM.conversations.<路径>.last_turn.events` | 最近一次**已提交**回合的事件摘要，最多 50 条、字段截到 200 字符；运行期缓存，不进快照/日志 |

- 工具响应先进入批次，下一轮推理前才写进历史；被投递的用户消息也先进批次。
- 单字段读取支持 `identity` / `path`（返回路径）、`name`、`mode`、`groups`、`roots`、`meta`、`tools`、`event_scopes`、`context`、`messages`、`batch`、`last_turn`，以及 `.meta.<键>` 与 `.last_turn.events`；`groups`/`tools`/`roots`/`meta` 返回 JSON 文本。摘要里的 `state`/`python`/`is_sub`/`para` 读完整 `<路径>` 摘要获取。
- `$MEM.conversations` 根列表按状态分组，每行给 `path=... name=... para=... python=... mode=... groups=...`；关闭的对话不在列表里。
- `.context.last_error` 是最近一次 API 失败的分类信息（类别/消息/状态码/上下文上限等）；成功一轮后清空。
- **历史与批次的区别**：历史是“已经发生的对话”，批次是“已经送达但还没被处理的输入”。想总结/回收对话，读 `.context` + `.messages`；想知道它下一步会看到什么，读 `.batch`。

## 创建

### create_cmd

```text
create_cmd {system_ref: "$MEM.work.helper", para_ref: "$MEM.work.helper_para",
            member_name: "helper"}
→ Success created: helper
```

- 子对话立即休眠，等 `send_instruction`；父继续执行。
- 子有独立预算、独立生命周期；父关闭不影响子。
- 没有默认返回通道：子结束时的纯文本不写回父、不自动进 `$outputs`。要结果就在投递内容里说明完成后按路径投递回来，或写 `$MEM` 由等待方读/订阅事件。
- 省略 `member_name`（及 `space_path`）时自动生成局部名，实际路径以回执为准。

### create_sub

```text
create_sub {system_ref: "$MEM.work.worker", user_ref: "$MEM.work.task",
            para_ref: "$MEM.work.worker_para"}
```

- 父让出；子立即执行；子结束本轮时最后输出成为父对应 `create_sub` 的工具响应；子个体删除。
- 父等待期间不参与调度；同一轮多个 `create_sub` 等全部返回才恢复，父子之间不插其他对话。
- 子不能向祖先投递、不能关闭祖先、不能跨模式；共享父的预算链。
- 子被关闭/上下文超限跳过 → 父收到 `Error:` 响应；子用完即删，之后 `send_instruction` 按路径报“不存在”。

### init / guest 角色

- init 是 0 号对话，冷启动/reboot 创建并运行；resume 模式不跑 init。
- `meta.guest_programs` 声明的 guest 角色（`resume` / `idle` / `shutdown`）在 init 之后按固定顺序创建内核态对话，写 `attrs["guest_role"]` 并注册同名中断向量。
- Python 角色入口是 `yield from <角色>()`，LLM 角色收到角色名 + 数据行。
- 声明的 guest 角色在快照里找不到时拒绝 resume，不允许补建；只能 reboot/reset。

## 投递

```text
send_instruction {target: "helper", content: "请处理 $MEM.work.task，完成后投递回 <你的路径>"}
```

- 内容原样进入目标批次；目标若休眠则进就绪队列末尾，已在就绪队列中则保留队位；调用者继续。
- 多播先整体校验存在性与开启状态；部分目标被拦截/处理失败不阻断其他目标。
- 不能发自身；亚对话不能发祖先；隐藏对话按不存在处理。
- 投递只保证送达；不保证执行、不保证回复。
- **等待返回的父对话**：如果父在等 `create_sub`，投递给它的内容只进批次、不唤醒；亚对话返回后父立即运行，届时一起消费。事件通知同理。

## 关闭

```text
close_conversation {target: "helper"}
```

- 参数是规范空间路径；从 `$MEM.conversations`、`$MEM.spaces` 或创建回执里拿。
- 关闭后：不可调度/调用；离开运行期表；该对话拥有的事件节点与最终处理器槽位级联移除、行为日志清除；PLM 状态释放；未执行批次丢弃；响应说明是否丢弃。
- 可关闭自身；亚对话不能关闭祖先；用户态不能关闭内核态。被关闭目标不存在/隐藏时返回 `Error:`。
- 关闭亚对话时，等待中的父收到 `Error: 亚对话（<路径>）在返回结果前被关闭`。
- 关闭普通对话不会自动通知其父/子；子对话（`create_cmd`）是独立个体，不级联删除。
- 历史留在 `$MEM.history.by_path.<路径>`（日志为权威）；`$MEM.conversations` 不再列出它。

## 事件配置与对话

- 对话默认事件范围 `caps.event_scopes` 决定自己可从事件树看到/操作的入口：`own_requests` 给自己的请求根，`inbound_send` 给自己的 `send_instruction.request`。内核态不受限。
- 普通对话可以修改自己的 `send_instruction.request` 最终处理器槽位（需 `inbound_send`）；其它槽位与结果槽位由 OS 维护。事件树节点管理与最终处理器配置都在 `listen_event` 中，不写对话设备。
- 关闭对话会清掉它拥有的全部事件节点、以它为目标的最终处理器槽位和行为日志；节点/最终处理器细节见 `$MEM.manual.events`。

## 预算

- 每轮激活有 `instruction_budget` 条工具调用预算；base 镜像配的是 100（镜像未配时默认 50）。
- 每条工具调用计 1；纯文本不计。
- 达到预算：本轮已产生的工具调用全部执行完、响应进批次，对话被放到就绪队列末尾，计数归零。
- 同一调用链共享：亚对话与父共享；`create_cmd` 子对话独立；链断开（选中另一个无关对话）时重新计数。
- 关机等待期间（镜像声明 `shutdown` 角色时），非 shutdown 对话共享一份固定的关机预算；用尽即补一枚 `shutdown` 中断交给 guest-shutdown，详见 `$MEM.manual.os` / `$MEM.manual.lifecycle`。
- 预算不是错误；不要为“避免预算”而把多条操作塞进一条指令——指令不支持批量。

## API 失败

外部模型调用失败由内核处置，不需要在提示词里写分支：

| 分类 | 判据 | 处置 |
|---|---|---|
| 余额不足 | HTTP 402，或消息含 `insufficient_quota` / `insufficient balance` / `余额` / `billing` / `payment` / `credit` | 暂停执行：不重试、不关闭对话；宿主恢复后继续 |
| 上下文超限 | HTTP 400/413/422 且消息含 `context_length_exceeded` / `maximum context length` / `context window` / `too many tokens` / `exceeds the maximum` / `上下文` / `token limit` | 跳过该对话：不关闭、不重试、不消费批次；普通对话回休眠；亚对话给父补 `Error:` 后删除；错误写进 `.context` |
| 其它 | 网络、鉴权、超时、普通限流等 | 重试同一轮；连续失败超过上限（默认 5，即第 6 次失败）后暂停 |

- 成功执行一轮后，该对话的连续失败计数清零。
- 暂停时 `run()` 在安全点返回；宿主负责恢复。暂停期间对话不推进，但已挂起的 `shutdown` 等中断仍会在安全点派发。
- 上下文超限后的回收/总结是软件任务：读 `.context` 与 `.messages`，决定裁剪、总结、显式关闭或用摘要重建新对话。
- 失败回合不提交历史与日志；重试同一轮是干净的。

## 名字

- 名字来自程序节点的 `value.name`（可选）；显示名不唯一，不用于寻址。
- 没有“按名字查对话”的指令；要按名字找，读 `$MEM.conversations` / `$MEM.spaces` 自己匹配，但随后发送/关闭仍用匹配到的**规范空间路径**。
- 亚对话的显示名同样可选，身份坐标是它的规范空间路径，用完即删。

## 操作员对话（隐藏宿主对话）

- 宿主控制台使用的保留对话；对普通对话隐藏：不出现在 `$MEM.conversations` / `$MEM.scheduler` / `$MEM.caps` / `$MEM.spaces`，按它的路径 `send_instruction` / `close_conversation` 也按不存在处理。
- 隐藏由对话 `attrs` 决定（宿主标记 `host="console"`、`hidden="1"`），不是内存树节点；隐藏只是显示与寻址策略，不影响恢复。
- 初始在休眠队列，只有中断能激活；它活跃就等于全局暂停（其他对话不推进）。宿主用 `operator` 中断让它接管。
- 它的 `caps` 是完整权限且不是创建时固定的：模块目录变化后按当前可授予目录刷新导入白名单（普通对话不追溯）。
- 面板的命令台以它的身份按路径 `send_instruction` 给目标对话，然后让它让出。
- 普通对话不应依赖它；需要操作员介入时，把请求写进约定节点或投递给已知的操作员通道（如果你被授予）。

## 历史设备

```text
$MEM.history                     # 本代际记录摘要、最近结束的路径、读法
$MEM.history.recent              # 最近结束/删除的路径（JSON 数组，最多 20）
$MEM.history.by_path.<路径>       # 摘要：path/name/parent/para_ref/is_python/mode/created_seq/closed_seq/end/message_count
$MEM.history.by_path.<路径>.messages  # 完整消息 JSON
```

- 历史以回合日志为权威；没有挂日志（镜像没声明 `journal_to`）时读根得到“未挂载日志”，没有历史记录。
- `by_path.<路径>` 按规范空间路径查询本代际历史；关闭的对话与删除的亚对话都会在历史里留下 `end`（`closed` / `deleted`）。
- 首次结束/删除的路径进入 `.recent`；存活对话的 transcript 在 `$MEM.conversations.<路径>.messages`。

## 一个对话的完整生命周期

```text
创建（分配规范空间路径，dormant 或 ready）
  → 被投递/被调度（ready → active）
  → 推理：工具调用 → 响应进批次 → 继续；或纯文本 → 本轮结束
  → dormant（等下一次投递/事件）
  → 再次唤醒……
  → close_conversation(target=路径)：finished，离开运行期表，事件节点/槽位清除，批次丢弃
  → 历史留在 $MEM.history.by_path.<路径>
```

`create_sub` 的亚对话是短生命周期变体：创建 → 立即执行 → 返回输出写回父 → 个体删除；没有“之后再次投递”的阶段。
