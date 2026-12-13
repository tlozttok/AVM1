# 对话

对话是最小可调度执行单元。它由「程序节点 + para + 一条消息历史 + 待发批次」组成；LLM 与 Python 程序在调度上是同类。

## 身份

| 标识 | 何时分配 | 是否可变 | 用途 |
|---|---|---|---|
| `cid` | 创建时取当前最小空闲非负整数 | 关闭后释放、可复用 | 运行期寻址、`send_instruction`、设备字段 |
| `uid` | 创建时分配 `u<代际>-<序号>` | 不变 | 关闭对话、历史查询；`close_conversation` 只认它 |
| `name` | 程序节点 `value.name`（可选） | 运行期不改 | 身份显示；不唯一，冲突用 cid 消歧 |

- 没有 name 的对话身份是「父身份#cid」；根对话无 name 时身份 = cid。
- 操作员对话 cid=`-1`，uid 形如 `u<代际>-panel`；不参与正常分配，对普通对话隐藏。
- 关闭对话后，旧 cid 可被新对话复用；旧 uid 进入历史，不再对应存活个体。

## 状态与调度

| 状态 | 含义 |
|---|---|
| active | 正在推理；全局唯一 |
| ready | 在就绪队列等待 |
| dormant | 休眠，等事件/投递唤醒 |
| finished | 概念态：被 `close_conversation` 关闭；不在调度状态机里 |

进入规则：

- 创建：`create_cmd` 子对话进 dormant；`create_sub` 亚对话插到就绪队首立即执行；init/guest 按启动流程。
- 唤醒：`send_instruction`、事件 `notify` 进就绪队列**末尾**。
- 中断：被抢占的活跃对话插回**队首**；中断目标直接成为活跃。
- 预算用尽：当前对话放回就绪队列末尾，计数归零。
- 回合结束（无工具调用）：进 dormant。
- 等待亚对话返回：父进 dormant，且**不参与调度**；投递给它的内容只进批次。
- 上下文超限跳过：进 dormant，不关闭。
- 关闭：离开运行期表，cid 释放。

`$MEM.scheduler` 的 `ready`/`dormant` 是集合（按 cid 排序），**顺序没有意义**；不要推断下一个执行谁。

## 消息、批次与历史

一个对话有三份可观察的状态：

| 路径 | 内容 |
|---|---|
| `$MEM.conversations.<cid>.messages` | 已进入历史的 transcript（`role`/`content`；assistant 带 `tool_calls`/`reasoning_content`，tool 带 `tool_call_id`） |
| `$MEM.conversations.<cid>.batch` | 未消费的待发批次：`{"user_contents": [...], "tool_responses": [{"content","tool_call_id"}]}`，不截断 |
| `$MEM.conversations.<cid>.context` | `{"messages","chars","tool_messages","last_error","context_limit"}` |

- 工具响应先进入批次，下一轮推理前才写进历史。
- 被投递的用户消息也先进批次。
- `$MEM.conversations.<cid>` 详情给身份、状态、模式、组、根名、工具数、消息数、meta 键。
- `.groups` / `.roots` / `.meta` 是 JSON；`.mode` / `.tools` 也可单读。
- `.last_turn.events` 是最近一次**已提交**回合的事件摘要，最多 50 条、target/source 截到 200 字符；不进快照/日志，重启后为空。
- `.context.last_error` 是最近一次 API 失败的分类信息（category/message/status_code/context_limit/at）；成功一轮后清空。

**历史与批次的区别**：历史是“已经发生的对话”，批次是“已经送达但还没被处理的输入”。想总结/回收对话，读 `.context` + `.messages`；想知道它下一步会看到什么，读 `.batch`。

## 创建

### create_cmd

```text
create_cmd {system_ref: "$MEM.work.helper", para_ref: "$MEM.work.helper_para"}
→ Success created: cid=12
```

- 子对话立即休眠，等 `send_instruction`。
- 父继续执行；子有独立预算、独立生命周期；父关闭不影响子。
- 没有默认返回通道：子结束时的纯文本不写回父、不自动进 `$outputs`。
- 要结果：在投递内容里约定“完成后投递回 cid=N”，或让子写 `$MEM` 并由父监听。

### create_sub

```text
create_sub {system_ref: "$MEM.work.worker", user_ref: "$MEM.work.task", para_ref: "$MEM.work.worker_para"}
```

- 父让出；子立即执行；子结束本轮时最后输出成为父的工具响应；子个体删除。
- 父等待期间不参与调度；同一轮多个 `create_sub` 等全部返回。
- 子不能向祖先投递、不能关闭祖先、不能跨模式。
- 子被关闭/上下文超限跳过 → 父收到 `Error:` 响应。
- 子用完即删，之后 `send_instruction` 报“对话不存在”。

### init / guest 角色

- init 是 0 号对话，冷启动/reboot 创建；resume 模式不跑 init。
- guest 角色 `resume` / `idle` / `shutdown` 在 init 之后按固定顺序创建，写 `attrs["guest_role"]`，注册同名中断向量。
- guest 对话是内核态；Python 角色入口是 `yield from <role>()`，LLM 角色收到角色名 + 数据行。
- 声明的 guest 角色在快照里找不到时拒绝 resume，不允许补建（会错位 cid）；只能 reboot/reset。

## 投递

```text
send_instruction {cid: 12, content: "请处理 $MEM.work.task，完成后投递回 cid=7"}
```

- 内容原样进入目标批次；目标若休眠则进就绪队列末尾；调用者继续。
- 多播先整体校验；部分目标被拦截不阻断其他。
- 不能发自身；亚对话不能发祖先；隐藏对话按不存在处理。
- 投递只保证送达；不保证执行、不保证回复。

**等待返回的父对话**：如果父在等 `create_sub`，投递给它的内容只进批次、不唤醒；亚对话返回后父立即运行，届时一起消费。事件 `notify` 同理。

## 关闭

```text
close_conversation {uid: "u12-4"}
```

- 参数是历史 UID，不是 cid；从 `$MEM.conversations` 或关闭响应里拿。
- 关闭后：不可调度/调用；cid 释放；监听器撤销；PLM 状态释放；未执行批次丢弃；响应说明是否丢弃。
- 可关闭自身；亚对话不能关闭祖先；用户态不能关闭内核态。
- 关闭亚对话时，等待中的父收到 `Error: 亚对话（cid=N）在返回结果前被关闭`。
- 关闭普通对话不会自动通知其父/子；子对话（`create_cmd`）是独立个体，不级联删除。
- 历史留在 `$MEM.history.by_uid.<uid>`（日志为权威）；`$MEM.conversations` 不再列出它。

## 预算

- 每轮激活有 `instruction_budget` 条工具调用预算；base 镜像配的是 100。
- 每条工具调用计 1；纯文本不计。
- 达到预算：本轮已产生的工具调用全部执行完、响应进批次，对话被放到就绪队列末尾，计数归零。
- 同一调用链共享：亚对话与父共享；`create_cmd` 子对话独立；链断开（选中另一个无关对话）时重新计数。
- 预算不是错误；不要为“避免预算”而把多条操作塞进一条指令——指令不支持批量。

## API 失败

外部模型调用失败由内核处置，不需要在提示词里写分支：

| 分类 | 判据 | 处置 |
|---|---|---|
| 余额不足 | HTTP 402，或消息含 `insufficient_quota` / `insufficient balance` / `余额` / `billing` / `payment` / `credit` | 暂停执行：不重试、不关闭对话；宿主恢复后继续 |
| 上下文超限 | HTTP 400/413/422 且消息含 `context_length_exceeded` / `maximum context length` / `context window` / `too many tokens` / `exceeds the maximum` / `上下文` / `token limit` | 跳过该对话：不关闭、不重试、不消费批次；普通对话回休眠；亚对话给父补 `Error:` 后删除；错误写进 `.context` |
| 其它 | 网络、鉴权、超时、普通限流等 | 重试同一轮；连续失败超过上限（默认 5，即第 6 次失败）后暂停 |

- 成功执行一轮后，该对话的连续失败计数清零。
- 暂停时 `run()` 在安全点返回；宿主负责恢复。暂停期间对话不推进，但已挂起的 shutdown 等中断仍会在安全点派发。
- 上下文超限后的回收/总结是软件任务：读 `.context` 与 `.messages`，决定裁剪、总结、显式关闭或用摘要重建新对话。
- 失败回合不提交历史与日志；重试同一轮是干净的。

## 名字

- 名字来自 settingup 节点的 `name`；`python` 节点也可以有 `name`（`create_cmd` 会读）。
- 名字不唯一；`$MEM.conversations` 总是带 cid，冲突时用 cid。
- 没有“按名字查 cid”的指令；要按名字找，读 `$MEM.conversations` 自己匹配。
- 亚对话身份是「父身份#cid」，没有自己的 name。

## 操作员对话（cid = -1）

- 宿主控制台持有的保留对话；**对普通对话隐藏**：不出现在 `$MEM.conversations` / `$MEM.scheduler` / `$MEM.caps` 列表，不可 `send_instruction` / `close_conversation`，`$conv.-1` / `$batch.-1` 按不存在处理。
- 隐藏由对话 `attrs` 里的 `hidden="1"` 决定，不是由 cid 决定；但 `-1` 是保留值，正常分配不会产生。
- 初始在休眠队列，只有中断能激活；它活跃就等于全局暂停（其他对话不推进）。
- `caps` 是完整权限，且不是创建时固定的：模块目录变化后刷新导入白名单。
- 宿主用 `operator` 中断让它接管；面板在操作员通道上阻塞等待，系统即处于空闲态。
- 面板的命令台以它的身份 `send_instruction` 给目标对话，然后让它让出。
- 普通对话不应依赖它；需要操作员介入时，把请求写进约定节点或投递给已知的操作员通道（如果你被授予）。

## 历史设备

```text
$MEM.history                    # 本代际记录数、最近结束的 UID、读法
$MEM.history.recent             # 最近结束的 UID（JSON 数组，最多 20）
$MEM.history.by_uid.<uid>       # 摘要：cid/结束时 cid/name/parent_uid/para_ref/mode/created_seq/closed_seq/end/message_count
$MEM.history.by_uid.<uid>.messages  # 完整消息 JSON
```

- 历史以回合日志为权威；没有挂日志（镜像没声明 `journal_to`）时读根得到“没有历史记录”。
- UID 在本代际内唯一；`reset` 归档日志、开新代际，旧代际不跨代际查询。
- 已关闭对话的 `.messages` 在历史里；存活对话的 transcript 在 `$MEM.conversations.<cid>.messages`。

## 一个对话的完整生命周期

```text
创建（cid/uid 分配，dormant 或 ready）
  → 被投递/被调度（ready → active）
  → 推理：工具调用 → 响应进批次 → 继续；或纯文本 → 本轮结束
  → dormant（等下一次投递/事件）
  → 再次唤醒……
  → close_conversation(uid)：finished，cid 释放，监听撤销，批次丢弃
  → 历史留在 $MEM.history.by_uid.<uid>
```

`create_sub` 的亚对话是短生命周期变体：创建 → 立即执行 → 返回输出 → 个体删除；没有“之后再次投递”的阶段。
