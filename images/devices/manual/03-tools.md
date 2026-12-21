# 十条指令

工具面固定十条，不多不少。宿主控制台永远拿全量；对话看到的是自己的 `caps.tools` 子集。模型看到的 schema、Python 程序注入的函数、Core 实际调度的检查三处一致。

模型可见的对话坐标是**根起点的规范空间路径**（如 `helper`、`team.worker`）；没有按整数或内部标识寻址的入口，工具返回、事件视图和观测设备也不暴露内部标识。

## 共同协议

- 参数是一个 JSON 对象。**未声明的参数键会被忽略**；声明过的键按 JSON Schema 校验必填与类型，不合格直接 `Illegal: ...`，且不产生事件，指令不会执行。
- 每次工具调用只写一条工具响应。失败也是响应，不是异常；对话保持活跃，可以继续调用。
- 返回是字符串。以这些前缀开头时含义固定：

| 前缀 | 含义 |
|---|---|
| 无前缀 / `Success ...` | 成功；具体文本见各指令 |
| `Error:` | 世界与期望不符（不存在、类型不符、链接坏、设备拒绝、最终处理器显式拒绝）——换办法，不要重试同一参数 |
| `Illegal:` | 参数在入口可判定为不合法（语法、必填、枚举、越权用法）——改参数再试 |
| `Error: 工具 <名> 未授权给本对话` | 该指令不在你的 `caps.tools` 里 |
| `（该工具调用未执行）` | 协议层拒绝（未知工具名、参数不是合法 JSON、缺调用配对标识），细节只在宿主 stderr |

- **请求事件在参数入口校验之后、实际操作之前分发。** 参数本身不合法会直接得到 `Illegal:`，没有事件；参数合法后，地址不存在、类型不符等世界问题仍可能让操作失败并返回 `Error:`。
- 请求最终处理器可以 `reject` 本次操作，调用者得到 `Error: 最终处理器拒绝`（或附原因）；这比实际执行早，操作不发生。分支处理器的 `process`/`observe` 失败只影响该分支和其通知，不会改变工具回执。
- 未知工具名不会执行，也不会报“未知工具”给你；你只会看到占位响应。检查工具名拼写与自己的工具集。
- 每轮激活的工具调用计入预算。预算用尽时不会报错，你会被让出、排到队尾，下一轮继续。
- 事件节点、最终处理器与行为日志见 `$MEM.manual.events`。

## 1. memory_read

```text
memory_read {ref: "$MEM.a.b"}
```

读内存或设备。`ref` 必须以 `$` 开头。str 返回原文；dict 返回键列表与描述；list 返回长度/元素类型/描述；设备返回自述或设备子路径的结果；只读设备的字段也可返回 JSON 文本。

- 读设备可能触发动作（`$MEM.inputs.next` 阻塞等一行；`$MEM.AVMRepo.read."x"` 读文件）。
- 读容器不展开子节点。
- 路径不存在 → `Error:`；根名未授予/拼错 → `Error: 引用根不可用…`；受限对话用设备简写或未知根名同样按根不可用/无此根处理；内核态无法识别的引用前缀 → `Illegal: 无法识别的引用前缀…`。
- 读到的值不是字符串时不能作为工具响应 → `Error: … 的值是 <类型>，不能作为工具响应`。
- 根起点坐标：读 `$whoami` / `$whoami.<字段>` 看本对话自述；读 `$MEM.conversations.<路径>` 看对话摘要；读 `$MEM.spaces.<路径>` 看空间投影。

## 2. memory_write

```text
memory_write {ref: "$MEM.a.b", content: "文本"}
```

写一个**已存在**的地址；不建节点、不建中间路径。

- str：替换内容，保留 ctrl。返回 `Success set: <ref>`。
- dict/list：改描述的 meta，不是加键/追加。返回 `Success set: <ref>`。
- list 的 `ref` 末段是 `-1`：追加一个 str，返回 `Success appended str at <真实地址>`。地址里的下标是追加后的真实下标。
- 设备：交给设备解释；成功返回通常是 `Success set: <ref>`，具体看设备。
- 内容必须是字符串（schema 强制）；`content` 里可以有换行与任意 Unicode。
- `memory_write` 到 `$MEM.control`：唯一控制写入口，见第 10 节之后的说明与 `$MEM.manual.devices`。

常见失败：末段不存在、中间段不存在（`Error: 路径不存在…`）、字典上用 `-1`（`Illegal`）、列表同类规则不符（`Error`）、设备拒绝（`Error`）。请求值可被事件树 `process` 分支改写，但只有最终处理器选择该候选时才生效。

## 3. memory_make

```text
memory_make {ref: "$MEM.a", key: "b", mem_type: "dict"}
```

在父容器里创建新键。`ref` 是父路径；`key` 是单段键名（不能含点、不能空）；`mem_type` 是 `str` / `dict` / `list`。

- 只创建、不覆盖；键已存在（含设备挂载点）→ `Error: 地址已存在…`。
- `ref` 上缺失的中间段会自动补建（下一段是 `-1` 建 list，否则 dict）；链上任一失败不留半成品。
- 列表的 `key` 只能是 `-1`（追加）；追加元素必须与已有元素同类型。
- 成功返回 `Success created <type> at <最终地址>, key='<key>'`；`key="-1"` 时返回不带 `key=` 的 `Success created <type> at <最终地址>`。
- 新节点不带 ctrl；程序节点要再用 `edit_metadata` 设 `type`。
- 设备路径下不能创建新键。

## 4. memory_delete

```text
memory_delete {ref: "$MEM.a.b"}
```

只删 str 叶子、空容器、指向 `$MEM` 树节点的链接。

- 非空容器 → `Error: 非空容器不能删除…`；根、挂载点、指向设备的链接、设备空间路径 → `Illegal` / `Error:`。
- 删除链接节点保留其目标；中间段跟随链接，最终段不跟随。
- 列表元素删除后后续下标前移，响应给出被删位置。
- 整棵子树删除不存在；从叶子往上删。
- 成功返回 `Success deleted <type> at <ref>`。
- 删除内存节点不会移除针对该路径配置的事件节点；事件节点按事件树的 `scope` 与引用字符串匹配。

## 5. edit_metadata

```text
edit_metadata {ref: "$MEM.a", type: "get"}
edit_metadata {ref: "$MEM.a", type: "set", key: "type", value: "python"}
edit_metadata {ref: "$MEM.a", type: "del", key: "type"}
```

编辑节点的 ctrl（`dict[str,str]`），不是可寻址子树。

- `get` 无 key：整个 ctrl 的 JSON（空 ctrl 是 `{}`）；有 key：该值，缺失 → `Error: ctrl 中没有键 x`。
- `set`：key 非空、value 必须给（可为空串）；成功 `ctrl.<key> = <repr> 已写入`（`type=set` 的 `value` 是事件树可写字段）。
- `del`：key 必需且存在；成功 `ctrl.<key> 已删除`。
- 设备/伪地址 → `Error: … 不是带控制数据的节点`。
- 只改取值，不做语义校验：把 `type` 设成什么都可以，直到消费者（`create_cmd`/`create_sub`/`listen_event`）才拒绝。

## 6. create_cmd

```text
create_cmd {system_ref: "$MEM.sys.programs.helper", para_ref: "$MEM.sys.para.assistant"}
create_cmd {system_ref: "$MEM.sys.programs.helper", para_ref: "$MEM.sys.para.assistant",
            member_name: "helper"}
create_cmd {system_ref: "$MEM.sys.programs.helper", para_ref: "$MEM.sys.para.assistant",
            space_path: "team", member_name: "worker"}
```

创建一个独立子对话，立即让它休眠；本对话继续执行，不等待结果。

- `system_ref` 必须是 `ctrl.type=settingup` 或 `python` 的 dict 节点，且 `value.content` 是字符串。
- `para_ref` 必须是 `ctrl.type=para` 的 dict 节点。
- 可选 `space_path` 是相对创建者归属空间的空间路径（点号分隔，按空间名解析，不按 `$` 引用）；省略或空串表示与创建者同属当前空间。`member_name` 是目标空间中的局部名；省略时内核生成 `~member` 形式的名字并处理冲突。
- 同空间里成员名与子空间名共用命名空间；冲突或非空路径已占名 → `Error:`，不创建对话与空间。
- 创建前交叉校验命名空间：Python 程序的 `model` 必须是 PLM 注册名；settingup 程序的 `model` 必须是该 `api`/`provider` 清单里的 LLM 模型名（清单取不到时只警告）。配错 → `Error:`/`Illegal:`，不创建。
- 成功返回 `Success created: <规范空间路径>`（如 `Success created: helper` 或 `Success created: team.worker`）。之后用 `send_instruction` 按这条路径投递第一条指令，它才会运行。
- 子对话休眠、等投递；有独立预算与生命周期，父结束不影响它。创建关系不构成返回通道：子结束时的纯文本输出没有落点（不写回父、不自动进 `$MEM.outputs`）；要留痕让子自己 `memory_write`。
- 子对话的显示名取程序节点的 `value.name`（可选），但显示名不用于寻址；路径才是坐标。

## 7. create_sub

```text
create_sub {system_ref: "$MEM.sys.programs.worker", user_ref: "$MEM.work.task",
            para_ref: "$MEM.sys.para.assistant"}
```

创建亚对话并同步等待：本对话本轮立即让出，亚对话马上执行；它结束本轮时，最后输出写回本对话对应的工具响应，亚对话个体删除，本对话恢复。

- `user_ref` 必须指向 str 节点；内容作为亚对话的首条用户消息。`space_path`/`member_name` 规则同 `create_cmd`。
- 成功时**没有普通创建回执**：父进入等待（历史里留下未答的 `create_sub` 工具调用），子结束后父收到结果字符串作为该调用的响应。
- 亚对话共享本对话的预算链；不能跨模式；不能向父/祖先投递、不能关闭祖先；不能把亚对话发给祖先/主对话。
- 同一轮可声明多个 `create_sub`，父等全部返回才恢复；早完成的不提前唤醒父。等待中的父不参与调度，别人投递给它的内容与事件通知只进批次、不唤醒它。
- 亚对话被关闭/上下文超限跳过 → 父收到 `Error: 亚对话（<规范路径>）在返回结果前被关闭`（或带原因）。
- 亚对话用完即删：完成写回、或被关闭后个体立即从运行期表移除（其子亚对话级联删除），之后按路径投递会报“不存在”。亚对话不能关闭主对话（`Illegal:`）。

## 8. send_instruction

```text
send_instruction {target: "helper", content: "请做 X，完成后把结果投递回 <你的路径>"}
send_instruction {target: ["alpha", "beta"], content: "同步通知"}
```

按规范空间路径投递内容；内容原样进入目标的待发批次并唤醒它（除非它在等亚对话返回）。调用者继续执行，不自动等待。

- `target` 是字符串路径或路径数组；空列表 → `Error: send_instruction 失败：目标列表为空`；非字符串/空路径 → `Error: send_instruction 失败：目标必须是非空路径…`。
- 路径指向当前持有该名字（规范路径）的对话；同名显示名不作寻址依据。
- 多播先整体校验存在性与开启状态：任一不存在、已关闭或被隐藏 → 整体失败，一条都不投，返回 `Error: send_instruction 失败：对话 <路径> 不存在`（或 `已关闭`）。全部通过后逐个投递，单个目标被请求最终处理器拦截/处理失败不阻断其他目标。
- 不能发给自身（`Illegal: send_instruction 不允许自我投递`）；亚对话不能发给主对话/祖先（`Illegal: send_instruction 失败：亚对话不能向主对话发送消息，只能用 create_sub 的返回通道`）；隐藏的宿主对话路径按不存在处理。
- 回报文本：
  - 单目标成功：`已投递到 <路径>`
  - 多目标全部成功：`已投递到 [<路径1>, <路径2>, ...]`（数组表示）
  - 部分成功：`已投递到 [<成功路径...>]（x 个被拦截，y 个处理失败）`
  - 全部失败/被拦截：返回第一条 `Error:`（如请求最终处理器拒绝的文本）。
- 发送者能设置的是每个收件人的请求事件与收件人自己的最终处理器槽位；最终处理器拒绝会让该收件人未送达并计入被拦截。
- 投递只保证送达，不保证回复。要结果就在内容里约定回投，或让接收方走事件通知。目标存在性/路径用 `$MEM.conversations` 或 `$MEM.spaces` 查。

## 9. close_conversation

```text
close_conversation {target: "helper"}
```

内核级关闭对话（可关闭自身）。参数 `target` 是规范空间路径。

- 关闭后：不可再调度/投递；离开运行期表与 `$MEM.conversations` 列表；该对话拥有的事件节点与最终处理器槽位级联移除、行为日志清除；PLM 状态释放；未执行输入批次丢弃。
- 成功：`对话 <路径> 已关闭（finished）`，若有未执行批次/仍在就绪队列则附 `，其待执行批次已丢弃`。
- 目标不存在或被隐藏：`Error: 对话 <路径> 不存在`；亚对话不能关闭祖先：`Illegal: close_conversation 失败：亚对话不能关闭主对话，只能通过返回通道结束`；用户态不能关闭内核态对话：`Illegal: 用户态对话不能关闭内核态对话（目标 <路径>）`。
- 关闭亚对话时，等待中的父收到 `Error: 亚对话（<路径>）在返回结果前被关闭`；关闭普通对话不会自动通知它的父/子（子对话是独立个体，不级联删除）。
- 历史留在 `$MEM.history.by_path.<路径>`（日志为权威）；关闭的对话不再出现在 `$MEM.conversations` 列表里。

## 10. listen_event

```text
listen_event {action: "query"}
listen_event {action: "query", ref: "listener:3", log: 5}
listen_event {action: "apply", changes: [
  {"op": "add", "parent": "memory_write.request", "role": "process",
   "name": "guard", "handler_ref": "$MEM.handlers.guard"}
]}
listen_event {action: "final", op: "memory_read",
              handler_ref: "$MEM.sys.handlers.avmrepo_policy"}
listen_event {action: "final", op: "send_instruction",
              handler_ref: "$MEM.handlers.inbox"}
listen_event {action: "final", op: "memory_write", handler_ref: null}
```

查看与配置事件树、唯一最终处理器。只有 `query` / `apply` / `final` 三个动作；事件树节点角色为请求阶段的 `bus`/`process` 与结果阶段的 `bus`/`observe`。完整契约、节点字段、scope/访问窗口、权限与行为日志见 `$MEM.manual.events`，这里只列操作面。

- `action=query`：只读。无 `ref` 返回获准根入口与最终处理器摘要 `{"roots": [...], "finalizers": [...]}`；带 `ref` 返回该引用及直接子结构；带 `log=N` 读节点或最终处理器的最近 N 条行为日志（`0..50`）。成功返回 JSON 文本；权限不足/引用不可用返回 `Error:`。
- `action=apply`：`changes` 数组原子增/改/移除节点，成功返回 `事件树已更新`；批内任一步失败整批回滚并返回 `Error:`。`add` 需要 `parent` 与 `role`（`process`/`observe` 还需 `handler_ref`）；`update` 给 `ref` 与字段；`remove` 给 `ref`。处理器节点在登记时抄代码与导入快照，改内存里的 handler 节点不会自动生效。
- `action=final`：按 `op`、`phase`（缺省 `request`）配置唯一最终处理器槽位；`send_instruction` 按 `target` 收件路径分槽，省略 `target` 表示自己的收件槽位。`handler_ref` 为非空引用时设置/替换（返回 `最终处理器已更新`）；`handler_ref: null` 清除（`最终处理器已清除` / `最终处理器原本为 original`）；省略 `handler_ref` 更新已有槽位的 `params`。普通对话只能改自己的 `send_instruction.request` 槽位（需 `event_scopes` 含 `inbound_send`），其它槽位与结果槽位只有内核态可配。
- `apply`/`final` 本身产生 `listen_event` 请求与结果事件，经当时的 `listen_event` 最终处理器通过后才提交；提交写一条 `event_config_replace` 日志效果，配置版本为 `2`。配置只影响后续事件。
- 入口参数形状错误（动作非三值、`apply` 缺 `changes`、`final` 缺 `op` 等）是 `Illegal:`；配置校验/权限失败与最终处理器拒绝返回 `Error:`。

## 指令之外：你还能做什么

- **读设备**：设备是唯一的外部接口；设备自述写明了动作语法。
- **写控制面**：`memory_write` 到 `$MEM.control`（内核态），一次一个 JSON 动作；对话动作使用 `path`。
- **写模块注册**：`memory_write` 到 `$MEM.module_loader`（JSON 命令）。
- **写设备**：例如 `$MEM.outputs.out` 追加输出、`$MEM.device_loader.request.<名字>` 申请装设备。
- **改节点类型**：`edit_metadata` 设 `ctrl.type`，再用 `create_cmd` / `create_sub` 消费（事件处理器节点由 `listen_event` 消费）。
- **事件管理**：读/配事件树与最终处理器只用 `listen_event`，没有独立的事件设备。

## 工具面裁剪

- 模型看到的工具 schema 只含 `caps.tools` 里的指令。
- Python 程序注入的工具函数也只含这些；程序里 `yield from` 未授权工具会在编译期被 `SecurityError` 拒绝。
- Core 实际调度再检查一次：未授权调用返回 `Error: 工具 <名> 未授权给本对话`，并写 stderr。
- 旧对话（没有 caps）默认全量十条。

## 预算与让出

- 每条工具调用计 1；纯文本回复不计。
- 达到预算后，本轮所有调用执行完、响应进批次，对话被放回就绪队列末尾，计数归零。
- 同一调用链（亚对话与父）共享计数；`create_cmd` 子对话独立；链断开时重新计数。
- 预算不是错误，不要把它当异常处理；它是“这一轮先到这，下一轮继续”。
