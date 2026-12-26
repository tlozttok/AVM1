# 事件与中断

这是两套不同的机制，不要混：

- **事件**：每次工具调用对应一条请求事件，成功提交后对应一条结果事件。事件是瞬时的，不落盘、不重放、没有历史；每条事件先经过事件树分支，再交给该事件唯一的**最终处理器**。
- **中断**：外部发起的控制权转移。它决定“下一个执行谁”，把执行权交给向量指向的对话，并把 payload 放进该对话的输入批次。中断不经过事件树，事件处理器拦不住它。

模型可见的坐标一律是空格规范路径与内存引用；来源、目标、节点摘要和最终处理器摘要里都不出现内部标识。

## 事件类型与时序

十条指令各有一种事件类型，名字与指令相同：

```text
memory_read  memory_write  memory_make  memory_delete  edit_metadata
create_cmd   create_sub    send_instruction  close_conversation  listen_event
```

- 每次工具调用的参数通过入口校验后、执行实际操作前，产生一条 `stage="request"` 的请求事件（事件根来源 `<op>.request`）。入口校验失败（缺必填、类型错、非法引用形态等）直接回 `Illegal:`，不产生事件。
- 操作**成功提交**后产生一条 `stage="result"` 的结果事件（根来源 `<op>.result`）。操作失败、被请求最终处理器 `reject` 阻断时不产生结果事件。
- `listen_event` 的 `query` 是只读查询，不产生事件、不运行处理器、不写行为日志；`apply` 与 `final` 是 `listen_event` 操作本身，产生请求事件与（提交后的）结果事件。
- 结果事件不能撤回已经提交的操作：结果阶段最终处理器 `reject` 只丢弃本次通知交付，操作结果保持不变。

## 事件载荷与视图

请求事件的事件流 ID 形如 `evt-<n>-request`，结果事件为同一序号的 `evt-<n>-result`。

事件的公共形状（处理器看到的是视图，不是内存里的原始对象）：

```json
{
  "op": "memory_write",
  "stage": "request",
  "source": {"name": "helper", "path": "helper", "mode": "kernel", "groups": []},
  "target": {"kind": "memory", "ref": "$MEM.a.b", "exists": true,
             "node_type": "str", "meta": null, "ctrl": {}, "status": "ok"},
  "facts": {"ref": "$MEM.a.b"},
  "values": {"content": "x"},
  "flags": {}
}
```

- `source`：发起本次操作（请求事件）或原操作发起者（结果事件）的对话摘要，字段为 `name` / `path` / `mode` / `groups`。
- `target`：目标摘要，由内核在事件派发前解包（处理器不能访问内存树或设备）。内存目标带 `ref`（请求引用）、`exists`、`node_type`（`str` / `dict` / `list` / `link` / `device`）、`meta`、`ctrl`、`status`（`ok` / `missing` / `device` / `invalid` / `unavailable`）；`memory_make` 另带 `parent`（父容器摘要，含自己的 `ref`）与 `key_exists`；列表末尾追加（`memory_make` 的 `key="-1"` 或 `memory_write` 的 `.-1`）同样带 `parent` / `key_exists` 且目标不存在。`memory_delete` 的摘要描述被删节点（中间段跟随链接，最终段不跟随）。设备目标的 `node_type="device"`、`status="device"`、`exists=null`，内核不调用设备方法，设备内容留在设备操作边界。
- 对话目标带 `path`（规范空间路径）、`display_name`、`mode`、`groups`、`is_sub`、`is_python`、`parent_path`、`state`、`para_ref`、`tools`、`event_scopes`；`name` 仍是目标路径文本。`listen_event` 目标为 `{"kind": "event_tree", "op": "listen_event"}`。视图不含 `uid`。
- `facts`：只读描述数据：请求参数与内核算出的派生事实；结果事件给提交后的效果事实。目标摘要只给元数据与结构，不预读节点正文；设备内容不进入请求视图。
- `values`：本操作可改写字段的字符串值；只有指定操作的指定字段可被 `process` 节点改写（见下）。
- `flags`：数据字段，默认 `{}`；`process` 分支可以设置。`flags` 是普通数据，不是权限依据。

请求事件 `facts`：

| 操作 | target | facts / values |
|---|---|---|
| `memory_read` | 原 `ref` | facts `{ref}` |
| `memory_write` | 原 `ref` | facts `{ref}`；values `{content}` |
| `memory_make` | `<ref>.<key>`（`ref="$MEM"` 时为 `$MEM.<key>`） | facts `{ref, key, mem_type}` |
| `memory_delete` | 原 `ref` | facts `{ref}` |
| `edit_metadata` | 原 `ref` | facts `{ref, type, key}`；`type=set` 时 values `{value}` |
| `create_cmd` | `system_ref` | facts `{system_ref, para_ref, space_path, member_name, program, para, home_space}` |
| `create_sub` | `system_ref` | 同上并加 `user_ref`、`user_content` |
| `send_instruction` | 每个收件人一条：`conversation` | facts `{target}`；values `{content}` |
| `close_conversation` | 被关闭对话：`conversation` | facts `{target}` |
| `listen_event`（仅 `apply`/`final`） | `event_tree` | facts `{action, changes}` 或 `{action, op, phase, target, handler_ref}`；`final` 另加 `handler`（处理器节点摘要或 `null`），`op=send_instruction` 时加 `target_conversation` |

`create_cmd` / `create_sub` 的派生事实：`program` 含 `type`、`name`、`caps_decl`（程序声明的 `value.caps`）与 `child_caps`（按当前规则算出的候选子对话能力摘要：`mode` / `groups` / `roots` 名字 / `tools` / `imports` / `whoami_fields` / `event_scopes`），解析不到时为 `null`；`para` 为 `{model, api, provider}`（缺失字段 `null`）；`home_space` 是落点校验成功后的绝对归属路径数组，失败为 `null`；`user_content`（仅 `create_sub`）是 `user_ref` 的字符串值，非纯内存字符串节点时为 `null`。这些字段都不含真实内存路径或 `uid`。

结果事件 `facts`：

| 操作 | target | facts |
|---|---|---|
| `memory_read` | 原 `ref` | `{ref, result}` |
| `memory_write` | 原 `ref`（追加时为实际写入地址） | `{ref, content}`；追加时含 `address` |
| `memory_make` | 新节点地址（memory） | `{key, mem_type, path}` |
| `memory_delete` | 被删地址（memory，摘要为删除前节点） | `{ref: <address>, deleted_type}` |
| `edit_metadata` | 原 `ref` | set：`{ref, type, key, value, old_value}`；get：另含 `value`（返回的文本）；del：`{ref, type, key, old_value}` |
| `create_cmd` / `create_sub` | 新对话 | `{path, name, is_sub}` |
| `send_instruction` | 收件对话 | `{path, name, content}` |
| `close_conversation` | 被关闭对话（关闭前摘要） | `{path, dropped}` |
| `listen_event` | `event_tree` | `{action, changed}` |

结果 target 描述提交后的对象：`memory_make` / `memory_write` / `edit_metadata` 重新解包；`memory_read` / `memory_delete` / `close_conversation` 沿用请求时的前快照（`memory_delete` 即被删节点，`close_conversation` 即关闭前对话摘要）；创建与投递结果取目标对话当前摘要。`edit_metadata` 的 `old_value` 原本不存在时为 `null`。

结果事件还带 `notifications` 字段（已交付的通知正文列表，见 `last_turn.events` 摘要）。

## 事件树节点与分支契约

每个事件流有两棵根来源：`<op>.request`（请求）与 `<op>.result`（结果）。子节点通过 `parent` 挂在根或另一个节点下，形成树；同一父节点下的兄弟分支各拿父事件的独立副本，互不影响。遍历按 `(order, 节点序号)` 升序进行。

角色与根来源固定对应：

| 阶段 | 根来源可用角色 |
|---|---|
| 请求 `request` | `bus`、`process` |
| 结果 `result` | `bus`、`observe` |

### `bus`

`bus` 没有处理器（`handler_ref` 必须缺省/`null`），原样把事件副本交给自己的下级，不产生候选。

### `process`（请求分支）

处理器节点 `ctrl.type="handler"` 的 `content` 必须定义可调用的 `handle(view)`。视图键：

```text
role="process", op, stage="request", source, target, facts, flags, params, values
```

返回约定（只允许下列形状；未知键、类型错、抛异常都算该分支失败）：

```python
{}
{"values": {"content": "改写后的值"}}          # 只允许本操作的可写字段
{"flags": {"seen": True}}                     # flags 值是 JSON 可序列化数据
{"values": {...}, "flags": {...}}
{"drop": True}                                # 必须单独出现，丢弃本分支
```

- 可写字段由操作决定：`memory_write` 的 `content`、`edit_metadata` 的 `value`、`send_instruction` 的 `content`。其它操作没有可写 `values` 字段；写了不可写字段是分支错误。值必须是字符串。
- `process` 改写只进入自己的分支与下级，不修改父事件、兄弟分支或原操作；需要串联改写就把节点挂成下级。
- `process` 失败或 `drop`：该分支没有候选，其子树不再求值；兄弟分支和原操作继续。成功且未 drop 的分支把最终的 `{values, flags}` 记入候选表 `branches[<节点引用>]`。

### `observe`（结果分支）

视图键：

```text
role="observe", op, stage="result", source, target, facts, flags, params
```

返回约定：

```python
{}
{"notify": ["非空字符串", "..."]}
```

- `notify` 必须是非空字符串列表；每项是一条通知正文。节点有 `notify_to`（目标对话的空间路径），省略时是创建该节点的对话。普通对话只能把 `notify_to` 设为自己；内核态可以指定任意存活对话路径。
- 成功分支的通知列表记入候选表 `branches[<节点引用>]` 与交付表；失败只让该节点的通知为空，兄弟分支和原操作继续。
- 通知在结果已提交后交付给目标对话的输入批次并唤醒目标（若目标正在等待亚对话返回，只进批次不唤醒）。通知不是 `send_instruction`，不产生事件、不递归；目标不存在或已关闭时写 stderr 丢弃。

### 节点字段

`listen_event action=apply` 的 `add` 接受以下字段（`update` 可改除 `parent` 外的字段，未给出的字段保留原值）：

| 字段 | 说明 |
|---|---|
| `parent` | 父来源：根名（如 `memory_write.request`）或节点引用 `listener:<n>`；`add` 必填 |
| `role` | `bus` / `process` / `observe`；必须属于该阶段的允许角色；`add` 必填 |
| `name` | 可选显示名，不含点号；不参与寻址 |
| `handler_ref` | `process`/`observe` 必填，指向 `ctrl.type="handler"` 的 dict 节点；`bus` 不可给 |
| `params` | 传给 `handle(view)` 的 `params` 字典，默认 `{}` |
| `scope` | 只让匹配的事件进入本节点；见下 |
| `enabled` | 布尔，默认 `true`；关闭后该节点及其子树不参与事件 |
| `order` | 非负整数，默认 `0`；同级按 `(order, 序号)` 排序 |
| `access` | 哪些调用者可以发现/查询/绑定本节点；`{"kind":"all"}` / `{"kind":"owner"}` / `{"kind":"groups","groups":[...]}`（另有内部形式，模型材料不提供） |
| `attach` | 哪些调用者可以在本节点下挂子节点；形态同 `access`，默认 `owner` |
| `allow_roles` | 本节点允许下级使用的角色列表；默认等于阶段允许角色 |
| `child_window` | 到达本节点下级的事件还必须满足的 scope 窗口；默认无 |
| `can_republish` | 是否允许下级使用比本节点更宽的 `access`；默认 `false` |
| `notify_to` | 仅 `observe`：通知目标对话的规范空间路径；省略为自己 |

`scope` 形状：

```json
{
  "target": {"kind": "any" | "self" | "exact" | "subtree" | "path" | "paths", ...},
  "source": {"mode": "kernel" | "user", "groups": ["worker"]}
}
```

- `target.kind=any`：任意目标；`self`：目标对话是节点所有者自己；`exact`/`subtree`：内存目标引用等于/前缀匹配 `target.ref`；`path`/`paths`：对话目标规范路径等于 `target.path` / 属于 `target.paths`。
- `source.mode` 按来源对话模式过滤；`source.groups` 与来源组标签有交集才匹配。省略某部分表示不过滤。

规则：

- 处理器节点在 `add`/`update` 提供 `handler_ref` 时**抄快照**：复制 `handle` 代码与「基线模块 `math`/`json`/`re` ∪ 创建者对话 `caps.imports`」的导入快照。之后改内存里的 handler 节点不会自动生效；要改代码，用 `apply update` 重新给 `handler_ref`，或移除节点后重新 `add`。
- 处理器在全新受限命名空间执行：不能调用工具、不能创建对话、不保留状态、不能访问外部；只能读视图并返回契约对象。要产生副作用就让 `observe` 发通知唤醒一个有工具的对话。
- 普通对话默认只可操作自己的 `own_requests`（自己发起的请求根）与获准的可挂接分支；子节点的可见人群不能宽于祖先，祖先未允许再公开时子节点只能用 `owner`。内核态可以管理全部节点。

## 唯一最终处理器

每个事件有且只有一个最终处理器槽位，键是 `(stage, op)`；`send_instruction` 按**每个收件对话**分别建立槽位 `(stage, send_instruction, <收件对话路径>)`，所以多播时发送者只影响投给该收件人的消息。未配置的槽位等价于 `original`。

### 权限

- 内核态（OS）可以配置全部槽位（请求与结果、所有操作与收件人）。
- 普通对话只能配置自己的 `send_instruction.request` 槽位，前提是它的 `event_scopes` 包含 `inbound_send`；不能配置别人的槽位、任何结果槽位或其它操作。
- 配置与清空都通过 `listen_event action=final` 完成；它本身是一次 `listen_event` 请求，经当时的 `listen_event` 最终处理器通过后才会修改配置。当前事件始终使用事件开始时冻结的配置，新配置只影响后续事件（包括本次 `listen_event` 自己的结果事件仍用旧配置）。

### 最终处理器视图与返回

```text
role="final", op, stage, source, target, facts, original, branches, params
```

- 请求阶段 `original` 是 `{"values": <原始 values>, "flags": {}}`；结果阶段 `original` 是 `{"notifications": [全部观察通知正文]}`。
- `branches` 是本次事件成功分支的候选表：`process` 分支为 `{"values": {...}, "flags": {...}}`；`observe` 分支为 `{"notifications": [...]}`。键是节点引用（如 `listener:3`）。
- 返回约定：

```python
{}                                              # 等价 allow + original
{"decision": "allow", "source": "original"}     # 原始值/交付全部通知
{"decision": "allow", "source": "listener:3"}   # 采用某个分支的候选
{"decision": "reject", "reason": "拒绝说明"}
```

- 请求阶段 `reject` 阻断本次操作，不产生结果事件，调用者得到 `Error: 最终处理器拒绝`（有 `reason` 时附 `：<原因>`）。`allow` + `source` 选择原始值或某分支候选作为实际提交的值。
- 结果阶段 `reject` 只丢弃通知交付，操作已提交、不能撤回；`allow` + `source` 决定交付全部通知还是某 `observe` 分支的通知列表。
- 未知键、非法类型、不存在的 `source` 引用、处理器抛错或缺少可调用的 `handle`：记 `error` 并**回退 `original`**（最终处理器日志标 `fallback`），不阻断操作；只有显式 `reject` 才产生拒绝。请求阶段的拒绝会作为工具响应 `Error:` 返回给调用者；结果阶段的拒绝不回显给触发操作的人。
- `process`/`observe` 的失败不回退到最终处理器，只丢该分支候选；最终处理器仍从剩余候选和 `original` 决定。

## 行为日志

每个可执行处理器实例有独立的行为日志（树节点按节点引用 `listener:<n>`，最终处理器槽位按 `final:<slot_id>`）：

- 保存最近 50 条，运行期事实，不写入快照或日志，恢复后为空；删除节点、关闭对话、替换/清除最终处理器会清掉对应日志。
- 每条保存：`seq`、`processor`、`event_id`、`op`、`stage`、`role`、`outcome`（`pass` / `drop` / `allow` / `reject` / `error` / `fallback`）、可能的原因/错误（截断）、`source`（最终允许时采用的来源）、`fallback` 标记；不保存完整视图、正文或通知。
- 错误不即时反馈给触发操作的人，也不撑大工具响应；用 `listen_event action=query` 带 `ref` 与 `log=N`（`0..50`）查询。
- 权限：普通节点日志只有节点所有者与内核态可读；最终处理器日志只有有权配置该槽位者与内核态可读；把节点或最终处理器引用交给无权限者是 `Error:`。

## 配置管理与查询

`listen_event` 只有三个动作：

| action | 参数 | 语义 |
|---|---|---|
| `query` | `ref`?, `log`? | 只读查询；无 `ref` 返回 `{"roots":[...], "finalizers":[...]}`（获准的根入口与可配置最终处理器摘要），带 `ref` 返回该引用及其直接子级结构或对应行为日志；不产生事件 |
| `apply` | `changes` | 原子增加/更新/移除节点 |
| `final` | `op`, `phase`?, `target`?, `handler_ref`?, `params`? | 设置、更新参数或清除唯一最终处理器槽位 |

### 查询

```text
listen_event {action: "query"}
listen_event {action: "query", ref: "memory_write.request"}
listen_event {action: "query", ref: "listener:3", log: 5}
listen_event {action: "query", ref: "final:1", log: 5}
```

- 无 `ref` 的查询只返回获准根与可配置最终处理器摘要，不返回整棵树；带 `ref` 只展开直接子级，不递归。
- 节点摘要包含引用、路径、父来源、角色、状态、可见性窗口、处理器引用与参数（仅所有者/内核可见处理器字段）；不包含处理器代码。
- 普通对话的根入口由 `caps.event_scopes` 裁出：`own_requests` 给自己的全部 `<op>.request`；`inbound_send` 给自己的 `send_instruction.request`。空范围得到 `{"roots": [], "finalizers": []}`；内核态不受限。
- 最终处理器摘要含 `ref`、`phase`、`op`、`handler_ref`、`params`、`imports`，`send_instruction` 槽位另带 `target` 路径。
- `query` 的 `log` 只对处理器节点（`process`/`observe`）或最终处理器引用有效，根、`bus`、无处理器节点给 `Error:`。

### `apply`

```text
listen_event {
  action: "apply",
  changes: [
    {"op": "add", "parent": "memory_write.request", "name": "guard",
     "role": "process", "handler_ref": "$MEM.handlers.guard",
     "scope": {"target": {"kind": "subtree", "ref": "$MEM.protected"}}},
    {"op": "update", "ref": "listener:3", "fields": {"enabled": false}},
    {"op": "remove", "ref": "listener:4"}
  ]
}
```

- `add`：给出节点规格（`parent`/`role` 必填；`process`/`observe` 必填 `handler_ref`），成功返回 `事件树已更新`。
- `update`：必须给 `ref` 与 `fields`（或直接给可改字段）；不能改 `parent`；未给字段保留原值；只有节点所有者或内核态可改。
- `remove`：给 `ref`；移除该节点及整棵子树并清掉其行为日志；普通对话只能移除自己拥有的节点。
- `changes` 是批操作：任一步校验/解析失败则整批回滚，配置不留半棵树；批失败也不清除被移除节点的日志。
- 每次成功提交写一条 `event_config_replace` 日志效果并随快照保存（事件配置版本为 `2`）。

### `final`

```text
listen_event {action: "final", op: "memory_read", handler_ref: "$MEM.sys.handlers.avmrepo_policy"}
listen_event {action: "final", op: "send_instruction", phase: "request",
              target: "worker", handler_ref: "$MEM.handlers.inbox"}
listen_event {action: "final", op: "memory_write", params: {"tag": "v2"}}
listen_event {action: "final", op: "memory_write", handler_ref: null}
```

- `op` 必填，必须是十条指令之一；`phase` 缺省 `request`，可取 `request`/`result`；`target` 只用于 `send_instruction` 的收件对话路径，省略表示自己（普通对话只能设自己，内核态可指定任意存活对话）。
- `handler_ref` 给非空字符串：解析并抄处理器快照，设置/替换槽位，返回 `最终处理器已更新`；给 `null`：清除槽位（不存在时返回 `最终处理器原本为 original`，存在时返回 `最终处理器已清除`）；省略 `handler_ref` 且槽位存在：只更新 `params`（保留处理器快照）。
- 未配置槽位等价于 `original`；`params` 必须是对象。
- 错误：入口参数形状不合（如 `action` 非三值、`final` 缺 `op`、`apply` 缺 `changes`）是指令入口 `Illegal:`；事件配置校验/权限/引用失败在动作执行阶段返回 `Error:`；被当前 `listen_event` 最终处理器 `reject` 阻断时返回 `Error: 最终处理器拒绝...`。

## 处理器示例

`process` 改写投递内容（挂在 `send_instruction.request`）：

```python
def handle(view):
    text = view["values"].get("content", "")
    return {"values": {"content": "[已消毒] " + text}}
```

`observe` 发出通知（挂在某结果根或可挂接分支，`notify_to` 指向等待方路径）：

```python
def handle(view):
    return {"notify": ["完成：" + str(view["facts"].get("ref", ""))]}
```

最终处理器拒绝受保护路径（OS 为 `memory_write` 设置请求槽位）：

```python
def handle(view):
    if view["source"]["mode"] == "kernel":
        return {}
    facts = view.get("facts") or {}
    ref = facts.get("ref") if isinstance(facts, dict) else ""
    if isinstance(ref, str) and ref.startswith("$MEM.protected"):
        return {"decision": "reject", "reason": "ACL 只读"}
    return {}
```

普通收件人限制自己的收件入口（需 `event_scopes` 含 `inbound_send`）：

```text
listen_event {action: "final", op: "send_instruction", handler_ref: "$MEM.handlers.inbox"}
```

## 中断

中断是外部发起的控制权转移，只有宿主/内核侧能挂起；对话没有“发中断”的指令。

- 当前向量名：`operator`（控制面板对话）、`resume` / `idle` / `shutdown`（镜像声明的 guest 角色 / 空闲回退）。
- 任意线程可挂起；同类型已有未派发的挂起时去重。
- Core 在**安全点**派发：一轮推理（含该轮产生的全部指令）执行完之后、下一次推进之前。
- 派发把执行权交给向量指向的对话；被打断的活跃对话插回就绪队列**队首**。目标从就绪/休眠队列摘除；调用链断开时重置指令预算。
- payload 投进目标输入批次（目标已是活跃也投，下一轮消费）；目标正在等待亚对话返回时先暂存，等它能运行时按暂存顺序优先派发。
- 没有注册向量、目标不存在或已关闭 → 丢弃，原因记 stderr；目标已是活跃 → 仍投 payload，但不切换，记录为 `noop`。
- `operator` 指向控制面板对话；`idle` 由 console 宿主指向面板对话（面板阻塞等操作员即空闲），镜像也可声明 `idle` guest；`shutdown` 指向 guest-shutdown；`resume` 只在 resume 模式唤醒 guest-resume 并带 `last_exit`。
- 中断优先级、屏蔽位、以及它与其他中断源的关系不存在；不要设计依赖它们。
- 关闭对话会撤销指向它的向量与暂存请求；角色不自动移交。

## 持久化与观测

- 事件配置（树节点、处理器代码/导入快照、访问窗口、最终处理器表）版本为 **2**，随快照 `event_config` 与日志 `event_config_replace` 效果保存；恢复只替换配置，不运行处理器、不重放通知。旧快照/旧日志/旧事件配置版本拒绝恢复，不静默迁移。
- 行为日志只在运行期；事件本身瞬时。最近一次已提交回合的请求/结果轨迹见 `$MEM.conversations.<路径>.last_turn.events`（最多 50 条，字段截断到 200 字符，运行期缓存）。
- 没有独立的事件列表或事件历史设备；观测用 `listen_event action=query` 与 `last_turn.events`。
