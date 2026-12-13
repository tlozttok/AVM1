# 事件与中断

这是两套不同的机制，不要混：

- **事件**：每次工具调用前后各有一条瞬时通知。监听器可以观察、改写允许的字段、拦截操作、投递通知。事件不落盘、不重放、没有历史。
- **中断**：外部发起的控制权转移。它决定“下一个执行谁”，把执行权交给向量指向的对话，并把 payload 放进该对话的批次。中断不经过事件管道，事件处理器拦不住它。

## 事件类型

十条指令各有一种事件类型，名字与指令相同：

```text
memory_read  memory_write  memory_make  memory_delete  edit_metadata
create_cmd   create_sub    send_instruction  close_conversation  listen_event
```

每次工具调用先有一条 `phase="before"` 的请求事件；操作**成功**后再有一条 `phase="after"` 的事实事件。失败、被 `replace`、处理器 `handler_error` 的操作没有 after。

## 事件形状

```json
{
  "event_id": "evt-17",
  "event_type": "memory_write",
  "phase": "before",
  "source": {"kind": "core", "initiator_cid": 7, "conversation": {...}},
  "target": "$MEM.a.b",
  "payload": {"ref": "$MEM.a.b", "content": "x"},
  "target_info": {...},
  "action": "execute",
  "response": "",
  "notify": []
}
```

- `event_id` 单调递增；事件瞬时。
- `source.kind`：before 是 `core`；after 是 `memory` / `device` / `core`。
- `source.initiator_cid`：before 的发起对话；after 的执行者看 `payload.actor_cid`。
- `target` 是**请求别名**，不是 canonical 真实路径。
- 内部还有 canonical `target_ref`，只用于匹配与权限判定，不放进处理器载荷。

### 来源对话快照 `source.conversation`

```json
{
  "cid": 7, "identity": "helper", "name": "helper", "mode": "kernel",
  "groups": ["worker"], "is_sub": false, "is_python": false,
  "parent_cid": null, "state": "active", "para_ref": "$MEM.sys.para.assistant"
}
```

### 目标信息 `target_info`

| 字段 | 含义 |
|---|---|
| `kind` | `memory` / `device` / `conversation` / `listener` / `wildcard` / `unknown` |
| `ref` | 请求别名 |
| `exists` | 目标是否存在 |
| `type` | 节点类型（memory）或 `conversation` / `listener` |
| `meta` / `ctrl` | 目标的描述与控制数据（memory） |
| `ancestors` | 从根到父的简单信息 `[{depth,type,meta,ctrl}]`，最多 32 层，不含真实路径 |
| `parent` | 直接父节点信息（memory） |
| `longest_existing_prefix` | 目标不存在时（make/追加）最近的存在前缀 |
| `device` / `mount` / `remainder` | 设备目标的自述、挂载键、剩余段 |
| `conversation` | 对话目标的快照 |
| `listener` | 监听器目标的摘要（不含处理器代码） |

kernel 级监听器额外拿：

- `target_full`：内存目标的完整 JSON 数据 `{kind,meta,ctrl,value}`；链接只给 `target`，不展开；设备目标没有。
- `source_context`：来源对话最近 20 条消息 `{messages,total,truncated}`。

normal 级拿不到这两个重块。级别由**注册者模式**决定，不采信 handler 节点自报。

### before 载荷

| event_type | target | payload |
|---|---|---|
| `memory_read` | 原 ref | `{ref}` |
| `memory_write` | 原 ref | `{ref, content}` |
| `memory_make` | 新完整路径 `ref.key` | `{ref, key, mem_type}` |
| `memory_delete` | 原 ref | `{ref}` |
| `edit_metadata` | 原 ref | `{ref, type, key, value}` |
| `send_instruction` | `cid:<目标>`（每个目标一条） | `{cid, content}` |
| `create_cmd` | `system_ref` 程序节点别名 | `{system_ref, para_ref}` |
| `create_sub` | `system_ref` 程序节点别名 | `{system_ref, user_ref, para_ref}` |
| `close_conversation` | `cid:<目标>` | `{cid, uid}` |
| `listen_event` | 条件的 canonical 目标；无 target 为 `*`；`cid_owner`/`self_lifecycle` 为 `cid:<cid>`；modify/cancel 为 `listener:<id>` | listen：`{action, handler_ref, condition, priority, tier}`；modify/cancel：`{action, listener_id, handler_ref, priority}` |

`listen_event` 的 `condition` 是**解析后**的条件（`events` / `phases` / `target` 已 canonical 化 / `source`），Guard 可以直接读它，不必再解析 handler 节点。

### after 载荷

| event_type | target | payload |
|---|---|---|
| `memory_read` | 原 ref | `{ref, actor_cid, result}` |
| `memory_write` | 原 ref（追加时真实地址在 `address`） | `{ref, content, actor_cid, address?}` |
| `memory_make` | 新完整路径 | `{ref, key, mem_type, path, actor_cid}` |
| `memory_delete` | 原 ref | `{ref, deleted_type, actor_cid}` |
| `edit_metadata` | 原 ref | `{ref, type, key, value, actor_cid}` |
| `send_instruction` | `cid:<目标>` | `{cid, content, actor_cid}` |
| `create_cmd` / `create_sub` | `cid:<新 cid>` | `{cid, actor_cid}` |
| `close_conversation` | `cid:<被关闭 cid>` | `{cid, uid, actor_cid}` |
| `listen_event` | `listener:<id>` | `{listener_id, action, actor_cid}` |

after 的 `action` 固定 `execute`；处理器返回的决策被忽略。after 阶段改写 payload 会并入事件，但操作已经完成，不改变结果。

## 监听器节点

监听器是普通 dict 节点，`ctrl.type="handler"`：

```json
{
  "kind": "dict",
  "meta": "监听 memory_write 并拦截",
  "ctrl": {"type": "handler"},
  "value": {
    "content": {"kind": "str", "value": "def handle(event):\n    ...\n    return {\"action\": \"replace\", \"response\": \"拒绝\"}\n"},
    "condition": {"kind": "str", "value": "{\"events\": [\"memory_write\"], \"phase\": [\"before\"], \"target\": {\"kind\": \"subtree\", \"ref\": \"$MEM.protected\"}}"}
  }
}
```

- `content` 必须定义可调用的 `handle(event)`，返回 dict。
- `condition` 必须是 JSON **字符串**叶子（不是 dict）；未知字段、未知事件类型、非法 target 都会被拒绝。
- 注册时**抄副本**：之后改节点里的代码或条件不会自动生效，必须 `listen_event action=modify` 重新解析。
- 处理器在全新受限命名空间执行：基线 `math` / `json` / `re` + 注册者对话 `caps.imports` 快照；不能调用工具、不能创建对话、不保留状态。
- 处理器里可以 `return`，也可以抛异常；异常按阶段处理（见下）。

## 条件 schema

```json
{
  "preset": "inbox",
  "events": ["send_instruction"],
  "phase": ["before", "after"],
  "target": {"kind": "subtree", "ref": "$MEM.protected"},
  "source": {"mode": ["user"], "groups": ["worker"]}
}
```

| 字段 | 取值 | 缺省 | 说明 |
|---|---|---|---|
| `preset` | `inbox` / `self.lifecycle` | 无 | 用户态必须用；展开成完整条件 |
| `events` | 事件类型列表 | 全部 | 未知类型报错 |
| `phase` | `before` / `after` 列表，或 `"all"` | 两者 | `"all"` 等价于两者 |
| `target.kind` | `exact` / `subtree` / `cid_owner` / `self_lifecycle` | 无 | 无 target 表示全局（内核态） |
| `target.ref` | `$` 引用 | — | `exact`/`subtree` 必填 |
| `source.mode` | `["kernel"]` / `["user"]` | 无 | 按发起者模式过滤 |
| `source.groups` | 组名列表 | 无 | 与发起者组有交集才匹配 |

已移除、出现即报错的形态：

- `target.kind="owned_by_owner"`：节点所有权数据已删除。
- `source.cid`：不能按来源 cid 过滤（用 `groups` 或 `mode`）。
- preset `own_work.memory` / `own_nodes.memory`：工作目录与节点所有权已移除。
- 用户态自定义条件（非 preset）：拒绝；用户态只能用 `inbox` / `self.lifecycle`。

匹配规则：

- `events` 与 `phase` 先过滤。
- `exact`：canonical 目标完全相等。
- `subtree`：canonical 目标的前缀匹配；`memory_delete` 用“不跟随最终段”的引用，匹配被删的链接节点本身。
- `cid_owner`：事件目标 cid 等于注册者 cid（“发往我的消息”）。
- `self_lifecycle`：目标 cid 是注册者，或发起者是注册者（自己相关的创建/关闭/监听生命周期）。
- `source`：按发起者对话的 `mode` / `groups` 过滤。
- 无 target：匹配该事件类型的所有目标（内核态）。
- 匹配用 canonical 目标：用户态在 `$lib.x` 上的事件，会命中内核态注册在 `$MEM.lib.x` 的监听器；别名与真实路径互相命中。处理器看到的 `target` 仍是请求别名。

## 处理器的返回

```python
def handle(event):
    return {
        "action": "replace",          # execute / replace / allow
        "response": "拒绝的理由",      # replace 时给调用者
        "payload": {"content": "改写后的值"},  # 仅允许的字段
        "notify": [{"cid": 3, "content": "提醒"}],
    }
```

| 键 | 规则 |
|---|---|
| `action` | before：`execute` 继续、`replace` 阻断原指令、`allow` 放行短路；after：忽略 |
| `response` | `replace` 时给调用者的文本；内核统一加 `Interrupted: ` 前缀；缺省 `事件被监听器拦截` |
| `payload` | 只能改允许的字段；见下 |
| `notify` | `[{cid:int, content:str}]`；由 Core 在管道结束后内部投递 |

可改的 payload：

| 事件 | 可改字段 | 条件 |
|---|---|---|
| `memory_write` | `content` | 必须是字符串 |
| `send_instruction` | `content` | 必须是字符串 |
| `edit_metadata` | `value` | 仅原操作 `type=set`；必须是字符串 |

身份字段不可改；未知键忽略；类型不符算处理器错误。

`allow` 只有 kernel 级监听器可返回；normal 级返回 `allow` 是处理器错误（before fail closed）。

`notify` 规则：

- 每项必须是 `{"cid": int, "content": str}`。
- **禁止自我投递**：before 阶段视为处理器错误；after 阶段丢弃该条并记入 `handler_errors`。
- 用户态监听器只能通知注册者自己；内核态监听器可通知任意存活对话（策略层负责）。
- notify 不产生 `send_instruction` 事件、不递归；目标不存在/已关闭时写 stderr 丢弃。
- 目标在等亚对话返回时，notify 只进批次、不唤醒。
- before 处理器失败时，**已累积的 notify 仍会投递**。

## 执行管道

- 匹配到的监听器按 `priority` 降序、同优先级按 `listener_id`（注册顺序）升序执行。
- 首个 `allow` / `replace` 短路；`execute` 继续；管道结束仍无决定则执行原指令。
- before 处理器失败（抛异常、返回非法 action、非法 notify、`allow` 越级）→ `action="handler_error"`：管道停止、原指令不执行、调用者收到 `Error: 事件监听器 N 处理失败: …`，已收集的 notify 仍投递。
- after 处理器失败 → fail open：记录 stderr、跳过该处理器的 notify、继续后续监听器；操作结果不变。
- after 的决策动作被忽略；after 的 payload 改写只影响事件本身。
- 条件同时包含 before 与 after 时，一次成功操作会调用处理器两次。
- 监听器失败计数与最近错误写进 `$MEM.listeners`。

## 注册、修改、取消

```text
listen_event {action: "listen", handler_ref: "$MEM.handlers.guard", priority: 100, tier: "kernel"}
→ listener_id=3 已注册

listen_event {action: "modify", listener_id: 3, handler_ref: "$MEM.handlers.guard2"}
→ listener_id=3 已更新

listen_event {action: "cancel", listener_id: 3}
→ listener_id=3 已取消
```

- `tier=kernel` 与 `priority>0` 只有内核态可设；普通对话只能 `tier=normal`、`priority=0`。
- `priority` 非负整数；没有上限（控制面设置上限 10000，指令没有另设上限）。
- `modify` 只能改 `handler_ref` 与 `priority`；不能改事件/目标/阶段/tier。
- `modify` 只允许注册者；`cancel` 只允许注册者。
- 注册/修改/取消本身也会发 `listen_event` before 事件；Guard 可以在这里裁决。
- handler 节点缺 `condition`（含节点不是 dict 的情况）→ `Illegal: handler 节点没有 condition 数据；新式监听器必须在 handler 节点声明条件`。
- `condition` 是合法 JSON 且字段通过，但节点不是 `ctrl.type=handler`、缺 `content`、引用不存在 → `Error:`（`resolve_handler` 的 ValueError）。
- 条件非法（未知字段、未知事件、非法 target、用户态自定义）→ `Illegal:`。

## 监听注册权限

- **内存目标：Core 不做节点所有权判定。** 没有 `ctrl.owner`，没有“谁拥有这个节点”的数据。监听注册策略由软件层的 Guard 监听器负责：它监听 `listen_event` 的 before 事件，读解析后的条件，返回 `replace` 拒绝或 `allow` 放行。
- **base 镜像没有装 Guard。** 因此在 base 里，内核态对话的监听注册不受限；用户态对话受命名条件子集限制（只能 `inbox` / `self.lifecycle`）。这是当前事实，不是漏洞描述。
- **设备目标：** `listen_event` 的新式条件路径不调用设备 `authorize_listener`；设备授权钩子只在宿主侧注册/更新路径上使用。设备路径监听同样由 Guard 裁决；没装 Guard 时不受限。
- `listen_event` 自身：普通对话只能使用 preset；内核态可以用完整条件、`subtree`、任意范围、`tier=kernel`、`priority>0`。
- 旧式 `EventSystem.register`（宿主/内部入口，不是 `listen_event`）另有目标检查：`send_instruction` 普通对话只能监听发往自己的 cid；`close_conversation` 只能监听关闭自己的；`create_cmd`/`create_sub` 只允许程序节点；通配只有内核态。这些检查不作用于新式条件路径——新式路径的策略在 Guard。
- `modify` / `cancel` 只允许注册者。

**Guard 的写法**（如果镜像要装）：

```python
# handler 节点 condition：
# {"events": ["listen_event"], "phase": ["before"]}
def handle(event):
    condition = (event.get("payload") or {}).get("condition") or {}
    target = condition.get("target") or {}
    source = (event.get("source") or {}).get("conversation") or {}
    if target.get("kind") in ("exact", "subtree") and source.get("mode") == "user":
        return {"action": "replace", "response": "Guard: 用户态禁止监听内存路径"}
    return {}
```

放行返回 `{}`（不短路，管道继续）；只有确实要短路后续监听器时才返回 `{"action": "allow"}`。

## 监听器生命周期

- 监听器跟随**注册者对话**，不跟随目标：关闭对话时撤销它的全部监听；目标路径被删除时监听器悬空（不删、不报错），路径重建后可能重新生效。
- 亚对话被关闭时自动撤销其监听。
- 注册时抄 handler 代码、条件、导入白名单；之后改节点不生效，必须 `modify`。
- 监听器记录进快照与日志（`listener_modify` 完整快照），重启后恢复。
- `$MEM.listeners` 是只读列表：`listener_id` / `owner_cid` / `event_type` / `target` / `phase` / `tier` / `priority` / `enabled` / `handler_ref`，有错误时附 `error_count` / `last_error`。`event_type` / `target` / `phase` 是**显示摘要**（条件有多个事件时显示 `*`，cid 条件显示 `*`）；真实条件读 handler 节点。
- 控制面可改 `priority` / `enabled`（`$MEM.control` 的 `set_listener_priority` / `set_listener_enabled`），不改 owner/条件。

## 中断

中断是外部发起的控制权转移，只有宿主/内核侧能挂起；对话没有“发中断”的指令。

- 当前向量名：`operator`（面板）、`resume` / `idle` / `shutdown`（guest 角色）。
- 任意线程可挂起；同类型已有未派发的挂起中断时去重（连点两次等价一次）。
- Core 在**安全点**派发：一轮推理（含该轮全部指令）执行完之后、下一次推进之前；与预算中断同一边界。
- 派发把执行权交给向量指向的对话；被打断的活跃对话插回就绪队列**队首**；目标从就绪/休眠队列摘除；断链时重置预算计数。
- payload 投进目标 `user_batch`（即使目标已是活跃也投；下一轮消费）。中断不走事件系统。
- 没有注册向量、目标不存在/已关闭 → 丢弃，原因记 stderr；目标已是活跃 → 仍投 payload，但不算 switch。
- `operator` 是面板对话；`idle` 在 console 宿主指向面板，面板阻塞等操作员就是空闲；`shutdown` 指向 guest-shutdown；`resume` 只在 resume 模式唤醒 guest-resume。
- 中断优先级、屏蔽位、与其他中断源的关系**不存在**；不要设计依赖它们。

## 常见用法

### 拦截写入（ACL 示例）

handler `condition`：

```json
{"events": ["memory_write"], "phase": ["before"], "target": {"kind": "subtree", "ref": "$MEM.protected"}}
```

handler：

```python
def handle(event):
    source = (event.get("source") or {}).get("conversation") or {}
    if source.get("mode") == "kernel":
        return {}
    return {"action": "replace", "response": "ACL: 只读"}
```

### 改写投递内容

```python
def handle(event):
    text = (event.get("payload") or {}).get("content", "")
    return {"payload": {"content": "[已消毒] " + text}}
```

只有 `send_instruction` 的 `content` 可改；改完目标收到的是改写后的值。

### 观察并记录

```python
def handle(event):
    info = event.get("target_info") or {}
    # 处理器没有工具；记录只能通过 notify 让另一个对话写
    return {"notify": [{"cid": 7, "content": "写入事件：" + str(info.get("ref"))}]}
```

处理器**不能** `memory_write`；要落盘就让 notify 唤醒一个有工具的对话。

### 等待异步事实

在对话 A 里：

```text
listen_event {action: "listen", handler_ref: "$MEM.handlers.on_done"}
```

handler 在目标事件发生时 `return {"notify": [{"cid": A, "content": "完成了"}]}`；A 被唤醒。注意 notify 不能发给当前对话自身——这里的“当前对话”指事件发起者，不是监听器所有者；A 监听的是别人/设备的事件时通常没问题，但 A 自己触发的 before 事件里不能 notify 自己。

### 静默丢弃自己的收件箱

目标对话可以监听发往自己的 `send_instruction` before 并 `replace`，效果是消息不进入批次（投递者仍得到“已投递”或拦截结果）。
