# 十条指令

工具面固定十条，不多不少。宿主控制台永远拿全量；对话看到的是自己的 `caps.tools` 子集。模型看到的 schema、Python 程序注入的函数、Core 实际调度的检查三处一致。

## 共同协议

- 参数是一个 JSON 对象。**未声明的参数键会被忽略**（不会报错）；声明过的键按 JSON Schema 校验必填与类型，不合格直接 `Illegal: …`，指令不会执行。
- 每次工具调用只写一条工具响应。失败也是响应，不是异常；对话保持活跃，可以继续调用。
- 返回是字符串。以这些前缀开头时含义固定：

| 前缀 | 含义 |
|---|---|
| 无前缀 / `Success …` | 成功；具体文本见各指令 |
| `Error:` | 世界与期望不符（不存在、类型不符、链接坏、设备拒绝）——换办法，不要重试同一参数 |
| `Illegal:` | 参数在入口可判定为不合法（语法、必填、枚举、越权用法）——改参数再试 |
| `Interrupted:` | 被 before 监听器 `replace` 拦截；文本由拦截者给出 |
| `（该工具调用未执行）` | 协议层拒绝（未知工具名、参数不是合法 JSON、缺 call_id），细节只在宿主 stderr |
| `Error: 工具 <名> 未授权给本对话` | 该指令不在你的 `caps.tools` 里 |

- **before 事件在参数校验之前分发。** 监听器可以先拒绝，哪怕参数本来就不合法；也可以放行，随后你仍会收到 `Illegal:`。
- 未知工具名不会执行，也不会报“未知工具”给你；你只会看到占位响应。检查工具名拼写与自己的工具集。
- 每轮激活的工具调用计入预算。预算用尽时不会报错，你会被让出、排到队尾，下一轮继续。
- 工具调用里的 `cid` / `uid` / `listener_id` 都是运行期值，可能因关闭/复用而失效；用前先读设备确认。

## 1. memory_read

```text
memory_read {ref: "$MEM.a.b"}
```

读内存或设备。`ref` 必须以 `$` 开头。str 返回原文；dict 返回键列表与描述；list 返回长度/元素类型/描述；设备返回自述或设备子路径的结果。

- 读设备可能触发动作（`$MEM.inputs.next` 阻塞等一行；`$MEM.AVMRepo.read."x"` 读文件）。
- 读容器不展开子节点。
- 路径不存在 → `Error:`；用户态根名未授予 → `Error: 引用根不可用…`；内核态未知前缀 → `Illegal: 无法识别的引用前缀…`。
- 读到的值不是字符串（例如 `$conv.3`）→ `Error: … 的值是 Conversation，不能作为工具响应`。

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

常见失败：末段不存在、中间段不存在（`Error: 路径不存在…`）、字典上用 `-1`（`Illegal`）、列表同类规则不符（`Error`）、设备拒绝（`Error`）。

## 3. memory_make

```text
memory_make {ref: "$MEM.a", key: "b", mem_type: "dict"}
```

在父容器里创建新键。`ref` 是父路径；`key` 是单段键名（不能含点、不能空）；`mem_type` 是 `str` / `dict` / `list`。

- 只创建、不覆盖；键已存在 → `Error: 地址已存在…`。
- `ref` 上缺失的中间段会自动补建（下一段是 `-1` 建 list，否则 dict）。
- 列表的 `key` 只能是 `-1`（追加）；追加元素必须与已有元素同类型。
- 成功返回 `Success created <type> at <最终地址>, key='<key>'`；`key="-1"` 时返回不带 `key=` 的 `Success created <type> at <最终地址>`。
- 新节点不带 ctrl；程序节点要再用 `edit_metadata` 设 `type`。

## 4. memory_delete

```text
memory_delete {ref: "$MEM.a.b"}
```

只删 str 叶子、空容器、指向 `$MEM` 树节点的链接。

- 非空容器 → `Error: 非空容器不能删除…`；根/挂载点/设备空间 → `Illegal`。
- 列表元素删除后后续下标前移。
- 整棵子树删除不存在；从叶子往上删。
- 成功返回 `Success deleted <type> at <ref>`。

## 5. edit_metadata

```text
edit_metadata {ref: "$MEM.a", type: "get"}
edit_metadata {ref: "$MEM.a", type: "set", key: "type", value: "python"}
edit_metadata {ref: "$MEM.a", type: "del", key: "type"}
```

编辑节点的 ctrl（`dict[str,str]`），不是可寻址子树。

- `get` 无 key：整个 ctrl 的 JSON（空 ctrl 是 `{}`）；有 key：该值，缺失 → `Error: ctrl 中没有键 x`。
- `set`：key 非空、value 必须给（可为空串）；成功 `ctrl.<key> = <repr> 已写入`。
- `del`：key 必需且存在；成功 `ctrl.<key> 已删除`。
- 设备/伪地址 → `Error: … 不是带控制数据的节点`。
- 只改取值，不做语义校验。

## 6. create_cmd

```text
create_cmd {system_ref: "$MEM.sys.programs.helper", para_ref: "$MEM.sys.para.assistant"}
```

创建一个独立子对话，立即让它休眠；本对话继续执行，不等待结果。

- `system_ref` 必须是 `ctrl.type=settingup` 或 `python` 的 dict 节点，且 `value.content` 是字符串。
- `para_ref` 必须是 `ctrl.type=para` 的 dict 节点。
- 建对话前交叉校验命名空间：python 程序的 `model` 必须是 PLM 注册名；settingup 程序的 `model` 必须是该 `api`/`provider` 清单里的 LLM 模型名（清单取不到时只警告）。配错 → `Illegal:`，不创建。
- 成功返回 `Success created: cid=N`。子对话休眠、等 `send_instruction`；有独立预算与生命周期，父结束不影响它。
- 子对话的身份取程序节点的 `name`；没有 name 时回退「父身份#cid」。
- 例：`create_cmd` 出子对话后，父要投递第一条指令它才会醒。

## 7. create_sub

```text
create_sub {system_ref: "$MEM.sys.programs.worker", user_ref: "$MEM.work.task", para_ref: "$MEM.sys.para.assistant"}
```

创建亚对话并同步等待：本对话本轮立即让出，亚对话马上执行；它结束本轮时，最后输出写回本对话对应的工具响应，亚对话个体删除，本对话恢复。

- `user_ref` 必须指向 str 节点；内容作为亚对话的首条用户消息。
- 亚对话共享本对话的预算链；不能跨模式；不能向祖先投递、不能关闭祖先。
- 同一轮可声明多个 `create_sub`，父等全部返回才恢复；早完成的不提前唤醒父。
- 亚对话被关闭/上下文超限跳过 → 父收到 `Error: 亚对话（cid=N）在返回结果前被关闭`（或带原因）。
- 父等待期间不参与调度；别人投递给它的内容只进批次，不唤醒它。
- 亚对话的身份是「父身份#cid」，没有自己的 name。

## 8. send_instruction

```text
send_instruction {cid: 3, content: "请做 X，完成后把结果投递回 cid=7"}
send_instruction {cid: [3, 4], content: "同步通知"}
```

按 cid 投递内容；内容原样进入目标的待发批次并唤醒它（除非它在等亚对话返回）。调用者继续执行，不自动等待。

- `cid` 可以是整数或整数列表；空列表 → `Error: send_instruction 失败：cid 列表为空`。
- 多播先整体校验存在性与开启状态：任一不存在/已关闭 → 整体失败，一条都不投。全部通过后，单个目标被监听器拦截/处理失败不阻断其他目标。
- 不能发给自身（`Illegal`）；亚对话不能发给主对话/祖先（`Illegal`）；隐藏的宿主对话按不存在处理（`Error`）。
- 单目标成功：`已投递到 <名字>（cid=N）`；多目标：`已投递到 cid=[...]`；部分成功：`已投递到 cid=[...]（x 个被拦截，y 个处理失败）`。
- 投递只保证送达，不保证回复。要结果就在内容里约定回投，或注册事件监听。
- 目标存在性/名字/状态用 `$MEM.conversations` 查。

## 9. close_conversation

```text
close_conversation {uid: "u12-4"}
```

内核级关闭对话（可关闭自身）。参数是**历史 UID**，不是 cid。

- 关闭后：不可再调度/调用；cid 释放可复用；监听器撤销；PLM 状态释放；未执行批次丢弃。
- 成功：`对话 cid=N（uid=…）已关闭（finished）`，有未执行批次时附 `，其待执行批次已丢弃`。
- UID 不存在：`Error: uid … 不存在`；已结束：`Error: uid … 已结束（历史记录见 $MEM.history.by_uid.…）`。
- 亚对话不能关闭祖先（`Illegal`）；用户态不能关闭内核态（`Illegal`）。
- 关闭亚对话时父会收到 `Error:` 响应；关闭普通对话不会自动通知它的父/子。

## 10. listen_event

```text
listen_event {action: "listen", handler_ref: "$MEM.handlers.on_write", priority: 10, tier: "kernel"}
listen_event {action: "modify", listener_id: 3, handler_ref: "$MEM.handlers.new"}
listen_event {action: "cancel", listener_id: 3}
```

注册/修改/取消事件监听。条件写在 handler 节点的 `condition` 数据叶子里，注册时解析并抄副本。

- `action=listen`：只给 `handler_ref`（`ctrl.type=handler` 节点）；`priority` 非负整数，`tier=normal/kernel`。成功 `listener_id=N 已注册`。
- `action=modify`：必须给 `listener_id`，以及 `handler_ref` 或 `priority` 至少一个；可改 handler 与 priority，不能改事件/目标/阶段/tier。成功 `listener_id=N 已更新`。
- `action=cancel`：必须给 `listener_id`；只能取消自己注册的。成功 `listener_id=N 已取消`。
- 用户态只能用命名条件子集（`preset: inbox` / `preset: self.lifecycle`）；内核态可写完整条件。
- `tier=kernel` 与 `priority>0` 只有内核态能设；`allow` 只有 kernel 级监听器能返回。
- 处理器在受限沙箱执行，不创建对话、不保留状态；不能调用工具，只能返回决策与 `notify`。
- 改 handler 节点后必须 `modify` 才生效；注册时抄的是副本。

详见 `$MEM.manual.events`。

## 指令之外：你还能做什么

- **读设备**：设备是唯一的外部接口；设备自述写明了动作语法。
- **写控制面**：`memory_write` 到 `$MEM.control`（内核态），一次一个 JSON 动作。
- **写模块注册**：`memory_write` 到 `$MEM.module_loader`（JSON 命令）。
- **写设备**：例如 `$MEM.outputs.out` 追加输出、`$MEM.device_loader.request.<名字>` 申请装设备。
- **改节点类型**：`edit_metadata` 设 `ctrl.type`，再用 `create_cmd` / `create_sub` 消费。

## 工具面裁剪

- 模型看到的工具 schema 只含 `caps.tools` 里的指令。
- Python 程序注入的工具函数也只含这些；程序里 `yield from` 未授权工具会在编译期被 `SecurityError` 拒绝。
- Core 实际调度再检查一次：未授权调用返回 `Error: 工具 <名> 未授权给本对话`，并写 stderr。
- 旧对话（没有 caps）默认全量十条。

## 预算与让出

- 每条工具调用计 1；纯文本回复不计。
- 达到预算后，本轮所有调用执行完、响应进批次，对话被放回就绪队列末尾，`_activation_instructions` 归零。
- 同一调用链（亚对话与父）共享计数；`create_cmd` 子对话独立；链断开时重新计数。
- 预算不是错误，不要把它当异常处理；它是“这一轮先到这，下一轮继续”。
