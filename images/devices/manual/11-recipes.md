# 做法

下面都是可以照抄的最小流程。路径按规范空间路径写；示例里的 `helper`、`worker` 是成员名，实际以创建回执或 `$MEM.spaces` 为准。节点路径用 `$MEM.work`，你可以换成自己的目录。

## 1. 先弄清自己是谁、能做什么

```text
memory_read {ref: "$whoami"}
memory_read {ref: "$whoami.roots"}
memory_read {ref: "$whoami.tools"}
```

- `$whoami` 从设备得到当前调用者的摘要：`identity`（自己的规范空间路径）/ `name` / `mode` / `groups` / `roots` / `tools` / `imports` / `event_scopes`；可读字段由创建时的 `whoami_fields` 决定。没有内部标识字段。
- 如果你持有 `MEM` 根，需要观察全局时可再读 `$MEM.conversations`、`$MEM.scheduler`、`$MEM.model_catalog.summary`、`$MEM.spaces`。
- 不知道自己该做什么：有相应根时读 `$MEM.sys.handbook` 与 `$MEM.sys.manual`；仍没有就报告，不要凭空开工。

## 2. 建目录、写笔记

```text
memory_make {ref: "$MEM", key: "work", mem_type: "dict"}
memory_make {ref: "$MEM.work", key: "notes", mem_type: "list"}
memory_write {ref: "$MEM.work.notes.-1", content: "第一条"}
memory_write {ref: "$MEM.work", content: "本对话的工作区"}
```

- `memory_make` 的返回地址才是最终地址。
- 容器描述用 `memory_write`；节点 ctrl 用 `edit_metadata`。
- 列表追加只能 `.-1`，且必须与已有元素同类型。

## 3. 建一个 LLM 对话并投递第一条指令

```text
# 1) 建 para
memory_make {ref: "$MEM.work", key: "para_helper", mem_type: "dict"}
memory_make {ref: "$MEM.work.para_helper", key: "model", mem_type: "str"}
memory_write {ref: "$MEM.work.para_helper.model", content: "deepseek-chat"}
memory_make {ref: "$MEM.work.para_helper", key: "provider", mem_type: "str"}
memory_write {ref: "$MEM.work.para_helper.provider", content: "default"}
memory_make {ref: "$MEM.work.para_helper", key: "temperature", mem_type: "str"}
memory_write {ref: "$MEM.work.para_helper.temperature", content: "0.2"}
edit_metadata {ref: "$MEM.work.para_helper", type: "set", key: "type", value: "para"}

# 2) 建程序节点
memory_make {ref: "$MEM.work", key: "helper", mem_type: "dict"}
memory_make {ref: "$MEM.work.helper", key: "name", mem_type: "str"}
memory_write {ref: "$MEM.work.helper.name", content: "helper"}
memory_make {ref: "$MEM.work.helper", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.helper.content", content: "你是 helper。读 $MEM.work.task，完成后把结果写到 $MEM.work.result，并用 send_instruction 投递回调用者给的路径。"}
edit_metadata {ref: "$MEM.work.helper", type: "set", key: "type", value: "settingup"}

# 3) 建对话（member_name 决定规范路径）
create_cmd {system_ref: "$MEM.work.helper", para_ref: "$MEM.work.para_helper",
            member_name: "helper"}
→ Success created: helper

# 4) 投递；你的路径从 $whoami.identity 读
send_instruction {target: "helper", content: "开始：任务在 $MEM.work.task；完成后 send_instruction 到 <你的路径>"}
→ 已投递到 helper
```

先读 `$MEM.model_catalog.summary` 确认模型 id / provider 存在；不存在就换清单里的 id/provider。`create_cmd` 只创建、不唤醒；不投递它就一直休眠。

## 4. 建一个 Python 程序并运行

```text
memory_make {ref: "$MEM.work", key: "py_para", mem_type: "dict"}
memory_make {ref: "$MEM.work.py_para", key: "model", mem_type: "str"}
memory_write {ref: "$MEM.work.py_para.model", content: "plm.python"}
edit_metadata {ref: "$MEM.work.py_para", type: "set", key: "type", value: "para"}

memory_make {ref: "$MEM.work", key: "py", mem_type: "dict"}
memory_make {ref: "$MEM.work.py", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.py.content", content: "def process(text):\n    yield from memory_write('$MEM.work.output', '处理：' + str(text))\n    return 'done'"}
edit_metadata {ref: "$MEM.work.py", type: "set", key: "type", value: "python"}

create_cmd {system_ref: "$MEM.work.py", para_ref: "$MEM.work.py_para", member_name: "runner"}
→ Success created: runner
send_instruction {target: "runner", content: "text = yield from memory_read('$MEM.work.input')\nresult = yield from process(text)\nprint(result)"}
```

- `plm.python` 的 system 是 setup 代码（顶层不能调用工具，只能定义函数/变量）；user 消息才是每次运行的程序。
- 顶层 `yield from` 在 user 程序里合法。
- 跨轮状态写 `$MEM`，不要只放变量。
- 每条 user 消息会关闭仍挂起的旧程序。

## 5. 挂事件节点与最终处理器

事件节点是事件树里的分支，不是内存 handler 上的条件字段。先建 `ctrl.type="handler"` 的代码节点（只有 `content`），再用 `listen_event` 挂它：

```text
# 1) handler 节点（content 定义 handle(view)）
memory_make {ref: "$MEM.work", key: "handlers", mem_type: "dict"}
memory_make {ref: "$MEM.work.handlers", key: "clean_write", mem_type: "dict"}
memory_make {ref: "$MEM.work.handlers.clean_write", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.handlers.clean_write.content", content: "def handle(view):\n    text = view['values'].get('content', '')\n    return {'values': {'content': '[clean] ' + text}}\n"}
edit_metadata {ref: "$MEM.work.handlers.clean_write", type: "set", key: "type", value: "handler"}

# 2) 在 memory_write.request 下加一个 process 节点
listen_event {action: "apply", changes: [
  {"op": "add", "parent": "memory_write.request", "name": "clean_write",
   "role": "process", "handler_ref": "$MEM.work.handlers.clean_write"}
]}
→ 事件树已更新

# 3) 查看（只读）
listen_event {action: "query"}
listen_event {action: "query", ref: "memory_write.request"}
listen_event {action: "query", ref: "listener:1", log: 5}
```

- `process` 返回 `{}` / `{"values": {"content": "..."}}` / `{"drop": true}`；只能改本操作允许的字段。
- `observe` 挂到结果根（如 `memory_write.result`），返回 `{}` 或 `{"notify": ["通知正文"]}`；`notify_to` 是通知目标路径，普通对话只能设自己。
- 普通对话默认只能挂自己 `own_requests` 的请求根 / 获准分支；挂结果根、给别人开窗口由内核态 OS 做。
- 改 handler 节点代码不会自动生效：用 `apply` 的 `update` 重新提供 `handler_ref`，或移除节点重新 `add`。
- 旧式节点条件字段、优先级、评分等已不存在；节点行为靠角色契约、`scope` 与最终处理器决定。

挂最终处理器：

```text
listen_event {action: "final", op: "memory_read",
              handler_ref: "$MEM.sys.handlers.avmrepo_policy"}
→ 最终处理器已更新

# 只更新参数（保留已有处理器）
listen_event {action: "final", op: "memory_write", params: {"tag": "v2"}}

# 清除槽位
listen_event {action: "final", op: "memory_write", handler_ref: null}
→ 最终处理器已清除
```

- 最终处理器默认 `original`；返回 `{}` / `{"decision":"allow","source":"original"|<分支引用>}` / `{"decision":"reject","reason":"..."}`。
- 请求阶段 `reject` 阻断操作，调用者得到 `Error: 最终处理器拒绝：<原因>`；结果阶段 `reject` 只丢弃通知，操作已提交。
- 普通对话只能改自己的 `send_instruction.request` 槽位（需 `event_scopes` 含 `inbound_send`）；其它槽位由 OS 维护。

## 6. 建一个用户态对话并授根

内核态父：

```text
# 1) 镜像 security.roots 里先有根名，或运行期改根注册表
memory_make {ref: "$MEM.work", key: "lib", mem_type: "dict"}
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_root\", \"name\": \"lib\", \"target\": \"$MEM.work.lib\"}"}

# 2) 建用户态程序：value.caps 是数据节点，不是 ctrl
memory_make {ref: "$MEM.work", key: "user_prog", mem_type: "dict"}
memory_make {ref: "$MEM.work.user_prog", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.user_prog.content", content: "你是 worker。只能读 $lib。"}
memory_make {ref: "$MEM.work.user_prog", key: "caps", mem_type: "dict"}
memory_make {ref: "$MEM.work.user_prog.caps", key: "mode", mem_type: "str"}
memory_write {ref: "$MEM.work.user_prog.caps.mode", content: "user"}
memory_make {ref: "$MEM.work.user_prog.caps", key: "roots", mem_type: "list"}
memory_write {ref: "$MEM.work.user_prog.caps.roots.-1", content: "lib"}
memory_make {ref: "$MEM.work.user_prog.caps", key: "tools", mem_type: "list"}
memory_write {ref: "$MEM.work.user_prog.caps.tools.-1", content: "memory_read"}
memory_write {ref: "$MEM.work.user_prog.caps.tools.-1", content: "memory_write"}
edit_metadata {ref: "$MEM.work.user_prog", type: "set", key: "type", value: "settingup"}

create_cmd {system_ref: "$MEM.work.user_prog", para_ref: "$MEM.work.para_helper",
            member_name: "worker"}
→ Success created: worker
```

- `caps` 是 `value` 下的数据 dict，不是 ctrl；`ctrl.caps` 会被拒绝。
- 用户态根表只能引用根注册表里的名字；不能声明 `MEM`、不能提权。
- 目录要自己建：`memory_make $MEM.work.lib`，再授根。内核不分配工作目录。
- 运行期改根：`$MEM.control` 的 `set_conversation_roots`，目标用 `path`（整体替换，省略即撤销）。

## 7. 给运行中的对话加/撤根

```text
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_roots\", \"path\": \"worker\", \"roots\": {\"lib\": \"$MEM.work.lib\", \"out\": \"$MEM.work.out\"}}"}
```

- 整体替换非 core 根表；`caps` 与 `whoami` 自述根保留、不可覆盖。
- 目标不能是 `$MEM` 根本身，不能落在内核保留设备；与其他存活对话根及根注册表两两前缀无关（共享相同目标允许）。
- 撤销就省略该根；内核态对话的 `MEM` 根不能经控制面改写。
- 读 `$MEM.caps.worker` 或 `$MEM.conversations.worker.roots` 查看结果。

## 8. 用亚对话做一次同步计算

```text
memory_make {ref: "$MEM.work", key: "task", mem_type: "str"}
memory_write {ref: "$MEM.work.task", content: "把 3 和 4 相加"}
memory_make {ref: "$MEM.work", key: "worker", mem_type: "dict"}
memory_make {ref: "$MEM.work.worker", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.worker.content", content: "你是计算助手。"}
edit_metadata {ref: "$MEM.work.worker", type: "set", key: "type", value: "settingup"}
memory_make {ref: "$MEM.work", key: "worker_para", mem_type: "dict"}
memory_make {ref: "$MEM.work.worker_para", key: "model", mem_type: "str"}
memory_write {ref: "$MEM.work.worker_para.model", content: "deepseek-chat"}
memory_make {ref: "$MEM.work.worker_para", key: "provider", mem_type: "str"}
memory_write {ref: "$MEM.work.worker_para.provider", content: "default"}
edit_metadata {ref: "$MEM.work.worker_para", type: "set", key: "type", value: "para"}

create_sub {system_ref: "$MEM.work.worker", user_ref: "$MEM.work.task",
            para_ref: "$MEM.work.worker_para"}
```

- 父本轮让出；子执行；子最后输出成为这次 `create_sub` 的工具响应；子删除。
- 子不能向父/祖先投递、不能关闭祖先；要返回就正常结束。
- 同一轮多个 `create_sub` 等全部返回。
- 子被关闭 → 父收到 `Error: 亚对话（<路径>）在返回结果前被关闭`。

## 9. 等一个异步结果

内核态 OS 为等待方在结果分支挂一个 `observe` 节点，把通知目标指向等待方路径：

```text
# 1) handler 节点
memory_make {ref: "$MEM.work", key: "on_done", mem_type: "dict"}
memory_make {ref: "$MEM.work.on_done", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.on_done.content", content: "def handle(view):\n    return {'notify': ['B 完成了：' + str(view['facts'].get('ref', ''))]}\n"}
edit_metadata {ref: "$MEM.work.on_done", type: "set", key: "type", value: "handler"}

# 2) 挂在结果根，notify_to=等待方路径
listen_event {action: "apply", changes: [
  {"op": "add", "parent": "memory_write.result", "name": "on_done",
   "role": "observe", "handler_ref": "$MEM.work.on_done", "notify_to": "waiter"}
]}
```

- 操作成功后结果事件经过 `observe`；默认结果最终处理器 `original` 交付全部通知：通知正文进入 `waiter` 的输入批次并唤醒它（若它在等亚对话返回，只进批次）。
- 普通对话不能直接挂结果根；要么由 OS 在它获准的公共/窗口分支下挂节点，要么由 OS 用 `notify_to` 指向它。
- 用户态观察节点只能通知自己。
- 事件条件由节点的 `scope` 过滤（目标引用、来源模式/组）；不确定就用 `listen_event action=query` 看结构，或读 `.last_turn.events` 看最近事件。

## 10. 读上下文、总结、关闭

```text
memory_read {ref: "$MEM.conversations.helper.context"}
memory_read {ref: "$MEM.conversations.helper.messages"}
memory_read {ref: "$MEM.conversations.helper.batch"}
```

- `.context` 看消息量/字符数/最近 API 失败/上下文上限。
- `.messages` 是已进入历史的 transcript；`.batch` 是未消费输入。
- 上下文超限的对话不会被自动关闭；回收/总结是软件任务：读完后决定裁剪、总结、显式关闭或用摘要重建。
- 关闭：`close_conversation {target: "helper"}`；关闭后路径不再出现在 `$MEM.conversations`，历史在 `$MEM.history.by_path.helper`。

## 11. 查/改能力、事件与最终处理器

```text
memory_read {ref: "$MEM.conversations.worker.groups"}
memory_read {ref: "$MEM.conversations.worker.roots"}
memory_read {ref: "$MEM.caps.worker"}
memory_read {ref: "$whoami"}
listen_event {action: "query"}
listen_event {action: "query", ref: "listener:1", log: 10}
listen_event {action: "query", ref: "final:1", log: 10}
```

改：

```text
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_groups\", \"path\": \"worker\", \"groups\": [\"worker\"]}"}
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_meta_key\", \"path\": \"worker\", \"key\": \"role\", \"value\": \"builder\"}"}
```

- 旧写路径（直接写 `.groups`/`.roots`/`.meta`）已关闭，返回 `Error:`；事件树与最终处理器只能经 `listen_event` 管理。
- `mode` / `tools` / `imports` / `whoami_fields` / `event_scopes` 运行期只读（创建时确定）。
- 控制动作一次一个；未知 action/字段拒绝。

## 12. 经 device_loader 装一台设备

```text
# 1) 申请（只算哈希）
memory_write {ref: "$MEM.device_loader.request.echo", content: "{\"file\": \"../devices/echo.py\", \"class\": \"EchoDevice\", \"args\": {\"value\": \"hi\"}}"}
→ Success set: $MEM.device_loader.request.echo

# 2) 等操作员在面板批准；查状态
memory_read {ref: "$MEM.device_loader.request.echo"}

# 3) 批准后挂载
memory_write {ref: "$MEM.device_loader.resume.echo", content: ""}
```

- 请求方只给 `file`/`class`/`args`/`id`；审批值由面板生成，不要自己写。
- 批准后文件变化会使批准作废；重新申请。
- 运行期挂载是纯内存操作，不发事件；重启恢复依赖文件与哈希。
- 挂载名不能与已有设备/内存节点冲突。

## 13. 搜本手册

```text
memory_read {ref: "$MEM.manual.find.\"memory_make\""}
memory_read {ref: "$MEM.manual.find.\"memory_make\".1"}   # 第二页
```

返回匹配的章节、小节、行号与片段；先看索引 `$MEM.manual` 再决定读哪章。

## 14. 排查一个错误

1. 看前缀：`Illegal:` 改参数；`Error:` 换办法或核对策略拒绝原因（`Error: 最终处理器拒绝...`）。
2. 读 `$MEM.conversations.<路径>.last_turn.events`，看请求/结果事件、最终处理器决定与 `branches`、有没有错误。
3. 用 `listen_event action=query` 看事件树结构；用 `ref`+`log=N` 看处理器最近行为日志；没有独立的事件列表设备。
4. 读 `$MEM.scheduler`，确认不是预算/休眠/等待亚对话。
5. 读 `.context.last_error`，确认不是 API 失败/暂停。
6. 如果返回是设备自述，读设备根按动作语法重来。

## 15. 把工作交还给人/操作员

- 写结论到约定节点（例如 `$MEM.work.result`），不要只写在回复里。
- 需要人来决定：写约定节点或投递给已知的操作员通道（如果你被授予）；不要反复轮询。操作员对话对普通对话隐藏，不能直接按路径投递它。
- 需要关系统：不要自己写 `power.state="off"`，除非你是 supervisor 且已确认所有应用收尾；正常路径是宿主挂 `shutdown` 中断。
- 交接内容写清楚：做了什么、结果在哪、还剩什么、下次从哪开始。

## 16. 用 builder 建一组节点

```python
spec = {
  "mode": "create",
  "ops": [
    {"type": "para", "path": "$MEM.work.para2",
     "fields": {"model": "deepseek-chat", "provider": "default", "temperature": 0.1}},
    {"type": "settingup", "path": "$MEM.work.prog2", "name": "prog2",
     "content": "你是 prog2……", "meta": "示例程序"},
    {"type": "handler", "path": "$MEM.work.h2", "name": "h2",
     "content": "def handle(view):\n    return {}\n"},
  ],
  "calls": [{"tool": "memory_read", "arguments": {"ref": "$MEM.model_catalog.summary"}}],
}
resp = yield from create_cmd("$MEM.sys.programs.builder", "$MEM.sys.para.builder",
                             member_name="builder")
yield from send_instruction("builder", json.dumps(spec, ensure_ascii=False))
```

等它跑完（读 `$MEM.conversations.builder.context` 或等它把结果写进约定节点）；builder 的 `calls` 直通，结果收进摘要；它不校验模型名/事件语义，handler 节点也不带条件字段。

## 17. 在 Python 程序里跨轮保存状态

```python
state = yield from memory_read("$MEM.work.counter")
if state.startswith("Error:") or state == "":
    count = 0
else:
    count = int(state)
count += 1
yield from memory_write("$MEM.work.counter", str(count))
print("count=" + str(count))
```

- 不要依赖命名空间变量跨轮/跨重启；每次从 `$MEM` 读。
- 工具响应是字符串，错误也返回字符串；程序自己判断 `Error:` / `Illegal:` 前缀。
- 一条命令最多挂起一个工具调用；需要多步就多次 `yield from`（同一程序内可以连续挂起）。
