# 做法

下面都是可以照抄的最小流程。cid、uid、listener_id 是示例值，实际以返回为准；路径用 `$MEM.work`，你可以换成自己的目录。

## 1. 先弄清自己是谁、能做什么

```text
memory_read {ref: "$MEM.conversations"}
memory_read {ref: "$MEM.scheduler"}
memory_read {ref: "$MEM.model_catalog.summary"}
```

用户态：

```text
memory_read {ref: "$caps"}
memory_read {ref: "$caps.roots"}
memory_read {ref: "$caps.tools"}
```

- `$caps` 给你 cid/identity/mode/groups/roots/tools/imports。
- `$MEM.conversations` 里按 identity 找自己；你的 cid 也可以由创建者在第一条消息里告诉你。
- 不知道自己该做什么：读 `$MEM.sys.handbook` 与 `$MEM.sys.manual`；仍没有就报告，不要凭空开工。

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
memory_write {ref: "$MEM.work.helper.content", content: "你是 helper。读 $MEM.work.task，完成后把结果写到 $MEM.work.result，并用 send_instruction 投递回 cid=7。"}
edit_metadata {ref: "$MEM.work.helper", type: "set", key: "type", value: "settingup"}

# 3) 建对话
create_cmd {system_ref: "$MEM.work.helper", para_ref: "$MEM.work.para_helper"}
→ Success created: cid=12

# 4) 投递
send_instruction {cid: 12, content: "开始：任务在 $MEM.work.task；完成后 send_instruction 到 cid=7"}
→ 已投递到 helper（cid=12）
```

先读 `$MEM.model_catalog.summary` 确认 `deepseek-chat` / `default` 存在；不存在就换清单里的 id/provider。`create_cmd` 只创建、不唤醒；不投递它就一直休眠。

## 4. 建一个 Python 程序并运行

```text
memory_make {ref: "$MEM.work", key: "py_para", mem_type: "dict"}
memory_make {ref: "$MEM.work.py_para", key: "model", mem_type: "str"}
memory_write {ref: "$MEM.work.py_para.model", content: "plm.python"}
edit_metadata {ref: "$MEM.work.py_para", type: "set", key: "type", value: "para"}

memory_make {ref: "$MEM.work", key: "py", mem_type: "dict"}
memory_make {ref: "$MEM.work.py", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.py.content", content: "# setup：定义函数，不在顶层调用工具\ndef process(text):\n    yield from memory_write('$MEM.work.output', '处理：' + str(text))\n    return 'done'"}
edit_metadata {ref: "$MEM.work.py", type: "set", key: "type", value: "python"}

create_cmd {system_ref: "$MEM.work.py", para_ref: "$MEM.work.py_para"}
→ Success created: cid=13
send_instruction {cid: 13, content: "text = yield from memory_read('$MEM.work.input')\nresult = yield from process(text)\nprint(result)"}
```

- `plm.python` 的 system 是 setup 代码（顶层不能调用工具，只能定义函数/变量）；user 消息才是每次运行的程序。
- 顶层 `yield from` 在 user 程序里合法。
- 跨轮状态写 `$MEM`，不要只放变量。
- 每条 user 消息会关闭仍挂起的旧程序。

## 5. 挂一个监听器

```text
# 1) handler 节点
memory_make {ref: "$MEM.work", key: "handlers", mem_type: "dict"}
memory_make {ref: "$MEM.work.handlers", key: "on_task_write", mem_type: "dict"}
memory_make {ref: "$MEM.work.handlers.on_task_write", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.handlers.on_task_write.content", content: "def handle(event):\n    return {'notify': [{'cid': 7, 'content': 'task 被写了'}]}\n"}
memory_make {ref: "$MEM.work.handlers.on_task_write", key: "condition", mem_type: "str"}
memory_write {ref: "$MEM.work.handlers.on_task_write.condition", content: "{\"events\": [\"memory_write\"], \"phase\": [\"after\"], \"target\": {\"kind\": \"exact\", \"ref\": \"$MEM.work.task\"}}"}
edit_metadata {ref: "$MEM.work.handlers.on_task_write", type: "set", key: "type", value: "handler"}

# 2) 注册
listen_event {action: "listen", handler_ref: "$MEM.work.handlers.on_task_write"}
→ listener_id=1 已注册
```

- `condition` 必须是 JSON **字符串**；写 dict 进去会报 `condition 必须是 str 数据叶子`。
- notify 的 cid 写**等待方**（不是事件发起者）；如果等待方就是发起者，这条 notify 会被当作自我投递而失败，改用写节点 + 让对方下次读，或让另一个对话触发事件。
- 改 handler 节点后要 `listen_event action=modify` 才生效。
- 用户态只能用 `preset: inbox` / `preset: self.lifecycle`。

## 6. 建一个用户态对话并授根

内核态父：

```text
# 根注册表里先有名字（镜像 security.roots 或运行期 control）
memory_make {ref: "$MEM.work", key: "lib", mem_type: "dict"}
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_root\", \"name\": \"lib\", \"target\": \"$MEM.work.lib\"}"}

# 建用户态程序：value.caps 是数据节点，不是 ctrl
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

create_cmd {system_ref: "$MEM.work.user_prog", para_ref: "$MEM.work.para_helper"}
→ Success created: cid=14
```

- `caps` 是 `value` 下的数据 dict，不是 ctrl。
- 用户态根表只能引用根注册表里的名字；不能声明 `MEM`；不能提权。
- 目录要自己建：`memory_make $MEM.work.lib`，再授根。
- 运行期改根：`$MEM.control` 的 `set_conversation_roots`（整体替换，省略即撤销）。

## 7. 给运行中的对话加/撤根

```text
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_roots\", \"cid\": 14, \"roots\": {\"lib\": \"$MEM.work.lib\", \"out\": \"$MEM.work.out\"}}"}
```

- 整体替换非 core 根表；`caps` 自述根保留。
- 目标不能是 `$MEM` 根本身，不能落在内核保留设备；与其他存活对话根/注册表两两前缀无关。
- 撤销就省略该根。
- 内核态对话的 `MEM` 根不能经控制面改写。

## 8. 用亚对话做一次同步计算

```text
memory_make {ref: "$MEM.work", key: "task", mem_type: "str"}
memory_write {ref: "$MEM.work.task", content: "把 3 和 4 相加"}
create_sub {system_ref: "$MEM.work.worker", user_ref: "$MEM.work.task", para_ref: "$MEM.work.worker_para"}
```

- 父本轮让出；子执行；子最后输出成为这次 `create_sub` 的工具响应；子删除。
- 子不能向父/祖先投递；要返回就正常结束。
- 同一轮多个 `create_sub` 等全部返回。
- 子被关闭 → 父收到 `Error:`。

## 9. 等一个异步结果

A 对话：

```text
listen_event {action: "listen", handler_ref: "$MEM.work.handlers.on_done"}
```

handler：

```python
def handle(event):
    return {"notify": [{"cid": 7, "content": "B 完成了"}]}
```

B 完成后写 `$MEM.work.done` 或调用 `send_instruction` 给一个会触发事件的路径；A 被唤醒。注意：

- notify 的目标不能是事件发起者自身。
- 用户态监听器只能 notify 注册者自己。
- 事件条件必须真的匹配；不确定就读 `$MEM.conversations.<cid>.last_turn.events` 看最近事件。

## 10. 读上下文、总结、关闭

```text
memory_read {ref: "$MEM.conversations.12.context"}
memory_read {ref: "$MEM.conversations.12.messages"}
memory_read {ref: "$MEM.conversations.12.batch"}
```

- `.context` 看消息量/字符数/最近 API 失败/上下文上限。
- `.messages` 是已进入历史的 transcript；`.batch` 是未消费输入。
- 上下文超限的对话不会被自动关闭；回收/总结是软件任务：读完后决定裁剪、总结、显式关闭或用摘要重建。
- 关闭：从 `.uid` 或列表拿 uid，`close_conversation {uid: "u12-4"}`；关闭后 cid 可复用，历史在 `$MEM.history.by_uid.<uid>`。

## 11. 查/改能力与监听器

```text
memory_read {ref: "$MEM.conversations.12.roots"}
memory_read {ref: "$MEM.conversations.12.groups"}
memory_read {ref: "$MEM.caps.12"}
memory_read {ref: "$MEM.listeners"}
memory_read {ref: "$MEM.listeners.3"}
```

改：

```text
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_groups\", \"cid\": 12, \"groups\": [\"worker\"]}"}
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_listener_priority\", \"listener_id\": 3, \"priority\": 50}"}
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_listener_enabled\", \"listener_id\": 3, \"enabled\": false}"}
```

- 旧写路径（直接写 `.groups`/`.roots`/`.meta`/`.priority`）已关闭，返回 `Error:`。
- `mode`/`tools`/`imports` 运行期只读。
- 控制动作一次一个；未知 action/字段拒绝。

## 12. 经 device_loader 装一台设备

```text
# 1) 申请（只算哈希）
memory_write {ref: "$MEM.device_loader.request.echo", content: "{\"file\": \"../devices/echo.py\", \"class\": \"EchoDevice\", \"args\": {\"value\": \"hi\"}}"}

# 2) 等操作员在面板批准；查状态
memory_read {ref: "$MEM.device_loader.request.echo"}
# 状态 approved 后：

# 3) 挂载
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

1. 看前缀：`Illegal:` 改参数；`Error:` 换办法；`Interrupted:` 是策略。
2. 读 `$MEM.conversations.<cid>.last_turn.events`，看哪条事件、哪个 listener、什么 action、有没有 `handler_error`。
3. 读 `$MEM.listeners`，看 `error_count` / `last_error` / priority / enabled。
4. 读 handler 节点的 `condition`（真实条件在那里，不在 `$MEM.listeners` 的摘要里）。
5. 读 `$MEM.scheduler`，确认不是预算/休眠/等待亚对话。
6. 读 `.context.last_error`，确认不是 API 失败/暂停。
7. 如果返回是设备自述，读设备根按动作语法重来。

## 15. 把工作交还给人/操作员

- 写结论到约定节点（例如 `$MEM.work.result`），不要只写在回复里。
- 需要人来决定：投递给操作员通道（如果你被授予）或写到约定节点并结束本轮；不要反复轮询。
- 需要关系统：不要自己写 `power.state="off"`，除非你是 supervisor 且已确认所有应用收尾；正常路径是宿主挂 `shutdown` 中断。
- 交接内容写清楚：做了什么、结果在哪、还剩什么、下次从哪开始。

## 16. 用 builder 建一组节点

```python
spec = {
  "mode": "create",
  "ops": [
    {"type": "para", "path": "$MEM.work.para2", "fields": {"model": "deepseek-chat", "provider": "default", "temperature": "0.1"}},
    {"type": "settingup", "path": "$MEM.work.prog2", "name": "prog2", "content": "你是 prog2……", "meta": "示例程序"},
    {"type": "handler", "path": "$MEM.work.h2", "name": "h2", "content": "def handle(event):\n    return {}\n", "condition": {"events": ["memory_write"], "phase": ["before"]}}
  ],
  "calls": [{"tool": "memory_read", "arguments": {"ref": "$MEM.model_catalog.summary"}}]
}
cid = yield from create_cmd("$MEM.sys.programs.builder", "$MEM.sys.para.builder")
yield from send_instruction(cid, json.dumps(spec, ensure_ascii=False))
```

等它跑完，读它的输出或看节点是否建好。builder 的 `calls` 直通，结果收进摘要；它不校验模型名/条件语义。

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
