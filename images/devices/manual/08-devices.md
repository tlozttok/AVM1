# 设备

设备是挂在内存路径上的宿主对象。它不是数据节点：读 `$MEM.<设备>` 得到设备自述，读子路径由设备解释，写子路径可能触发动作。

## 设备接口

设备由宿主代码实现（`MemoryDevice` 子类），对对话呈现四个面：

| 面 | 行为 |
|---|---|
| 读设备本身 | `to_llm_string()`：设备说明书（做什么、动作语法、例子） |
| 读子路径 | `resolve_path(path)`：设备自己定义语法；可能触发动作（阻塞、读文件、查询） |
| 写设备本身 | `set_value(value)`：设备自己解释；不支持则报错 |
| 写子路径 | 先 `__getitem__` 再 `__setitem__`，由设备决定 |

设备也可以覆盖可选入口 `resolve_path_with_context(path, context)` / `write_path(path, value, context)`：前者带调用者 cid 和 `for_llm`（是否面向对话工具投影），后者一次得到相对设备根的完整剩余路径（空列表写根）；覆盖 `write_path` 后不再走旧的取值/赋值入口，旧入口出错也不会被重试。没有覆盖时仍是上表的旧协议。

约定：

- **设备自述是接口的一部分。** 第一次接触设备先读设备根；缺参数的读取通常返回该动作用法，而不是报错。参数写错仍报错。
- **子路径按名称访问**（`next`、`out`、`read`、`request`…）；数字下标只用于列表式设备的内容读取（非负）。设备没有 `-1` 语义。
- 设备可以读宿主文件/环境（它是宿主代码），但对话只能通过设备暴露的语法访问。
- 设备写不一定产生事件；是否发 after 由设备决定。内核设备的读写通常有事件。
- 设备挂载点在树里是链接节点；卸载会摘掉链接节点。
- 运行期挂载/卸载是纯内存操作，不发事件；设备内部状态不自动持久化（除非设备自己写 `$MEM` 或宿主机制）。

## 内核设备

这些设备由 Core 在每个核里挂载，路径固定：

| 路径 | 类型 | 用途 |
|---|---|---|
| `$MEM.conversations` | 只读 | 对话列表、单对话详情、上下文、历史、批次、最近回合事件 |
| `$MEM.scheduler` | 只读 | active/ready/dormant、预算、关机预算 |
| `$MEM.memory` | 只读 | 内存树摘要（顶层键 + 节点统计） |
| `$MEM.history` | 只读 | 按 UID 查已结束对话的历史（日志为权威） |
| `$MEM.listeners` | 只读 | 监听器列表与字段 |
| `$MEM.roots` | 只读 | 根注册表 |
| `$MEM.caps` | 只读 | 能力自述（用户态经 `$caps` 根读自己；自己读取时按字段名单过滤） |
| `$MEM.whoami` | 只读 | 按读取上下文的调用者返回基础信息；`$whoami` 根固定指向它 |
| `$MEM.module_catalog` | 只读 | 宿主模块目录（模块名、导出名） |
| `$MEM.module_loader` | 命令 | 运行期注册模块 |
| `$MEM.control` | 命令 | 唯一控制写入口 |

`conversations` / `listeners` / `roots` / `caps` / `whoami` / `control` / `module_loader` 是**内核保留设备**：镜像 `security.roots`、运行期授予根、`caps.roots` 都不能指向它们；它们也不可作为普通根授予。

### `$MEM.conversations`

```text
$MEM.conversations
  对话列表（按状态分组；cid 空洞表示已关闭或已回收的个体）
  字段：identity / para / python / mode / groups；隐藏的宿主对话不在列表里

$MEM.conversations.<cid>
  cid=… name=… identity=… state=… is_sub=… is_python=… para=… messages=… mode=… groups=… roots=… tools=… meta_keys=…

$MEM.conversations.<cid>.<字段>
  uid / groups / roots / meta / mode / tools / context / messages / batch / last_turn
$MEM.conversations.<cid>.meta.<key>
$MEM.conversations.<cid>.last_turn.events
```

- `.messages` 是 transcript（已进入历史的消息），不含未消费批次。
- `.batch` 是未消费批次全文。
- `.context` 是消息量、字符数、工具消息数、最近 API 失败、上下文上限。
- `.last_turn.events` 只保留最近一次已提交回合，最多 50 条；重启后为空。
- 写入返回 `Error: $MEM.conversations 是只读设备；写走 $MEM.control`。

### `$MEM.scheduler`

```text
active=<cid 或 None>
ready=[...] (集合，顺序无意义)
dormant=[...] (集合，顺序无意义)
instruction_budget=<上限> (当前链计数=<n>)
shutdown_budget=<余量> (shutdown_cid=<cid 或 None>)
```

单字段：`active` / `ready` / `dormant` / `budget` / `shutdown_budget`。

### `$MEM.memory`

只读摘要：`内存树: 顶层键=[...] 节点统计={'dict':n,'list':n,'str':n,'link':n}`。要读具体路径用 `memory_read`。

### `$MEM.history`

```text
$MEM.history
$MEM.history.recent
$MEM.history.by_uid.<uid>
$MEM.history.by_uid.<uid>.messages
```

没有挂日志的镜像读根得到“未挂载日志”；已结束对话的 UID 在 `$MEM.conversations` 里不再出现，需要从关闭响应或 `.recent` 拿。

### `$MEM.listeners`

```text
$MEM.listeners
$MEM.listeners.<id>
$MEM.listeners.<id>.<字段>   # priority / enabled / event_type / target / phase / tier / handler_ref
```

显示字段是摘要：条件有多个事件时 `event_type="*"`，`cid_owner`/`self_lifecycle` 的 `target="*"`；真实条件读 handler 节点。有错误时附 `error_count` / `last_error`。

### `$MEM.roots` / `$MEM.caps` / `$MEM.whoami`

```text
$MEM.roots                # {"lib": "$MEM.lib", ...}
$MEM.roots.<name>         # 目标别名
$MEM.caps.<cid>           # JSON：cid/identity/name/mode/groups/roots/tools/imports
$MEM.caps.<cid>.roots.<name>
```

用户态对话通过保留根读自己：`$caps`、`$caps.mode`、`$caps.roots`、`$caps.tools`、`$caps.imports`。

`$whoami` 是所有对话的只读自述根，固定指向 `$MEM.whoami`。设备按读取上下文的调用者返回摘要，字段为 `cid`、`uid`、`identity`、`name`、`mode`、`groups`、`roots`、`tools`、`imports`，由创建时的 `whoami_fields` 决定可读子集；`$whoami.<字段>` 读单个顶层字段。设备不接受 cid 参数，不能拿来查其他对话。旧 `$caps` 的自身读取使用同一字段集，内核按 cid 读取别人仍得到完整摘要。

### `$MEM.control`

唯一控制写入口。写入一个 JSON 对象，一次一个动作：

```text
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_groups\", \"cid\": 12, \"groups\": [\"worker\"]}"}
```

| action | 字段 | 语义 | 日志效果 |
|---|---|---|---|
| `set_conversation_groups` | `cid`, `groups` | 整体替换组（字符串数组，去重） | `conversation_groups` |
| `set_conversation_roots` | `cid`, `roots` | 整体替换非 core 根表（`{根名:"$MEM..."}`） | `conversation_roots` |
| `set_conversation_meta` | `cid`, `meta` | 整体替换自由元数据（字符串→字符串） | `conversation_attrs` |
| `set_conversation_meta_key` | `cid`, `key`, `value` | 单键写自由元数据 | `conversation_attrs` |
| `set_listener_priority` | `listener_id`, `priority` | 0..10000 | `listener_modify` |
| `set_listener_enabled` | `listener_id`, `enabled` | true/false | `listener_modify` |
| `replace_root_registry` | `roots` | 整体替换根注册表 | `root_registry`（世界效果） |
| `set_root` | `name`, `target` | 单条新增/替换根 | `root_registry`（世界效果） |

- 未知 action、未知字段、缺字段、类型/范围错 → `Illegal:`；目标不存在/已关闭 → `Error:`；被 Guard replace → `Interrupted:`。
- 一次一条，没有批量。
- 对话动作使用运行期 cid；监听器动作使用 listener_id；控制动作不接受 UID。
- 只有根表含 `MEM` 的内核态对话能命名 `$MEM.control`；它不可授予。
- 真相在 Core 运行时对象，不在内存树；读对应只读设备得到实时值。
- 旧写路径（`$MEM.conversations.<cid>.groups/roots/meta`、`$MEM.listeners.<id>.priority/enabled`、`$MEM.roots`）已关闭，返回 `Error: … 是只读设备；写走 $MEM.control`。

### `$MEM.module_loader`

写 JSON 命令注册宿主模块：

```json
{"action": "register", "name": "mylib", "file": "lib/mylib.py", "exports": ["foo", "Bar"], "note": "可选"}
{"action": "register", "name": "stats", "module": "statistics", "exports": ["mean"]}
```

- `file` 相对镜像目录；`module` 是宿主已安装模块名。注册时在宿主进程 import。
- 注册只影响之后创建的新对话；已有对话不追溯；`-1` 操作员对话例外，刷新为完整目录。
- 描述进快照 `module_specs` 与日志世界效果；重启恢复，文件缺失按恢复失败。
- 只经 `$MEM` 可达；审批流程未实现（描述里的 sha256 是留给它的）。

## base 的设备

### `$MEM.device_loader`

```text
读 $MEM.device_loader                    说明书 + 申请摘要
读 $MEM.device_loader.request            申请列表：名字/状态/短哈希
读 $MEM.device_loader.request.<名字>     申请详情
写 $MEM.device_loader.request.<名字>     提交申请：{"file","class","args"[,"id"]}；只算哈希，不挂载
写 $MEM.device_loader.resume.<名字>      面板批准后完成挂载（值忽略）
```

- 根地址、`.request`、`.resume` 不接受写入；审批值（`approved_sha256` / `approved_at` / `approved_via`）由面板设备动作生成，申请方不能提供。
- 设备名是单段挂载名，不能含点、不能以 `$` 开头；挂载名不能已被设备/内存节点占用。
- 流程：申请（pending）→ 操作员在面板批准（approved，仍不挂载）→ 写 `resume` 完成挂载。批准后文件变化会使批准作废；`resume` 前会重算哈希，不符则失败并要求重新申请。
- 申请与批准状态**不持久化**：重启后重新申请、重新批准；已挂载设备从 `device_mount` 记录重放。
- 文件路径：相对镜像目录（设备 `_base()`），也可以绝对路径。设备类必须继承 `MemoryDevice` 且出现在文件里（AST 检查，不 import）。

### `$MEM.AVMRepo`

只读仓库设备，暴露 git 跟踪文件。base 的 init 注册了一个监听器：**只允许名字为 `maintainer` 的对话读它**；其他对话得到 `Interrupted: Error: AVMRepo 只允许 maintainer 访问`（由监听器 replace）。

```text
$MEM.AVMRepo                          说明书
$MEM.AVMRepo.ls."<path>"              列目录；"" 与 "." 是仓库根
$MEM.AVMRepo.read."<path>".<page>     按页读文件；page 缺省 0
$MEM.AVMRepo.search."<expr>".<page>   在跟踪文件里找子串；page 缺省 0
$MEM.AVMRepo.ls / .read / .search     不带参数读动作，得到用法
```

路径参数用双引号包裹（因为 Core 按点号切段）；`docs/private/`、`.env`、未跟踪文件不在地址空间。

### `$MEM.pkgrepo`

只读包目录接入设备（OS 层包约定，不提供镜像）：

```text
$MEM.pkgrepo                       说明书（装载状态 + 读语法）
$MEM.pkgrepo.manifest              manifest.json 原文
$MEM.pkgrepo.data                  data.json 原文
$MEM.pkgrepo.installer             install.py 原文（没有则报错）
$MEM.pkgrepo.files                 文件清单：<相对路径> <字节> <sha256>
$MEM.pkgrepo.read."<相对路径>"      读包内已列文件全文
写 $MEM.pkgrepo                     一行相对路径：装载/替换包；空串清除
```

- 包格式：`manifest.json`（至少 `name`、`package_version`）、`data.json`（显式节点、根为 dict）、可选 `install.py`、可选 `devices/*.py`。
- 设备只把文件作为文本暴露，不 import、不执行；子路径写入一律 `MemoryTypeError`。
- 装载先验证后替换：失败时旧包不变；路径限制在 root 内，拒绝 `..`、绝对路径、越界符号链接。

### `$MEM.inputs`

```text
读 $MEM.inputs          已收到的行数/最近几行 + 用法
读 $MEM.inputs.next     阻塞等待下一行输入（宿主/面板喂入），追加到列表后返回
读 $MEM.inputs.<n>      读已有行（非负下标）
```

输入设备只读；写入报 `MemoryTypeError`。终端宿主从终端读；console 宿主只从面板队列读。行首 `/save` 在终端模式是宿主调试命令，对话看不到。

### `$MEM.outputs`

```text
写 $MEM.outputs.out     追加一行输出并打印到屏幕
读 $MEM.outputs         行数/最近内容 + 用法
读 $MEM.outputs.<n>     读历史行（非负）
```

不能改已有行；`set_value` 接受字符串（追加）或列表（整体替换，宿主用）。

### `$MEM.manual`

本手册设备。读根得到索引；读 `$MEM.manual.<章节>` 得到整章；读 `$MEM.manual.find."<词>"` 搜索。只读；章节列表见根读。它随 base 镜像发布，内容描述内核与 base。

## 设备自述怎么用

```text
memory_read {ref: "$MEM.device_loader"}
→ device_loader：设备装载入口（申请 / 面板批准 / 挂载）
    写 $MEM.device_loader.request.<名字>   提交申请：{"file","class","args"[,"id"]}；不挂载
    ...
```

- 读设备根先看“支持什么动作、参数怎么写、一个例子”。
- 读一个动作名（不带参数）通常给该动作的用法；这是设备作者实现的，不是内核统一行为。
- 设备子路径里出现数字时，先确认它是“列表内容下标”还是“动作参数”；不确定就读设备根。

## 运行期装载与恢复

- 哈希校验只有一个落点：`avm/image.py` 的 `mount_device_entry`。文件型设备在 import 前重算 sha256；请求带 `approved_sha256` 时必须相等，否则必须与来源表 `sha256` 相等；不相等拒绝装载。
- 镜像装载、运行期装载、日志重放、快照恢复共用这条路径。
- 运行期装卸是纯内存操作，不发事件；可以在指令执行中途安全调用。
- 重启恢复依赖设备文件仍在原路径与哈希一致；文件缺失/变化 → 恢复失败（`SnapshotError`），不会静默跳过。
- 卸载/重新挂载等于设备屏蔽：设备表与挂载点链接一起变，对话看到的是“键不存在”；调试控制台的屏蔽走这条路径，不产生事件。

## 监听设备路径

- 新式 `listen_event` 条件可以写 `target.ref="$MEM.<设备>..."`；canonical 匹配按设备路径。
- 设备 `authorize_listener` 钩子只在宿主侧注册/更新路径上调用；`listen_event` 不调用它。设备路径监听由 Guard 裁决；base 没装 Guard，内核态不受限。
- 设备 after 事件由设备或 Core 发布；不是所有设备都有。

## 设备调试动作

`debug_actions()` 是给宿主面板的按钮（投喂输入、批准装载等），**不经指令集、不产生事件**，对话看不到也调不了。不要设计依赖它们的自动化流程；它们是操作员工具。
