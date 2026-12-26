# 设备

设备是挂在内存路径上的宿主对象。它不是数据节点：读 `$MEM.<设备>` 得到设备自述，读子路径由设备解释，写子路径可能触发动作。设备挂载点在树里是链接节点。

## 设备接口

设备由宿主代码实现（`MemoryDevice` 子类），对对话呈现这些面：

| 面 | 行为 |
|---|---|
| 读设备本身 | `to_llm_string()`：设备说明书（做什么、动作语法、例子） |
| 读子路径 | `resolve_path(path)`：设备自己定义语法；可能触发动作（阻塞、读文件、查询） |
| 带调用者读取 | `resolve_path_with_context(path, context)`：`context` 提供调用者内部标识与 `for_llm`（是否面向对话工具投影）；基类默认委托 `resolve_path`，空路径返回设备自身 |
| 写设备本身 | `set_value(value)`：设备自己解释；不支持则报错 |
| 写子路径 | 旧协议按 `__getitem__`/`__setitem__`；覆盖 `write_path(path, value, context)` 时一次交出相对设备根的完整剩余路径（空列表写根），覆盖后不再走旧入口，入口报错也不回退 |
| 事件授权钩子 | 旧设备钩子保留兼容；当前事件树的节点权限与访问窗口在事件层裁决，不调用设备 `authorize_listener`，也不发逐事件设备钩子 |

约定：

- **设备自述是接口的一部分。** 第一次接触设备先读设备根；缺参数的读取通常返回该动作用法，而不是报错。参数写错仍报错。
- **子路径按名称访问**（`next`、`out`、`read`、`request`…）；数字下标只用于列表式设备的内容读取（非负）。设备没有 `-1` 语义。
- 设备可以读宿主文件/环境（它是宿主代码），但对话只能通过设备暴露的语法访问。
- 设备挂载/卸载是纯内存操作，不发事件；设备内部状态不自动持久化（除非设备自己写 `$MEM` 或宿主机制）。
- 设备路径的事件目标仍然是内存操作的引用路径（例如 `memory_read` 的 `ref="$MEM.dev..."` 形成 `{"kind":"memory","ref":"$MEM.dev...","node_type":"device","status":"device","exists":null,...}`）；事件节点按引用字符串的 `scope.target` 匹配，不需要设备额外动作。解包事件载荷不调用设备方法，设备剩余段的存在性与内容由设备自己的操作解释。

## 内核设备

这些设备由 Core 在每个核里挂载，路径固定：

| 路径 | 类型 | 用途 |
|---|---|---|
| `$MEM.conversations` | 只读 | 对话列表（按状态）、单对话详情、上下文、消息、批次、最近回合事件 |
| `$MEM.spaces` | 只读 | 空间投影：空间目录与成员摘要 |
| `$MEM.scheduler` | 只读 | active/ready/dormant 路径、预算、关机预算 |
| `$MEM.memory` | 只读 | 内存树摘要（顶层键 + 节点统计） |
| `$MEM.history` | 只读 | 本代际按空间路径查询结束/删除对话的历史（日志为权威） |
| `$MEM.roots` | 只读 | 根注册表（名字 → `$MEM` 路径） |
| `$MEM.caps` | 只读 | 能力自述；按空间路径查询，按调用者字段过滤 |
| `$MEM.whoami` | 只读 | 按读取上下文的调用者返回自己的基础信息；`$whoami` 根固定指向它 |
| `$MEM.module_catalog` | 只读 | 宿主模块目录（模块名、导出名） |
| `$MEM.module_loader` | 命令 | 运行期注册模块 |
| `$MEM.control` | 命令 | 唯一控制写入口 |

`conversations` / `roots` / `caps` / `control` / `module_loader` / `whoami` 是**内核保留设备**：镜像 `security.roots`、运行期授予根、程序 `caps.roots` 都不能指向它们；它们也不可作为普通根授予。`$MEM.spaces` 可以按整个设备授予根，但设备内部路径不能作为根目标，且它只读。

### `$MEM.conversations`

```text
$MEM.conversations
  对话列表（按状态分组；成员用规范空间路径表示）
  每行：path=… name=… para=… python=… mode=… groups=…
  隐藏的宿主对话不在列表里；关闭的对话不在列表里

$MEM.conversations.<路径>
  JSON 摘要：path / identity / name / mode / groups / roots / tools / event_scopes /
             python / is_sub / para / state / messages(条数) / meta

$MEM.conversations.<路径>.<字段>
  identity（或 path）/ name / groups / roots / meta / mode / tools /
  event_scopes / context / messages / batch / last_turn
$MEM.conversations.<路径>.meta.<键>
$MEM.conversations.<路径>.last_turn.events
```

- `.messages` 是已进入历史的 transcript，不含未消费批次。
- `.batch` 是未消费批次：`{"user_contents": [...], "tool_responses": [{"content","tool_call_id"}]}`。
- `.context` 是消息量、字符数、工具消息数、最近 API 失败分类、上下文上限。
- `.last_turn.events` 只保存最近一次已提交回合，最多 50 条、字段截到 200 字符；不进快照/日志，重启后为空。
- `.roots` 给根名与目标/是否 core；`.tools` 给排序后的工具名数组；`.event_scopes` 给排序后的范围数组。
- 写入返回 `Error: $MEM.conversations 是只读设备；写走 $MEM.control`。

### `$MEM.spaces`

只读空间投影设备，写法同其他设备空间：

```text
$MEM.spaces                        根空间目录（JSON：kind=space, name=null, spaces=[...], members=[...]）
$MEM.spaces.<空间路径>             该空间目录
$MEM.spaces.<成员路径>             成员摘要（JSON：kind=member + 摘要）
```

- 空间目录字段：`kind="space"`、`name`（根空间为 `null`，否则当前段名）、`spaces`（子空间名列表）、`members`（直接成员摘要列表）。
- 成员摘要：`member`（局部名）、`path`（规范空间路径）、`name`、`state`、`para_ref`、`is_python`、`mode`、`groups`。不含内部标识。
- 空间随活对话路径投影出现/消失；隐藏成员不出现在投影中但占用名字；非根空间只在有成员或后代时存在；读不存在路径报 `Error:`。
- 写入一律 `Error: $MEM.spaces 是只读设备…`。

### `$MEM.scheduler`

```text
$MEM.scheduler
active=<路径 或 null>
ready=[...] (集合，按路径排序，顺序无意义)
dormant=[...] (集合，按路径排序，顺序无意义)
instruction_budget=<上限> (当前链计数=<n>)
shutdown_budget=<余量>
```

单字段可读 `active` / `ready` / `dormant` / `budget` / `shutdown_budget`。`budget` 返回 `计数/上限`。隐藏对话不出现。

### `$MEM.memory`

只读摘要：`内存树: 顶层键=[...] 节点统计={'dict':n,'list':n,'str':n,'link':n}`。要读具体路径用 `memory_read`。

### `$MEM.history`

```text
$MEM.history                          本代际记录数、最近路径、读法
$MEM.history.recent                   最近结束/删除的路径（JSON 数组，最多 20）
$MEM.history.by_path.<路径>            摘要（JSON：path/name/parent/para_ref/is_python/mode/created_seq/closed_seq/end/message_count）
$MEM.history.by_path.<路径>.messages  完整消息 JSON
```

没有挂日志（镜像没有 `journal_to`）时读根得到“未挂载日志”；已结束对话的路径不再出现在 `$MEM.conversations` 里。

### `$MEM.roots` / `$MEM.caps` / `$MEM.whoami`

```text
$MEM.roots                      # JSON：{"lib": "$MEM.lib", ...}
$MEM.roots.<根名>                # 目标引用字符串
```

根注册表操作由 `$MEM.control` 管；`$MEM.roots` 只读。

`$MEM.caps` 与 `$MEM.whoami` 按路径/调用者读取自己的摘要：

```text
$MEM.caps                        # 可用路径列表
$MEM.caps.<路径>                  # 能力摘要 JSON
$MEM.caps.<路径>.<字段>
$whoami                           # 当前调用者自己的摘要 JSON
$whoami.<字段>
```

- 摘要字段固定为 `identity`（规范空间路径）、`name`、`mode`、`groups`、`roots`、`tools`、`imports`、`event_scopes`。**没有**内部标识字段。
- `roots` 是 `{根名: {"core": true|false}}`：只给根名与是否 Core 保留根（`caps`、`whoami`），普通授予根为 `false`，不给真实目标路径。
- `imports` 是 `{"base": ["math","json","re"], "granted": [...]}`：基线模块与授予模块名单。
- `$whoami` 永远按读取上下文的调用者回答，能读的字段由该对话的 `whoami_fields` 裁剪；没有可读上下文的直接读取会报错。`$MEM.caps.<路径>` 由内核态查询任意可见对话；普通对话查询自己时按同样的 `whoami_fields` 过滤。
- 用户态对话创建时还绑定只读 `$caps` 自述根到自己的路径；`$caps`、`$caps.<字段>` 与 `$whoami` 使用同一字段集合与过滤。`$caps.<根名>` 只在该根名被授予且当前模式允许时返回 `$<根名>`（这是旧根名前缀兼容），不暴露目标路径。
- `$MEM.whoami` 设备本身只读，写入返回 `Error:`。

### `$MEM.control`

唯一控制写入口。写入一个 JSON 对象，一次一个动作；对话目标参数是**规范空间路径 `path`**：

```text
memory_write {ref: "$MEM.control", content: "{\"action\": \"set_conversation_groups\", \"path\": \"worker\", \"groups\": [\"worker\"]}"}
```

| action | 字段 | 语义 | 日志效果 |
|---|---|---|---|
| `set_conversation_groups` | `path`, `groups` | 整体替换组（JSON 字符串数组，去空白去重） | `conversation_groups` |
| `set_conversation_roots` | `path`, `roots` | 整体替换非 core 根表（`{根名: "$MEM..."}`）；Core 的 `caps` 与 `whoami` 保留 | `conversation_roots` |
| `set_conversation_meta` | `path`, `meta` | 整体替换自由元数据（字符串→字符串） | `conversation_attrs` |
| `set_conversation_meta_key` | `path`, `key`, `value` | 单键写自由元数据（value 必须是字符串） | `conversation_attrs` |
| `replace_root_registry` | `roots` | 整体替换根注册表 | `root_registry`（世界效果） |
| `set_root` | `name`, `target` | 单条新增/替换根注册表 | `root_registry`（世界效果） |

- 未知 action、未知字段、缺字段、类型/范围错 → `Illegal:`；目标对话不存在/已关闭 → `Error:`；被 `memory_write` 请求最终处理器拒绝 → `Error: 最终处理器拒绝...`。
- 一次一条，没有批量。
- 内核态对话的 `MEM` 根表固定，不能通过 `set_conversation_roots` 改写（返回 `Illegal:`）；只能对用户态对话授予/撤销根。
- 根注册表与授予校验：根名规则、目标非空且不是 `$MEM` 根本身、不落在内核保留设备路径、目标两两前缀无关（不同对话共享同一目标路径允许，新根与已有根/存活对话根不能互为前缀）。
- 真相在 Core 运行时对象，不在内存树；读对应只读设备得到实时值。
- 旧字段写路径（直接写 `$MEM.conversations.<路径>.groups/roots/meta`、`$MEM.roots`）已关闭，返回 `Error: … 是只读设备；写走 $MEM.control`。

### `$MEM.module_catalog` / `$MEM.module_loader`

`$MEM.module_catalog` 只读列出宿主模块目录：

```text
$MEM.module_catalog               摘要（基线模块、可授予名单、读法）
$MEM.module_catalog.<模块名>       JSON：name / kind(base|grantable) / note / exports(列表)
$MEM.module_catalog.<模块名>.exports
```

`$MEM.module_loader` 写入 JSON 命令注册宿主模块：

```json
{"action": "register", "name": "mylib", "file": "lib/mylib.py", "exports": ["foo", "Bar"], "note": "可选"}
{"action": "register", "name": "stats", "module": "statistics", "exports": ["mean"]}
```

- `file` 相对镜像目录；`module` 是宿主已安装模块名；`exports` 必须显式列出且非空。注册时在宿主进程 import（信任边界目前是能写 `$MEM` 的内核态对话）。
- 注册只影响之后创建的新对话；已有对话不追溯；隐藏的操作员对话是完整权限，按当前目录刷新。
- 注册描述进快照 `module_specs` 与日志世界效果 `module_register`；重启恢复时重新加载宿主文件/模块，文件缺失按恢复失败。同描述重复注册幂等。

## base 的设备

### `$MEM.device_loader`

```text
读 $MEM.device_loader                    说明书 + 申请摘要
读 $MEM.device_loader.request            申请列表：名字/状态/短哈希
读 $MEM.device_loader.request.<名字>     申请详情
写 $MEM.device_loader.request.<名字>     提交申请：{"file","class","args"[,"id"]}；只算哈希，不挂载
写 $MEM.device_loader.resume.<名字>      面板批准后完成挂载（值忽略）
```

- 根地址、`.request`、`.resume` 不接受写入；审批值（`approved_sha256` / `approved_at` / `approved_via`）由控制台设备动作在批准时生成，申请方不能提供。
- 设备名是单段挂载名，不能含点、不能以 `$` 开头；挂载名不能已被设备/内存节点占用。
- 流程：申请（pending）→ 操作员在面板批准（approved，仍不挂载）→ 写 `resume` 完成挂载。批准后文件变化会使批准作废；`resume` 前重算哈希，不符则失败并要求重新申请。
- 申请与批准状态不持久化：重启后重新申请、重新批准；已挂载设备从 `device_mount` 记录重放。
- 文件路径相对镜像目录（设备 `_base()`），也可绝对路径；设备类必须继承 `MemoryDevice`。

### `$MEM.AVMRepo`

只读仓库设备，暴露 git 跟踪文件。base 的 init 冷启动安装一个 `memory_read` 最终处理器（节点 `$MEM.sys.handlers.avmrepo_policy`）：**只允许规范空间路径为 `maintainer` 的对话读它**。其他路径（即使显示名也叫 maintainer）得到 `Error: 最终处理器拒绝：AVMRepo 只允许 maintainer 访问`。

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

输入设备只读；写入报 `MemoryTypeError`。终端宿主从终端读；console 宿主从面板队列读。行首 `/save` 在终端模式是宿主调试命令，对话看不到。

### `$MEM.outputs`

```text
写 $MEM.outputs.out     追加一行输出并打印到屏幕
读 $MEM.outputs         行数/最近内容 + 用法
读 $MEM.outputs.<n>     读历史行（非负）
```

不能改已有行；`set_value` 接受字符串（追加）或列表（整体替换，宿主用）。

### `$MEM.manual`

本手册设备。读根得到索引；读 `$MEM.manual.<章节>` 得到整章；读 `$MEM.manual.find."<词>"` 搜索（可加页码）。只读；章节列表见根读。它随 base 镜像发布，内容描述内核与 base。

## 设备自述怎么用

```text
memory_read {ref: "$MEM.device_loader"}
→ device_loader：设备装载入口（申请 / 面板批准 / 挂载）
    写 $MEM.device_loader.request.<名字>   提交申请：{"file","class","args"[,"id"]}；不挂载
    ...
```

- 读设备根先看“支持什么动作、参数怎么写、一个例子”。
- 读一个动作名（不带参数）通常给该动作用法；参数写错仍报错。
- 设备子路径里出现数字时，先确认它是“列表内容下标”还是“动作参数”；不确定就读设备根。

## 运行期装载与恢复

- 哈希校验只有一条路径：`avm/image.py` 的 `mount_device_entry`。文件型设备在 import 前重算 sha256；请求带 `approved_sha256` 时必须相等，否则必须与来源表 `sha256` 相等；不相等拒绝装载。
- 镜像装载、运行期装载、日志重放、快照恢复共用这条路径。
- 运行期装卸是纯内存操作，不发事件；可以在指令执行中途安全调用。
- 重启恢复依赖设备文件仍在原路径与哈希一致；文件缺失/变化 → 恢复失败（`SnapshotError`），不会静默跳过。
- 卸载/重新挂载等于设备屏蔽：设备表与挂载点链接一起变，对话看到的是“键不存在”；控制台屏蔽走这条路径，不产生事件。

## 设备调试动作

`debug_actions()` 是给宿主面板的按钮（投喂输入、批准装载等），**不经指令集、不产生事件**，对话看不到也调不了。不要设计依赖它们的自动化流程；它们是操作员工具。
