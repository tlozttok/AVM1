# 内存

内存是一棵全局键值树，根是 `$MEM`。节点只有五种形态：str、dict、list、link、device。设备不是数据节点，它挂在树里的某个路径上，读写由设备解释。

## 五种节点

| 形态 | 读到的表示 | 有 meta? | 有 ctrl? | 说明 |
|---|---|---|---|---|
| str | 原文 | 否 | 是 | 叶子。内容就是字符串本身；ctrl 存 `type` 等控制数据 |
| dict | `dict[keys=['a', 'b'],metadata='描述']` | 是 | 是 | 只列键与描述，不展开子节点 |
| list | `list[len=2,elem=str,metadata=None]` | 是 | 是 | `elem` 是元素类型；混合列表给 `mixed(...)` |
| link | 跟随目标后返回目标的表示 | 链接自身有 | 链接自身有 | 地址别名。读取时进入目标；设备挂载点也是 link |
| device | 设备自述 | — | — | 子路径语法由设备定义 |

补充：

- 没有“普通 dict/list”——内存里只有 `MetaDict` / `MetaList`。读到 `dict[keys=...]` 就是容器。
- `metadata=None` 表示没有描述；`metadata='...'` 里的引号是 Python repr，内容可能带转义。
- 空列表的 `elem` 默认是 `str`（因为 `memory_write` 追加的默认类型是 str）；非空同类列表给类型名；混合列表给 `mixed(dict,str)` 之类。混合列表不能追加（同类规则没有唯一依据）。
- 列表元素用非负数字下标读：`$MEM.a.0`。读侧拒绝所有负下标，包括 `-1`。
- **str 没有 meta。** 你只能在父容器上写描述；str 自身只有 ctrl。镜像里给 str 写 `meta` 会直接报 `ImageError`。

## 描述（meta）与控制数据（ctrl）

每个容器有两份元数据，用途完全不同：

| 名字 | 写给谁 | 怎么读写 | 形态 |
|---|---|---|---|
| 描述 `meta` / `metadata` | 给 LLM 快速扫描：这个节点是什么 | `memory_write` 对容器写入即改描述 | 字符串 |
| 控制数据 `ctrl` | 给 Core 与内核态程序：这个节点怎么用 | `edit_metadata` 读写 | `dict[str,str]` |

`ctrl.type` 的约定：

| `ctrl.type` | 节点用途 | 必需的数据字段 |
|---|---|---|
| `para` | 模型调用参数 | `model`（LLM 模型名或 PLM 注册名） |
| `settingup` | LLM 程序（提示词） | `content`（字符串） |
| `python` | Python 程序（PLM） | `content`（字符串） |
| `handler` | 事件处理器（`process`/`observe`/最终处理器） | `content`（代码，定义 `handle(view)`） |

`edit_metadata` 只编辑取值，不做语义校验：你可以把 `type` 设成任意字符串，直到某个消费者（`create_cmd`、`listen_event`）才拒绝。`ctrl` 不是可寻址子树，不能 `memory_read $MEM.x.ctrl`；用 `edit_metadata type=get` 读。

**写入规则容易记混，记住这三句：**

1. 对 str 写 → 换内容，保留它的 ctrl。
2. 对 dict/list 写 → 改它的描述，不是加键、不是替换。
3. 对列表 `.-1` 写 → 追加一个 str。

## 地址语法

引用以 `$` 开头，按点号分段：

```text
$MEM                      根
$MEM.sys                  根下的 sys 节点
$MEM.sys.para.python      更深一层
$work.lib.greeting        用户态：根名 work 被授予时才存在
```

规则与边界：

- 必须以 `$` 开头；不以 `$` 开头不是内存引用，`Illegal: ref 必须是 $ 开头的内存引用`。
- 不能有空段（`$MEM..x`）；最多 64 段。
- 第一段是根名，按当前对话的根表精确匹配。内核态有 `MEM`；用户态只有被授予的根与只读 `caps`；两种模式都含固定的 `whoami`。
- 用户态根名不在根表：统一 `Error: 引用根不可用：'x'（本对话根表不含该根）`，拼错与未授权同一句。
- 内核态保留 `MEM` 根、固定的 `whoami` 根与已挂载设备路径简写；前缀既不在根表也不是已挂载设备：`Illegal: 无法识别的引用前缀：'x'（引用 $x…）；只允许已声明的根或已挂载设备路径`。
- 根名存在但目标路径缺失：`Error: 引用根无效：'x'（目标不存在）`。
- 键名不能含点号（点号是分隔符）；带点的键建得出来也读不回来，`memory_make` 直接拒绝。
- 根名是保留命名空间：`MEM` / `caps` / `whoami` 等保留名不能被新根占用。
- 设备子路径用命名子键，不用数字下标（数字下标只用于列表式设备的内容读取，非负）。设备没有 `-1` 语义。

## 根与能力

- **内核态**根表固定含 `MEM`，因此能命名整棵树与设备。
- **用户态**根表来自创建时的 `value.caps.roots`（根注册表里的名字）、Core 绑定的只读 `caps` 根与固定的 `whoami` 根。用户态没有默认工作目录：目录由软件 `memory_make` 建，根由 `$MEM.control` 的 `set_conversation_roots` 动态授予。
- **所有对话**另有 Core 固定的 `whoami` 自述根，不能由程序声明或动态授予改名；`whoami` 根由创建时设定的 `whoami_fields` 决定可读字段。
- 根注册表在镜像 `security.roots` 声明，运行期可经 `$MEM.control` 的 `replace_root_registry` / `set_root` 改。注册表内目标必须两两前缀无关（相同也算冲突）；不同对话的根表可以共享同一目标。目标不能指向内核保留设备。
- 授予根是**整体替换**该对话的非 core 根表：省略某个根就是撤销，不是合并。`caps` 与 `whoami` 自述根由 Core 保留，不可覆盖。

对话读自己的基础信息（字段取决于创建时的 `whoami_fields`）：

```text
$whoami                → JSON：identity / name / mode / groups / roots / tools / imports / event_scopes
$whoami.identity       → 自己的规范空间路径
$whoami.roots          → {"lib": {"core": false}, "caps": {"core": true}, ...}
```

摘要中没有内部标识字段。`roots` 只给根名与是否 Core 保留根，不给真实目标路径；`imports` 为 `{"base": [...], "granted": [...]}`。用户态对话还保留只读 `$caps` 根绑定到自己；`$caps` 与 `$whoami` 使用同一字段集合与过滤。

## 链接与挂载

**链接节点（link）** 是地址别名。寻址遇到它就进入 `target` 指向的地址：

- `target` 以 `$` 开头 → 内存树地址（只支持 `$MEM...`）。
- 否则 → 设备唯一标识符；被指向的设备登记在设备表里。
- 读、写、`memory_make`、`edit_metadata` 都进入目标；`memory_delete` 的中间段进入目标，**最终段不进入**（删的是链接节点本身）。
- 目标被删除后链接节点保留，访问时报 `Error: 链接无效：…（目标不存在）`；指向未登记设备的链接同样按链接无效处理。
- 成环报 `Error: 链接成环: …`，错误只含链接路径链，不暴露真实目标。
- 所有错误只含你请求的路径，不暴露链接背后的真实路径。
- **运行期没有创建链接的指令**；链接只由镜像 `mem` 段、设备挂载、宿主调试原语创建。运行期能删的只有指向 `$MEM` 树节点的链接；设备挂载点与指向设备的链接不能删。

**设备挂载点**在树里就是一个 link（`target` 是设备标识符）。因此：

- 读 `$MEM` 根会看到设备名；读 `$MEM.<设备名>` 得到设备自述。
- 设备挂载点不能 `memory_delete`；由宿主/OS `unmount`。
- 不能在设备路径下 `memory_make` 新键（`Error: 不支持在设备路径下创建新键`）。
- 在挂载点上 `memory_make` 同名键：`Error: 地址已存在…memory_make 只创建新地址，不覆盖`。
- 在挂载点上 `memory_write`：内核把值交给设备的 `set_value`；设备不接受就 `Error: 设备 … 不支持直接写入`。这不会造成内核恐慌。
- 运行期挂载/卸载是纯内存操作，不发事件。

## 读（memory_read）

```text
memory_read {ref: "$MEM"}
→ dict[keys=['sys', 'conversations', 'control', ...],metadata=None]

memory_read {ref: "$MEM.sys.para.python"}
→ dict[keys=['model'],metadata='模型调用参数']

memory_read {ref: "$MEM.sys.para.python.model"}
→ plm.python
```

- 读容器只给键与描述；要读子节点就继续往下读。
- 读设备根给设备自述；读设备子路径可能触发动作（例如 `$MEM.inputs.next` 会阻塞等一行输入）。
- 读 `$MEM.memory` 是内存树摘要（顶层键与节点统计），不是全树。
- 读一个不是字符串的值会得到 `Error: … 的值是 <类型>，不能作为工具响应`。

## 建（memory_make）

在父容器里创建新节点。`ref` 是父路径，`key` 是单段键名，`mem_type` 是 `str` / `dict` / `list`。

```text
memory_make {ref: "$MEM", key: "home", mem_type: "dict"}
→ Success created dict at $MEM.home, key='home'

memory_make {ref: "$MEM.home", key: "notes", mem_type: "list"}
→ Success created list at $MEM.home.notes, key='notes'
```

关键规则：

- **只创建、不覆盖。** 键已存在（包括设备挂载点）→ `Error: 地址已存在：…——memory_make 只创建新地址，不覆盖`。
- **`ref` 会自动补建中间路径。** 缺失的名字段按“下一段是不是 `-1`”推断：是 `-1` 建 list，否则建 dict。链上任何一步失败都不留半成品。
- **`-1` 段**表示在列表末尾追加一个 dict 并继续。例：`memory_make(ref="$MEM.a.-1", key="b")` 在 `a` 是 dict 列表时追加一个 dict 再建 `b`，响应报 `$MEM.a.3.b`。
- **列表的 `key` 只能是 `-1`**（追加）；追加的元素必须与已有元素同类型。
- 父是 str → `Error: 不能在字符串类型的路径下创建新键`。
- 设备路径 → `Error: 不支持在设备路径下创建新键`。
- 设备名/键名带点 → `Illegal`。
- 成功响应的地址才是最终地址；`-1` 已换成真实下标。**不要自己拼地址**，用返回值。

新节点的初始值：str 是空串，dict/list 是空容器。`ctrl.type` 不在这里设，用 `edit_metadata`。

## 写（memory_write）

只改已存在的地址，不建节点、不建中间路径。

```text
memory_write {ref: "$MEM.home.notes", content: "第一行"}
→ Success set: $MEM.home.notes

memory_write {ref: "$MEM.home.notes.-1", content: "第二行"}
→ Success appended str at $MEM.home.notes.1
```

规则：

| 目标 | 写入含义 |
|---|---|
| str | 替换内容；保留原 ctrl |
| dict | 改这个 dict 的描述（meta），不是加键 |
| list | 改这个 list 的描述，不是追加 |
| list 的 `.-1` | 追加一个 str；返回 `Success appended str at <真实地址>` |
| 列表里的 str 元素 | 替换该元素内容，保留 ctrl |
| 列表里的 dict 元素 | 改该元素的描述（不是替换成字符串） |
| 设备 | 交给设备解释；命名子键决定动作 |
| `$MEM` 根本身 | 改根的描述（边界用法，通常不要用） |

失败：

- 中间段或末段不存在：`Error: 路径不存在：…——memory_write 不建节点，先用 memory_make 创建`，或 `Error: 键 'x' 不存在：…`。
- 字典上 `-1`：`Illegal: 字典里不能用 -1（-1 只表示列表追加位置）`。
- 列表元素类型不一致：`Error: 同类节点必须与已有元素同类型：…`。
- 设备不接受：`Error: 设备 … 不支持直接写入`。

## 删（memory_delete）

只删 str 叶子、空容器、指向 `$MEM` 树节点的链接。

```text
memory_delete {ref: "$MEM.home.notes.1"}
→ Success deleted str at $MEM.home.notes.1
```

- 删列表元素后，后面的下标前移。
- 根名本身、设备挂载点、指向设备的链接、设备空间路径、非空容器 → `Illegal` 或 `Error`。
- 中间段跟随链接；最终段不跟随（删的是链接节点）。
- **整棵子树删除不存在。** 要清空目录只能从叶子往上逐个删；或者换一个新建的容器。
- 删除内存节点不会移除针对该路径配置的事件节点：事件节点的 `scope` 按引用字符串匹配，目标删除后节点保留；路径重建后同一 `scope` 可能重新匹配。事件节点由 `listen_event` 管理。

## 改 ctrl（edit_metadata）

```text
edit_metadata {ref: "$MEM.sys.programs.foo", type: "set", key: "type", value: "python"}
→ ctrl.type = 'python' 已写入

edit_metadata {ref: "$MEM.sys.programs.foo", type: "get"}
→ {"type": "python"}

edit_metadata {ref: "$MEM.sys.programs.foo", type: "get", key: "type"}
→ python

edit_metadata {ref: "$MEM.sys.programs.foo", type: "del", key: "type"}
→ ctrl.type 已删除
```

- `type=get` 无 key：整个 ctrl 的 JSON；空 ctrl 返回 `{}`。
- `type=get` 有 key 但不存在：`Error: ctrl 中没有键 x`。
- `type=set`：`key` 必须非空；`value` 可以空串但必须给；ctrl 不存在则创建。
- `type=del`：key 必须存在。
- 目标必须是带 ctrl 的节点（dict/list/str）；设备与伪地址 → `Error: … 不是带控制数据的节点`。
- 不校验语义：把 `type` 设错、把 para 的 `model` 设成不存在的名字，写入都会成功；第一次被消费者使用才报错。

## 常见错误与处理

| 返回 | 原因 | 处理 |
|---|---|---|
| `Error: 引用根不可用：'x'（本对话根表不含该根）` | 根名拼错或未授予 | 读 `$whoami.roots` 或 `$MEM.caps.<路径>.roots`；向有权限的对话申请授予 |
| `Error: 引用根无效：'x'（目标不存在）` | 根注册了但目标路径没建 | 先建目标，或修根注册表 |
| `Error: 键 'x' 不存在：$MEM.a（可用 memory_make 创建）` | 读不存在的子键 | 先 `memory_make` |
| `Error: 路径不存在：…memory_write 不建节点` | 写不存在的末段/中间段 | 先 `memory_make` |
| `Error: 非空容器不能删除：…` | 容器还有子节点 | 从叶子往上删；整树删除不存在 |
| `Illegal: 字典里不能用 -1` | 在 dict 上用追加语法 | 列表才用 `-1` |
| `Illegal: 负下标不支持` | 读/写/删用了 `-1` 或更小 | 读长度后读 `N-1`；追加只能写 `.-1` |
| `Error: 链接无效：…（目标不存在）` | 链接目标被删/设备未登记 | 重建目标或忽略该链接 |
| `Error: 链接成环: …` | 链接互相指向 | 不要跟随；报告维护者 |
| `Error: 地址已存在：…memory_make 只创建新地址，不覆盖` | 键已存在（含设备挂载点） | 换名字，或 `memory_write`/`edit_metadata` 改已有节点 |
| `Error: 不支持在设备路径下创建新键` | 在设备空间 `memory_make` | 设备内容由设备自己管理 |
| `Error: 设备 … 不支持直接写入` | 设备没有 `set_value` | 读设备自述，按设备语法写命名子键 |

## 一个完整的例子

```text
# 建目录
memory_make {ref: "$MEM", key: "work", mem_type: "dict"}
→ Success created dict at $MEM.work, key='work'

memory_make {ref: "$MEM.work", key: "tasks", mem_type: "list"}
→ Success created list at $MEM.work.tasks, key='tasks'

# 追加两条任务
memory_write {ref: "$MEM.work.tasks.-1", content: "读手册"}
→ Success appended str at $MEM.work.tasks.0

memory_write {ref: "$MEM.work.tasks.-1", content: "写报告"}
→ Success appended str at $MEM.work.tasks.1

# 读列表与元素
memory_read {ref: "$MEM.work.tasks"}
→ list[len=2,elem=str,metadata=None]
memory_read {ref: "$MEM.work.tasks.1"}
→ 写报告

# 写描述、写 ctrl
memory_write {ref: "$MEM.work", content: "本对话的工作区"}
→ Success set: $MEM.work
edit_metadata {ref: "$MEM.work", type: "set", key: "stage", value: "draft"}
→ ctrl.stage = 'draft' 已写入

# 删除
memory_delete {ref: "$MEM.work.tasks.1"}
→ Success deleted str at $MEM.work.tasks.1
```

## 关于“原子性”

单条指令要么完成、要么报错，不会留下半条指令的中间状态。但**多条指令之间没有事务**：你 `memory_make` 了父节点、随后写内容失败，父节点会留下。需要“全有或全无”时，先写到一个临时路径，全部成功后再改引用/换目录；或者用 `plm.command` 程序把步骤包起来，在程序里处理失败。

`memory_make` 的**路径补建与最终创建也不是事务**：`ref` 上补建的中间节点在最终一步失败时可能已经留下。例如 `memory_make(ref="$MEM.a.b", key="-1")` 会在报 `Illegal: 字典里不能用 -1` 之前先把 `a`、`b` 建出来。重要的目录先建父、再建子，或先确认参数再调用。
