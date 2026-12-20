# AVM 能力模型与权限机制

本文是 AVM 权限体系的完整说明：运行器提供了什么机制、镜像层如何用它做权限策略、以及写一个安全的镜像程序需要知道什么。

术语以 [CONTEXT.md](../CONTEXT.md) 为准，运行时机制细节见 [docs/runtime.md](runtime.md)，镜像格式见 [docs/system-image.md](system-image.md)。

## 1. 两层边界：机制在 Core，策略在镜像层

AVM 的权限不放在 Core 的硬编码规则里，分两层：

| 层 | 提供什么 | 不做什么 |
| --- | --- | --- |
| Core（机制层） | 每对话根表与地址空间、能力数据（模式/组/根/工具集/自述字段集合）、工具面裁剪、10 条指令的请求/结果来源、不可变事件分支树、输入采用位置、评分处理器与每操作唯一最终策略、总线开放策略、内核设备控制面 | 不判断"谁可以访问哪个节点"、不做节点所有权判定、不内置 ACL 语法、不预置保护策略、不强制引导顺序 |
| 镜像层（策略层） | 初始 Python 程序建立内核态安全对话；安全对话建立事件节点/最终策略/总线开放策略、在节点 `ctrl` 里放权限数据、按事件视图作 allow/reject；运行期用控制面调整组/根 | 不修改 Core 代码、不假定内置规则、不把设备读上下文当权限裁决依据 |

这条边界对应设计稿的"内核只提供可查、可拦、可分级的工具调用事件"。镜像作者写策略；Core 保证策略拿得到信息、拦得住操作。

## 2. 对话能力（caps）

每个对话有 `Conversation.caps`（[avm/capabilities.py](../avm/capabilities.py)）：

| 字段 | 含义 |
| --- | --- |
| `mode` | `kernel`：持有真实 `MEM` 根、默认全部工具；`user`：只有自己的根表，看不到 `MEM`、设备路径简写与 `$conv`/`$batch` |
| `groups` | 组标签（字符串元组），进事件载荷 `source.conversation.groups`，供 ACL 规则使用 |
| `roots` | 根表：根名 → `$MEM` 之后的真实段序列；解析引用时第一段按根表匹配；所有模式都含固定的 `whoami` 根 |
| `tools` | 工具集：本对话可调用的指令名集合 |
| `imports` | 模块导入白名单：本对话额外可 import 的模块名（宿主模块目录的子集；基线 `math`/`json`/`re` 不可裁剪、不需要声明） |
| `whoami_fields` | `$whoami` 允许披露的字段集合；缺省为固定基础字段，创建时可由程序节点收窄 |

宿主侧创建（`Core.start`、操作员对话）默认内核态全能力：`MEM` 与 `whoami` 根 + 全部 10 条工具 + 模块目录全部可授予项（目录实时，运行期注册后新建对话即包含）。检查点保存 `caps` 与 `attrs`；旧检查点的 caps 没有 `imports` 字段时按空集恢复（基线模块仍可用，不静默扩权），没有 `whoami_fields` 时按固定缺省字段集合恢复。

### 2.1 创建时委托：程序节点的 `value.caps`

程序节点（`ctrl.type="settingup"` 或 `"python"`）用**节点数据** `value.caps` 声明由它创建的对话的能力：`ctrl` 只描述类型与数据组织格式，能力是普通数据节点。

```json
{
  "kind": "dict",
  "ctrl": {"type": "settingup"},
  "value": {
    "content": {"kind": "str", "value": "..."},
    "caps": {
      "kind": "dict",
      "value": {
        "mode":      {"kind": "str",  "value": "user"},
        "groups":    {"kind": "list", "value": [{"kind": "str", "value": "worker"}]},
        "roots":     {"kind": "list", "value": [{"kind": "str", "value": "lib"}]},
        "tools":     {"kind": "list", "value": [{"kind": "str", "value": "memory_read"}]},
        "imports":   {"kind": "list", "value": [{"kind": "str", "value": "itertools"}]},
        "whoami_fields": {"kind": "list", "value": [{"kind": "str", "value": "cid"}]}
      }
    }
  }
}
```

`ctrl.caps` 不再支持：镜像装载与创建对话都会拒绝（`ImageError` / `Illegal:`）。

规则（`Core._derive_child_caps`）：

- `mode` 缺省继承父模式；用户态父对话只能创建用户态对话；亚对话（`create_sub`）不能跨模式；镜像 init 强制内核态。
- `tools` 缺省继承父工具集；显式声明必须 ⊆ 父工具集；未知指令名报错。
- `imports` 缺省继承父白名单；显式声明必须 ⊆ 父白名单；名字必须在宿主模块目录的可授予集合里（目录外的名字在创建对话时失败；基线模块名声明即报错——它们不可裁剪、也不需要声明）。
- `groups` 缺省继承父组；用户态父对话只能给子对话父已有的组（内核态父对话可以指定任意组，这是策略权限）。
- `roots` 是镜像 `security.roots` 注册表里的**名字列表**，只有内核态父对话能授予；同域创建（亚对话、用户态父建子对话）只能沿用父根表，不能新增根。
- `whoami_fields` 是 `$whoami` 的字段名列表；缺省继承父对话允许的集合，没有父对话时使用固定缺省集合（`cid`、`uid`、`identity`、`name`、`mode`、`groups`、`roots`、`tools`、`imports`）。显式声明必须是父集合的子集；未知字段名或越权字段会拒绝。空列表允许；以后新增的自述字段不自动加入缺省集合。
- `workspace` 已移除：程序声明它会报错。内核不分配工作目录，目录由软件用 `memory_make` 建、根由控制面动态加（见 3.3）。
- 没有 `caps` 的程序继承父能力（旧镜像行为不变）。

### 2.2 导入白名单

`caps.imports` 控制 Python 对话（以及 `plm.command` / `plm.function` 等执行器）能 import 哪些宿主模块：

- 可导入宇宙是宿主目录（`avm/modules.py`），不是 Python 解释器里存在的全部模块。首期：基线 `math` / `json` / `re`（不可裁剪、所有 Python 对话可用）+ 可授予 `itertools` / `functools` / `collections`。
- 模块以**视图**（`GuestModule`）出现：只暴露目录里审计过的导出名，双下划线/内省属性不可见，只读；每个 PLM 实例一份缓存，视图不跨对话共享。
- 静态（编译期）与运行期 `__import__` 双层检查：白名单外模块、相对导入、子模块导入、star import、未导出的 `from` 名字都以 `SecurityError` 拒绝。
- `$MEM.module_catalog` 是宿主挂载的只读目录设备（根摘要 + `<模块名>` JSON），回答「有什么模块、每个模块导出哪些名字」；`$MEM.caps.<cid>.imports` 给本对话的授予面。
- **运行期注册**：宿主/内核态对话写 `$MEM.module_loader`（JSON 命令：file 或已安装 module + exports 名单）即把新库加入目录；注册只影响之后创建的新对话（已有对话的 caps 不追溯），`-1` 操作员对话例外——它是完整权限、非创建时固定，注册后刷新为当前完整目录。注册描述进快照 `module_specs` 与 journal 世界效果，重启恢复；审批流程留待下一步（描述里已记 sha256）。
- 运行期不提供修改白名单的入口（与 `mode` / `tools` 一致）。事件处理器按**创建者对话**的白名单导入：登记节点/策略时把基线 ∪ `caps.imports` 抄进代码/导入快照，每次调用在全新命名空间按该快照检查。

### 2.3 模式的实际差别

- 根表：内核态含 `MEM`；用户态没有 `MEM`，因此无法命名内核设备、`$conv`/`$batch` 伪根与设备路径简写。
- 工具面：由 `tools` 决定，与模式独立（模式不硬编码工具宇宙）。普通对话是否能有 `create_cmd`/`listen_event`/`close_conversation` 由镜像授予。
- 事件配置：内核态 OS 可管理任意节点、采用位置、评分/最终策略和公共总线；普通对话只能在自己可访问的总线与范围内挂节点、绑定自己的收件采用位置，角色需父节点 `allow_roles` 允许（见 5.5/5.6）。

## 3. 地址空间：根表、根注册表、动态授予根

### 3.1 根表与显示纪律

- 引用第一段是根名（`MEM`、`work`、`lib`…），按对话根表精确匹配；未命中的根得到统一错误 `引用根不可用…`，不区分拼错与未授权。
- 根表里含 `MEM` 的对话保留旧途径（`$MEM....`、设备路径简写、`$conv`/`$batch`）。
- 根目标缺失时报"引用根无效"；链接目标缺失同样不打印真实目标。
- 所有错误响应与成功地址只写请求别名（如 `$work.list.3`），不泄露真实路径。内核转储/宿主控制台是例外（宿主特权面）。
- 事件匹配与所有权判定用 canonical 目标（跟随根别名、链接与 `LinkDevice` 透明挂载），处理器看到的目标仍是别名。

### 3.2 根注册表（镜像 `security` 段）

```json
"security": {
  "roots": {"lib": "$MEM.lib", "repo": "$MEM.AVMRepo"}
}
```

- `roots` 是可授予根的注册表；装载时校验名字规则、目标两两前缀无关、不落在内核控制面设备路径。
- `workspace_region` 已移除：出现即报 `ImageError`，内核不再分配工作空间。
- 该段在设备挂载之后安装；`roots` 目标不要求已存在（先授根后建节点合法，访问时报"根无效"）。运行期根注册表经 `$MEM.control` 的 `replace_root_registry` / `set_root` 修改。

### 3.3 动态授予根（`$MEM.control` 的 `set_conversation_roots`）

- 用户态对话创建时只有 `caps.roots` 声明的根、只读 `caps` 自述根与 Core 固定的 `whoami` 自述根，没有默认工作目录。目录由软件用 `memory_make` 建。
- 授予/撤销走 `$MEM.control` 的 `set_conversation_roots`：`roots` 是 `{"<根名>": "$MEM.<路径>", ...}`，**整体替换该对话的非 core 根表**——省略某个根即撤销，不是合并。
- Core 自述根 `caps` 与固定的 `whoami` 保留、不可覆盖；内核态对话的 `MEM` 根表不能通过控制面改写。
- 校验：根名规则、目标非空且不是 `$MEM` 根本身、不落在内核控制面设备路径（显式授予设备本身允许）、与其他存活对话根及根注册表两两前缀无关（相同目标允许共享）。`$MEM.spaces` 可按整个设备作为根目标，设备内部路径不合法。
- 成功写入记日志效果 `conversation_roots`（cid + 完整非 core 根表），随日志重放；`reboot` 丢弃对话态效果，由 init 里的软件重新授予。
- 整棵子树删除与自动回收未实现：软件自己删节点/撤根。

## 4. 工具面：三处一致裁剪

对话的 `tools` 决定三处：

1. 模型看到的工具 schema（`_build_tools(conv)`）；
2. PLM 注入的工具函数（`plm.python`/`plm.command`/`plm.machine` 的命名空间与校验）；
3. Core 实际调度（`_process_return_calls` 对未授权指令返回 `Error: 工具 <名> 未授权给本对话`）。

宿主控制台 `/api/tools` 始终是全量。旧对话（无 caps）默认全部 10 条。工具描述文本由内核配置 `avm/tool_schema.json` 提供（工具名 → 描述字符串）；代码里的 `tool_def` 保留参数结构与默认描述，配置覆盖 `function.description`，不改 `name`/`parameters`。镜像不能附加工具描述。

## 5. 事件机制：策略的抓手

### 5.1 请求与结果来源

10 个操作各有 `<op>.request` 请求根来源和成功后 `<op>.result` 结果根来源。请求事件进入事件树：节点 `bus` 原样转发，`process` 在本分支改 `values`/`flags` 或 drop；结果事件只允许 `bus`/`observe`，`observe` 可返回通知字符串列表。每个 `listen_event` 的 `apply`、`bind`、`policy` 也是 `listen_event` 请求并形成对应结果，`query` 只读不形成事件。

### 5.2 边界视图

处理器看到 `role`、`op`、`source`（UID/name/mode/groups）、`target` 描述（内存 ref 或会话 UID/name）、`facts`、`flags`、`params`；`process` 另有当前分支 `values`，评分/最终策略另有 `adopted` 和评分表。视图是独立深拷贝，不提供其他分支、其他处理器结果、canonical 真实内存路径或其他对话历史。节点和策略保存 `ctrl.type="handler"` 节点的代码与导入白名单快照；导入白名单按登记时创建者 `caps.imports` 固定，之后改内存节点不自动生效。

### 5.3 分支、采用位置与 flags

- 同一父来源下节点互不覆盖：每个节点得到父事件的独立副本。串联处理只在父子路径上发生；`order` 只定遍历/通知次序列。
- 请求原文始终保留。输入采用位置：`send_instruction.content@<uid>`（别名 `inbox`）、`memory_write.content`、`edit_metadata.value`；没有可写字段的操作有 `<op>.request` 位置承载 flags。默认绑定 `original`；绑定到同一请求树的分支后，分支未匹配/drop/错误/失权时回退原文并在 `adopted` 中标出。可访问分支由节点 `access`/祖先访问策略约束。
- flags 是可 JSON 序列化的普通数据，不是权限门，也不选择最终策略处理器或禁用评分处理器。`observe` 的 `notify_to` 固定：普通对话只能设为自身 UID，内核态可设为其他 UID；通知只在提交后的结果观察中入队。

### 5.4 唯一最终策略与独立评分

- OS 为每个操作配置评分处理器数组（`name` 唯一，可选 `handler_ref`、`params`、`scope`）和一个最终策略处理器（或 null 表示默认放行）。评分处理器匹配最终事件后各拿独立只读副本，返回 `allow`/`reject`/`reason?`；错误存为 `error`，scope 不匹配存为 `skipped`。它们不短路、互不可见。
- 最终策略处理器读取最终事件（含 flags、采用来源）和完整评分表，返回唯一的 `allow`/`reject`。内核不规定合取/析取；策略程序可以自行实现。缺失策略使用默认放行；最终策略出错/非法阻断；评分错误只是表项，不自动阻断。
- 只有内核态调用者能执行 `listen_event action=policy` 改配置。配置变更本身也走 `listen_event` 请求的当前策略，通过后只影响后续操作；结果观察使用开始时的树。

### 5.5 总线开放与接入

- 节点有 `access`（可访问人群）、`attach`（可挂下级的人群）、`allow_roles`、`child_window`（对直接子节点按所有者解析的额外范围模板）和 `can_republish`。节点 `scope` 支持 target 的 `self`/`exact`/`subtree`/`uid`/`uids`/`any` 和 source 的 `mode`/`groups`。
- 可见性和事件边按祖先链求交；子节点不能在父窗口之外收事件。改变祖先策略只影响后续求值，节点不自动删除。管理者开放公共或分组总线后，普通对话可在窗口内订阅其他成员事件；不存在统一的“用户只能监听自身事件”限制。根来源只允许内核态直接接入。
- 关闭对话或移除节点会级联移除子树并重置指向它们的采用位置；查询不可访问节点返回与不存在相同的不可用错误。

### 5.6 管理动作

`query`、`apply`（原子批）、`bind`、`policy` 四种动作见 `docs/runtime.md` 的“事件树与最终策略”。旧的 `listen/modify/cancel`、`condition`、`priority`、`tier`、`allow/replace/execute` 和 Guard 监听器方案已移除；权限策略直接由总线开放、节点角色/范围和最终策略程序表达。

## 6. 内核设备

| 类 | 设备 | 语义 |
| --- | --- | --- |
| 观测面（只读） | `$MEM.conversations`、`$MEM.scheduler`、`$MEM.memory`、`$MEM.history`、`$MEM.roots`、`$MEM.spaces` | 读运行时状态；写入返回 `Error:` |
| 控制 | `$MEM.control` | 唯一控制写入口；一条 JSON 命令、一个动作、默认拒绝 |
| 能力自述（只读） | `$MEM.caps` | 用户态经保留根 `caps` 读自己的能力摘要（含 `imports` 的基线与授予面）；自己读取时按 `whoami_fields` 过滤 |
| 自述（只读） | `$MEM.whoami` | 按读取上下文的调用者返回对话基础信息摘要；`$whoami` 根固定指向它，字段由 `whoami_fields` 决定 |
| 目录（只读） | `$MEM.module_catalog` | 宿主挂载的模块目录：基线/可授予模块、导出名；内核态直接读，用户态要授根 |
| 注册入口（命令） | `$MEM.module_loader` | 写 JSON 命令注册新模块；单一用途，不并入 `control` |
| 镜像设备 | 镜像 `devices` 段挂载的设备 | 各自定义，与内核设备分开 |

`conversations` / `roots` / `caps` / `whoami` / `control` / `module_loader` 是内核保留设备，不能作为普通根授予；镜像 `security.roots`、运行期 `set_conversation_roots` 与 `replace_root_registry` 都校验这一点。`$MEM.spaces` 是按活对话路径投影的只读空间映射，可按整个设备授予根，设备内部路径不能作为根目标。

### 6.1 `$MEM.control`

写入一个 JSON 对象，一次一个动作：

| action | 字段 | 语义 |
| --- | --- | --- |
| `set_conversation_groups` | `cid`, `groups` | 整体替换组（JSON 字符串数组） |
| `set_conversation_roots` | `cid`, `roots` | 整体替换非 core 根表；Core 自述根 `caps` 与固定的 `whoami` 保留并标 `core: true`；记 `conversation_roots` |
| `set_conversation_meta` | `cid`, `meta` | 整体替换自由元数据进 `Conversation.attrs`；记 `conversation_attrs` |
| `set_conversation_meta_key` | `cid`, `key`, `value` | 单键写入自由元数据；记 `conversation_attrs` |
| `replace_root_registry` | `roots` | 整体替换根注册表；记世界类 `root_registry` |
| `set_root` | `name`, `target` | 单条新增/替换根注册表；记世界类 `root_registry` |

规则：

- 未知 action、未知字段、缺字段、类型/范围错误 → `Illegal:`；目标不存在/已关闭 → `Error:`；被最终策略拒绝 → `Error:`。没有批量命令。
- 写入是普通 `memory_write`，最终策略可读目标 `$MEM.control`、`values.content` 命令 JSON 与评分表后拒绝或放行。设备自己做动作白名单与结构校验。
- 真相同上：改 Core 运行时对象，不写内存树；控制字段不进 `persist_to`，由日志效果/快照/内核转储保存。
- 对话动作用 `cid`；事件节点/策略通过 `listen_event` 管理，不使用独立 listener_id 控制动作。
- 只有根表含 `MEM` 的内核态对话能命名；`control` 不可授予。

旧写路径（`$MEM.conversations.<cid>.groups/roots/meta`、`$MEM.roots`）已关闭，写入返回 `Error: ... 是只读设备；写走 $MEM.control`。

`$MEM.conversations` /  `$MEM.roots` 的读形态不变（见运行时文档的字段表）；它们现在是只读观测设备。

## 7. 写一个镜像层安全程序

### 7.1 引导顺序

Core 不预置保护策略，也不强制顺序。镜像的初始程序应显式完成：

1. 建好权限数据节点（`ctrl.acl.*`、组标签、受保护节点）；
2. 建好处理器节点（`ctrl.type="handler"`）；
3. 安装总线开放策略与最终策略（内存读写、事件配置变更、对话创建/关闭、控制面写入）；
4. 再创建用户态对话、开放写入面。

顺序错误的后果是真实存在：先创建用户对话再注册保护，早期操作不受策略约束。这是镜像作者的责任。

### 7.2 ACL 数据约定

ACL 是策略层约定，Core 不认识 `acl.*`。推荐写在节点 `ctrl`（`dict[str,str]`，值为 JSON 字符串）：

```json
ctrl.acl.read  = {"allow": [{"group": "worker"}, {"cid": 3}], "deny": [{"cid": 9}]}
ctrl.acl.write = {"allow": [{"group": "worker"}], "deny": []}
```

规则项支持 `cid` 与 `group`；`deny` 与 `allow` 的取舍由处理器代码决定（推荐 deny 优先）；多个评分处理器的结果交给唯一最终策略程序决定。

### 7.3 最终策略示例

在新事件树中，访问表检查应写成某操作的最终策略处理器（或评分处理器 + 最终策略），不再返回 `allow`/`replace`：

```python
def handle(view):
    if view["source"]["mode"] == "kernel":
        return {"decision": "allow"}
    ref = (view.get("target") or {}).get("ref", "")
    acl = view["params"].get("acl") or {}
    groups = view["source"].get("groups") or []
    if ref in (acl.get("deny") or []):
        return {"decision": "reject", "reason": "ACL 拒绝读取"}
    if ref in (acl.get("allow") or []):
        return {"decision": "allow"}
    return {"decision": "reject", "reason": "ACL 默认拒绝读取"}
```

由内核态镜像程序通过 `listen_event(action="policy", op="memory_read", policy={"handler_ref": ..., "params": ...}, assessors=[...])` 安装。最终策略可以读取评分处理器表并自行决定合取、析取或忽略；节点 flags 只能作为数据，不能跳过它。

### 7.4 自保护清单

- 总线开放策略：节点 `access`/`attach`/`allow_roles`/`child_window`/`can_republish` 限制谁能在哪条来源下挂何种角色、看见哪些事件；节点所有者与内核态 OS 管理。
- 最终策略：`listen_event action=policy` 只有内核态可写；当前策略决定这次配置修改是否提交，修改只影响后续事件。
- 处理器代码：节点和策略保存代码/导入快照，改内存节点不会自动更新已登记配置。
- 数据有效性：修改 `memory_write.content`、`edit_metadata.value`、`send_instruction.content` 的节点只在采用位置绑定后生效；原分支保留，权威限制放在访问/采用可选来源或最终策略上。
- 权限数据：`ctrl.acl.*` 等策略数据应通过控制面/节点策略保护，别让普通分支改写；flags 不是权限依据。
- 控制面：只有内核态对话能命名 `$MEM.control`；写入是普通 `memory_write`，可由最终策略检查目标和内容。

### 7.5 错误契约

| 前缀 | 含义 | 来源 |
| --- | --- | --- |
| `Error:` | 可判定失败或最终策略拒绝 | 指令校验、采用失败、最终策略拒绝/失败 |
| `Illegal:` | 语法/契约违规或权限不合法 | 指令边界、节点/策略配置管理、控制面 |
| `Interrupted:` | 旧监听器动作的拒绝前缀，已随旧事件系统移除 | — |

分支 `process` 出错只丢弃该分支并允许采用位置回退原文；评分处理器出错记为 `error` 评分项；最终策略出错或返回非法时操作不提交、不发结果事件。`observe` 出错只丢弃该节点的通知。

## 8. 当前边界（未实现）

- `mode` / `tools` / `imports` / `whoami_fields` 运行期写入（控制面只读，`whoami_fields` 只在创建时确定）。
- 节点级内存访问权限（密码、访问回调等）未实现；设备 `authorize_access` 不做。
- 任意多输入值图、异步策略处理器/待决请求、逐节点私有状态、事件持久化与重放、定时器未实现。
- 事件树关闭级联、采用绑定和最终策略配置已持久化；旧监听器配置不迁移。
- 安全对话的自动初始化/监督（Core 不预置；镜像作者负责）。
- 多对话共享 ACL 数据的统一格式（当前是约定，不是 Core 校验的 schema）。

## 9. 参考

- [docs/runtime.md](runtime.md)：事件模型、设备、调度、检查点。
- [docs/system-image.md](system-image.md)：镜像 `security` 段与程序节点格式。
- [CONTEXT.md](../CONTEXT.md)：术语。
- 设计稿（开发记录，仓库内不跟踪）：`docs/private/Agents/implemented/design-permission-system-2026-10-27.md`、`docs/private/Agents/implemented/design-event-layer-permission-2026-10-28.md`。
- 计划与报告：`docs/private/Agents/implemented/plan-permission-phase{1,2,3,4}-*.md`、`report-permission-phase{1,2,3,4}-*.md`。

## 讨论区

- **原 Guard / 条件监听方案**：已由不可变事件树、独立评分处理器、每事件唯一最终策略和总线开放策略替代；旧 `listen_event listen/modify/cancel`、`condition`、`priority`、`tier`、`allow/replace` 不再提供。
- **设备事件钩子**：旧 `emit_device_event` 与设备 `after_event` 尚未迁入新事件层；当前由操作根和结果来源统一产生请求/结果事件。
