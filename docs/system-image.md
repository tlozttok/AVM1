# AVM 系统镜像规范（System Image Specification）

**一句话**: 一个 JSON 文件 + 若干设备 Python 文件 = 一个标准 AVM 系统镜像。

启动方式：

```bash
python -m avm.image <image.json>
```

---

## 顶层结构

| 键 | 必填 | 说明 |
|---|---|---|
| `meta` | 否 | 元信息：`version` 必须为 1；`instruction_budget` 可覆盖每轮指令预算（正整数，默认 50）；`snapshot_every` 为正整数时每 N 个已提交回合写一次定时快照（缺省不写）；`journal_sync` 取 `each`（缺省，每条日志立即 fsync）或 `batch`（每 `journal_sync_turns` 条同步一次，允许最多该数减一个回合的掉电丢失）；`journal_sync_turns` 为批同步间隔（`batch` 时必须为正整数，缺省 10；其它模式忽略并提示）；`guest_programs` 声明 guest 角色程序（见 init 与启动流程）；`api_error.max_retries` 覆盖 API 其它类失败的重试上限（非负整数，默认 5） |
| `mem` | 是 | 内存树（对象，顶层键 → 显式节点） |
| `para_ref` | 否 | para 节点路径，默认 `$MEM.model_params` |
| `devices` | 否 | 设备挂载列表 |
| `plms` | 否 | 镜像声明的自定义 PLM 列表（`{model, file, class}`，见下文） |
| `security` | 否 | 权限段：只含根注册表 `roots`（见下文） |
| `init` | 否 | 启动对话配置（缺省时不启动任何对话） |
| `persist_to` | 否 | 运行结束后内存写回路径（相对镜像文件所在目录） |
| `journal_to` | 否 | 回合级效果日志路径（JSONL；相对镜像文件所在目录）。声明后每个提交回合追加一条紧凑 JSON 记录，是持久化的依据；启动时按启动模式重放（`resume` 续代际，`reboot`/`reset` 归档当前日志并开新代际）。同步策略由 `meta.journal_sync` / `meta.journal_sync_turns` 控制。记录格式显式版本化（当前 `v=6`），旧版本记录拒绝读取并提示 `reset` |
| `snapshot_to` | 否 | 重启快照路径（相对镜像文件所在目录）。正常退出（`run()` 返回或运行者选择退出）时写一份；启动时按启动模式读取或归档。快照格式 `version=7`，旧版本拒绝恢复并提示 `reset`。`resume`/`reboot` 没有可读快照时拒绝启动，不静默退回冷启动 |

## mem 节点格式

每个节点都是显式对象，**无任何隐式转换**（str 也必须显式包装）：

| 字段 | 含义 |
|---|---|
| `kind` | `str` / `dict` / `list` / `device` / `link` |
| `meta` | 可选字符串——描述（description），给 LLM 看的一句话摘要；仅容器（kind=dict/list）可带，str 没有描述数据 |
| `ctrl` | 可选对象（`dict[str,str]`）——控制数据，给 Core 的结构化控制信息；元数据之一 |
| `target` | `kind: "link"` 必填——`$MEM` 地址或设备标识符 |
| `value` | `str` → 字符串；`dict` → 子节点对象；`list` → 子节点数组；`device` → 不使用（`kind: "device"` 只作可读性标记，实际挂载由 `devices` 段完成）；`link` → 不使用 |

规则：

- `kind` 未知即报错；`ctrl` 必须是对象。
- `kind=device` 可出现在**任意层级**，作为可读性标记；该节点从 mem 根到自身的点号路径（如 `game.map.rooms`）必须在 `devices` 段的 `path` 里出现，否则加载报错。反向不要求：`devices` 段可以有 mem 里没有标记的挂载项，照样挂载。device 节点不写入数据树，实际挂载由 `devices` 段完成（挂载会在该路径物化一个链接节点，见[运行时](runtime.md)的挂载与链接节点一节）。
- `kind=link` 声明链接节点：`target` 以 `$` 开头是内存树地址（`$MEM.a.b`），否则是设备唯一标识符（`devices` 段条目的 `id`，缺省取 `path`）。寻址遇到链接即进入目标，读/写/`memory_make`/`edit_metadata` 都作用于目标；链接只由内核侧声明，运行期没有创建/删除链接的指令。
- `ctrl.type` 目前定义的取值：`para`（模型调用参数）、`settingup`（LLM 提示词程序）、`python`（Python 程序）、`handler`（事件处理器；处理器节点不再用 `python` 类型）。
- `kind="str"` 的节点只有控制数据：可带 `ctrl`，**不能带 `meta`**（镜像装载报 `ImageError`）。字符串节点在运行时是 `StrNode`（str 子类）。
- Core 不写节点所有权：`memory_make` / `memory_write` 不写 `ctrl`，`edit_metadata` 可自由编辑 `ctrl` 的任意键。`ctrl.owner` 不是保留键；内存里出现的 `"owner": "0"` 只是普通控制数据。

```json
{
  "kind": "dict",
  "ctrl": { "type": "settingup" },
  "value": { "content": { "kind": "str", "value": "..." } }
}
```

**程序节点（settingup / python）**：`create_cmd` / `create_sub` 的 `system_ref` 必须指向这类节点（运行时校验；指向 str 节点、无类型 dict 节点或其他类型会报错，不创建对话）。`settingup` 节点的 `value` 含 `name`（显示名，不用于寻址）与 `content`（提示词文本）；`python` 节点的 `value` 含 `content`（Python 代码）。两者均可带可选的 `signature`（预期输入/输出描述）与 `para_ref`（该程序使用的模型参数节点，`init` 指向它时按这个字段取 para；`create_cmd` / `create_sub` 的 para 由指令参数给出）。`content` 必须是字符串（缺失或类型不符会在创建对话时被拒）；`name` 可选；对话身份坐标是规范空间路径，省略局部名时由内核生成 `~member` 形式。

**程序能力声明 `value.caps`**：程序节点用数据节点 `value.caps` 声明由它创建的对话的能力（详见 [runtime.md](runtime.md#对话能力与权限)）；`ctrl` 只描述类型与数据组织，`ctrl.caps` 不再支持：

```json
{"kind": "dict", "ctrl": {"type": "settingup"},
 "value": {"content": {"kind": "str", "value": "..."},
           "caps": {"kind": "dict", "value": {
             "mode": {"kind": "str", "value": "user"},
             "roots": {"kind": "list", "value": [{"kind": "str", "value": "lib"}]},
             "tools": {"kind": "list", "value": [{"kind": "str", "value": "memory_read"}]},
             "imports": {"kind": "list", "value": [{"kind": "str", "value": "itertools"}]},
             "whoami_fields": {"kind": "list", "value": [{"kind": "str", "value": "identity"}]},
             "event_scopes": {"kind": "list", "value": [{"kind": "str", "value": "own_requests"}]}}}}}
```

缺省字段继承父对话；`roots` 是 `security.roots` 注册表里的名字列表；`tools` 必须是父工具集的子集；`imports` 必须是宿主模块目录可授予集合的子集（基线 `math`/`json`/`re` 不可声明，目录外的名字创建对话时报错）；`whoami_fields` 是 `$whoami` 可读字段名列表，省略继承父集合，显式值必须是父集合子集；`workspace` 已移除（声明即报错）——内核不分配工作目录，目录由软件建、根由 `$MEM.control` 的 `set_conversation_roots` 动态加。没有 `caps` 的程序继承父能力。程序节点的 `caps` 在创建对话时校验，非法时不创建对话。

运行期可用 `edit_metadata` 指令给节点补 ctrl（例如给运行时创建的 dict 节点设置 `type='settingup'` / `'python'`），配合 `memory_make` / `memory_write` 组合出可被 `create_cmd` 使用的程序节点——程序节点不一定只在镜像中预置。

程序的 `para` 里 `model` 取 LLM 模型名，或 PLM 注册表（`PLM_REGISTRY`）中的名字（`plm.simple` / `plm.function` / `plm.machine` / `plm.command` / `plm.python`）。

两个命名空间由 `create_cmd` / `create_sub` 在输入边界交叉校验，依据是启动自带的 `$MEM.model_catalog`（结构见 [docs/runtime.md](runtime.md) 的"模型目录"一节）：`python` 程序的 `model` 必须是 `plm` 注册名；`settingup` 程序的 `model` 在清单取到时必须在对应的 `llm.interfaces.<api>.providers.<provider>.models` 里，取不到时只警告不拦。清单来自宿主启动时对每个 `(接口, provider)` 的一次 `GET /models`，失败不影响加载。

`init` 的入口也是程序节点（`settingup` 或 `python`），校验与 `create_cmd` 一致；`init.system` 字面量那条路不注册节点，只用于 LLM 入口。

## para（模型调用参数）

- mem 中必须存在一个 `ctrl.type="para"` 的 dict 节点（默认路径 `$MEM.model_params`），否则加载报错。
- 其 `value` 是 LLM API 参数（`model`、`api`、`provider`、`temperature`、`use_tool` 等），均以 str 存储；数值型参数（temperature、max_tokens、top_p 等）在每次调用 API 前由 LLM 服务模块转回数值，镜像加载本身不做转换。
- `api`（可选，LLM 对话）：接口声明，取 `chat`（缺省）/ `responses` / `anthropic` / `gemini`。
- `provider`（**LLM 对话必填**）：供应方声明，取宿主 LLM 配置里该接口下的 provider id；无配置文件时 legacy 单 provider 的 id 固定为 `"default"`（示例镜像用它）。`model` 按 `$MEM.model_catalog.llm.interfaces.<api>.providers.<provider>` 的清单校验。python 程序忽略 `api` 与 `provider`。
- `para_ref` 顶层声明 para 路径，覆盖默认值。

## devices（设备插件）

数组，每项：

| 键 | 必填 | 说明 |
|---|---|---|
| `path` | 是 | 挂载键，访问方式 `$MEM.<path>` |
| `file` | 否* | Python 模块路径，相对镜像文件所在目录（也允许绝对路径） |
| `class` | 是 | 模块中的类名（外层插件）或内建注册表类名（`builtin=true`） |
| `builtin` | 否 | `true` 时使用内建设备注册表 `BUILTIN_DEVICE_CLASSES`，不允许提供 `file` |
| `args` | 否 | 传给构造函数的对象，默认 `{}` |
| `id` | 否 | 设备唯一标识符，缺省取 `path`；链接节点的 `target` 不以 `$` 开头时按它解析 |
| `sha256` | 否 | 设备文件内容哈希；给出时装载前核对，不一致拒绝装载（镜像作者可用来钉住设备代码） |

- 外层设备插件：`builtin` 缺省或 `false`，必须提供 `file` + `class`，`class` 必须继承 `avm.memory_device.MemoryDevice`。
- 内建设备：`builtin: true`，`class` 取内建注册表（当前包含 `LinkDevice`，保留兼容、不用于新设计），参数走 `args`。
- 挂载会在 `path` 物化一个链接节点，因此挂载点出现在 `$MEM` 根读里；`path` 不能与已有数据节点同名，父段不存在时自动建空 dict。

接口约定：

- `to_llm_string() -> str`：LLM 读取该设备时看到的表示（必实现）。
- `resolve_path(path: list)`：子路径访问（可选覆盖，默认抛错）。
- `resolve_path_with_context(path, context)`：带读取上下文的入口（可选）；基类委托旧的 `resolve_path`（空路径返回设备自身）。`context` 提供内部调用者 uid 和 `for_llm`（是否面向对话工具投影）；不覆盖的设备保持旧行为。
- `set_value(value)`：旧的整设备写入入口（可选）。
- `write_path(path, value, context)`：带完整剩余路径的写入入口（可选）；Memory 只在子类覆盖它时调用，路径相对设备根、空列表写设备根，覆盖后不再经过 `set_value` / `__getitem__` / `__setitem__`，入口抛错也不回退旧入口。写入上下文始终是 `DeviceContext`，宿主直写时 `caller_uid=None`。
- `authorize_listener(event_type, remainder, owner_uid) -> bool`：是否允许监听该设备内路径（保留兼容的 `LinkDevice` 会委托给真实目标）。该钩子在宿主侧注册/更新路径上调用；事件树节点不做设备目标授权（见 [docs/capabilities.md](capabilities.md)）。
- `after_event(event_type, remainder, result) -> Optional[dict]`：旧设备事实钩子；新事件层的请求/结果根来源不调用它。
- **子路径按名称访问**：设备自己定义命名子键（如 `next`、`out`、`append`、`latest`）；数字下标只用于列表式设备的内容读取（非负）。设备没有"`-1` 是最后一条/追加位置"的语义（`-1` 只属于内存列表的追加位置），设备写入只走命名接口。

**设备自述（帮助说明）**：镜像自带的设备对两类读取给出用法说明。

- 读设备本身（`$MEM.<path>`）返回设备说明书：设备做什么、支持哪些动作及其语法、一个可照抄的例子。由 `to_llm_string()` 给出。
- 读一个缺少必需参数的动作（如 `$MEM.<path>.ls`）返回该动作的用法说明；参数齐全时按动作执行，参数写错仍报错。由 `resolve_path()` 收到残缺段时给出；带缺省值的参数（如页码）不算缺参数。

挂载点在 `$MEM` 根读里以键的形式可见（键就是链接节点），但读取经过链接不会提示跨越，链接自身也不返回描述：设备是这条边界的唯一信息来源；第一次接触设备的对话应当一次读取拿到完整接口。运行时不为此增加机制：读设备本身已经走 `to_llm_string()`，残缺的段已经交给 `resolve_path()`。

参考现有设备：Core 内建的 `avm/memory_device.py`（`InputsListDevice`、`OutputsListDevice`、`LinkDevice` 等），以及镜像层的例子 `images/devices/`（`io.py`、`avm_repo.py`）。

#### 链接节点声明示例

```json
{
  "mem": {
    "game": { "kind": "dict", "value": { "map": { "kind": "dict", "value": {
      "rooms": { "kind": "dict", "meta": "房间列表", "value": {} }
    }}}},
    "rooms": { "kind": "link", "target": "$MEM.game.map.rooms" }
  },
  "devices": []
}
```

#### LinkDevice 示例（保留兼容，不用于新设计）

```json
{
  "mem": {
    "game": { "kind": "dict", "value": { "map": { "kind": "dict", "value": {
      "rooms": { "kind": "dict", "meta": "房间列表", "value": {} }
    }}}},
    "rooms": { "kind": "device" }
  },
  "devices": [
    { "path": "rooms", "class": "LinkDevice", "builtin": true,
      "args": { "target": "$MEM.game.map.rooms" } }
  ]
}
```

## plms（镜像声明的自定义 PLM）

可选数组，形状与 `devices` 对称：每个条目 `{model, file, class}`。

- `model` 是 PLM 注册名（如 `plm.custom`），不能与内建注册表重名；
- `file` 是实现文件，相对镜像目录；`class` 必须是 `avm.python_server.PLMServer` 的子类；
- 装载发生在模型目录安装之前，因此模型目录会列出它；`create_cmd` / `create_sub` 的程序节点用 `para.model` 选择它；
- 镜像声明的 PLM 只在当前核内可见，不随交付物分发（移植契约的硬约束）。
- 可导入模块的目录由宿主提供（`avm/modules.py`），宿主挂载只读设备 `$MEM.module_catalog` 供 AVM 内部查询；镜像只在程序节点 `value.caps.imports` 里做授予，不能扩展目录。

镜像也可以声明自定义 PLM；普通确定性服务优先写成 `plm.command` 程序——程序正文本身就是内存节点，改动不需要换执行器，也不需要新增 PLM 类型。参考 [images/base/README.md](../images/base/README.md) 的「构造器命令程序（plm.command）」一节。

## security（权限：根注册表）

可选对象；缺省时根注册表为空：

```json
"security": {
  "roots": { "lib": "$MEM.lib", "repo": "$MEM.AVMRepo" }
}
```

- `roots`：可授予根的注册表，名字 → `$MEM` 引用。装载时校验：名字规则（与程序 `caps.roots` 一致：非空、不含点号、不带 `$`、不占用 `MEM`/`conv`/`batch`/`caps`/`whoami`）、目标非空、不同目标**两两前缀无关**、不落在内核控制面设备路径。用户态对话的 `caps.roots` 只能引用这里的名字。
- `workspace_region` 已移除：出现即报 `ImageError`。内核不分配工作目录；目录由软件用 `memory_make` 建，根由 `$MEM.control` 的 `set_conversation_roots` 动态授予/撤销（整体替换非 core 根表，Core 自述根 `caps` 与固定的 `whoami` 保留）。
- 本段在设备挂载之后安装；`roots` 目标只校验语法与前缀，目标缺失在访问时报"引用根无效"。运行期根注册表可经 `$MEM.control` 的 `replace_root_registry` / `set_root` 修改。

## init（启动对话）

- `name`：0 号对话名，默认 `"init"`。
- `system` / `system_ref`：二选一。`system` 是字面量提示词（匿名 LLM 入口程序，不注册为节点）；`system_ref` 是 `$` 开头的内存引用，指向程序节点：`ctrl.type="settingup"` 是 LLM 入口（`value` 含 `content` 提示词文本，可选 `name`），`ctrl.type="python"` 是 PLM 入口（`value` 含 `content` 程序代码，0 号建为 Python 对话，与 `create_cmd` 指向 python 节点时同义）。指向 str 节点或无类型 dict 节点会报错（与 `create_cmd` / `create_sub` 的校验一致）。
- `para_ref`：可选，`$` 开头的内存引用，指定入口对话的 para 节点。缺省时取程序节点 `value.para_ref`，再缺省取镜像顶层 `para_ref`；PLM 入口在前两者都没有时报错（顶层 para 按约定是 LLM 参数）。
- `user` / `user_ref`：二选一。`user` 是字面量；`user_ref` 是 `$` 开头的内存引用，必须指向 str 节点（启动用户消息）。PLM 入口的首条用户消息就是这条（`plm.function` 的 JSON 输入、`plm.command` 的整行命令都从这里来）。

init 强制内核态：程序 `ctrl.caps.mode` 声明 `user` 时装载报 `ImageError`（没有内核态就无法管理权限）。只启动 0 号对话；**不预置其他对话**（其他对话由对话运行期自己 `create_cmd` / `create_sub` 创建）。PLM 入口的典型用法：0 号程序先做确定性的准备工作（读设备、组装提示词、写内存），再 `create_cmd` 出真正跑推理的 LLM 对话并 `send_instruction` 启动它，自己 `close_conversation`。

**guest 程序**：顶层 `meta.guest_programs` 可选，把角色名 `resume` / `idle` / `shutdown` 映射到程序节点引用（`$` 开头，指向 `settingup` 或 `python` 节点）。冷启动在 init 之后按固定顺序为每个角色创建内核态对话，写 `attrs["guest_role"]` 并注册同名中断向量；`resume` 模式的恢复按该 attrs 找回对话，不重建。`resume` 角色冷启动休眠，只在 resume 模式下由宿主用 `resume` 中断唤醒。Python 角色程序要定义与角色同名的生成器（入口 `yield from <role>()`），并给程序节点写 `para_ref`。声明了任意 guest 角色的镜像启用严格调度：空闲（活跃/就绪都空、无待派发中断）时 Core 向 `idle` 中断向量派发——console 宿主会把该向量注册为面板对话（面板阻塞等待即空闲态），镜像也可声明 `idle` guest 作为无面板宿主的 fallback；派发后仍无法离开空闲即 `KernelPanic`。嵌入式宿主未接入生命周期管理（镜像没有声明 guest 程序、也没有注册 idle 中断向量）时，队列空即 `run()` 返回。

## 启动流程

生命周期显式三段（`avm/persistence/boot.py` 是加载区）：**创建空核心**（`Core()`）→ **加载镜像**（`load_image(core, image_path)`，要求核心还没有对话，否则抛 `ImageError`）→ **启动核心**（`start_core(core)`：刷新模型目录；宿主可显式安装 API 失败策略，缺省走内核内置策略）。宿主通常只调 `boot(image_path)`，三段串在一起。

**加载镜像**依次做：

1. 解析 mem（严格校验：结构错误与类型滑档都抛 `ImageError`——`meta` 必须是对象、`para_ref` 必须是非空字符串、`devices` 条目必须是对象）；
2. 装载镜像 `plms` 段（自定义 PLM），安装启动自带的模型目录 `$MEM.model_catalog`（镜像或检查点里已有的字段不覆盖，只补缺失）；
3. 按 `para_ref` 校验 para 节点（`ctrl.type == "para"`）并配置 Core；
4. 加载设备插件文件（校验继承关系与挂载路径唯一）并挂载；
5. 解析并安装 `security` 段（根注册表；错误抛 `ImageError`），并校验 `meta.guest_programs` 的形状；
6. 启动 init 对话（新的内部 uid，`name`；LLM 入口或 PLM 入口），再按 `guest_programs` 创建 guest 对话。`init` 缺失或为空时给一行 stderr 诊断，不启动任何对话（guest 程序仍会创建）。

启动模式决定第 6 步与日志怎么处理：`resume` 跳过 init/guest 创建，由快照恢复对话、内存、调度、事件配置与设备表，再重放快照之后的日志尾部；`reboot` 只从快照恢复世界段（内存/安全配置/para/设备来源表）并重放日志尾部的世界类效果，然后重跑 init 与 guest 创建；`reset` 用原始镜像重跑 init，并把当前日志/快照归档后开新代际。`resume`/`reboot` 没有可读快照时拒绝启动并提示 `reset`；`auto`（默认）在快照可读时等价 `resume`，否则等价 `reset`，没有"镜像 + 日志重放"的冷启动路径。语义见 [runtime.md 的「启动模式与 guest 程序」](runtime.md#启动模式与-guest-程序)。

**启动核心**依次做：拉一次上游 `GET /models` 填模型目录（失败只警告，不拦启动）；缺省不装 API 失败策略（内核按余额不足暂停 / 上下文超限跳过对话 / 其余重试超过上限后暂停处置）；宿主传入 `api_error_policy` 时按旧语义覆盖（终端三选项：更新环境 / 继续 / 退出）。重试上限在镜像 `meta.api_error.max_retries`（默认 5），运行期也可改 `Core.api_error_max_retries`。

之后 `core.run()`；若声明 `persist_to`，在 `finally` 中写回内存（异常也写）；若声明 `snapshot_to`，在安全点退出时写重启快照（中断与未捕获异常不写，避免把半截回合拍进缓存）。

恢复与快照的语义见 [runtime.md 的「持久运行」](runtime.md#持久运行重启恢复--回合日志)。宿主入口：`python -m avm.image <image.json> --mode resume|reboot|reset` / `--restore <snapshot>`（等价于显式快照的 `resume`），`python main.py <image.json>` 同样支持，控制台入口 `python -m avm.console` 也接受这两个参数。

错误不吞：格式错误输出到 stderr，CLI 退出码 1。

## 示例

```json
{
  "meta": { "name": "demo", "version": 1 },
  "mem": {
    "system": {
      "kind": "dict",
      "meta": "init 的 LLM 提示词程序",
      "ctrl": { "type": "settingup" },
      "value": {
        "name": { "kind": "str", "value": "init" },
        "content": { "kind": "str", "value": "你是 init 对话。执行以下循环：……" }
      }
    },
    "user": { "kind": "str", "value": "开始" },
    "model_params": {
      "kind": "dict",
      "meta": "LLM API 调用参数",
      "ctrl": { "type": "para" },
      "value": {
        "model": { "kind": "str", "value": "gpt-4o-mini" },
        "provider": { "kind": "str", "value": "default" },
        "temperature": { "kind": "str", "value": "0.7" },
        "use_tool": { "kind": "str", "value": "auto" }
      }
    },
    "inputs": { "kind": "device" },
    "outputs": { "kind": "device" }
  },
  "para_ref": "$MEM.model_params",
  "devices": [
    { "path": "inputs", "file": "devices/io.py", "class": "InputsListDevice", "args": {} },
    { "path": "outputs", "file": "devices/io.py", "class": "OutputsListDevice", "args": {} }
  ],
  "init": {
    "name": "init",
    "system_ref": "$MEM.system",
    "user_ref": "$MEM.user"
  },
  "persist_to": "out/mem.json"
}
```

对应的设备文件 `devices/io.py`（两个类可共存于一个文件）：

```python
from avm.memory_device import InputsListDevice, OutputsListDevice
```
