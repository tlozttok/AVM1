# AVM — 以 LLM 推理为原始计算单元的运行时

一个以 LLM 推理为原始计算单元的运行时。程序以自然语言存放在内存中，AVM 负责调度和执行。

## Language

**对话 (Conversation)**:
AVM 中最小的可调度执行单元。由系统提示词和用户提示词启动，通过 LLM 推理 → 指令执行 → 结果返回的循环运行，直到返回不含指令的结果——交互结束，对话进入休眠，等待事件或再次被调用。可处于活跃、休眠、就绪三种调度状态；finished 是概念态（记录被关闭的对话），不在 Core 调度状态机中。
_Avoid_: 会话、agent

**对话结束 (Conversation end)**:
"结束"有两种含义，必须区分：
- **交互结束**：对话返回不含指令的结果，当前一轮执行结束。对话个体依然存在，之后可被唤醒（再次被投递、事件回调等），不代表失效。
- **个体结束**：对话被关闭——由对话自身或其他对话调用内核级关闭指令，关闭不需要被关闭对话的回应。关闭后不再可调度、不可再被调用，记录为 finished（概念态）；关闭时目标还有待执行批次（已投递未执行、未处理通知）会一并丢弃，工具响应里说明。只有个体结束才意味着失效。
_Avoid_: 会话结束、对话终止（指代不清）

**子对话 (Child conversation)**:
通过 `create_cmd` 指令创建的新对话。子对话对 AVM 整体内存的目的负责，不对父对话负责。父创建子后继续执行（不休眠），子对话创建后进入休眠、等待指令；父通过传指令工具（`send_instruction`）按 cid 寻址投递指令（内容原样，不包装信封）。子对话完成（仅输出内容、无工具调用）不会唤醒父。投递只确认送达，不保证返回——创建关系不构成默认返回通道，AI 的思考不默认透露给其他 AI，输出默认写入共享内存。子对话结束时的纯文本输出没有落点（不写回父对话、不自动进 `$MEM.outputs`）；要留痕由程序自己 `memory_write`。与 Linux 父子进程类似，父子松耦合。
_Avoid_: sub-agent

**亚对话 (Sub conversation)**:
通过 `create_sub` 指令创建的新对话。亚对话被父对话的提示词决定和控制，父子紧耦合。用途分两类：父是 AI 对话、任务需要模型判断（Agentic 任务）时，亚对话在功能上不可信（父可注入提示词导致过度附合或过度批判），只能用于为父对话节省 token，不能用于执行任务；父是确定性工作流（如 Python 程序）、亚对话用完即抛时，亚对话可以正常执行任务——system 提示词由程序生成或固定，不存在 AI 父向 AI 子注入自由文本。

**一轮多个亚对话**：同一轮可以声明多个 `create_sub`，父对话等全部返回后才恢复；每个亚对话返回后立即删除个体（早完成的不提前唤醒父）。

**用完即删**：亚对话完成（返回写回父）或被关闭后立即从对话表移除——不保留个体、不再休眠、不可再被投递（`send_instruction` 报「不存在」）、监听器与执行器一并清理；以它为父的亚对话级联删除。`create_cmd` 创建的子对话是独立个体，不在删除之列。

严格链规则：父子之间不插入其他对话（亚对话前插立即执行，完成后父立即运行）；父对话等待返回期间不参与调度，外部消息（`send_instruction`、事件 `notify`）只进待发批次、不唤醒它；亚对话不能向主对话（含祖先）发送消息（`send_instruction` 返回 `Illegal:`），也不能关闭主对话（`close_conversation` 返回 `Illegal:`），返回只能走 `create_sub` 的通道；亚对话在返回前被关闭时，内核给父补一条 `Error:` 响应。
_Avoid_: child conversation

**对话空间 (Conversation space)**:
由活对话的归属路径投影出来的分组，不保存空间节点。每个对话记录一个归属路径（段序列，空序列为根空间）和一个局部名；初始、宿主和旧数据恢复的对话进入根空间。创建指令的 `space_path` 相对创建者归属空间，`member_name` 指定目标空间里的局部名；省略时进入当前空间并由内核生成局部名。同层成员名与子空间名共用命名空间，名字非空且不含点号。最后一个归属路径包含某空间前缀的成员关闭后，该空间从映射中消失；空间没有独立建立、删除、迁移或空置形式。只读设备 `$MEM.spaces` 按调用时的活对话投影出目录和成员摘要，摘要不返回 cid；现有 `$MEM.conversations` 与 `send_instruction` 仍按 cid 工作。
_Avoid_: 工作目录、空间树节点

### 内存中的文件类型

**Settingup**:
已注册的提示词程序，取代"系统提示词"这个概念。为一个 `MetaDict`，type = `"settingup"`。必须有 `content` 字段（提示词文本），可选的 `signature` 字段（描述预期输入和输出）。MetaDict 的元信息对 LLM 描述该程序的行为，对 Core 包含 `type` 字段。
_Avoid_: system prompt、系统提示词

**Python 程序**:
已注册的 Python 代码，与 Settingup 对等——都是 AVM 中的一等执行单元。type = `"python"`。结构同 Settingup：`content`（Python 代码）、可选的 `signature`（输入/输出规格）。执行器接口与各家 AI 厂商提供的 API 一致（兼容 OpenAI）：输入 OpenAI 格式的 messages 列表（system/user/assistant/tool），输出 content + tool_calls，与真实 LLM 端点对等。Python 和 LLM 在 AVM 中无层级差异，可互相外包弱点。
_Avoid_: plugin、tool、function

**Para**:
LLM API 参数文件。type = `"para"`。存储模型名、temperature 等 API 调用参数配置。`model` 一个字段承载两种命名：settingup 程序配 LLM 模型名，python 程序配 PLM 注册名（`plm.simple` 等）；两种命名由 `create_cmd` / `create_sub` 在建对话前按模型目录交叉校验。

**Conversation**:
对话序列化文件。type = `"conversation"`。存储持久化的对话记录。

**内核态 (Kernel mode)**:
持有真实 `$MEM` 根、默认拥有全部工具的一类对话，负责内存分区管理、Settingup 注册、根授予等系统管理任务（具体做哪些由镜像层的策略决定）。不是 Core 的 Python 代码；模式只是能力上界的一部分。
_Avoid_: Core、Python 代码

**用户态 (User mode)**:
只有自己的根表（软件授予的根、只读 `caps` 自述根与固定的 `whoami` 自述根）和收窄工具集的一类对话。只能通过指令访问内存，看不到 `$MEM`、设备路径简写与 `$conv`/`$batch` 伪根。内核不分配工作目录：目录由软件用 `memory_make` 建，根由控制面动态授予（见 **授予根**）。

**Core**:
AVM 的指令分发层和调度器。不参与管理决策——只执行指令、调度对话、提供内存和设备总线。相当于操作系统的 CPU + 调度器，但不包含内核逻辑。

### 指令集

**内存指令 (Memory instructions)**:
`memory_read`、`memory_write`、`memory_make`、`memory_delete`、`edit_metadata`（只编辑控制数据，不做语义校验）——读写内存、创建新内存地址、删除叶子/空容器/树链接（只创建、不覆盖；`ref` 可建链；键非空且不含点号）、编辑节点的控制数据（ctrl，set/get/del）。五条的引用/键语法在指令边界统一校验：引用以 `$` 开头、路径不能有空段。创建与修改分工：`memory_write` 只修改已存在地址、不建节点；新地址（含整条链）由 `memory_make` 创建。列表用 `-1` 表示追加位置（不是下标）：`memory_write` 末段 `-1` 追加 str，`memory_make` 的 `key="-1"` 追加 `mem_type` 节点；读侧拒绝所有负下标（含 `-1`）。同类规则对 write 与 make 一致：列表已有值时追加节点必须与已有元素同类型；列表为空时 write 默认 str、make 按 `mem_type` 指定。追加响应带真实下标。

**对话程序指令 (Conversation program instructions)**:
`create_cmd`、`create_sub`——创建子对话或亚对话以启动 Settingup 程序。`create_cmd` 只创建并返回 cid（父不休眠、子对话休眠等待指令）；`create_sub` 保留 user_ref、立即执行。

**投递指令 (Delivery instruction)**:
`send_instruction`——按 cid 向对话投递指令内容（支持多播）。内容原样投递，不包装 JSON 信封；只返回"已投递"确认（单目标带身份与 cid，多播给 cid 列表），不保证对方返回消息。多播在投递前整体校验所有目标的存在性与开启状态：任一不存在或已关闭则整体不投；全部通过后，单个目标被事件拦截/处理失败不阻断其他目标。投递后调用者继续执行，不自动休眠——是否休眠由对话自己决定（在内容里要求对方完成时通知自己，或注册事件监听）。

**事件指令 (Event instruction)**:
`listen_event`——注册/修改/取消事件监听。监听器是 `ctrl.type="handler"` 节点：`content` 是普通 Python 代码，`condition` 数据叶子声明监听条件（事件/相位/目标/来源，用户态只能用命名条件子集）；事件触发时按 `priority` 降序、同优先级按注册顺序以 waterfall 管道处理，首个 `allow`/`replace` 短路。监听器分 normal/kernel 两级（kernel 级只有内核态对话可注册，载荷含目标完整数据与来源上下文）；处理器可返回 `notify` 让 Core 向指定对话内部投递消息。

**内核指令 (Kernel instruction)**:
`close_conversation`——关闭对话（个体结束）。可由对话自身或其他对话调用，不需要被关闭对话的回应；关闭后不可再调度、不可再被调用，记录为 finished，其注册的事件监听自动撤销。

### 内存与数据

**内存 (Memory)**:
全局共享的键值树。四种节点：MetaDict、MetaList、字符串（`StrNode`，str 子类）、链接节点（LinkNode）。内核态对话管理根目录 `$MEM`，用户态对话经自己的根表被映射到自己被授予的子树。根是对话能力的名字，不是内存树节点。

**MetaDict / MetaList**:
带元数据的复合类型。元数据统称描述与控制数据两部分：描述（`str`，代码/镜像字段名 `meta`/`metadata`）：给 LLM 快速扫描的文件摘要/描述；控制数据（`dict[str,str]`，字段名 `ctrl`）：给 Core/内核态的结构化控制信息（如 `type`、`signature`）。Core 不写节点所有权：`memory_make` 只创建、`memory_write` 只改值或描述，`edit_metadata` 可自由编辑 `ctrl`。字符串叶子只有控制数据、没有描述数据：`StrNode` 带 `ctrl`，不接受 `meta`。LLM 读取时默认只看到描述和键列表；深入索引后才返回子节点。`memory_write` 对容器改的是描述，`edit_metadata` 改的是控制数据。

**字符串 (str / StrNode)**:
叶子节点，直接返回内容。只有**控制数据**（`ctrl`，如 `type`），没有**描述数据**（`meta`）；需要描述时用 MetaDict 包装。作为 str 子类，比较、JSON 序列化与 `isinstance(x, str)` 保持原语义。
_Avoid_: 普通字符串

**链接 (Link)**:
内存树节点（`LinkNode`），`target` 以 `$` 开头是内存树地址，否则是设备唯一标识符；寻址遇到即进入目标（如 `rooms` → `$MEM.game.map.rooms`，或指向某台设备）。对话通过链接访问目标内容，但读取返回值不提示跨越，链接自身也不返回描述，因此看不到真实路径、无法借链接访问兄弟节点——这是 capability 边界的实现方式。读取/写入/`memory_make`/`edit_metadata` 都进入目标，`memory_delete` 的中间段进入目标、最终段不进入（删链接本身）；目标被删除后链接节点保留但访问报 `MemoryLinkBrokenError`（链接无效），指向未登记设备的链接同样按链接无效处理；成环抛 `MemoryCircularReferenceError`，访问集合是本次解析的，错误只含链接路径链（键不存在、类型不符等报错也只写请求路径，不暴露真实目标）。挂载设备会在挂载点物化链接节点，所以 `$MEM` 根读能列出全部挂载点。链接只由内核侧创建（镜像 `mem` 段声明、挂载物化），运行期没有创建链接的指令；指向树节点的链接可用 `memory_delete` 删除，挂载点与指向设备的链接不行。设备层的 `LinkDevice` 保留兼容，不再用于新设计。
_Avoid_: 解引用、符号、指针

### 调度

**活跃 (Active)**:
当前正在执行 LLM 推理的对话。同时只有一个活跃对话。

**休眠 (Dormant)**:
主动挂起、等待事件或再次被调用的对话。事件触发（处理器返回 notify 的内部投递）会将对话转为就绪。

**就绪 (Ready)**:
等待被调度的对话队列。被唤醒的对话进入就绪队列末尾；`create_sub` 亚对话前插、立即执行（唯一例外）。

**事件 (Event)**:
每个工具调用对应一个瞬时事件，`listen_event` 可注册监听。事件按发布者分工：Core 发布 before 请求事件（source 含 `initiator_cid`），Memory/设备/Core 发布 after 事实事件（payload 含 `actor_cid`）。10 条指令都有 before 请求事件，10 条在成功后各产生一条 after 事实事件。监听器是 `ctrl.type="handler"` 节点：`content` 是处理器代码，`condition` 数据叶子声明条件（事件/相位/目标/来源），每次事件在全新受限命名空间执行、无状态。用户态对话只能用命名条件子集（`inbox` / `self.lifecycle`），内核态可以写完整条件。监听注册的内存目标授权不在内核：Core 不做节点所有者判定，由软件层的 Guard 监听器在 `listen_event` 的 before 事件上按解析后的条件裁决（没有装 Guard 时注册不受限）。事件匹配与所有权判定用 canonical 目标（跟随链接与别名的真实地址），处理器看到的目标仍是请求别名。载荷分 normal/kernel 两级：normal 给来源对话快照与目标的类型/描述/ctrl/祖先链，kernel 级（只有内核态对话可注册）追加目标完整数据与来源对话上下文。监听器按 `priority` 降序、同优先级按注册顺序执行，首个 `allow`/`replace` 短路（`allow` 放行原指令、只有 kernel 级可返回；normal 级返回 `allow` 按处理器错误处理）。处理器可返回 `notify` 由 Core 内部投递并唤醒目标，但禁止自我投递。before 处理器失败会以 `handler_error` 事件结果返回，原指令不执行、已收集 notify 仍投递。事件条件（ECA 的 C）、事件持久化/重放、事件总线、定时器等仍在设计/后续计划中。

**中断 (Interrupt)**:
外部发起的控制权转移请求。与事件分工不同：**事件通知"发生了什么"，中断夺取"下一个执行谁"**。外部线程可挂起中断；Core 在安全点（一轮推理含该轮产生的全部指令执行完之后，与预算中断用的是同一边界）派发：把执行权交给向量指向的对话，被打断的活跃对话插回就绪队列**队首**，让出后先跑；派发时把中断 payload 作为正文投进目标输入批次。没有注册向量、目标不存在或已关闭 → 丢弃（原因记 stderr）；同类型已有未派发的挂起中断时去重。当前向量名：面板的 `operator`、guest 角色 `resume` / `idle` / `shutdown`。console 宿主把 `idle` 向量注册为面板对话（面板在操作员通道上阻塞等待，系统即空闲态）；resume 模式下宿主用 `resume` 中断唤醒 `guest-resume`；操作员的关机请求经 `shutdown` 中断通知镜像声明的处理程序（中断是 VM 通知软件的通道），OS 收尾后写 `$MEM.sys.power.state`，其 `off` 边沿是正常断电边界（VM 唯一读取的 OS 节点）。stopping 期间，VM 的关机预算把非 shutdown 对话共享的一份固定 `instruction_budget` 用尽时补一枚 `shutdown` 中断（处理程序自己的指令不扣），系统先空闲时也把空闲交给该处理程序；关机等待不依赖 guest 钟或宿主墙钟。优先级、屏蔽位，以及它与其他中断源（预算中断、事件 notify）的关系仍未实现。
_Avoid_: 事件、信号

**UID（对话）**:
对话的历史唯一标识符，创建时分配，形状 `u<generation>-<n>`，本代际内唯一。cid 是运行期槽位：关闭后释放、可被新对话复用；UID 跨关闭、resume、reboot 不变，是 `$MEM.history` 的主键。`close_conversation` 的参数是 UID 而不是 cid（关闭代表对话进入历史，属于高权限行为）；关闭响应返回 cid 与 uid。历史以日志为权威存储，`$MEM.history` 提供 `.recent` / `.by_uid.<uid>` / `.by_uid.<uid>.messages`；reset 归档旧代际，不跨代际查询。

**名字 (Name)**:
对话的身份标识，来自其 settingup 文件（name 是信息不是元信息，不放 meta/ctrl，放节点数据）。名字不唯一，冲突时用文件地址消歧（如 `MEM.math Analysis`）。带名字的对话必然有 settingup 文件（`create_cmd` 创建）；没有 `name` 的对话身份回退为「父身份#cid」（亚对话、无 name 的 python 子对话），根对话无 name 时身份 = cid。名字↔cid 转换是内核职责，不是 VM 职责（简单内核字符串匹配，复杂内核可支持 AI 匹配）；`send_instruction` 只用 cid 寻址，`$MEM.conversations` 与投递确认总是带 cid。

### 虚拟文件

**虚拟文件 (Virtual file)**:
挂载到内存路径上的伪节点，模拟文件读写但实际接入外部交互。已实现的是 `$inputs`（用户输入）与 `$outputs`（用户输出）；同一形态还可接入时钟、随机数、休眠（`$time` / `$random` / `$sleep`，未实现）。与 Linux `/proc`、`/dev` 的伪文件对齐。
_Avoid_: Device、设备、挂载点

**授予根 (Granted root)**:
用户态对话根表里由软件授予的根。目录不由内核分配：软件用 `memory_make` 建子树，再把「根名 → `$MEM` 路径」全量写进 `$MEM.control` 的 `set_conversation_roots` 动作（整体替换非 core 根表）。写入记 `conversation_roots` 日志效果、随日志重放；省略某个根就是撤销。根目标必须与其他存活根、根注册表两两前缀无关，且不落在内核控制面设备路径；Core 自述根 `caps` 与固定的 `whoami` 不可覆盖。
_Avoid_: 工作空间、workdir

**用户 (User)**:
AVM 的使用者，通过虚拟文件或指令操作 AVM。不是任何 LLM 对话的聊天对象。AVM 中的对话优先处理内存中设定的目的，用户输入只是外部信息源之一。
_Avoid_: 聊天对象、对话伙伴

**模型目录 (Model catalog)**:
启动自带的普通内存节点 `$MEM.model_catalog`（不是设备、不产生事件），由内核在 `Core()` 与镜像装载之后安装，镜像里已有的字段不覆盖。两侧分别列出可用的 LLM 模型（`llm`：来源 `source`、上游清单 `models`、可写进 para 的 API 参数 `params`）与本地 PLM 注册表（`plm`：注册名、固定行为说明、参数要求）。名字（`plm.*` 与带点的模型 id）装在列表项的 `name` / `id` 字段里，不当键。宿主启动时拉一次上游 `GET /models` 填充；取不到时标为 `unavailable`，只警告、不拦启动也不拦模型名——清单只当参考。
_Avoid_: 模型注册表、白名单

**生命周期三段**:
内核启动的显式三步：**创建空核心**（`Core()`）→ **加载镜像**（`load_image(core, path)`，要求核心还没有对话）→ **启动核心**（`start_core(core)`：刷新模型目录；宿主可显式安装 API 失败策略，缺省走内核内置策略）。`avm/persistence/boot.py` 是加载区，三段都收在那里，宿主通常只调 `boot(image_path)`。`boot(mode=auto|resume|reboot|reset)`（默认 `auto`：快照可读则等价 `resume`，否则等价 `reset`）选择世界从快照/快照世界段/原始镜像来；日志记录版本 5、快照版本 5，旧版本恢复输入被明确拒绝并提示 `reset`。声明了 `meta.guest_programs` 的镜像在冷启动 init 之后创建 guest 角色对话（`resume` / `idle` / `shutdown`）并注册同名中断向量；`resume` 角色冷启动休眠，只在 resume 模式下由宿主中断唤醒。
_Avoid_: 引导、初始化

**根 (Root)**:
引用第一段的名字，如 `MEM`、`lib`、`repo`。根不是内存树节点；每个对话有一张**根表**（根名 → `$MEM` 之后的真实段序列），解析引用时第一段按该表匹配，未命中的根得到统一错误。内核态根表含 `MEM`；用户态根表由软件授予（见 **授予根**），另有只读 `caps` 自述根；两种模式都含固定的 `whoami` 自述根。镜像 `security.roots` 声明可授予的**根注册表**；运行期根注册表可经 `$MEM.control` 的 `replace_root_registry` / `set_root` 修改。

**自述根 `$whoami`**:
每个能力自带的固定只读根，指向 `$MEM.whoami`，按读取上下文的调用者返回 `cid`、`uid`、`identity`、`name`、`mode`、`groups`、`roots`、`tools`、`imports` 中允许披露的字段。字段集合 `whoami_fields` 在创建时由父集合和程序节点决定。设备不接收 cid 查询参数；旧 `caps` 根自行读取时共用同一字段集合。

**对话能力 (Capability)**:
每个对话的模式、组、根表、工具集、模块导入白名单与 `whoami_fields` 的合称（`avm/capabilities.py` 的 `Capability`）。创建子对话时按程序节点的 `value.caps` 数据计算：模式不可提权、子工具集 ⊆ 父工具集、子导入白名单 ⊆ 父白名单、自述字段 ⊆ 父自述字段、同域子对话沿用父根表；内核态父对话可按根注册表给用户态子对话授予根。目录由软件建设；创建之后的新根走控制面动态授予，`whoami_fields` 不在运行期修改。宿主侧（`Core.start`、操作员对话）默认内核态全能力。

**工具集 (Tool set)**:
对话可调用的指令名集合。决定模型看到的工具 schema、PLM 注入的工具函数与 Core 实际接受的指令三处；宿主控制台的工具表始终是全量。旧对话（无 caps）默认全部 10 条。

**模块导入白名单 (Import allowlist)**:
对话可 import 的宿主模块名集合（`caps.imports`）。可导入宇宙是宿主模块目录（`avm/modules.py`）；基线 `math`/`json`/`re` 不可裁剪、所有 Python 对话可用，其余模块按白名单授予。每个 PLM 实例拿到的是裁剪过的只读模块视图（`GuestModule`），不是宿主真模块；`$MEM.module_catalog` 设备给出目录，`$MEM.caps.<cid>.imports` 给出本对话授予面。目录可在运行期经 `$MEM.module_loader` 追加（注册只影响之后创建的新对话；`-1` 操作员对话例外，始终按当前完整目录刷新）；注册描述随快照/journal 恢复。

### 安全

**Capability 模型**（机制层已实现；节点级内存访问权限仍在设计；完整说明见 [docs/capabilities.md](docs/capabilities.md)）:
AVM 的安全基础。对话不知道内存地址就无法访问——不存在遍历根目录的操作。对话持有一份**对话能力（caps）**：模式（内核态/用户态）、组、根表、工具集与 `whoami_fields`。用户态对话看不到 `$MEM`，只知道自己的根表（软件授予的根、只读 `caps` 自述根与固定 `whoami` 根）。链接是"特定节点引用"的实现方式：内核态把真实地址或设备挂载为链接，对话只能通过链接访问目标内容，看不到真实路径。

**控制面 (Control surface)**:
`$MEM.control` 命令设备是内核唯一的控制写入口。写入一个 JSON 对象、一次一个动作（八条动作：对话 groups/roots/meta、监听器 priority/enabled、根注册表），未知动作与未知字段默认拒绝。动作直接改 Core 运行时对象，不在内存树生成节点，也不进 `persist_to`；每条动作有语义日志效果（`conversation_roots` / `conversation_groups` / `conversation_attrs` / `listener_modify` / `root_registry`）。只有根表含 `MEM` 的内核态对话能命名它，且它不可授予。`$MEM.conversations` / `$MEM.listeners` / `$MEM.roots` 是只读观测设备，旧字段写路径返回 `Error:`。授权交给镜像层事件监听器：写入是普通 `memory_write`，`before` 事件 target 是 `$MEM.control`，payload 的 `content` 是命令 JSON，可被 `allow`/`replace`。

**文件安全性**（设计中，未实现）:
对话可以为其拥有的文件设定访问密码，阻止其他对话访问。可注册回调：当其他对话尝试访问受保护文件时，所有者获得通知。
_Avoid_: ACL、RBAC、权限位

### 错误与停机

分类判据是"这个错误能否由调用者输入决定"，处置分四处（机制细节见 [docs/runtime.md](docs/runtime.md) 的"错误输出"一节）。

**非法操作 (Illegal operation)**:
调用者输入在边界上可判定为不合法：缺必填参数、类型不符、枚举外、引用不带 `$`、地址语法错误、程序类型与 `model` 命名空间不配、向自己投递、向主对话发送、创建宿主独占 PLM。处置：拒绝并回一条 **`Illegal: ...`** 工具响应，状态不动，对话继续（改参数可重试）。参数 schema 只有一个来源（`Instruction.tool_def`）。
_Avoid_: 异常、报错、抛错

**异常返回 (Abnormal return)**:
操作合法而世界与期望不符：键不存在、索引越界、类型不符、链接无效、链接成环、设备拒绝、事件处理器失败。处置：容许异常值，返回带说明的结果——工具响应以 **`Error: ...`** 开头（换办法，不是重试同一参数）。
_Avoid_: 容错、兜底、吞掉

**内核恐慌 (Kernel panic)**:
六条具名内核不变量（调度互斥、活跃有来源、历史配对、值域、设备表一致、预算计数）之一被破坏。处置：记录监测帧后终止。出现即说明某条边界少了一条判定——可判定的输入不该走到这里。
_Avoid_: 崩溃、报错退出

**API 失败 (API failure)**:
外部 API 调用失败（缺 key、断网、超时、协议错误、限流、余额不足、上下文超限）。处置按原因分类：余额不足暂停执行；上下文超限跳过该对话（不关闭、回休眠、错误信息留在对话设备，回收/总结由软件任务处理）并继续其他对话；其余重试同一轮，重试次数超过 `Core.api_error_max_retries`（默认 5，即失败 6 次后暂停）后暂停。暂停由宿主恢复（`Core.clear_api_pause()`）；成功一轮后连续失败计数清零。宿主可用 `api_error_policy` 覆盖内置策略；内核自身不含终端逻辑。
_Avoid_: API 报错、接口异常
