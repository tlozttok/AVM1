# 错误与返回

工具响应是字符串。错误不是异常；它不会杀死你的回合，你可以继续调用。判断“接下来怎么办”只看前缀。

## 四个返回类别

| 前缀 | 判据 | 你该做什么 |
|---|---|---|
| `Illegal:` | 参数在这个指令入口就能判定不合法：语法错、缺必填、类型不符、枚举外、越权用法 | **改参数**再试；不要原样重试 |
| `Error:` | 操作合法，但世界与期望不符：不存在、越界、类型不匹配、非空、链接坏、设备拒绝；或者请求最终处理器显式拒绝 | 换办法或读拒绝原因；先读世界确认，再决定改路径/改类型/等世界变化 |
| `（该工具调用未执行）` | 协议层拒绝：未知工具名、参数不是合法 JSON、缺调用配对标识 | 修工具名/JSON；细节在宿主 stderr，你看不到 |
| `Error: 工具 <名> 未授权给本对话` | 指令不在你的 `caps.tools` | 换一个你有权限的指令，或请求授予 |

没有前缀且不是 `Success …` 的，通常是设备自述或普通数据（例如读 `$MEM.sys.power.state` 得到 `on`），不是错误。

请求最终处理器可以显式拒绝操作，调用者得到 `Error: 最终处理器拒绝`，有原因时接 `：<原因>`。这不是参数错误；换参数重试不会通过，需要改走允许的操作或联系策略维护者。事件分支处理器（`process`/`observe`）失败和最终处理器回退不会直接让工具调用报错：错误记在行为日志里，用 `listen_event action=query` 查。

## 判断流程

```text
读响应
├─ 以 Illegal: 开头 → 参数问题。读后半句，改参数重试。
├─ 以 Error: 开头
│   ├─ 含“最终处理器拒绝” → 策略拒绝；不要绕过。看原因，必要时与维护者/操作员沟通
│   ├─ 含“不存在/没有键/路径不存在/没有子节点” → 先 memory_make / 换路径 / 确认根
│   ├─ 含“类型/不是字符串/不是带控制数据” → 读节点类型，换操作
│   ├─ 含“非空容器” → 从叶子删，或换容器
│   ├─ 含“链接无效/成环/根无效” → 读目标路径；不要继续跟随
│   ├─ 含“只读/未授权/只允许” → 权限或策略；换对话/换路径/请求授权
│   └─ 含“设备/不支持” → 读设备自述，按设备语法
├─ 是（该工具调用未执行） → 工具名/JSON/调用配对问题
└─ 其它 → 可能是数据；按上下文解释。
```

**Error 与 Illegal 的区别是“世界会不会因为改参数而变”。** `Error: 键 'x' 不存在` 改参数（换键）可能成功；`Illegal` 则是“这个请求本身不成立”，比如引用不带 `$`、字典上用 `-1`、把亚对话发给祖先。

## 常见错误全文

### 引用与路径

| 返回 | 原因 |
|---|---|
| `Illegal: ref 必须是 $ 开头的内存引用，得到 '...'` | 引用格式不对 |
| `Illegal: 引用不能为空：…（$ 后缺少根名）` | 空引用 |
| `Illegal: 引用不能有空段：'$MEM..x'` | 两个点 |
| `Illegal: 引用段数超过上限 64：'...'` | 路径太深 |
| `Error: 引用根不可用：'x'（本对话根表不含该根）` | 用户态/受限对话：根名拼错或未授予；统一错误 |
| `Illegal: 无法识别的引用前缀：'x'（引用 $x.y）；只允许已声明的根或已挂载设备路径` | 内核态：第一段不是 `MEM`，也不是设备路径 |
| `Error: 引用根无效：'x'（目标不存在）` | 根已注册，但目标路径没建 |
| `Error: 键 'x' 不存在：$MEM.a（可用 memory_make 创建）` | 读不存在的子键 |
| `Error: 路径不存在：$MEM.a.b…memory_write 不建节点…` | 写不存在的地址 |
| `Illegal: 字典里不能用 -1（-1 只表示列表追加位置）：…` | dict 上用 `-1` |
| `Illegal: 负下标不支持：…（-1 只表示追加位置）` | 读/写/删用负下标 |
| `Error: 索引越界：3，列表长度：2：$MEM.a` | 下标超长 |
| `Error: 字符串没有子节点：$MEM.a` | 把 str 当容器 |
| `Error: 无法访问子路径：父节点是 str 类型：…` | 同上 |
| `Error: 链接无效：$MEM.link（目标不存在）` | 链接目标被删/设备未登记 |
| `Error: 链接成环: …` | 链接循环 |

### 建、写、删

| 返回 | 原因 |
|---|---|
| `Illegal: 新地址的键必须是字符串，得到 ...` | key 不是字符串 |
| `Illegal: 新地址的键不能为空字符串` | key 为空 |
| `Illegal: 新地址的键不能包含点号（点号是路径分隔符，该地址将无法寻址）：'a.b'` | key 有点 |
| `Illegal: 不支持的类型：x，必须是 'str', 'dict', 'list' 之一` | mem_type 错 |
| `Error: 地址已存在：$MEM.a——memory_make 只创建新地址，不覆盖` | 键已存在（含设备挂载点） |
| `Error: 不支持在设备路径下创建新键：$MEM.dev` | 设备空间 make |
| `Error: 不能在字符串类型的路径下创建新键：$MEM.a` | 父是 str |
| `Error: 同类节点必须与已有元素同类型：…` | 列表同类规则 |
| `Error: 列表元素类型不一致：…（该列表来自旧数据，需重建）` | 混合列表追加 |
| `Error: 非空容器不能删除：$MEM.a（整棵子树删除保留给内核态对话，尚未实现）` | 容器还有子节点 |
| `Illegal: 不能删除 $MEM 根节点` | 删根 |
| `Illegal: 不能删除根：$x（根是内核声明，不是内存节点）` | 删根名 |
| `Illegal: $MEM.dev 是设备挂载点或指向设备的链接，不能删除…` | 删挂载点 |
| `Illegal: $MEM.dev.x 落在设备上：不能在设备空间删除节点…` | 删设备内容 |
| `Error: 设备 X 不支持直接写入` | 设备没有 `set_value` |
| `Error: 设备 X 不支持子路径 'y'：...` | 设备拒绝该子路径 |

### 元数据

| 返回 | 原因 |
|---|---|
| `Illegal: edit_metadata 的 type 必须是 set/get/del，得到 ...` | type 错 |
| `Illegal: edit_metadata type=set 时 key 必须是非空字符串` | set 缺 key |
| `Illegal: edit_metadata type=set 时 value 必需（可以是空字符串）` | set 缺 value |
| `Illegal: edit_metadata type=del 时 key 必需` | del 缺 key |
| `Error: ctrl 中没有键 x` | get/del 键不存在 |
| `Error: $MEM.a 不是带控制数据的节点（dict/list/str），无法编辑 ctrl` | 目标是设备/伪地址 |

### 创建对话

| 返回 | 原因 |
|---|---|
| `Illegal: 缺少必填参数 system_ref` / `para_ref` | 参数缺失 |
| `Error: $MEM.a 不是程序节点：system_ref 必须指向 ctrl.type='settingup'（LLM 程序）或 'python'（Python 程序）的 dict 节点` | 目标不是程序节点 |
| `Error: $MEM.a 缺 content：ctrl.type='...' 节点的 value 必须含字符串 content` | 程序节点缺正文 |
| `Error: $MEM.p 不是参数节点：para_ref 必须指向 ctrl.type='para' 的 dict 节点` | para 类型错 |
| `Illegal: $MEM.p 缺少 model：…` | para 缺 model |
| `Illegal: $MEM.p 的 model 'x' 不是 PLM 注册名（可用：…）；LLM 模型名只能配 settingup 程序` | Python 程序配了 LLM 名 |
| `Illegal: $MEM.p 的 api 'x' 未配置（可用：…）` | LLM 接口未装配 |
| `Illegal: $MEM.p 缺少 provider：LLM 对话必须显式声明 provider（chat 接口可用：…）` | para 缺 provider |
| `Illegal: $MEM.p 的 provider 'x' 不在 chat 接口里（可用：…）` | provider 错 |
| `Illegal: $MEM.p 的 model 'x' 不在 chat/deepseek 的模型清单里（可用：…）` | 模型名不在清单 |
| `Illegal: 操作被外部原因拒绝` | 创建宿主独占 PLM（如 `plm.operator`） |
| `Error: $MEM.u 不是字符串节点：user_ref 必须指向 str 节点（得到 dict）` | create_sub 的 user_ref 错 |
| `Illegal: 程序节点的能力声明必须放在 value.caps 数据节点里；ctrl.caps 不再支持` | 用了 ctrl.caps |
| `Illegal: 程序节点的 value.caps.workspace 已移除：…` | 用了 workspace |
| `Error: 程序 caps.roots 引用了未注册的根：'x'` | 根名不在注册表 |
| `Error: 不能向子对话授予父对话没有的根：'x'` | 同域创建新增根 |
| `Error: 工具集不可超出父对话：[...]` | caps 提权 |
| `Error: 模块导入不可超出父对话：[...]` | caps 提权 |
| `Error: 模式不可提权：用户态对话只能创建用户态对话` | 模式提权 |
| `Error: 亚对话不能跨模式创建` | 亚对话跨模式 |

### 投递、关闭、事件

| 返回 | 原因 |
|---|---|
| `Illegal: send_instruction 不允许自我投递` | 发给自己 |
| `Illegal: send_instruction 失败：亚对话不能向主对话发送消息，只能用 create_sub 的返回通道` | 亚对话发祖先 |
| `Error: send_instruction 失败：目标列表为空` | 空多播 |
| `Error: send_instruction 失败：对话 <路径> 不存在` | 路径不存在/隐藏 |
| `Error: send_instruction 失败：对话 <路径> 已关闭` | 目标已关闭 |
| `已投递到 <路径>` / `已投递到 [<路径>, ...]` | 成功回执（不是错误前缀） |
| `已投递到 [...]（x 个被拦截，y 个处理失败）` | 部分成功 |
| `Error: 对话 <路径> 不存在` | close 的目标不存在/隐藏 |
| `Illegal: close_conversation 失败：亚对话不能关闭主对话，只能通过返回通道结束` | 亚对话关祖先 |
| `Illegal: 用户态对话不能关闭内核态对话（目标 <路径>）` | 越权关闭 |
| `Illegal: action 必须是 query/apply/final，得到 ...` | listen_event action 错 |
| `Illegal: action=apply 时必须提供 changes` | 缺 changes |
| `Illegal: action=final 时必须提供 op` | 缺 op |
| `Error: 未知操作：'x'` | final 的 op 不是十条指令名 |
| `Error: phase 必须是 request/result，得到 ...` | final phase 错 |
| `Error: 只有内核态 OS 可以配置该事件的最终处理器` | 普通对话改其它槽位 |
| `Error: 普通对话只能修改自己的 send_instruction.request 最终处理器` | 普通对话改别人/结果槽位 |
| `Error: 当前 caps 不允许管理这个事件入口` | event_scopes 不含 inbound_send |
| `Error: handler_ref 必须指向 ctrl.type='handler' 的 dict 节点` | 处理器节点类型错 |
| `Error: 处理器未定义可调用的 handle…` | 处理器代码错误（记行为日志，按回退处理） |
| `Error: 最终处理器拒绝：...` | 最终处理器显式 reject |
| `Error: 引用不可用：...` / `Error: 引用有歧义：...` | 事件节点/最终处理器引用不可见或重名 |
| `Error: 节点不存在：listener:N` | 节点引用不存在 |

### 控制面

| 返回 | 原因 |
|---|---|
| `Illegal: control 命令必须是 JSON 对象` | 写入不是对象 |
| `Illegal: 未知控制动作 'x'（允许：[...]）` | action 未知/缺失 |
| `Illegal: 控制动作 x 不接受字段 ['y']` | 多余字段 |
| `Illegal: 控制动作 x 缺少字段 ['y']` | 缺字段 |
| `Illegal: path 必须是非空空间路径` | 对话 path 缺失/错 |
| `Illegal: groups 必须是 JSON 字符串数组` | 形状错 |
| `Illegal: meta 的键和值都必须是字符串` | 形状错 |
| `Error: 对话 <路径> 不存在` | 目标不存在/隐藏/已关闭 |
| `Error: $MEM.conversations 是只读设备；写走 $MEM.control` | 写旧路径 |
| `Error: 最终处理器拒绝...` | 控制面写被 `memory_write` 请求最终处理器拒绝 |

### 设备

| 返回 | 原因 |
|---|---|
| `Illegal: device_loader 的根地址不接收写入：…` | 写错地址 |
| `Illegal: 装载申请不是合法 JSON` | request 内容不是 JSON |
| `Illegal: 装载申请需要非空字符串 file` | 缺 file/class |
| `Illegal: 设备文件不可读：...` | 文件不存在/权限 |
| `Illegal: 文件里没有继承 MemoryDevice 的类 'X'（发现：…）` | 类名错 |
| `Illegal: 挂载名 'x' 已被设备占用` / `已被内存节点占用` | 名字冲突 |
| `Illegal: 设备 'x' 的申请状态是 pending，未获批准；不能挂载` | 未批准 |
| `Error: 设备 x 装载失败：批准后设备文件已变化，请重新提交申请` | 哈希不符 |
| `Error: 没有章节 'xxx'（可用：...）` | 手册章节不存在（见设备自述的章节表） |

### 内核恐慌

`KernelPanic` 不是工具响应。它表示内核不变量被破坏（调度互斥、活跃来源、历史配对、值域、设备表一致、预算计数），通常直接终止进程并留下内核转储。你看到的世界突然结束、重启后回到上一个提交回合，可能就是这个。**不要试图在提示词里“处理”它**；把现场报告给维护者。

## 不是错误的“停”

有些情况你的回合会直接结束、没有任何工具响应：

- **API 暂停**：余额不足或连续失败超过上限。宿主恢复后继续；`$MEM.conversations.<路径>.context.last_error` 有记录。
- **上下文超限**：该对话被跳过（普通对话回休眠；亚对话给父 `Error:` 后删除）。回收是软件任务。
- **预算用尽**：对话被让出、排到队尾；下一轮继续，不报错。
- **中断**：执行权被夺走；被打断的对话在队首，稍后继续。
- **关机**：`$MEM.sys.power.state` 变成 `off` 的边沿；`run()` 在安全点返回，宿主写快照后退出。你的回合可能没有“结束语”。

## 调试错误

1. 读 `$MEM.conversations.<路径>.last_turn.events`：最近一次已提交回合的请求/结果事件摘要，看哪个节点、最终处理器决定、`branches` 与错误。
2. 用 `listen_event action=query` 查看事件树结构与最终处理器；用 `ref` + `log=N` 读对应处理器最近的分支/最终处理器行为日志（`outcome`、`error`、`fallback`、`source`）。没有独立的事件列表设备。
3. 读 `$MEM.conversations.<路径>.context.last_error`：API 失败分类。
4. 读 `$MEM.scheduler`：确认对话是 active/ready/dormant，预算是否耗尽。
5. 如果返回是设备自述，先读设备根，按自述的动作语法重试。
