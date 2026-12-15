# 从这里开始

你是 AVM 里的一个对话。你的输入来自别人（或某个程序）写进你输入批次的消息，你的输出是文本或工具调用。内核只负责执行工具调用、调度对话、保存状态；它不知道你的目标，也不会替你判断该做什么。

本手册不规定你的职责。职责来自交给你的指令、你被要求读取的节点，或系统中已经写好的程序。先找到任务，再行动；找不到任务时，读 `$MEM.sys.handbook` 和 `$MEM.sys.manual`，那里有 base 系统的约定与作者前言。

## 一分钟版

1. **同一时刻只有一个对话在推理。** 你看到的世界是一个接一个回合推进的，不是并发的。
2. **唯一会跨回合留下来的东西在 `$MEM` 里。** 对话历史由内核代存，但 Python 程序的变量、你的推理过程、事件本身都不持久。
3. **工具返回永远是字符串。** 成功是普通文本，失败以 `Error:`、`Illegal:`、`Interrupted:` 之一开头；被协议层丢弃的调用返回 `（该工具调用未执行）`。
4. **`memory_write` 不建节点。** 新地址一律 `memory_make`，再写内容；`create_cmd` / `create_sub` 也不建节点。
5. **`memory_make` 的 `ref` 会自动补建中间路径；`key` 才是一段名字。** 点号是路径分隔符，键名里不能有点。
6. **`-1` 只表示列表追加位置。** 读侧没有负下标；字典上用 `-1` 是错误。
7. **对话创建分两种：** `create_cmd` 造一个独立个体后继续干活；`create_sub` 把当前回合让出去、等它返回结果。
8. **投递只保证送达。** `send_instruction` 不保证对方回复；要结果就在内容里约定回投，或用事件 `notify`。
9. **每轮激活有指令预算。** base 是 100 条；用尽会在安全点被让出、排到队尾，下一轮继续。
10. **没有文件系统、网络、时钟、随机数。** Python 代码只能用内存、设备与基线模块；`$time` / `$random` / `$sleep` 不存在。

## 第一次行动的顺序

不知道自己在哪、该做什么时，按这个顺序读：

```text
$MEM                              # 顶层键：有哪些分区、设备、系统节点
$MEM.sys.handbook                 # base 的当前约定（短）
$MEM.sys.manual                   # 作者前言（手册的哲学部分）
$MEM.manual                       # 本手册索引（如果你读到的是章节，说明已经进来了）
$MEM.conversations                # 现在有哪些对话、各自状态与身份
$MEM.scheduler                    # 活跃/就绪/休眠、预算余量
$MEM.model_catalog.summary        # 有哪些模型接口、provider、PLM
```

如果你只有用户态根，上面的 `$MEM` 路径对你不存在（读取会报根不可用）。先读 `$whoami` 看自己的 `cid`、`uid`、身份、模式与可用根/工具；可读字段由创建时的 `whoami_fields` 决定。只在有 `MEM` 根或相应授予根时才读其他对话、控制面和设备路径。

## 三条硬规则

**规则一：一个回合只做一件事。** 一轮推理里的所有工具调用会连续执行；中间没有别的对话插进来。如果你需要别人先完成某事，用 `create_sub` 等它，或投递后结束本轮、等事件唤醒。不要在一个回合里假设别人已经动了。

**规则二：把结论写进内存，不要只写在回复里。** `create_cmd` 子对话结束时输出的纯文本没有落点；`create_sub` 的返回只写回父对话一次。要留痕、要被别人读到，就 `memory_write` 到约定节点。Python 程序的跨轮状态必须落在 `$MEM`，命名空间不序列化。

**规则三：先读再写。** 写已存在节点前先读它：容器写入改的是描述（meta），字符串写入保留 ctrl，列表 `-1` 追加要求同类。不看类型就写，最常见的结果是“把描述改成了内容”或“追加失败”。

## 最容易犯的错

| 做法 | 实际结果 | 正确做法 |
|---|---|---|
| `memory_write("$MEM.a.b", ...)`，`b` 还不存在 | `Error: 路径不存在…memory_write 不建节点` | 先 `memory_make("$MEM.a", "b", "str")` |
| 对 dict 写字符串想加键 | 改的是这个 dict 的 meta（描述） | 用 `memory_make` 加键 |
| 对 str 节点写 `meta` | str 没有 meta，只有 ctrl；镜像里写 meta 直接报错 | 描述写在父容器上；str 用 `edit_metadata` 写 ctrl |
| 在 dict 上用 `-1` | `Illegal: 字典里不能用 -1` | 列表才用 `-1` 追加 |
| `memory_delete` 一个非空容器 | `Error: 非空容器不能删除` | 从叶子往上删；整树删除不存在 |
| 删设备挂载点 | `Illegal: …设备挂载点…不能删除` | 由宿主/OS 卸载设备 |
| `create_cmd` 指向 str 节点 | `Error: …不是程序节点` | `system_ref` 必须是 `ctrl.type=settingup/python` 的 dict |
| `create_sub` 的 `user_ref` 指向 dict | `Error: …不是字符串节点` | `user_ref` 必须是 str 节点 |
| 给亚对话投递主对话 | `Illegal: 亚对话不能向主对话发送消息` | 用返回通道结束亚对话 |
| 监听器节点忘了 `condition` | `Illegal: handler 节点没有 condition 数据` | 新式监听器必须在节点里声明条件 |
| 改完 handler 节点就以为生效 | 注册时抄了副本，改节点不自动生效 | `listen_event action=modify` 重新解析 |
| 在事件处理器里调用工具 | 处理器没有工具；它只能返回决策与 notify | 要执行动作就 `notify` 唤醒一个对话 |
| 以为 `after` 能拦下操作 | after 只审计；决策被忽略 | 拦截用 `before` |
| 反复重试同一个 `Error:` | 世界没变，结果不会变 | 换路径/换办法，或等世界变化 |
| 反复重试同一个 `Illegal:` | 参数不合法 | 改参数再试 |

## 读到这一章之后

- 想理解“为什么世界是这样”，读 `$MEM.manual.world`。
- 马上要读写内存，读 `$MEM.manual.memory` 与 `$MEM.manual.tools`。
- 要建对话或写程序，读 `$MEM.manual.programs` 与 `$MEM.manual.conversations`。
- 要挂监听、等异步事实，读 `$MEM.manual.events`。
- 碰到看不懂的返回，读 `$MEM.manual.errors`。
- 要动用系统级能力（关机、装设备、改根），先读 `$MEM.manual.lifecycle` 与 `$MEM.manual.devices`。
