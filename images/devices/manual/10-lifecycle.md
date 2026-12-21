# 生命周期与持久化

AVM 的持久化不是“把整个进程存下来”。内核只承诺：**已提交回合对 `$MEM` 的变更，以及各对话的消息历史、身份（规范空间路径、caps、attrs 等）与待发批次，重启后一致。** 运行态按数据重建；设备内部状态、未提交回合的副作用、宿主特权操作不在承诺内。

## 宿主的生命周期三段

```python
core = Core()                       # 1. 创建空核心（挂内核设备、装模型目录）
load_image(core, image_path)        # 2. 加载镜像（要求核心还没有对话）
start_core(core)                    # 3. 刷新模型目录、装 API 失败策略
core.run()                          # 4. 调度循环
```

- 镜像装载顺序：mem → plms/模型目录 → para → devices → security → init/guest。
- `load_image` 要求核心没有对话；宿主通常用 `boot(image, mode=...)` 一次走完。
- `start_core` 缺省拉一次上游 `/models`，失败只警告；缺省走内核内置 API 失败分类。
- 正常退出写 `persist_to`；声明 `snapshot_to` 时在安全点写快照。

## 启动模式

| 模式 | 世界来源 | 对话/事件配置/调度 | 日志 |
|---|---|---|---|
| `auto`（默认） | 快照可读则 `resume`，否则 `reset` | 同等价模式 | 同等价模式 |
| `resume` | 最近快照 + 日志尾部重放 | 从快照恢复，不跑 init | 续当前代际 |
| `reboot` | 最近快照的世界段 + 日志尾部世界类效果 | 全部丢弃，init 重跑；下一个内部标识序号来自快照 | 归档当前代际，开新代际 |
| `reset` | 原始镜像 | init 重跑 | 归档当前日志与快照，开新代际 |

- `resume` / `reboot` **需要可读快照**；没有快照直接拒绝并提示 `reset`。日志不能单独重建对话。
- `auto` 没有“镜像 + 日志重放”的冷启动路径。
- `reboot` 只重放世界类效果：`memory_set` / `memory_make` / `memory_delete` / `memory_attach` / `memory_detach` / `edit_metadata` / `device_mount` / `device_unmount` / `module_register` / `root_registry`。消息、批次、调度、对话创建/关闭、根授予、投递、事件配置效果一律跳过。
- `reset` 把当前日志与快照改名归档（`<base>.<generation><ext>`），开新代际；首次启动没有旧输入时留在当前代际。
- `reboot` 总是进入新代际，即使没有旧日志。

## 日志（journal）

- 一轮 = 一次推理 + 该轮产生的全部指令。执行完回到安全点、提交后才记一条记录。
- API 失败的重试/跳过回合与未捕获异常不提交；该回合视为未发生。
- 记录形状显式版本化，**当前为 v6**：`{"v": 6, "generation", "seq", "at", "changes": [...]}`（另有内部对话标识字段，只用于宿主持久化，不出现在模型可见视图）。旧版本/旧形状不读取也不迁移，启动报错并提示 `reset`。
- `changes` 按执行顺序：
  - `message`：本轮真正追加进历史的消息（工具响应、投递进来的用户内容、assistant 消息），按实际追加记。
  - `effect`：语义效果（内存写/建/删、edit_metadata、对话创建/关闭/删除、根授予、投递、事件配置变化、设备装卸、模块注册、根注册表）。
  - `batch`：待发批次变化（可能落在别的对话上）。
  - `scheduler`：调度增量（活跃/就绪/休眠/预算计数）。
- 日志是 JSONL，每行 flush；缺省每条 fsync，镜像 `meta.journal_sync="batch"` 时按 `journal_sync_turns` 批同步。
- 代际：每条记录带 `generation`；新代际从 `seq=0` 开始。`resume` 续代际；`reboot`/`reset` 归档旧日志开新代际。
- 重放按 seq 连续应用，不连续直接报错；同一段重放两次第二次是空操作。
- `snapshot_every=N`：每 N 个已提交回合写一次快照；崩溃后最多重放 N 个回合。写失败只警告，日志仍是依据。

## 快照（snapshot）

- `format="avm.snapshot"`、**`version=7`**（显式版本化；旧版本拒绝恢复并提示 `reset`）、`generation` 正整数。
- 内容：调度、内存、安全配置（根注册表）、`para_ref`、对话（含归属空间路径/成员名/待发批次）、`event_config`（事件配置版本 2：事件树节点与最终处理器）、设备表 `device_specs`、模块注册描述 `module_specs`、`seq`、`generation`、中断最近派发记录等。
- **快照不保存隐藏的宿主操作员对话本身**；以它为父的子对话会在恢复时挂回重建出的面板对话。隐藏标记在对话 `attrs`。
- 快照是日志的缓存，不是唯一依据：正常恢复 = 快照 + 日志尾部重放；没有快照就没有可恢复的对话态。
- 恢复设备时用来源表的 `sha256` 重算设备文件；不一致/缺失 → `SnapshotError`，明确失败，不静默跳过。审批哈希只是历史事实，不参与本次核对。
- 恢复模块时重新加载宿主文件/模块；文件缺失按恢复失败处理。
- 恢复顺序：清空调度/对话/事件配置 → 换内存树 → 按设备来源表重建设备并重物化挂载点 → 重建模块 → 重建对话与归属路径/父子引用 → 恢复事件配置（不运行处理器、不重放通知）→ 安全配置/para/内部标识序号/中断记录 → 安全点自检。
- 事件配置版本为 **2**；事件树节点、处理器代码/导入快照、最终处理器槽位随 `event_config` 与日志 `event_config_replace` 持久化。行为日志只在运行期，恢复后为空。

## 什么能活过重启

**硬承诺**：

- 已提交回合对 `$MEM` 的变更（数据与程序）。
- 各对话的消息历史、身份（规范空间路径、对应位置、para、caps、attrs）、待发批次。

**软承诺（重建结果，不是逐字段契约）**：

- 事件树与最终处理器配置、调度队列、设备表按日志/快照重建。
- LLM 对话沿用消息历史；Python 对话重放 system 消息（setup），命名空间变量不恢复。
- 设备实例重新构造；设备内部状态不序列化。
- 运行期注册的模块描述恢复，文件/模块重新加载。
- 处理器行为日志不持久化；通知不重放。

**不承诺**：

- 设备内部状态与设备副作用。
- 未提交回合的副作用（可能已经发生，日志里没有）。
- 宿主特权操作（控制台屏蔽、直接改配置、外部输入中未读部分）。
- 调度队列逐字段一致、事件历史、监测帧、临时缓存。
- 生成器挂起状态：一次工具调用中途崩溃/恢复，当前程序丢失。

## guest 角色与严格调度

镜像 `meta.guest_programs` 把角色名映射到程序节点：

```json
{"resume": "$MEM.sys.programs.resume", "shutdown": "$MEM.sys.programs.supervisor"}
```

- 角色限定 `resume` / `idle` / `shutdown`；宿主的中断向量名就是角色名。
- 冷启动在 init 之后按固定顺序 `resume` → `idle` → `shutdown` 创建内核态对话，写 `attrs["guest_role"]`，注册同名中断向量。
- `resume` 冷启动休眠，只在 resume 模式由宿主 `resume` 中断唤醒；payload 带 `last_exit`。
- 声明了任意 guest 角色 → 启用严格调度。
- resume 恢复时按 `attrs` 找回对话；声明的角色在快照里找不到、或同一角色多个对话 → 拒绝启动，不允许补建，只能 `reboot`/`reset`。
- 快照里有、镜像不再声明的角色：告警，对话按普通对话保留，不注册向量。

**严格调度下的空闲**：

```text
活跃为空、就绪为空、无待派发中断 = 空闲
```

- 空闲是 guest 活体错误：Core 向 `idle` 向量派发。
- console 宿主把 `idle` 向量注册为面板对话：面板在操作员通道上阻塞等待，系统就处于空闲态。
- 镜像也可以声明 `idle` guest 作为无面板宿主的 fallback。
- 派发后仍无法离开空闲（无向量/处理程序没让系统离开）→ `KernelPanic`。
- 嵌入式宿主没声明 guest、也没注册 idle 向量：队列空即 `run()` 返回（不启用严格调度）。

## 关机预算

宿主请求关机且镜像声明了 `shutdown` 角色时打开：

- stopping 期间，非 shutdown 对话不再各自拥有预算，而是共享一份固定的 `instruction_budget`（不随对话数扩大）。
- 它们的指令从这份池里扣；用尽时 Core 在安全点补一枚 `shutdown` 中断，把执行权交给 guest-shutdown，池续满。
- guest-shutdown 是内核态进程管理，自己的指令不扣预算。
- stopping 期间系统先进入空闲时，空闲也派给 `shutdown` 中断，而不是面板；处理程序跑过一次且没写 off 时不重复派发，避免空转。
- 这套机制不依赖 guest 钟、VM timer 或宿主墙钟轮询。

## 断电边沿

- VM 唯一读取的 OS 节点是 `$MEM.sys.power.state`（断电寄存器）。
- 只有 `非 off → off` 的一次跳变才算断电请求；启动时恢复出来的存量 off 不算（否则一上电就退出）。
- 看到边沿后 `run()` 在安全点返回；宿主写快照与 `persist_to` 后退出。
- VM 不写 `clean`、不碰 `$MEM.sys.boot.*`；脏关闭判定属于 OS 数据面。
- 重复关机仍能产生边沿：resume 由 guest-resume 复位 `"on"`，reboot/冷启动由 init 复位。

## 强制退出

- `force_stop_after` 秒后允许 `POST /api/system/force-stop`。
- force-stop **不写快照、不写 clean**，直接退出；响应 `{"status":"force-stopped","snapshot_written":false}`。
- 只在“已请求关机且等满秒数”后放行，防止顺手杀掉还在收尾的系统。

## 调试用单对话检查点

- `Core.save_conversation(路径, 保存路径)` / `restore_conversation(path)`：保存/恢复单个 LLM 对话；检查点含 caps/attrs；恢复后重新登记，模型可见坐标仍由归属位置决定。
- `--checkpoint-in` 只用于冷启动（`reset`；`auto` 无快照时等价 reset）；`resume`/`reboot` 同时给会报错。
- 终端输入 `/save` 在输入前保存当前活跃对话，对话感知不到。
- 检查点 v1 不支持 Python 对话。

## 恢复报告

`boot` 把 `recovery` 写到 `core.recovery`（宿主可读，不进 `$MEM`）：

```text
mode / source(cold|snapshot) / world_source(image|snapshot|snapshot+journal)
snapshot_seq / replayed / world_effects / generation / 内部标识序号计数
guest_programs(角色→内部标识) / interrupt_vectors / last_exit(normal|forced|unknown)
restored(数量，仅展示) / warnings
```

`last_exit` 只是数据：VM 不替 OS 写 `$MEM.sys.boot.*`。guest-resume 的 payload 会带上它。

## API 暂停与生命周期

- 余额不足/连续失败超限 → `core.paused=True`，`run()` 在安全点返回，不抛异常、不写快照、不关闭对话。
- 宿主负责恢复：`clear_api_pause()` 清暂停并重置该对话的失败计数，再进 `run()`。
- console 宿主恢复时先看隐藏的操作员对话有没有待处理行为，有就让面板跑一轮再回原对话。
- 暂停期间请求关机会先清暂停、唤醒主线程，让 shutdown 中断能在安全点派发；force-stop 仍按秒数放行。
- 上下文超限不暂停整个系统：只跳过该对话（普通对话回休眠；亚对话给父 `Error:` 后删除）。

## 一句话

**日志（v6）是权威，快照（v7）是缓存；事件配置版本 2；已提交回合的 `$MEM`、历史、身份与批次能活过重启；其余都按数据重建。** 需要跨重启的东西写进 `$MEM`，不要藏在 Python 变量、设备内部状态或事件里。
