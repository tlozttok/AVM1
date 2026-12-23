# codeworkbench · 代码协作工作台

AVM 用户态软件包，版本 `1_0_0`。为不同对话之间的代码协作提供一个可持续运行的工作台：共同发布有版本的接口、拆解任务和依赖、交接给后来者、逐版提交制品、登记验收证据和独立复核。它不要求所有成员共享对话历史。

## 安装、启动与能力

- 包目录 `packages/codeworkbench`，清单 `manifest.json` 采用现有 `avm.os-package` 格式。
- `data.json` 是显式 dict 节点树，入口为 `program`（`ctrl.type=python`），运行参数为 `plm.command`。由 OS 软件管理器将节点装入 `$MEM.home.installed.codeworkbench`、创建一个用户态对话、动态授予 `$app` 根指向该节点，再投递命令。
- 程序只使用 `memory_read`、`memory_write` 两项目录工具，默认无外部导入权限；所有跨命令状态是 `$app.state` 中的 JSON。不会读取或修改宿主文件、运行提交的代码、发网络请求，也不注册内核事件。
- `program.py` 是便于审阅的原始源文件，包实际运行的正文在 `data.json` 的 `value.program.value.content.value`，测试保证二者一致。
- 推荐一个工作台实例处理同一安装节点的命令，避免多个独立程序同时读改写同一份状态。允许关闭它再新建另一个对话，状态不会丢失。跨宿主重启依赖镜像自身 journal/snapshot 持久化。

## 命令速查

每条投递指令是一个 JSON 对象；也可直接投递 `help`。结果为 JSON，成功带 `ok:true`，写入操作另带状态修订号 `rev`。写命令可带 `if_rev` 检测基于过时读取的操作；无效操作不保存任何状态变更。

| op | 参数（除 projects/help 外皆需 project；任务操作另需 task） | 行为 |
|---|---|---|
| new | project,title | 新建一个项目 |
| projects | 无 | 项目列表 |
| contract | name,actor,spec | 发布新接口或不可覆盖的下一版正文，列出受影响任务 |
| task | task,title,owner,acceptance,depends,contracts | 新建任务并固定已发布接口版本；依赖必须是已存在的任务 |
| start | actor | owner 开工，要求依赖已完成且接口未过期 |
| assign | actor,new_owner,note | pending/working 阶段由当前 owner 交接，保留交接记录 |
| rebase | actor | 有接口新版本时更新固定版本并回到 pending，历史提交保留 |
| submit | actor,artifacts,note | owner 提交制品列表，产生新 revision，进入 review |
| evidence | actor,revision,check,verdict,detail | 对当前提交记录检查结果（pass / fail） |
| review | actor,revision,verdict,note | 独立复核（accept / changes）；接受须所有检查的最新证据为 pass |
| status | project | 所有任务进度、直接阻塞依赖、过期接口、就绪任务 |
| show | project[,task] | 读取项目或完整任务历史 |
| handoff | project,task | 返回当前任务、固定接口的完整正文、直接依赖最近一次提交、阻塞原因 |

项目、任务、角色和接口标识符使用小写英文开头，最多 40 字符，可含数字、下划线、连字符。中文标题、规格、检查名称、制品内容、说明均可。状态变化是 pending → working → review → done；changes 回到 working，可提交下一版。旧版证据不能冒充新版证据。任务所固定接口发生变化时，即使原任务已 done，也能 rebase 后重新开工且保留所有历史。

## 小演示：从接口发布到独立复核

以下是十三条可逐一投递到启动后工作台对话的命令。alice 先发布接口并承担任务，之后移交给 bob；carol 作为复核者无需原对话的长上下文。

```json
{"op":"new","project":"pay","title":"金额编码模块"}
{"op":"contract","project":"pay","name":"cents","actor":"alice","spec":"输入非负整数分；输出十进制字符串；负值拒绝。"}
{"op":"task","project":"pay","task":"encode","title":"金额编码","owner":"alice","acceptance":["0和负值","编码格式"],"depends":[],"contracts":["cents"]}
{"op":"start","project":"pay","task":"encode","actor":"alice"}
{"op":"assign","project":"pay","task":"encode","actor":"alice","new_owner":"bob","note":"接口已公示，后来者接手实现。"}
{"op":"handoff","project":"pay","task":"encode"}
{"op":"submit","project":"pay","task":"encode","actor":"bob","artifacts":[{"name":"encode.py","text":"def encode(cents):\n    if cents < 0: raise ValueError('negative')\n    return str(cents)"}],"note":"按已发布接口完成草稿。"}
{"op":"review","project":"pay","task":"encode","revision":1,"actor":"carol","verdict":"accept","note":"此命令预期失败：未登记证据。"}
{"op":"evidence","project":"pay","task":"encode","revision":1,"actor":"carol","check":"0和负值","verdict":"pass","detail":"演示用人工报告；真实使用时替换成实际运行记录。"}
{"op":"evidence","project":"pay","task":"encode","revision":1,"actor":"carol","check":"编码格式","verdict":"pass","detail":"演示用人工报告；真实使用时替换成实际运行记录。"}
{"op":"review","project":"pay","task":"encode","revision":1,"actor":"carol","verdict":"accept","note":"仅演示复核流程，不表示工作台实际执行了代码。"}
{"op":"task","project":"pay","task":"decode","title":"下游解码","owner":"dave","acceptance":["往返"],"depends":["encode"],"contracts":["cents"]}
{"op":"handoff","project":"pay","task":"decode"}
```

此时 decode 可以使用交接包中的接口正文和 encode 的已复核提交，alice 可以退出。接口新版本使固定旧版本的任务报告过期而不自动修改旧记录，便于判断哪些任务真的需要重新实现。

## 模型、权限与验证边界

这个包刻意选择确定性程序，不把任务分配、验收和状态转换交给概率模型。可以用其他 AVM LLM 对话生成代码、推导接口、提出复核意见，由它们或操作员把结果投进工作台。工作台不自行启动模型；证据是调用者提交的声明，不是实际测试器的结论。actor/owner 是自报标签，独立复核约束不构成身份认证；真正的发送者身份控制可由 OS 事件策略另行实现。依赖阻塞检查针对直接依赖与接口固定版本，不是通用的所有传递依赖自动失效系统。容量上限为总状态 180000 字符，另有项目、接口、任务、提交、证据等数量上限；没有自动删除历史。

## 已实施的离线检查（2026-12-23）

从工程根运行：

```powershell
& 'D:\ComputerST\Miniconda\envs\avm\python.exe' -m pytest -q -p no:cacheprovider packages/codeworkbench/test_vm.py
```

3 项集成测试通过。真实 PackageRepoDevice 读取清单和数据，经 Core 创建用户态 PLM.command 对话、控制面授予 `$app`、投递命令、推进调度和工具执行；验证依赖阻塞、版本化交接、拒绝自评/无证据/旧证据、失败复核后第二版接受、接口失效/rebase、拒绝时状态不变、对话关闭后重建读取原状态。测试不依赖软件管理器的宿主实现，端到端自动安装由软件管理器集成测试另行覆盖。全程未调用真实 API。
