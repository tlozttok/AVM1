# Research Desk (研究工作台) 1.0.0

面向可追溯的研究过程，而非自动搜索论文或代写研究结论。课题成员可以按同一 JSON 契约登记证据、预先写下假设及实验协议、保留失败实验、复核与阶段结论；后来加入的成员从记录中获取项目特有的知识，不需要把完整旧对话转发给它。

## 安装与启动

- 包目录 `packages/researchdesk`，清单格式 `avm.os-package` v1；只有 `manifest.json` 和 `data.json` 被 pkgrepo 接入。program.py 是便于人审阅的同一程序源文件，不由设备执行。
- 用 AVM 软件管理器装载包到 `$MEM.home.installed.researchdesk`，其 manifest 入口为 program、runtime=command，无 host 设备或安装脚本。用管理器启动该入口，参数为 `plm.command`，授予用户态对话根 `$app -> $MEM.home.installed.researchdesk`。
- 若从面板手动启动已安装的包：`create_cmd` 的 system_ref 为 `$MEM.home.installed.researchdesk.program`，para_ref 为已存在的 plm.command 参数节点（base 的 `$MEM.sys.para.builder` 可用）。对话初始休眠；内核态通过 `$MEM.control` 的 `set_conversation_roots` 授根，再投递命令。
- 启动后向软件对话 `send_instruction` 投递 `help` 即可查看命令。送达只表示投递成功；看软件对话本轮最后一个非空 assistant 消息取得 JSON 结果。使用管理器时遵循管理器自己的异步 send/status 契约。
- 本包只使用 memory_read / memory_write，状态仅在 `$app.state`，不会加载宿主模块、读宿主文件、搜索互联网或调用 AI API。记录内容和文献真实性由登记人负责。

## 实例：从假设到复核

在刚安装的空状态中，按下面顺序逐条向软件对话投递。以下为**虚构的测试材料**，不是实际已发生的实验结论。

```json
{"action":"project_add","title":"事件唤醒","question":"事件通知是否减少不必要的模型调用？"}
{"action":"evidence_add","project":"P1","source_type":"observation","locator":"synthetic/baseline/log","summary":"测试基线 12 次调用","limitations":"单次测试；未经独立复现"}
{"action":"hypothesis_add","project":"P1","claim":"事件通知减少模型调用","test":"比较相同工作负载的调用次数","falsifier":"调用数没有下降","basis":["E2"]}
{"action":"experiment_plan","project":"P1","hypothesis":"H3","title":"重放相同工作负载","method":"分别用轮询与事件通知执行","comparison":"两组使用同一份输入","metric":"提交的模型调用次数","expected":"事件通知组少于 12 次"}
{"action":"experiment_result","project":"P1","experiment":"X4","outcome":"observed","observation":"测试组 5 次调用","deviation":"无已知偏离","evidence":["E2"]}
{"action":"review_add","project":"P1","hypothesis":"H3","experiments":["X4"],"support":["E2"],"verdict":"supports","reasoning":"5 小于 12；只是初步证据","alternative":"可能受队列时序影响","next_check":"复现多个输入种子","reviewer":"reviewer-A"}
{"action":"conclusion_add","project":"P1","reviews":["R5"],"statement":"单次比较支持初步假设","uncertainty":"没有重复试验或误差范围","next_step":"多次独立重复"}
{"action":"summary","project":"P1"}
{"action":"search","query":"队列","project":"P1"}
{"action":"export","project":"P1"}
```

ID 为全局递增序号，类型前缀 P=课题、E=证据、H=假设、X=实验、R=复核、C=结论。实际请使用每次返回的 record.id，勿假定既有 ID。一次实验计划在写入成功前不会修改已有记录；结果提交后保留原计划，拒绝覆盖；复测请新建计划。复核为新增记录，不覆盖早期复核。阶段结论始终是 provisional，不冒充独立验证结论。

## JSON 命令契约

| action | 关键字段 |
|---|---|
| project_add | title, question, 可选 scope |
| evidence_add | project, source_type (paper/dataset/code/observation/note/other), locator, summary, limitations, 可选 accessed |
| hypothesis_add | project, claim, test, falsifier, 可选 basis（证据 ID 数组） |
| experiment_plan | project, hypothesis, title, method, comparison, metric, expected, 可选 protocol_version |
| experiment_result | project, experiment, outcome (observed/failed/inconclusive), observation, deviation, 可选 evidence |
| review_add | project, hypothesis, verdict (supports/challenges/mixed/insufficient), reasoning, alternative, next_check, reviewer, 可选 experiments/support/contradict |
| conclusion_add | project, reviews（至少一条）, statement, uncertainty, next_step |
| get | id |
| list | 可选 project/kind, offset（默认 0）, limit（默认 20，最大 50） |
| search | query, 可选 project/kind/offset/limit；对字符串字段全文匹配 |
| summary | project；返回计数、最近复核、待做实验、阶段结论 |
| export | 可选 project/kind；返回相应全部记录 JSON |
| help | 命令契约 |

写入成功返回 `{"ok":true,"revision":N,"record":{...}}`；失败返回 `{"ok":false,"error":"..."}`，不写状态。可在写命令中附带 expected_revision，过期 revision 被显式拒绝；它不是硬件级原子 CAS。一次命令先读状态再在本地校验，写操作只提交一个字符串节点。课题间不能互引，防止意外串档。状态有 200 条记录、250000 字符的上限。

## 交给 AVM 中的研究者和独立复核者

建议软件管理器保持同一已安装实例只有一个写入口。研究员对话可按上表发送 JSON 命令给软件对话，由拥有读取权限的操作者或管理器确认结果与 state；当前包不提供自动回复路由。内核态可以另外给独立复核者授予指向此包的根并仅提供 memory_read，令其读取 $app.state 的结构化记录。避免为读者授 memory_write；不要求内核权限。复核者提交新的审阅建议时，请经本包的唯一写入口使用 review_add，而不是直接修改 state。

可复制研究员程序提示：

> 你负责一个明确课题。回答之前读取项目当前研究记录，分辨操作者实测数据、论文引用、主观解释和待验证假设。只登记真实提供的信息，不捏造来源。写实验时先登记 experiment_plan 再填写结果；无数据时保留待查问题。请按 researchdesk 的 JSON action 契约提交，每次等待结果后再使用返回的 ID。阶段结论要关联真实复核记录并列出不确定性。无需取得宿主或内核权限。

可复制复核者程序提示：

> 你是后加入的独立复核者，只读取获授权的 $app.state；不要编辑原记录，也不要把登记证据当作已验证事实。选择一个假设，逐一检查 falsifier、实验计划与实际偏离、支持与反对证据，提出独立反例或替代解释。输出符合 review_add 的 JSON（project/hypothesis/verdict/reviewer/reasoning/alternative/next_check，按存在的 ID 关联 experiments/support/contradict）。若来源或实验缺失，使用 insufficient，不发明证据或从登记数量推断真伪。

## 验证与限制

从项目根以当前 avm 环境运行：

```powershell
python -B -m pytest -q -p no:cacheprovider packages/researchdesk/test_researchdesk.py
```

测试通过原生 pkg_repo、显式节点解析、实际 Core/PLM.command、用户态能力及动态根授予执行流程；包含成功链路、输入错误与跨课题/越权失败、新对话读取已有状态。没有真实 AI API 请求。这里没有权限防止已获整个 $app 写权限的用户态程序故意篡改整个状态，也没有多写者并发锁；请由管理器控制写入口。没有来源真实性验证、PDF 解析、网络检索、自动统计分析或永久删除命令。归档通过 export 获取结构化文本；重启恢复依赖 AVM 镜像自己的 journal/snapshot。