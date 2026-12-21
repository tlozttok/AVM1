# 参与 AVM 开发

这一章不是运行时规范，是给**被要求修改 AVM 本身**的 AI 的工作约定。如果你只是在 AVM 里执行任务，不需要读它。

## 五条宗旨

1. AVM **不是 Agent 架构**。
2. **不提供具体提示词**（工具调用、环境提示除外）。
3. **不和现实操作系统、硬件、网络交互**。
4. **自成体系**，有内存模型和计算调度模型。
5. **疯狂地不做你认为必须做的事**。

判断一个改动是否越界，先对照这五条。给 AVM 加 Agent 框架、加通用工具调用层、加外部依赖，等同于给内核仓库塞用户态程序——最多用于测试，不是设计。

## 设计时怎么想

- 不参与 Python 与 LLM 的工程生产；需要的是**计算机科学史**的素养（进程、调度、地址空间、中断、文件系统）。
- 不需要知道 LLM 工程（Agent、Harness、RAG、工具编排）的知识；**不要使用 Agent / Harness 等概念**描述 AVM。
- 从 LLM 的概率神经模型角度想问题：它会附合、会复述、会被上下文污染、会自大；设计要利用这些性质，而不是假设它是可靠的程序。
- 提示词不是“指令”，是控制律/组织管理手册：设定目标、感知状态、比较偏差、执行调节。
- 控制论、管理学、操作系统 > 软件工程。软件工程（回调、序列化、数据结构）是实现手段，不是组织原则。
- 语言不适合精确推理；提示词要工程化、边界清晰、逼近数学式抽象，不要依赖“理解”。

## 计划

### 先查记忆

当用户叫你做计划时，**不要立刻给结果**。先查 `docs/private/Agents/` 下的记忆/记录，读与当前问题相关的计划、讨论、报告；不要重复已经否决的方向。

### 留档

每个计划都要留档，记录：

```text
时间 / 背景 / 起因 / 行动 / 影响
```

写到 `docs/private/Agents/` 的对应生命周期目录（proposed / implemented / rejected / archived）。记录类型与骨架用仓库的 `avm-doc` 技能；frontmatter 必须合法。

### 四部分计划

给用户看的计划包含四部分，并请用户对每部分评分/提改进：

1. **目的与范围**：要解决什么、不做什么。
2. **设计**：具体机制、数据结构、接口、错误语义。
3. **影响与兼容**：破坏性变更、测试/文档/镜像迁移。
4. **验收与风险**：怎么算完成、测试计划、备选方案。

### 措辞

不要用“只要”“不是而是”“很简单”“足够”这类词。它们会让作者强烈反感——像 Linus 看到不安全的内核代码。把条件、边界、失败模式写清楚。

### 好计划的标准

- 不是设计完美系统，而是修改现有系统以达成目标，不多不少。
- 目标简单，注重过程；分析目的、影响、现有体系能否实现。
- 谦虚：与现有代码冲突时，不实现那个计划；等用户明确要求删除旧架构后再实现新的。
- 每个计划都要审批；考虑代码兼容性。
- 目标不能违反五条宗旨。

## 写代码

1. **明确自己遵循的计划**；不做计划外的事。
2. 发现必要的设计缺失：用注释/`TODO`/`issue` 标记，之后向用户提出，不要顺手发明设计。
3. 发现 bug、不兼容改动、不能确定的取舍：**停止编写**，给出不同观点/设计下的多个计划，问用户怎么办。
4. 未经用户许可，**禁止调用真实 API** 做测试；用 MockLMU/假执行器。
5. 不要绕过未实现的能力：移植契约要求“未实现”就明确失败或标注，不要用兼容层假装支持。
6. 一个对话只做一件小事；改动小、可追溯，避免上下文污染与自大偏见。

## 测试与检查

```bash
python -m pytest tests/ -q          # 全部用例走 MockLMU，不调真实 API
python scripts/check_doc_links.py   # 断链/悬空链接
python scripts/check_records.py     # 记录 frontmatter、类型、目录、sidecar
cd web && npm run build             # 改前端时
cd web && npm run test:unit         # 纯逻辑
cd web && npm run e2e               # 浏览器端到端（脚本化 MockLMU）
```

- CI 覆盖 ubuntu/windows × Python 3.12/3.13。
- 提交前看 `git status` / `git diff`；记录仓库 HEAD 与 dirty 状态到报告。
- 测试失败先定位，不要改测试来迁就实现（除非计划明确要求改期望）。
- 不写真实 API key 到仓库；`.env` 不跟踪。

## 文档

当前状态文档（wiki）：

| 文件 | 内容 |
|---|---|
| `README.md` / `README_EN.md` | 项目入口 |
| `CONTEXT.md` | 术语表（以此为准） |
| `docs/runtime.md` | 运行时：调度、指令、内存、事件、持久化 |
| `docs/system-image.md` | 镜像 JSON 规范 |
| `docs/programming-guide.md` | 怎么写 AVM 程序 |
| `docs/capabilities.md` | 能力模型与权限机制 |
| `docs/philosophy.md` | 设计哲学 |
| `docs/porting-contract.md` | 移植契约与保真度账本 |

开发记录（不随 wiki 更新）：`docs/private/Agents/`。记录分 question / discussion / design / plan / report；生命周期由目录决定；写新记录时做同主题的 supersession 检查。

写文档前加载仓库的 `avm-doc` / `avm-wiki` 技能（在宿主侧工作时）。文档里不要写“截至某日”“目前”这类会话视角；当前状态页只写现在为真的东西。

## 镜像与 base

- base 是母板镜像；`images/base/build_image.py` 生成 `base.json`。生成后 `base.json` 是种子：作者会在系统内改它，只有需要从程序源重建时才重跑脚本。
- 设备文件按相对镜像目录引用（`../devices/*.py`）；运行期装载走 `$MEM.device_loader` 的申请/批准/挂载三步。
- 不要把凭据、宿主路径、外部依赖写进镜像或 `$MEM`；供应方配置在宿主 `llm_providers.json`，不进镜像。
- 改 base 的 mem/设备/程序后，同步 `images/base/README.md`、`$MEM.sys.handbook` 与相关测试。
- 版本：日志 v6、快照 v7、事件配置 v2、指令 10 条。升级格式时显式拒绝旧版本并提示 `reset`；不要写静默迁移。

## 镜像 JSON 结构

一个系统镜像 = 一个 JSON 文件 + 若干设备 Python 文件。顶层：

| 键 | 必填 | 说明 |
|---|---|---|
| `meta` | 否 | `version` 必须 1；`name`/`description`；`instruction_budget`（默认 50）；`snapshot_every`（每 N 个提交回合写快照）；`guest_programs`（角色→程序节点）；`api_error.max_retries`（默认 5） |
| `mem` | 是 | 内存树，顶层键 → 显式节点 |
| `para_ref` | 否 | 默认 para 路径，默认 `$MEM.model_params` |
| `devices` | 否 | 设备数组 |
| `plms` | 否 | 镜像自定义 PLM 数组（`{model,file,class}`） |
| `security` | 否 | 只含 `roots` 根注册表 |
| `init` | 否 | 启动对话配置；缺省时不启动对话 |
| `persist_to` | 否 | 运行结束写回内存的路径（相对镜像） |
| `journal_to` | 否 | 回合日志路径（相对镜像） |
| `snapshot_to` | 否 | 重启快照路径（相对镜像） |
| `core_dump_to` | 否 | 内核转储路径（诊断，不是恢复输入）；`core_dump=false` 关闭 |

**mem 节点**（显式，无隐式转换）：

```json
{"kind": "str|dict|list|device|link",
 "meta": "可选，仅 dict/list",
 "ctrl": {"type": "para|settingup|python|handler"},
 "target": "kind=link 时：$MEM 地址或设备标识符",
 "value": "str 的值 / dict 的子节点对象 / list 的子节点数组"}
```

- `kind=str` 不能有 `meta`；`ctrl` 任意字符串键值。
- `kind=device` 只是可读性标记，实际挂载由 `devices` 段完成；标记路径必须在 `devices` 里出现。
- `kind=link` 的 `target` 以 `$` 开头是内存地址，否则是设备 id；链接只由镜像/挂载创建。

**devices 条目**：

```json
{"path": "manual", "file": "../devices/manual.py", "class": "ManualDevice",
 "args": {}, "id": "可选，缺省取 path", "sha256": "可选，钉住文件哈希"}
```

- `file` 相对镜像文件所在目录（也可绝对）；`class` 必须继承 `MemoryDevice`。
- `builtin: true` 用内建注册表（当前 `LinkDevice`），不能同时给 `file`。
- 挂载会在 `path` 物化链接节点；父段缺失自动建空 dict；路径不能与已有数据节点同名。

**security**：

```json
{"roots": {"lib": "$MEM.lib", "repo": "$MEM.AVMRepo"}}
```

- 名字规则：非空、不含点、不带 `$`、不占用 `MEM`/`conv`/`batch`/`caps`。
- 注册表内目标两两前缀无关；不能指向内核保留设备；`workspace_region` 已移除。
- 目标不要求已存在；访问缺失时报“引用根无效”。

**plms**：`{"model": "plm.custom", "file": "plms/custom.py", "class": "MyPLM"}`；文件相对镜像；类必须继承 `PLMServer`；不能与内建注册表重名；只在当前核可见。

**init**：

```json
{"name": "init",
 "system_ref": "$MEM.sys.programs.init",
 "user": "yield from init()",
 "para_ref": "$MEM.sys.para.python"}
```

- `system` 与 `system_ref` 二选一；`system` 字面量只用于 LLM 入口（不注册节点）。
- `system_ref` 必须指向 `ctrl.type=settingup` 或 `python` 的 dict，且 `value.content` 是字符串。
- `user` 与 `user_ref` 二选一；`user_ref` 必须指向 str 节点。
- `para_ref` 取 `init.para_ref` → 程序节点 `value.para_ref` → 镜像顶层 `para_ref`；python 入口在前两者都缺时报错。
- init 强制内核态；`caps.mode=user` 的 init 装载报错。

**路径**：`persist_to` / `journal_to` / `snapshot_to` / 设备 `file` 都相对镜像文件目录解析（绝对路径也允许）。

**生命周期三段**：`Core()` → `load_image(core, path)`（要求核心没有对话）→ `start_core(core)`；宿主通常 `boot(image, mode=auto|resume|reboot|reset)`。语义见 `$MEM.manual.lifecycle`。

**装载顺序**：mem → plms/模型目录 → para → devices → security → init/guest。镜像错误面向运行者（stderr / `ImageError`），不会静默修正。

## 报告的写法

完成后写 `report` 记录：

- 改了什么（文件级）。
- 为什么改（对应计划/讨论）。
- 测试结果（命令与通过数；不调真实 API）。
- 兼容性/迁移（旧快照/旧日志/镜像/测试）。
- 遗留问题与下一步。

不要只报“完成”。让没参与的人能据此判断是否可以接受。

## 一条底线

AVM 是作者的系统。你可以提出方案、实现已批准的计划、指出问题；不要替作者做设计决定，不要用“最佳实践”压过项目宗旨，不要把外部框架的习惯带进来。
