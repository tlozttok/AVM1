# 程序与节点

对话由两部分组成：一个**程序节点**（提示词或代码）和一个 **para 节点**（调用参数）。节点都在内存里，所以程序可以被读、被改、被另一个对话创建。

## 四类程序相关节点

| `ctrl.type` | 用途 | 必需的数据字段 | 谁消费 |
|---|---|---|---|
| `settingup` | LLM 程序（提示词） | `content` 字符串 | `create_cmd` / `create_sub` / `init` |
| `python` | Python 程序（PLM） | `content` 字符串 | 同上 |
| `para` | 模型调用参数 | `model` 字符串 | `create_*` 的 `para_ref` / `init` |
| `handler` | 事件处理器（`process`/`observe`/最终处理器） | `content` 代码（`def handle(view)`） | `listen_event` |

节点是 dict，`ctrl.type` 写在 ctrl 里，程序正文写在**数据** `value.content` 里。`ctrl` 只描述“这是什么、怎么组织”，能力与正文属于数据。事件节点、条件匹配与最终处理器槽位都由 `listen_event` 配置，不写在 handler 节点上。

## settingup 节点

```json
{
  "kind": "dict",
  "meta": "一句话描述",
  "ctrl": {"type": "settingup"},
  "value": {
    "name": {"kind": "str", "value": "helper"},
    "content": {"kind": "str", "value": "你是……"},
    "signature": {"kind": "str", "value": "可选：输入/输出约定"},
    "para_ref": {"kind": "str", "value": "$MEM.sys.para.assistant"}
  }
}
```

- `content` 必填，必须是字符串；缺失/类型不符 → `Error: … 缺 content`。
- `name` 可选，只作显示名（`identity` 常显示它），不用于寻址；对话坐标是规范空间路径，默认由创建时的 `space_path`/`member_name` 决定。
- `signature` 可选，只是给读程序的人看的约定，内核不解释。
- `para_ref` 可选；只有 `init` / guest 角色会从程序节点取它，`create_cmd` / `create_sub` 用显式参数。

你可以在运行期拼出这样的节点：

```text
memory_make {ref: "$MEM.work", key: "helper", mem_type: "dict"}
memory_make {ref: "$MEM.work.helper", key: "content", mem_type: "str"}
memory_write {ref: "$MEM.work.helper.content", content: "你是……"}
memory_make {ref: "$MEM.work.helper", key: "name", mem_type: "str"}
memory_write {ref: "$MEM.work.helper.name", content: "helper"}
edit_metadata {ref: "$MEM.work.helper", type: "set", key: "type", value: "settingup"}
```

然后 `create_cmd(system_ref="$MEM.work.helper", para_ref=..., member_name="helper")`，回执给出规范路径。

## python 节点

```json
{
  "kind": "dict",
  "ctrl": {"type": "python"},
  "value": {
    "name": {"kind": "str", "value": "worker"},
    "content": {"kind": "str", "value": "…Python 代码…"},
    "para_ref": {"kind": "str", "value": "$MEM.sys.para.python"}
  }
}
```

- `content` 是 Python 代码；执行器接口与 LLM 对等：输入完整消息列表，输出 `content` + `tool_calls`。
- `para.model` 必须是 PLM 注册名（`plm.python` / `plm.command` / `plm.function` / `plm.machine` / `plm.simple`，或镜像声明的 PLM），不能是 LLM 模型名。
- 没有 `value.caps` 时继承父能力；声明了就必须合法。

## para 节点

```json
{
  "kind": "dict",
  "ctrl": {"type": "para"},
  "value": {
    "model": {"kind": "str", "value": "deepseek-chat"},
    "api": {"kind": "str", "value": "chat"},
    "provider": {"kind": "str", "value": "deepseek"},
    "temperature": {"kind": "str", "value": "0.2"},
    "max_tokens": {"kind": "str", "value": "4096"},
    "use_tool": {"kind": "str", "value": "auto"}
  }
}
```

- 所有值都以**字符串**存储；数值型参数在每次调用 API 前由适配器转回数值。
- `model`：LLM 模型名或 PLM 注册名，由程序类型决定。
- `api`：接口，`chat`（缺省）/ `responses` / `anthropic` / `gemini`。
- `provider`：供应方 id。**LLM 对话必填**；python 程序忽略 `api` 与 `provider`。
- `use_tool`：传给 chat 接口的 `tool_choice`（如 `auto` / `none` / 指定工具）；其它接口未必支持。
- 其余参数按接口白名单：读 `$MEM.model_catalog.llm.interfaces.<api>.params`。chat 常见的有 `temperature`、`max_tokens`、`top_p`、`frequency_penalty`、`presence_penalty`、`stop`、`extra_body`、`seed`、`logit_bias`、`logprobs`、`top_logprobs`、`n`、`response_format`、`timeout`、`reasoning_effort`。数值型参数包括 `temperature`、`max_tokens`、`top_p`、`frequency_penalty`、`presence_penalty`、`n`、`seed`、`timeout`、`logprobs`、`top_logprobs`。
- `extra_body` 原样透传，适不适用取决于接口；不确定时不要写。
- para 节点必须有 `ctrl.type="para"`，`value.model` 必须是非空字符串；否则 `create_*` 报 `Error:`/`Illegal:`。
- 运行期可以改 para 的字段（`memory_write`），下一个回合生效；已创建的对话每次推理都读当前 para。

## 模型目录：先查再写

`$MEM.model_catalog` 是启动自带的普通内存节点（不是设备），由宿主在启动时安装/刷新：

```text
$MEM.model_catalog.summary                  # 一次读完基本数据
$MEM.model_catalog.llm.default              # 缺省接口，通常是 "chat"
$MEM.model_catalog.llm.interfaces.<api>.params
$MEM.model_catalog.llm.interfaces.<api>.providers.<provider>.source   # api / config / unavailable
$MEM.model_catalog.llm.interfaces.<api>.providers.<provider>.models   # 列表，每项有 id
$MEM.model_catalog.plm                      # PLM 列表，每项有 name / params
```

用法：

1. 读 `summary`，拿到接口、provider、模型 id、PLM 名单。
2. LLM 程序选 `api` + `provider` + `model`；`model` 用 models 里的 `id`。
3. Python 程序选 `model` = PLM 名；`api`/`provider` 不参与。
4. 清单来源是 `source`：`api` 表示从上游 `/models` 取到；`config` 表示配置里的静态清单；`unavailable` 表示没取到——此时建对话只警告、不拦模型名。

## 命名空间交叉校验

`create_cmd` / `create_sub` 在建对话前校验：

| 程序类型 | 检查 | 失败 |
|---|---|---|
| `python` | `model` 必须是 `$MEM.model_catalog.plm` 里的注册名 | `Illegal: … 的 model 'x' 不是 PLM 注册名（可用：…）` |
| `python` | 宿主独占 PLM（不在对话可见 PLM 列表里） | `Illegal: 操作被外部原因拒绝`（原因只写 stderr） |
| `settingup` | `api` 必须已装配 | `Illegal: … 的 api 'x' 未配置（可用：…）` |
| `settingup` | `provider` 必填且在接口里 | `Illegal: … 缺少 provider：LLM 对话必须显式声明 provider` |
| `settingup` | `model` 必须在清单里（清单可取到时） | `Illegal: … 的 model 'x' 不在 api/provider 的模型清单里（可用：…）` |
| `settingup` | 缺 `model` | `Illegal: … 缺少 model` |

清单取不到（`source=unavailable`）时只记 stderr、不拦模型名。配错的 para 在创建后仍可能被改坏；那时错误在第一次推理时暴露，不会静默回退到别的模型。

## 能力声明 value.caps

程序节点用**数据** `value.caps` 声明由它创建的对话的能力。`ctrl.caps` 不再支持，出现即报错。

```json
{
  "kind": "dict",
  "ctrl": {"type": "settingup"},
  "value": {
    "content": {"kind": "str", "value": "..."},
    "caps": {
      "kind": "dict",
      "value": {
        "mode": {"kind": "str", "value": "user"},
        "groups": {"kind": "list", "value": [{"kind": "str", "value": "worker"}]},
        "roots": {"kind": "list", "value": [{"kind": "str", "value": "lib"}]},
        "tools": {"kind": "list", "value": [{"kind": "str", "value": "memory_read"}]},
        "imports": {"kind": "list", "value": [{"kind": "str", "value": "itertools"}]},
        "whoami_fields": {"kind": "list", "value": [{"kind": "str", "value": "identity"}]},
        "event_scopes": {"kind": "list", "value": [{"kind": "str", "value": "own_requests"}]}
      }
    }
  }
}
```

规则：

- 缺省继承父对话。
- `mode`：`kernel` / `user`；用户态父只能建用户态；亚对话不能跨模式；init 强制内核态。
- `roots`：根注册表里的名字列表；只有内核态父能授予；同域创建（亚对话、用户态父子）只能沿用父根表，不能新增。内核态对话固定含 `MEM` 根。
- `tools`：必须是父工具集的子集；未知名字报错。
- `imports`：必须是父白名单的子集，且名字在宿主模块目录的可授予集合里；基线 `math`/`json`/`re` 不可声明（本来就可用）。
- `whoami_fields`：`$whoami` 允许披露的字段名列表，字段名取 `identity` / `name` / `mode` / `groups` / `roots` / `tools` / `imports` / `event_scopes`；缺省继承父集合，显式值必须是父集合的子集。未知字段名报错；空列表允许。
- `groups`：缺省继承；用户态父只能给子对话父已有的组。
- `event_scopes`：默认事件范围，取 `inbound_send` / `own_requests` 的子集；缺省继承父，显式只能收窄，不能扩权。
- `workspace` **已移除**：声明 `value.caps.workspace` 会得到“已移除”错误。内核不分配工作目录；目录用 `memory_make` 建，根用 `$MEM.control` 的 `set_conversation_roots`（参数 `path`）动态加。
- 没有 `caps` 的程序继承父能力。
- 能力在创建时计算；创建后 `mode` / `tools` / `imports` / `whoami_fields` / `event_scopes` 不再改变。组、根、自由元数据可经 `$MEM.control` 运行期改。

## 创建对话的两种方式

### create_cmd：独立个体

```text
create_cmd {system_ref: "$MEM.work.helper", para_ref: "$MEM.work.helper_para",
            member_name: "helper"}
→ Success created: helper
```

- 子对话创建后休眠，等 `send_instruction`。
- 父继续执行；子有独立预算与生命周期。
- 子对话结束时输出的纯文本没有落点；要留痕自己写 `$MEM`。
- 创建关系不构成返回通道；父要结果就在指令内容里说明回投路径，或让子写 `$MEM` 并等待事件通知。

### create_sub：同步子过程

```text
create_sub {system_ref: "$MEM.work.worker", user_ref: "$MEM.work.task",
            para_ref: "$MEM.work.worker_para"}
```

- 父本轮立即让出；子马上执行，首条用户消息来自 `user_ref`（str 节点）。
- 子结束本轮时，最后输出成为父对应 `create_sub` 的工具响应；子个体删除。
- 子与父共享预算链；子不能发消息给祖先、不能关闭祖先、不能跨模式。
- 同一轮多个 `create_sub`：父等全部返回；早完成的不提前唤醒父。
- 子被关闭或跳过：父收到 `Error:` 响应（如 `Error: 亚对话（<路径>）在返回结果前被关闭`）。
- 子用完即删，不能被再次投递（会报“不存在”）。

选择：**要一个长期存在、之后按需投递的个体 → `create_cmd`；要一次同步计算并拿结果 → `create_sub`。**

## Python 执行器（PLM）

Python 程序与 LLM 对等：输入完整消息列表，输出 `content` + `tool_calls`。`model` 选实现：

| model | 契约 | 适合 |
|---|---|---|
| `plm.python` | 持久命名空间；顶层代码包成生成器；工具写成 `yield from tool(...)`；stdout + `return` 字符串是输出 | 通用、需要跨轮状态（状态要写 `$MEM`） |
| `plm.command` | system 定义 `handle(cmd)`；user 是整行字符串；每条命令全新命名空间；`handle` 可生成器 | 确定性命令/构造器/工具 |
| `plm.function` | system 定义 `handle(input)`；user 是 JSON；返回可 JSON 序列化的值；无状态 | 纯函数 |
| `plm.machine` | system 是状态机 DSL；user 是 JSON 事件；状态跨消息保留 | 状态机 |
| `plm.simple` | 单行表达式求值；仅测试调试，不推荐 | 计算器 |
| `plm.operator` | 宿主操作员通道；对话看不到、也创建不了 | 面板对话专用 |

### plm.python

```python
def pack():
    text = yield from memory_read("$MEM.AVMRepo.read.\"CONTEXT.md\".0")
    yield from memory_write("$MEM.system.content", text)
    print("完成：" + str(len(text)) + " 字符")

yield from pack()
```

- 顶层 `yield from` 与 `return` 合法（代码被包进生成器）。
- 注入的工具函数与指令同名同参；返回工具响应字符串，包括 `Illegal:` / `Error:`，由程序自己处理。
- 一次只挂起一个工具调用，id 形如 `py-<n>`；工具响应回来后从断点继续，不重放前缀。
- 程序结束输出累计 stdout；`return` 字符串追加到输出；`return` 非字符串/None 报错。
- 新 user 消息会关闭仍挂起的旧程序。
- `yield from` 必须是工具调用的直接形式；嵌套/直接调用在编译检查时以 `SecurityError` 拒绝。

### plm.command

```python
def handle(cmd):
    op, _, rest = cmd.partition(' ')
    if op == 'bump':
        cur = yield from memory_read('$MEM.n')
        yield from memory_write('$MEM.n', str(int(cur) + 1))
        return 'n=' + str(int(cur) + 1)
    return 'unknown: ' + op
```

- 每条命令全新命名空间；`handle` 返回字符串即输出，`None` 视为空输出，其它类型报错。
- 可生成器；一条命令内可完成“读→算→写”往返；一条命令最多挂起一个工具调用。
- 命令未结束就投递新命令会丢弃旧生成器。
- stdout 丢弃；错误 `错误: CommandPLM: …`。

### plm.function

- system 定义 `handle(input)`；user 是 JSON 文本；每次调用全新命名空间；stdout 丢弃。
- 返回值必须可 JSON 序列化，作为 content；无 tool_calls。
- 错误 `错误: FunctionPLM: …`。

### plm.machine

system 是状态机 DSL：

```text
initial: idle

state idle:
  on start { set counter = 0 } -> running

state running:
  on tick if counter < 3 { set counter = counter + 1 } -> running
  on stop -> idle | {"content": "stopped", "tools": [
      {"name": "memory_write", "arguments": {"ref": "$MEM.log", "content": "stopped"}}
  ]}
```

- user 是 `{"event": "<str>", "data": {...}}`。
- 按定义顺序匹配 event（支持 `*`）与可选 guard；guard/set 在受限沙箱求值。
- set 块事务化；response 的 `content` / `tools` 可省略；tool 名必须是十条指令之一。
- 无匹配返回错误文本，状态不变。

## 沙箱

Python 代码运行在受限环境：

- 安全 builtins 白名单（`abs`…`zip`、常用异常类；没有 `open`/`eval`/`exec`/`compile`/`input`/`getattr`/`type`/`id`/`globals`/`locals`/`vars`/`dir`/`breakpoint`）。
- AST 检查：双下划线属性、内省属性（`gi_frame`/`f_globals`/`co_code`…）、危险调用名、导入白名单。
- `import` 可用，但只能导入「基线 ∪ 本对话 `caps.imports`」的模块视图；相对导入、子模块导入、`from x import *`、未导出名字都拒绝。
- 基线 `math` / `json` / `re` 不可裁剪、不需要声明；可授予模块首期 `itertools` / `functools` / `collections`，可在运行期经 `$MEM.module_loader` 追加。
- `$MEM.module_catalog` 查有什么模块、每个导出什么；`$MEM.caps.<路径>.imports` 查某对话授予面。
- 没有 `BaseException`：Python 程序不能触发“紧急停止”；停机只来自宿主。
- 事件处理器同样在受限命名空间执行，导入白名单取**创建者**对话的 `caps.imports` 快照（挂节点/设最终处理器时抄下）；处理器不能调用工具，只能读视图返回契约对象。

## 状态与恢复

- **Python 程序的跨轮状态必须落在 `$MEM`。** PLM 命名空间不序列化；快照恢复后执行器重建，Core 重放 system 消息（setup 代码），历史标记为已处理，历史里的 user/tool 消息不会重新执行。
- 生成器挂起状态也不序列化：崩溃/恢复发生在一次工具调用中途时，当前程序丢失。
- LLM 对话的历史由内核代存；assistant 的 `reasoning_content` 也完整回传，不暴露给 `$MEM` 设备。
- 恢复后对话按规范空间路径重建；模型可见坐标是路径。调试用单对话检查点恢复后重新登记，坐标仍由归属位置决定。

## 用构造器建节点

base 预置了构造器命令程序（`plm.command`）：`$MEM.sys.programs.builder`，para `$MEM.sys.para.builder`。用法：

```python
resp = yield from create_cmd("$MEM.sys.programs.builder", "$MEM.sys.para.builder",
                             member_name="builder")
yield from send_instruction("builder", json.dumps(spec, ensure_ascii=False))
```

规格：

```json
{
  "mode": "create",
  "ops": [
    {"type": "settingup", "path": "$MEM.work.helper", "name": "helper", "content": "你是……", "meta": "一句话"},
    {"type": "python", "path": "$MEM.work.py", "name": "py", "content": "..."},
    {"type": "handler", "path": "$MEM.work.h", "name": "h", "content": "def handle(view):\n    return {}\n"},
    {"type": "para", "path": "$MEM.work.para", "fields": {"model": "deepseek-chat", "provider": "default"}}
  ],
  "calls": [{"tool": "memory_read", "arguments": {"ref": "$MEM.x"}}]
}
```

- `create` 不覆盖已存在节点；`update` 只改已有节点。单点失败记进摘要的 `errors`，继续其余步骤。
- `calls` 是直通通道，结果原样收进摘要。
- 把 `help` 作为命令交给它，返回用法说明。
- 构造器不校验语义（模型名、事件节点可用性），只按字段形状建节点；handler 节点只有 content，事件树节点由 `listen_event` 另行挂接，第一次消费才暴露语义错误。
- 非法规格返回 `错误: builder: ...` 且不执行任何工具调用；正常摘要包含 `ok` / `mode` / `built` / `updated` / `skipped` / `errors` / `verified`。
