"""AVM 类型系统：带元数据的集合类"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union

from .capabilities import Capability, caps_from_dict, caps_to_dict, default_kernel_caps

CHECKPOINT_VERSION = 3

# 宿主面板对话的保留 uid；只存在于内核内部，不进入模型可见接口。
PANEL_UID = "panel"


def _part_field_order(part_type: str) -> tuple:
    return _PART_FIELD_ORDER.get(part_type, ())


_PART_FIELD_ORDER = {
    "text": ("type", "text"),
    "tool_call": ("type", "call_id", "name", "args"),
    "tool_result": ("type", "call_id", "content", "is_error"),
    "reasoning": ("type", "interface", "text", "opaque", "summary"),
    "provider": ("type", "interface", "kind", "data"),
}
PART_TYPES = tuple(_PART_FIELD_ORDER)


def normalize_part(part: dict) -> dict:
    """IR part 归一化：已知类型按声明字段顺序写，多余键按原顺序附后。

    字段顺序固定是检查点/日志"逐字节稳定"的基础；未知类型也保留，
    供跨协议扩展块原样往返。
    """
    if not isinstance(part, dict):
        raise TypeError(f"IR part 必须是对象，得到 {type(part).__name__}")
    part_type = part.get("type")
    if not isinstance(part_type, str) or not part_type:
        raise TypeError(f"IR part.type 必须是非空字符串，得到 {part_type!r}")
    order = _part_field_order(part_type)
    out = {}
    for key in order:
        if key in part:
            value = part[key]
            out[key] = dict(value) if isinstance(value, dict) else value
    for key, value in part.items():
        if key in out:
            continue
        out[key] = dict(value) if isinstance(value, dict) else value
    return out


def normalize_parts(parts) -> list:
    return [normalize_part(part) for part in (parts or [])]


def text_part(text: str) -> dict:
    return {"type": "text", "text": str(text)}


def tool_call_part(call_id: str, name: str, args: str) -> dict:
    return {"type": "tool_call", "call_id": call_id, "name": name, "args": args}


def tool_result_part(call_id: str, content: str, is_error=None) -> dict:
    part = {"type": "tool_result", "call_id": call_id, "content": content}
    if is_error is not None:
        part["is_error"] = bool(is_error)
    return part


def reasoning_part(interface: str, *, text=None, opaque=None, summary=None,
                   **extra) -> dict:
    part = {"type": "reasoning", "interface": interface}
    if text is not None:
        part["text"] = text
    if opaque is not None:
        part["opaque"] = opaque
    if summary is not None:
        part["summary"] = summary
    part.update(extra)  # 协议作用域的额外字段（如 Responses 的 reasoning item id）
    return part


def provider_part(interface: str, kind: str, data: dict) -> dict:
    return {"type": "provider", "interface": interface, "kind": kind, "data": data}


def _parts_text(parts) -> str:
    return "".join(part.get("text", "") for part in parts if part.get("type") == "text")


def message_to_dict(msg: "Message") -> dict:
    """消息的 IR JSON 形状（检查点、重启快照、回合日志共用；字段顺序固定）。"""
    return {"role": msg.role, "parts": [normalize_part(part) for part in msg.parts]}


def message_from_dict(d: dict) -> "Message":
    """message_to_dict 的逆操作：只接受 IR 形状（旧 chat 形状由版本号拒绝）。"""
    if not isinstance(d, dict):
        raise TypeError(f"消息载荷必须是对象，得到 {type(d).__name__}")
    parts = d.get("parts")
    if not isinstance(parts, list):
        raise TypeError(f"消息载荷缺少 parts 数组：{d!r}")
    return message_from_parts(d.get("role"), parts)


def message_from_parts(role, parts) -> "Message":
    normalized = normalize_parts(parts)
    if role == "assistant":
        return AssistantMessage(parts=normalized)
    if role == "tool":
        return ToolMessage(parts=normalized)
    if role == "user":
        return UserMessage(parts=normalized)
    if role == "system":
        return SystemMessage(parts=normalized)
    return Message(role=role or "", parts=normalized)


def batch_to_dict(batch: 'UserMessageBatch') -> dict:
    """待发批次的 JSON 形状（快照、回合日志共用）。"""
    return {
        "tool_responses": [
            {"content": r.content, "tool_call_id": r.tool_call_id}
            for r in batch.tool_responses
        ],
        "user_contents": list(batch.user_contents),
    }


def batch_from_dict(data) -> 'UserMessageBatch':
    """batch_to_dict 的逆操作。"""
    batch = UserMessageBatch()
    data = data or {}
    for item in data.get("tool_responses") or []:
        batch.add_tool_response(item.get("content", ""), item.get("tool_call_id", ""))
    for content in data.get("user_contents") or []:
        batch.add_user_content(content)
    return batch


class StrNode(str):
    """字符串叶子 + 控制数据（ctrl）。

    字符串只有控制数据，没有描述数据（描述属于容器）：`ctrl` 可存 `type` 等
    Core/内核态需要的结构化信息；`meta` 对字符串不适用。
    作为 str 的子类，比较、JSON 序列化、`isinstance(x, str)` 都保持原语义。
    """

    __slots__ = ("_ctrl",)

    def __new__(cls, value: str = "", ctrl=None):
        obj = super().__new__(cls, value)
        obj._ctrl = dict(ctrl) if ctrl else None
        return obj

    def get_ctrl(self):
        return self._ctrl

    def set_ctrl(self, ctrl) -> None:
        self._ctrl = ctrl

    def __reduce__(self):
        # pickle / copy 用：保留控制数据（否则 str 子类的属性会在复制中丢失）
        return (StrNode, (str(self), self._ctrl))

    def __copy__(self):
        return StrNode(str(self), dict(self._ctrl) if self._ctrl else None)

    def __deepcopy__(self, memo):
        import copy as _copy
        return StrNode(str(self), _copy.deepcopy(self._ctrl, memo))


class MetaList:
    """带元数据的列表，对 LLM 可展示自定义描述字符串"""
    def __init__(self, data=None, metadata=None, ctrl=None):
        self._data: list = data if data is not None else []
        self._metadata: Optional[str] = metadata
        self._ctrl: Optional[Dict[str, str]] = ctrl

    def __getitem__(self, index):
        return self._data[index]

    def __setitem__(self, index, value):
        self._data[index] = value

    def __delitem__(self, index):
        del self._data[index]

    def insert(self, index, value):
        self._data.insert(index, value)

    def append(self, value):
        self._data.append(value)

    def get_metadata(self):
        return self._metadata

    def set_metadata(self, metadata: str):
        self._metadata = metadata

    def get_ctrl(self):
        """元数据二：给 Core/内核态的结构化控制信息（如 {"type": "para"}）"""
        return self._ctrl

    def set_ctrl(self, ctrl: Dict[str, str]):
        self._ctrl = ctrl

    def __contains__(self, key):
        return key in self._data

    def _elem_kind(self) -> str:
        """元素类型自描述：空列表默认 str（追加的默认类型），混合列表给出各类型。"""
        kinds = set()
        for value in self._data:
            if isinstance(value, (MetaDict, dict)):
                kinds.add("dict")
            elif isinstance(value, (MetaList, list)):
                kinds.add("list")
            elif isinstance(value, LinkNode):
                kinds.add("link")
            else:
                kinds.add("str")
        if not kinds:
            return "str"
        if len(kinds) == 1:
            return kinds.pop()
        return "mixed(" + ",".join(sorted(kinds)) + ")"

    def to_llm_string(self):
        """返回给 LLM 的字符串表示（含元素类型，便于判断追加是否同类）"""
        return f"list[len={len(self._data)},elem={self._elem_kind()},metadata={self._metadata!r}]"

    def to_list(self):
        """递归转换为普通 list（用于 API 参数等需要纯 JSON 结构的场景）"""
        result = []
        for v in self._data:
            if isinstance(v, MetaDict):
                result.append(v.to_dict())
            elif isinstance(v, MetaList):
                result.append(v.to_list())
            elif isinstance(v, LinkNode):
                result.append(v.to_placeholder())
            else:
                result.append(v)
        return result

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __eq__(self, other):
        if isinstance(other, MetaList):
            return self._data == other._data
        if isinstance(other, list):
            return self._data == other
        return NotImplemented

    def __repr__(self):
        return f"MetaList(data={self._data}, metadata={self._metadata}, ctrl={self._ctrl})"


class MetaDict:
    """带元数据的字典，对 LLM 可展示自定义描述字符串"""
    def __init__(self, data=None, metadata=None, ctrl=None):
        self._data: dict = data if data is not None else {}
        self._metadata: Optional[str] = metadata
        self._ctrl: Optional[Dict[str, str]] = ctrl

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def setdefault(self, key, default=None):
        return self._data.setdefault(key, default)

    def copy(self):
        return MetaDict(data=self._data.copy(), metadata=self._metadata, ctrl=self._ctrl)

    def keys(self):
        return self._data.keys()
    
    def get(self, key, default=None):
        return self._data.get(key, default)

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def get_metadata(self):
        return self._metadata

    def set_metadata(self, metadata: str):
        self._metadata = metadata

    def get_ctrl(self):
        """元数据二：给 Core/内核态的结构化控制信息（如 {"type": "para"}）"""
        return self._ctrl

    def set_ctrl(self, ctrl: Dict[str, str]):
        self._ctrl = ctrl

    def __contains__(self, key):
        return key in self._data

    def to_llm_string(self):
        """返回给 LLM 的字符串表示"""
        return f"dict[keys={list(self._data.keys())},metadata={self._metadata!r}]"

    def to_dict(self):
        """递归转换为普通 dict（用于 API 参数等需要纯 JSON 结构的场景）"""
        result = {}
        for k, v in self._data.items():
            if isinstance(v, MetaDict):
                result[k] = v.to_dict()
            elif isinstance(v, MetaList):
                result[k] = v.to_list()
            elif isinstance(v, LinkNode):
                result[k] = v.to_placeholder()
            else:
                result[k] = v
        return result

    def __eq__(self, other):
        if isinstance(other, MetaDict):
            return self._data == other._data
        if isinstance(other, dict):
            return self._data == other
        return NotImplemented

    def __repr__(self):
        return f"MetaDict(data={self._data}, metadata={self._metadata}, ctrl={self._ctrl})"


class LinkNode:
    """内存树链接节点：寻址遇到它时进入 target 指向的地址。

    target 以 `$` 开头 → 内存树地址（`$MEM.a.b`）；否则 → 设备唯一标识符。
    链接的读写与元数据编辑都进入目标；target 只在创建时写入，运行期不改写。
    跟随过程由 Memory 记访问集合，成环抛 MemoryCircularReferenceError。
    """

    def __init__(self, target: str, metadata=None, ctrl=None):
        self.target = target
        self._metadata: Optional[str] = metadata
        self._ctrl: Optional[Dict[str, str]] = ctrl

    def get_metadata(self):
        return self._metadata

    def set_metadata(self, metadata: str):
        self._metadata = metadata

    def get_ctrl(self):
        """元数据二：给 Core/内核态的结构化控制信息"""
        return self._ctrl

    def set_ctrl(self, ctrl: Dict[str, str]):
        self._ctrl = ctrl

    def to_llm_string(self):
        """链接自身的 LLM 表示（寻址会进入目标，这个表示只在直接展示节点时用到）"""
        return f"link[target={self.target},metadata={self._metadata!r}]"

    def to_placeholder(self):
        """纯 JSON 结构里的占位（不跟随目标，避免只读转换产生寻址副作用）"""
        return {"$link": self.target}

    def __eq__(self, other):
        if isinstance(other, LinkNode):
            return self.target == other.target
        return NotImplemented

    def __repr__(self):
        return f"LinkNode(target={self.target!r}, metadata={self._metadata!r}, ctrl={self._ctrl!r})"

# ---------------------------------------------------------------------------
# 消息类型（原为独立模块，追加到本文件末尾；导入已并入顶部模块头）
#
# 存储形状是 `role + parts[]`（作者 2026-11-17 裁决）：reasoning 是 assistant 的
# part；工具返回在 tool 角色消息里；tool_call.args 保留原始 JSON 字符串；不透明
# 字段叫 opaque；system 允许多条。`content` / `tool_calls` / `reasoning_content` /
# `tool_call_id` 保留为 chat 投影属性——PLM 合同、guest transcript、monitor 与既有
# 测试都依赖它们。IR 的中立性与多协议落点见 plan-ir-multiprotocol-2026-11-17。
# ---------------------------------------------------------------------------


class ToolCall(TypedDict):
    """工具调用的 chat 投影形状（本仓类型；不再依赖 openai SDK 的类型）。"""
    id: str
    type: str
    function: dict


class Role(str, Enum):
    """消息角色"""
    SETTING = "system"
    CMD = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message:
    """消息基类：role + parts；content 是 text parts 的投影视图。"""

    def __init__(self, content: str = "", role: str = "", *, parts=None):
        self.role = role
        if parts is not None:
            self.parts = normalize_parts(parts)
        else:
            self.parts = [text_part(content)] if content != "" else []

    @property
    def content(self) -> str:
        return _parts_text(self.parts)

    @content.setter
    def content(self, value: str) -> None:
        others = [part for part in self.parts if part.get("type") != "text"]
        self.parts = ([text_part(value)] if value != "" else []) + others

    def __eq__(self, other):
        return (isinstance(other, Message) and other.role == self.role
                and other.parts == self.parts)

    __hash__ = None

    def __repr__(self):
        return f"{type(self).__name__}(role={self.role!r}, parts={self.parts!r})"


class SystemMessage(Message):
    """系统消息（IR 允许多条；投影规则由各协议决定）"""

    def __init__(self, content: str = "", role: Optional[str] = None, *, parts=None):
        super().__init__(content, role if role is not None else Role.SETTING.value,
                         parts=parts)


class UserMessage(Message):
    """用户消息"""

    def __init__(self, content: str = "", role: Optional[str] = None, *, parts=None):
        super().__init__(content, role if role is not None else Role.CMD.value, parts=parts)


class AssistantMessage(Message):
    """助手消息：text / reasoning / tool_call 都可以是它的 part。"""

    def __init__(self, content: str = "", role: Optional[str] = None,
                 tool_calls: Optional[List[dict]] = None,
                 reasoning_content: Optional[str] = None, *, parts=None):
        if parts is None:
            built = []
            if content != "":
                built.append(text_part(content))
            if reasoning_content is not None:
                built.append(reasoning_part("chat", text=reasoning_content))
            for tc in tool_calls or []:
                if isinstance(tc, dict):
                    call_id = tc.get("id")
                    fn = tc.get("function") or {}
                else:
                    call_id = getattr(tc, "id", None)
                    fn = getattr(tc, "function", None)
                    fn = {"name": getattr(fn, "name", None),
                          "arguments": getattr(fn, "arguments", "")} if fn is not None else {}
                built.append(tool_call_part(call_id, fn.get("name"), fn.get("arguments", "")))
            parts = built
        super().__init__("", role if role is not None else Role.ASSISTANT.value,
                         parts=parts)

    @property
    def tool_calls(self) -> Optional[List[dict]]:
        calls = [part for part in self.parts if part.get("type") == "tool_call"]
        if not calls:
            return None
        return [{"id": part.get("call_id"), "type": "function",
                 "function": {"name": part.get("name"),
                              "arguments": part.get("args", "")}}
                for part in calls]

    @tool_calls.setter
    def tool_calls(self, value) -> None:
        others = [part for part in self.parts if part.get("type") != "tool_call"]
        built = []
        for tc in value or []:
            fn = tc.get("function") or {}
            built.append(tool_call_part(tc.get("id"), fn.get("name"),
                                        fn.get("arguments", "")))
        self.parts = others + built

    @property
    def reasoning_content(self) -> Optional[str]:
        texts = [part.get("text", "") for part in self.parts
                 if part.get("type") == "reasoning" and part.get("interface") == "chat"]
        if not texts:
            return None
        return "".join(texts)

    @reasoning_content.setter
    def reasoning_content(self, value) -> None:
        others = [part for part in self.parts
                  if not (part.get("type") == "reasoning"
                          and part.get("interface") == "chat")]
        if value is None:
            self.parts = others
        else:
            self.parts = others + [reasoning_part("chat", text=value)]


class ToolMessage(Message):
    """工具响应消息：content 是 tool_result part 的投影。"""

    def __init__(self, content: str = "", tool_call_id: str = "",
                 role: Optional[str] = None, *, parts=None):
        if parts is None:
            parts = [tool_result_part(tool_call_id, content)]
        super().__init__("", role if role is not None else Role.TOOL.value, parts=parts)

    @property
    def content(self) -> str:
        for part in self.parts:
            if part.get("type") == "tool_result":
                return part.get("content", "")
        return ""

    @content.setter
    def content(self, value: str) -> None:
        for part in self.parts:
            if part.get("type") == "tool_result":
                part["content"] = value
                return
        self.parts.append(tool_result_part("", value))

    @property
    def tool_call_id(self) -> str:
        for part in self.parts:
            if part.get("type") == "tool_result":
                return part.get("call_id", "")
        return ""

    @tool_call_id.setter
    def tool_call_id(self, value: str) -> None:
        for part in self.parts:
            if part.get("type") == "tool_result":
                part["call_id"] = value
                return
        self.parts.append(tool_result_part(value, ""))


def message_to_api_dict(msg: Message) -> dict:
    d: dict = {"role": msg.role, "content": msg.content}
    if isinstance(msg, AssistantMessage):
        # 用户决定：回传所有推理内容（越来越多的模型回传全部思维链）。
        # 总是带 reasoning_content 字段：有值带值，无值带空字符串。
        d["reasoning_content"] = msg.reasoning_content or ""
        if msg.tool_calls:
            d["tool_calls"] = msg.tool_calls
    if isinstance(msg, ToolMessage):
        d["tool_call_id"] = msg.tool_call_id
    return d


def _copy_api_message(message: dict) -> dict:
    """投影缓存的外层与嵌套工具调用都复制；调用方改写自己的副本不影响缓存。"""
    copy = dict(message)
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        copied = []
        for call in tool_calls:
            if not isinstance(call, dict):
                copied.append(call)
                continue
            call_copy = dict(call)
            function = call.get("function")
            if isinstance(function, dict):
                call_copy["function"] = dict(function)
            copied.append(call_copy)
        copy["tool_calls"] = copied
    return copy


class Conversation:
    """
    对话历史封装
    负责消息的验证、合并和转换，内嵌用户消息批次
    """
    messages: List[Message]
    user_batch: 'UserMessageBatch'
    is_sub:bool
    parent: Optional['Conversation'] = None
    is_root: bool = False
    metadata: Dict[str, str]
    name: Optional[str] = None
    uid: Optional[str] = None  # 历史唯一标识符（创建时由 Core 分配，关闭后仍是历史主键）
    para_ref: Optional[str] = None  # 本对话的 para 引用（缺省用 Core.para_ref）
    is_python: bool = False  # 程序类型：True = Python 对话（system_ref 指向 type="python" 节点），False = LLM 对话
    # 归属空间路径（段序列，空元组为根空间）和在归属空间中的局部名。空间本身不保存节点；
    # 两者由 Core 在登记时校验/补齐，随快照和对话创建效果保存。
    home_space: Optional[Tuple[str, ...]] = None
    member_name: Optional[str] = None
    caps: 'Capability' = None  # 对话能力（模式/组/根表/工具集）；None 时用默认内核态全能力
    attrs: Dict[str, str] = None  # 自由元数据（镜像层权限策略用；不写内存树）
    # 运行态（不序列化、不写内存树）：最近一次 API 失败的分类详情与连续失败计数。
    # 由 Core 维护，对话观测面从这里生成；成功后清空。
    last_api_error: Optional[dict] = None
    api_error_streak: int = 0
    # 最近一次已提交回合的事件摘要（运行期缓存，不进检查点/快照/日志）。
    # 由 Core.advance_conversation 在提交后写入；观测会话最近事件时读取它。
    last_turn_events: List[dict] = None

    def __init__(self, messages: List[Message] = None, is_sub:bool=False, parent: Optional['Conversation'] = None, is_root: bool = False, metadata: Dict[str, str] = None, name: Optional[str] = None, caps: Optional['Capability'] = None, attrs: Dict[str, str] = None, uid: Optional[str] = None, home_space: Optional[Tuple[str, ...]] = None, member_name: Optional[str] = None):
        self.messages = messages or []
        self.user_batch = UserMessageBatch()
        self.is_sub = is_sub
        self.parent = parent
        self.is_root = is_root
        self.metadata = metadata or {}
        self.name = name
        self.uid = uid
        self.home_space = tuple(home_space) if home_space is not None else None
        self.member_name = member_name
        self.caps = caps if caps is not None else default_kernel_caps()
        self.attrs = dict(attrs or {})
        self.last_api_error = None
        self.api_error_streak = 0
        self.last_turn_events = []
        self._api_cache = None  # (消息数量, 末条消息 id, 投影列表)
        self.validate(require_last_assistant=False)

    @property
    def identity(self) -> str:
        """面向对话的身份文字：名字、空间路径或父路径下的局部位置。"""
        if self.name:
            return self.name
        if self.home_space is not None and self.member_name:
            return ".".join(tuple(self.home_space) + (self.member_name,))
        if self.parent is not None:
            base = self.parent.identity
            return f"{base}.{self.member_name}" if self.member_name else base
        return "对话"

    def space(self):
        """本对话的地址空间：根表加调用者内部 uid，供设备按调用者回答读取。"""
        return self.caps.space(caller_uid=self.uid)

    @property
    def path(self) -> str:
        """空间中的规范路径（空间段加局部名，点号连接）。"""
        if self.member_name and self.home_space is not None:
            return ".".join(tuple(self.home_space) + (self.member_name,))
        return self.member_name or ""
    
    

    def validate(self, require_last_assistant: bool = True) -> None:
        """
        验证对话格式
        :param require_last_assistant: 是否要求最后一条消息是 assistant
        :raises ValueError: 验证失败时抛出
        """
        if not self.messages:
            if require_last_assistant:
                raise ValueError("对话历史不能为空")
            return

        if require_last_assistant:
            last_msg = self.messages[-1]
            if last_msg.role != Role.ASSISTANT.value:
                raise ValueError(f"最后一条消息必须是 assistant，得到：{last_msg.role}")

    def merge_system_messages(self) -> List[SystemMessage]:
        """
        合并前 n 个连续的 system 消息为一个
        :returns: 合并后的消息列表
        """
        if not self.messages:
            return []

        result = []
        system_contents = []
        i = 0

        # 合并连续的 system 消息
        while i < len(self.messages) and self.messages[i].role == Role.SETTING.value:
            system_contents.append(self.messages[i].content)
            i += 1

        if system_contents:
            result.append(Message(
                role=Role.SETTING.value,
                content="\n\n".join(system_contents)
            ))

        # 添加剩余消息
        result.extend(self.messages[i:])
        return result

    def to_api_messages(self) -> List[dict]:
        """
        转换为 OpenAI API 格式的消息列表
        自动合并 system 消息并验证格式

        历史只在追加消息时变化，所以这里缓存投影结果。返回副本（含嵌套的
        tool_calls 与 function 字典）：调用方可以改自己拿到的副本，但不会写回
        缓存。消息数量或最后一条消息对象变化时重新构建；直接改写已有消息内容
        不走缓存失效，当前代码没有这种用法。
        """
        self.validate(require_last_assistant=False)
        last_id = id(self.messages[-1]) if self.messages else None
        cache = self._api_cache
        if cache is not None and cache[0] == len(self.messages) and cache[1] == last_id:
            return [_copy_api_message(message) for message in cache[2]]
        merged = self.merge_system_messages()
        result = [message_to_api_dict(msg) for msg in merged]
        self._api_cache = (len(self.messages), last_id, result)
        return [_copy_api_message(message) for message in result]

    def append_message(self, message: Message) -> None:
        """追加任意已构造的消息，并让 API 投影缓存失效。"""
        self.messages.append(message)
        self._api_cache = None

    def pending_messages(self) -> List[Message]:
        """本轮待提交的消息，工具响应在前，每次非空投递各占一条。"""
        batch = self.user_batch
        # PLM 按整批执行一段程序。逐条分派会使前一段的工具调用被下一段覆盖。
        contents = [batch.get_user_content()] if self.is_python else batch.user_contents
        return [*batch.tool_responses, *(UserMessage(text) for text in contents if text)]

    def messages_with_pending(self):
        """供各模型接口按同一顺序读取历史和本轮输入，不提前提交。"""
        yield from self.messages
        yield from self.pending_messages()

    def append_user_message(self, content: str) -> None:
        """添加用户消息"""
        self.append_message(UserMessage(role=Role.CMD.value, content=content))

    def append_assistant_message(
        self,
        content: str,
        tool_calls: Optional[List[dict]] = None,
        reasoning_content: Optional[str] = None,
    ) -> None:
        """添加助手消息"""
        self.append_message(AssistantMessage(
            role=Role.ASSISTANT.value,
            content=content,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
        ))

    def append_tool_message(self, content: str, tool_call_id: str) -> None:
        """添加工具响应消息"""
        self.append_message(ToolMessage(
            role=Role.TOOL.value,
            content=content,
            tool_call_id=tool_call_id
        ))

    def get_last_messages(self, count: int = 1) -> List[Message]:
        """获取最后 n 条消息"""
        return self.messages[-count:] if self.messages else []

    def to_checkpoint(self) -> dict:
        """单对话检查点：无损、确定性序列化（调试用）。

        存 IR（role + parts，字段顺序固定）；恢复后 to_api_messages()（chat 投影）
        与保存时逐字节一致（前缀缓存命中的前提）。
        """
        return {
            "version": CHECKPOINT_VERSION,
            "name": self.name,
            "uid": self.uid,
            "para_ref": self.para_ref,
            "is_python": self.is_python,
            "is_sub": self.is_sub,
            "is_root": self.is_root,
            "metadata": dict(self.metadata or {}),
            "caps": caps_to_dict(self.caps),
            "attrs": dict(self.attrs or {}),
            "messages": [message_to_dict(m) for m in self.messages],
        }

    def to_snapshot(self) -> dict:
        """重启快照里的单对话形状：检查点 + parent_uid + 待发批次。

        uid 是唯一内部主键；空间归属与名字随记录保存；Python 对话的跨轮
        命名空间不序列化，跨轮状态由约定落在 `$MEM`。
        """
        doc = self.to_checkpoint()
        doc["parent_uid"] = self.parent.uid if self.parent is not None else None
        doc["batch"] = batch_to_dict(self.user_batch)
        doc["space_path"] = list(self.home_space) if self.home_space is not None else None
        doc["member_name"] = self.member_name
        return doc

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'Conversation':
        """从检查点恢复对话（to_checkpoint 的逆操作；uid 在成功后登记）。"""
        version = cp.get("version")
        if version != CHECKPOINT_VERSION:
            raise ValueError(f"不支持的检查点版本 {version}（当前支持 {CHECKPOINT_VERSION}）")
        msgs = [message_from_dict(d) for d in cp.get("messages", [])]
        conv = cls(
            messages=msgs,
            is_sub=bool(cp.get("is_sub", False)),
            is_root=bool(cp.get("is_root", False)),
            metadata=cp.get("metadata") or {},
            name=cp.get("name"),
        )
        conv.uid = cp.get("uid")
        conv.para_ref = cp.get("para_ref")
        conv.is_python = bool(cp.get("is_python", False))
        caps = cp.get("caps")
        if caps is None:
            raise ValueError("检查点缺少 caps：旧版本检查点不再支持，请重新保存")
        conv.caps = caps_from_dict(caps)
        conv.attrs = dict(cp.get("attrs") or {})
        return conv

    @classmethod
    def from_snapshot(cls, doc: dict) -> 'Conversation':
        """从重启快照的单对话形状恢复（to_snapshot 的逆操作；parent 由调用方接回）。

        parent 按 parent_uid 在 snapshot.restore 中统一接；这里 parent 保持 None。
        """
        conv = cls.from_checkpoint(doc)
        conv.uid = doc.get("uid")
        space_path = doc.get("space_path")
        if space_path is not None:
            if not isinstance(space_path, list) or not all(isinstance(seg, str) for seg in space_path):
                raise ValueError("对话快照的 space_path 必须是字符串数组")
            conv.home_space = tuple(space_path)
        member_name = doc.get("member_name")
        if member_name is not None:
            if not isinstance(member_name, str):
                raise ValueError("对话快照的 member_name 必须是字符串")
            conv.member_name = member_name
        batch = doc.get("batch") or {}
        conv.user_batch = batch_from_dict(batch)
        return conv

    @classmethod
    def from_any_list(cls, items: list) -> 'Conversation':
        msgs = []
        for item in items:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                role, content = item
                msgs.append(cls._msg_for(role, content, {}))
            elif isinstance(item, dict):
                msgs.append(cls._msg_for(
                    item.get("role", ""), item.get("content", ""), item))
        return cls(messages=msgs)

    @staticmethod
    def _msg_for(role: str, content: str, extra: dict) -> Message:
        if role == "system":
            return SystemMessage(content=content)
        if role == "user":
            return UserMessage(content=content)
        if role == "assistant":
            return AssistantMessage(content=content, tool_calls=extra.get("tool_calls"))
        if role == "tool":
            return ToolMessage(content=content, tool_call_id=extra.get("tool_call_id", ""))
        return SystemMessage(content=content)


@dataclass
class UserMessageBatch:
    """
    用户消息批量输入
    支持混合工具响应和普通用户内容
    """
    tool_responses: List[ToolMessage] = field(default_factory=list)
    user_contents: List[str] = field(default_factory=list)

    def add_tool_response(self, content: str, tool_call_id: str) -> None:
        """添加工具响应。

        内容与配对 id 都必须是字符串：非字符串以 TypeError 拒绝（不静默 str()），
        由指令边界翻成 Error 工具响应，避免活对象流进对话历史后在下一次 API 调用炸掉。
        """
        if not isinstance(content, str):
            raise TypeError(f"工具响应内容必须是字符串，得到 {type(content).__name__}")
        if not isinstance(tool_call_id, str) or not tool_call_id:
            raise TypeError(f"工具响应的 tool_call_id 必须是非空字符串，得到 {tool_call_id!r}")
        self.tool_responses.append(ToolMessage(content=content, tool_call_id=tool_call_id))

    def add_user_content(self, content: str) -> None:
        """添加用户内容"""
        self.user_contents.append(str(content))

    def clear(self) -> None:
        """清空所有内容"""
        self.tool_responses.clear()
        self.user_contents.clear()

    @classmethod
    def from_any_list(cls, items: List[Union[Tuple[str, str], str]]) -> 'UserMessageBatch':
        """从任意输入列表创建 UserMessageBatch"""
        batch = cls()
        for item in items:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                batch.add_tool_response(content=str(item[0]), tool_call_id=str(item[1]))
            else:
                batch.add_user_content(str(item))
        return batch

    def to_tool_messages(self) -> List[dict]:
        """转换为工具消息列表。"""
        out = []
        for resp in self.tool_responses:
            out.append({"role": "tool", "content": resp.content, "tool_call_id": resp.tool_call_id})
        return out

    def get_user_content(self) -> str:
        """获取合并后的用户内容"""
        return "\n\n".join(self.user_contents)



def tool_exchange(conv: 'Conversation'):
    """最近一次"带工具调用"的 assistant 消息，与它已经拿到的响应。

    返回 (wanted, got)：

    - wanted：那条消息声明的 call id，按声明顺序，只留非空字符串（没有 id 的工具
      调用两边都配不上，不参与配对）；
    - got：已经能对上这些声明的响应 id，**按出现顺序、重复保留**——历史里排在它
      之后的每条 tool 消息算一个，待发批次里的响应也算（工具响应先进批次，下一轮
      推理才写进历史）。同一个 id 收到两次响应属于要判错的情形，去重会把它藏起来，
      所以这里返回列表而不是集合；只做包含判断的调用方自己转 set。

    从后往前找第一条带 tool_calls 的 assistant 消息：tool 响应总是紧跟它的那条，
    再往后没有别的声明，所以找到第一条就够了。
    """
    messages = conv.messages
    last = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "assistant" and getattr(messages[i], "tool_calls", None):
            last = i
            break
    if last is None:
        return [], []
    wanted = []
    for tc in messages[last].tool_calls or []:
        call_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
        if isinstance(call_id, str) and call_id:
            wanted.append(call_id)
    got = [m.tool_call_id for m in messages[last + 1:] if m.role == "tool"]
    got += [r.tool_call_id for r in conv.user_batch.tool_responses]
    return wanted, got


__all__ = [
    'MetaList',
    'MetaDict',
    'LinkNode',
    'Role',
    'ToolCall',
    'Message',
    'SystemMessage',
    'UserMessage',
    'AssistantMessage',
    'ToolMessage',
    'message_to_api_dict',
    'message_to_dict',
    'message_from_dict',
    'batch_to_dict',
    'batch_from_dict',
    'tool_exchange',
    'Conversation',
    'UserMessageBatch',
]
