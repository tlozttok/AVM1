"""对话空间：归属路径和成员的派生视图。

空间没有持久节点。一个对话的归属空间由 ``Conversation.home_space`` 记录，
局部名由 ``Conversation.member_name`` 记录；一个空间是否存在、有哪些子空间，
都由活对话的归属路径投影出来。这里只放解析、校验和投影逻辑，不保存状态。
"""

from typing import Iterable, Tuple

from .exceptions import IllegalOperationError, VMMemoryError


def _check_segment(name, what: str) -> str:
    if not isinstance(name, str) or name == "":
        raise IllegalOperationError(f"{what}必须是非空字符串")
    if "." in name:
        raise IllegalOperationError(f"{what}不能包含点号：{name!r}")
    return name


def parse_relative_space_path(raw) -> Tuple[str, ...]:
    """解析创建指令的 ``space_path``；省略或空串表示创建者的归属空间。"""
    if raw is None or raw == "":
        return ()
    if not isinstance(raw, str):
        raise IllegalOperationError(f"space_path 必须是字符串，得到 {type(raw).__name__}")
    parts = raw.split(".")
    for part in parts:
        _check_segment(part, "空间路径段")
    return tuple(parts)


def check_member_name(name) -> str:
    return _check_segment(name, "成员名")


def _check_home_path(path) -> Tuple[str, ...]:
    if not isinstance(path, (tuple, list)):
        raise VMMemoryError(f"归属路径必须是段序列，得到 {type(path).__name__}")
    result = []
    for seg in path:
        if not isinstance(seg, str) or seg == "":
            raise VMMemoryError(f"归属路径的段必须是非空字符串：{seg!r}")
        if "." in seg:
            raise VMMemoryError(f"归属路径的段不能包含点号：{seg!r}")
        result.append(seg)
    return tuple(result)


def _path_text(path) -> str:
    return ".".join(path) if path else "(根)"


class SpaceView:
    """一组活对话投影出的空间结构；不持有或修改 Core 状态。"""

    def __init__(self, conversations: Iterable):
        entries = []
        for conv in conversations:
            home = getattr(conv, "home_space", None)
            member = getattr(conv, "member_name", None)
            if home is None or member is None:
                continue
            entries.append((tuple(home), member, conv))
        self._entries = entries

    def _homes(self):
        return (home for home, _member, _conv in self._entries)

    def child_spaces(self, path) -> list:
        path = tuple(path)
        names = {
            home[len(path)]
            for home in self._homes()
            if len(home) > len(path) and home[:len(path)] == path
        }
        return sorted(names)

    def direct_members(self, path) -> list:
        path = tuple(path)
        members = [
            conv for home, _member, conv in self._entries if home == path
        ]
        return sorted(members, key=lambda c: c.member_name)

    def space_exists(self, path) -> bool:
        path = tuple(path)
        if not path:
            return True
        return any(
            home == path or (len(home) > len(path) and home[:len(path)] == path)
            for home in self._homes()
        )

    def validate_new_home(self, home) -> None:
        """新归属路径不得把某个成员名当作空间段使用。"""
        home = _check_home_path(home)
        for index, segment in enumerate(home):
            parent = home[:index]
            for other_home, other_member, _conv in self._entries:
                if other_home == parent and other_member == segment:
                    raise VMMemoryError(
                        f"空间路径 {_path_text(home)} 的段 {segment!r} "
                        f"已经是 {_path_text(parent)} 中的成员名"
                    )

    def check_name_free(self, home, name) -> None:
        """成员名不得与该空间的成员或子空间名冲突。"""
        home = tuple(home)
        for other_home, other_member, _conv in self._entries:
            if other_home == home and other_member == name:
                raise VMMemoryError(
                    f"空间 {_path_text(home)} 里已经存在名为 {name!r} 的成员"
                )
            if (
                len(other_home) > len(home)
                and other_home[:len(home)] == home
                and other_home[len(home)] == name
            ):
                raise VMMemoryError(
                    f"空间 {_path_text(home)} 里已经存在名为 {name!r} 的子空间"
                )

    def auto_member_name(self, home, base: str) -> str:
        candidate = base
        suffix = 2
        while True:
            try:
                self.check_name_free(home, candidate)
            except VMMemoryError:
                candidate = f"{base}-{suffix}"
                suffix += 1
                continue
            return candidate

    def resolve(self, path):
        """解析设备路径：返回 ("space", path) 或 ("member", conversation)。"""
        path = tuple(path)
        if not path:
            return ("space", ())
        parent, name = path[:-1], path[-1]
        member = None
        for home, member_name, conv in self._entries:
            if home == parent and member_name == name:
                member = conv
                break
        is_space = any(
            home == path or (len(home) > len(path) and home[:len(path)] == path)
            for home in self._homes()
        )
        if member is not None and is_space:
            raise VMMemoryError(
                f"空间路径 {_path_text(path)} 同时是成员和空间：当前归属记录不一致"
            )
        if member is not None:
            return ("member", member)
        if is_space:
            return ("space", path)
        raise VMMemoryError(f"空间路径不存在：{_path_text(path)}")
