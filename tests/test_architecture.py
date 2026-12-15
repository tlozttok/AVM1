"""架构规则：服务层与 Core 的依赖方向（计划 plan-service-layer-2026-11-17）。

规则只检查 avm/ 内的 import 语句（含函数内 import）；外部依赖（openai 等）
单独检查。每条规则都在实施时做过"注入违规必须失败"的校准，结果见
report-service-layer-2026-11-17.md。
"""

import ast
from importlib.util import resolve_name
from pathlib import Path

AVM = Path(__file__).resolve().parent.parent / "avm"
EXECUTION = AVM / "execution"


def _imports(path: Path):
    """按所在子包解析相对导入，同时检查绝对导入和函数内导入。"""
    package = ".".join(path.parent.relative_to(AVM.parent).parts)
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def modules(nodes):
        result = set()
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                names = [base] + [f"{base}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.startswith("avm."):
                    result.add(name.rsplit(".", 1)[-1])
                else:
                    result.add(name.split(".")[0])
        return result

    return modules(ast.walk(tree)), modules(tree.body)


def test_R1_service_modules_do_not_import_core():
    for path in EXECUTION.rglob("*.py"):
        relative, _ = _imports(path)
        assert "core" not in relative, f"{path} 不得 import core（含函数内）"


def test_R2_executor_does_not_import_llm_or_plm():
    relative, _ = _imports(EXECUTION / "executor.py")
    assert "llm" not in relative and "plm" not in relative


def test_R2b_llm_and_plm_do_not_import_each_other():
    llm_rel, _ = _imports(EXECUTION / "llm.py")
    plm_rel, _ = _imports(EXECUTION / "plm.py")
    assert "plm" not in llm_rel, "avm/execution/llm.py 不得 import plm"
    assert "llm" not in plm_rel, "avm/execution/plm.py 不得 import llm"


def test_R2c_instructions_does_not_import_core():
    relative, _ = _imports(AVM / "instructions.py")
    assert "core" not in relative, "指令集（L3）不得反向 import Core"


def test_R3_core_top_level_has_no_protocol_or_service_impl():
    _, top = _imports(AVM / "core.py")
    forbidden = {"openai", "dotenv", "python_server", "llm", "plm"}
    assert not (forbidden & set(top)), f"core.py 顶层出现协议/服务实现 import：{sorted(forbidden & set(top))}"


def test_R4_l0_modules_do_not_import_openai():
    for name in ("types", "exceptions", "memory/tree", "memory/codec", "memory/nodes",
                 "capabilities", "modules",
                 "sandbox", "memory_device"):
        relative, top = _imports(AVM / f"{name}.py")
        assert "openai" not in top and "openai" not in relative, f"L0 模块 {name}.py 依赖 openai"


# ----------------------------------------------------------------------
# PLM 包边界（计划 plan-plm-package-boundary-2026-12-14）
# ----------------------------------------------------------------------

PLM = AVM / "plm"
KERNEL_MODULES = ("avm.core", "avm.instructions", "avm.persistence", "avm.execution")
HOST_MODULES = ("avm.modules", "avm.sandbox")


def _package_of(path: Path) -> str:
    return ".".join(path.parent.relative_to(AVM.parent).parts)


def _resolved_modules(source: str, package: str) -> set:
    """完整点分模块路径。

    `_imports` 只保留路径末段，`from ..execution.plm import` 会退化成 `plm`，
    看不出包边界。R5 用这里的结果做前缀匹配。
    """
    tree = ast.parse(source)
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            result.add(base)
            result.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
    return result


def _modules_under(names, prefixes) -> list:
    hits = []
    for name in names:
        for prefix in prefixes:
            if name == prefix or name.startswith(prefix + "."):
                hits.append(name)
                break
    return sorted(hits)


def test_R5_plm_package_does_not_import_kernel():
    """实现层不得反向依赖内核；宿主环境只由 env.py 取得。"""
    for path in PLM.rglob("*.py"):
        modules = _resolved_modules(path.read_text(encoding="utf-8"), _package_of(path))
        forbidden = _modules_under(modules, KERNEL_MODULES)
        assert not forbidden, f"{path} 不得 import 内核模块：{forbidden}"
        if path.name != "env.py":
            leaked = _modules_under(modules, HOST_MODULES)
            assert not leaked, f"{path} 只能经 env.py 访问宿主环境：{leaked}"


def test_R5_detects_multi_segment_imports():
    """审查反馈第 6 项的两种写法必须被判为越界。"""
    samples = [
        ("from ..execution.plm import PLMService", "avm.plm"),
        ("import avm.persistence.journal", "avm.plm"),
    ]
    for source, package in samples:
        modules = _resolved_modules(source, package)
        assert _modules_under(modules, KERNEL_MODULES), (source, modules)


# ----------------------------------------------------------------------
# 调度器状态所有权（计划 plan-core-state-ownership-2026-12-15）
# ----------------------------------------------------------------------

SCHEDULER_STATE_FIELDS = {
    "_active_cid", "_ready_cids", "_dormant_cids",
    "_instruction_budget", "_activation_instructions",
    "_shutdown_cid", "_shutdown_budget", "_shutdown_idle_handed",
}
MUTATING_METHODS = {
    "append", "insert", "remove", "pop", "clear", "extend", "sort", "reverse",
}


def _scheduler_state_writes(source: str) -> list:
    """直接写调度器状态字段的位置：赋值、删除、下标写入、队列修改方法。"""
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in SCHEDULER_STATE_FIELDS:
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    found.append(node.attr)
            if (isinstance(node.ctx, ast.Load)
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr in SCHEDULER_STATE_FIELDS
                    and node.attr in MUTATING_METHODS):
                found.append(node.value.attr)
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr in SCHEDULER_STATE_FIELDS
                and isinstance(node.ctx, (ast.Store, ast.Del))):
            found.append(node.value.attr)
    return sorted(set(found))


def test_R6_scheduler_state_is_written_only_in_scheduler():
    for path in AVM.rglob("*.py"):
        if path == AVM / "scheduler.py":
            continue
        writes = _scheduler_state_writes(path.read_text(encoding="utf-8"))
        assert not writes, f"{path} 不得直接写调度器状态：{writes}"


def test_R6_detects_scheduler_state_writes():
    samples = [
        "scheduler._active_cid = 1",
        "self.scheduler._ready_cids.append(1)",
        "self.scheduler._dormant_cids = []",
        "self.scheduler._ready_cids[0] = 1",
        "self.scheduler._dormant_cids.clear()",
        "del self.scheduler._shutdown_cid",
    ]
    for source in samples:
        assert _scheduler_state_writes(source), source
    assert not _scheduler_state_writes("scheduler.restore_schedule(1, [], [])")
    assert not _scheduler_state_writes("state = scheduler.schedule_state()")
