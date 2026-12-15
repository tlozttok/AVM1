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


def test_R5_plm_package_does_not_import_kernel():
    """实现层不得反向依赖内核；宿主环境只由 env.py 取得。"""
    for path in PLM.rglob("*.py"):
        relative, _ = _imports(path)
        forbidden = {"core", "instructions", "persistence", "execution"} & relative
        assert not forbidden, f"{path} 不得 import 内核模块：{sorted(forbidden)}"
        if path.name != "env.py":
            leaked = {"modules", "sandbox"} & relative
            assert not leaked, f"{path} 只能经 env.py 访问宿主环境：{sorted(leaked)}"
