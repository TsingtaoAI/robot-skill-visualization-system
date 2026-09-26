#!/usr/bin/env python3
"""执行 DeepSeek Flash 给出的轨迹代码，把技能一步一步打到 stdout。

约束：
- 必须定义 plan()
- 只能用 math / emit / 少量内建
- 禁止 import、文件、网络、属性穿透
- 每产出一步立刻 print 一行 JSON（父进程边收边发给机器狗）
"""
from __future__ import annotations

import ast
import json
import math
import sys
import traceback

MAX_CODE_CHARS = 4000
MAX_STEPS = 40
MAX_AST_NODES = 400

ALLOWED_CALLS = {
    "range",
    "len",
    "min",
    "max",
    "abs",
    "float",
    "int",
    "enumerate",
    "zip",
    "list",
    "dict",
    "tuple",
    "round",
    "pow",
    "sum",
    "sorted",
    "reversed",
    "emit",
    "plan",
}
MATH_ATTR = {
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "pi",
    "tau",
    "e",
    "sqrt",
    "hypot",
    "radians",
    "degrees",
    "floor",
    "ceil",
    "fabs",
    "exp",
    "log",
    "log10",
    "pow",
    "isfinite",
    "copysign",
    "trunc",
    "fmod",
}
ALLOWED_NODE_TYPES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Yield,
    ast.For,
    ast.If,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.ListComp,
    ast.comprehension,
    ast.Subscript,
    ast.Slice,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


class CodeRejected(RuntimeError):
    pass


class StepLimit(RuntimeError):
    pass


def _dump(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def validate_ast(src: str) -> None:
    if len(src) > MAX_CODE_CHARS:
        raise CodeRejected(f"code too long ({len(src)}>{MAX_CODE_CHARS})")
    try:
        tree = ast.parse(src, filename="<flash>", mode="exec")
    except SyntaxError as e:
        raise CodeRejected(f"syntax: {e}") from e
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise CodeRejected("ast too large")
    has_plan = False
    for node in nodes:
        if not isinstance(node, ALLOWED_NODE_TYPES):
            raise CodeRejected(f"forbidden syntax {type(node).__name__}")
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                raise CodeRejected("function name not allowed")
            if node.name == "plan":
                has_plan = True
            if node.args.kwarg or node.args.vararg:
                raise CodeRejected("star args not allowed")
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise CodeRejected("name not allowed")
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.value.id != "math":
                raise CodeRejected("only math.* attributes allowed")
            if node.attr not in MATH_ATTR:
                raise CodeRejected(f"math.{node.attr} not allowed")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id not in ALLOWED_CALLS:
                    raise CodeRejected(f"call {func.id}() not allowed")
            elif isinstance(func, ast.Attribute):
                if not isinstance(func.value, ast.Name) or func.value.id != "math":
                    raise CodeRejected("only math.* calls allowed")
            else:
                raise CodeRejected("call not allowed")
        if isinstance(node, ast.For):
            if not isinstance(node.target, ast.Name):
                raise CodeRejected("for-target must be a name")
    if not has_plan:
        raise CodeRejected("must define plan()")


def _as_skill(item: object) -> dict | None:
    if not isinstance(item, dict):
        return None
    out = {}
    for key, val in item.items():
        if not isinstance(key, str):
            continue
        if key == "skill" and isinstance(val, str):
            out[key] = val
        elif key in ("nod",) and isinstance(val, bool):
            out[key] = val
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = float(val)
    if "skill" not in out:
        return None
    return out


def run_source(src: str) -> int:
    validate_ast(src)
    n_printed = 0

    def emit(**kwargs: object) -> None:
        nonlocal n_printed
        if n_printed >= MAX_STEPS:
            raise StepLimit()
        step = _as_skill(kwargs)
        if not step:
            return
        _dump(step)
        n_printed += 1

    safe_builtins = {
        "range": range,
        "len": len,
        "min": min,
        "max": max,
        "abs": abs,
        "float": float,
        "int": int,
        "enumerate": enumerate,
        "zip": zip,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "round": round,
        "pow": pow,
        "sum": sum,
        "sorted": sorted,
        "reversed": reversed,
        "True": True,
        "False": False,
        "None": None,
    }
    ns = {
        "__builtins__": safe_builtins,
        "math": math,
        "emit": emit,
    }
    exec(compile(src, "<flash>", "exec"), ns, ns)  # noqa: S102
    plan = ns.get("plan")
    if not callable(plan):
        raise CodeRejected("plan is not callable")
    used_emit = n_printed > 0
    try:
        result = plan()
    except StepLimit:
        return n_printed
    if used_emit:
        return n_printed
    if result is None:
        return n_printed
    if isinstance(result, dict):
        seq = [result]
    elif hasattr(result, "__iter__") and not isinstance(result, (str, bytes)):
        seq = result
    else:
        raise CodeRejected("plan() must emit, yield, or return skill dicts")
    try:
        for item in seq:
            if n_printed >= MAX_STEPS:
                break
            step = _as_skill(item)
            if not step:
                continue
            _dump(step)
            n_printed += 1
    except StepLimit:
        pass
    return n_printed


def main() -> int:
    src = sys.stdin.read()
    try:
        n = run_source(src)
    except CodeRejected as e:
        sys.stderr.write(f"REJECT {e}\n")
        return 2
    except Exception:
        traceback.print_exc()
        return 3
    if n <= 0:
        sys.stderr.write("REJECT plan produced 0 steps\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
