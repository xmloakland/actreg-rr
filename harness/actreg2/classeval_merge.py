"""ClassEval class handling for the second held-out bench: parse, merge, adapt tests. Torch-free.

A ClassEval row is one hand-written class (`solution_code`) with a unittest suite (`test`).
This module turns rows into harness tasks (`source` + embedded `test` script, pass = exit 0,
the same contract as `codeutil.run_behavior_test`):

* natural task: one class, its own suite;
* merged task: two cohesive classes with disjoint member names fused into one class (A's
  members, then B's; the constructor takes A's parameters then B's, each required parameter
  defaulting to None), whose suite is the union of both suites with every constructor call
  rewritten to keyword arguments and every reference to A or B renamed to the merged class.

Nothing is renamed inside the classes: a pair with any colliding member, constructor
parameter or test-class name is not merged (see BUILD.md for why).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

# Every test script runs in a fresh temporary directory (ClassEval suites create files and
# databases) and ends with a runner whose exit code is the verdict.
TEST_PREFIX = '''import os as _ce_os, tempfile as _ce_tf, shutil as _ce_sh, atexit as _ce_ax
_ce_home, _ce_dir = _ce_os.getcwd(), _ce_tf.mkdtemp(prefix="classeval_")
_ce_os.chdir(_ce_dir)
def _ce_clean():
    _ce_os.chdir(_ce_home)
    _ce_sh.rmtree(_ce_dir, ignore_errors=True)
_ce_ax.register(_ce_clean)
'''
TEST_SUFFIX = '''
import sys as _ce_sys, unittest as _ce_ut
_ce_res = _ce_ut.TextTestRunner(stream=_ce_sys.stderr, verbosity=0).run(
    _ce_ut.defaultTestLoader.loadTestsFromModule(_ce_sys.modules[__name__]))
_ce_sys.exit(0 if (_ce_res.wasSuccessful() and _ce_res.testsRun > 0) else 1)
'''


@dataclass
class ClassInfo:
    """One parsed ClassEval class, or the reason it cannot be used."""
    task_id: str
    name: str
    imports: list = field(default_factory=list)       # import statements, source text
    node: ast.ClassDef | None = None
    params: list = field(default_factory=list)        # [(name, default ast or None)]
    members: set = field(default_factory=set)         # methods, class attrs, self.<attr>
    test: str = ""
    test_classes: set = field(default_factory=set)
    reason: str = ""                                  # non-empty: unusable for merging


def _strip_main(tree: ast.Module) -> ast.Module:
    """Drop `if __name__ == "__main__": ...` blocks (the suffix runs the suite)."""
    tree.body = [n for n in tree.body if not (isinstance(n, ast.If)
                 and "__name__" in ast.unparse(n.test))]
    return tree


def wrap_test(test_body: str, imports: list) -> str:
    """Self-contained test script: sandbox prefix, the class's imports, suite, runner."""
    return TEST_PREFIX + "\n".join(imports) + "\n\n" + test_body.rstrip() + "\n" + TEST_SUFFIX


def _self_attrs(cls: ast.ClassDef) -> set:
    return {n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name) and n.value.id == "self"}


def _class_level_names(cls: ast.ClassDef) -> set:
    out = set()
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
    return out


def _init_of(cls: ast.ClassDef):
    return next((f for f in cls.body if isinstance(f, ast.FunctionDef)
                 and f.name == "__init__"), None)


def _init_params(init) -> tuple[list, str]:
    if init is None:
        return [], ""
    a = init.args
    if a.vararg or a.kwarg or a.posonlyargs or a.kwonlyargs:
        return [], "constructor uses *args/**kwargs/positional-only/keyword-only parameters"
    names = [x.arg for x in a.args[1:]]
    defaults = [None] * (len(names) - len(a.defaults)) + list(a.defaults)
    return list(zip(names, defaults)), ""


def parse_row(row: dict) -> ClassInfo:
    """Parse one ClassEval row. `reason` says why it cannot take part in a merge."""
    info = ClassInfo(task_id=row["task_id"], name=row["class_name"],
                     test=row["test"], test_classes=set(row.get("test_classes") or []))
    try:
        tree = ast.parse(row["solution_code"])
    except SyntaxError:
        info.reason = "solution does not parse"
        return info
    info.imports = [ast.unparse(n) for n in tree.body
                    if isinstance(n, (ast.Import, ast.ImportFrom))]
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    other = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef))]
    if len(classes) != 1 or other:
        info.reason = "module has code besides imports and one class"
        return info
    cls = info.node = classes[0]
    if cls.bases or cls.keywords or cls.decorator_list:
        info.reason = "class has bases, keywords or decorators"
        return info
    if any(isinstance(n, ast.Name) and n.id == cls.name for n in ast.walk(cls)):
        info.reason = "class body refers to its own name"
        return info
    info.params, info.reason = _init_params(_init_of(cls))
    info.members = (_class_level_names(cls) | _self_attrs(cls)) - {"__init__"}
    return info


def natural_task_parts(row: dict) -> tuple[str, str]:
    """(source, test script) of a natural task: the class as written, its own suite."""
    tree = _strip_main(ast.parse(row["test"]))
    imports = [ast.unparse(n) for n in ast.parse(row["solution_code"]).body
               if isinstance(n, (ast.Import, ast.ImportFrom))]
    return row["solution_code"].strip() + "\n", wrap_test(ast.unparse(tree), imports)


def collision(a: ClassInfo, b: ClassInfo) -> str:
    """Why A and B cannot be merged without renaming; '' if they can."""
    if a.name == b.name:
        return "same class name"
    if a.members & b.members:
        return "member names collide: %s" % sorted(a.members & b.members)[:5]
    pa, pb = {p for p, _ in a.params}, {p for p, _ in b.params}
    if pa & pb:
        return "constructor parameter names collide: %s" % sorted(pa & pb)
    if a.test_classes & b.test_classes:
        return "test class names collide"
    names = {a.name, b.name}
    if (pa | pb | a.members | b.members) & names:
        return "a member is named like one of the classes"
    return ""


def _body_without_init(cls: ast.ClassDef) -> list:
    body = [n for n in cls.body if not (isinstance(n, ast.FunctionDef) and n.name == "__init__")]
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None),
                                                               ast.Constant):
        body = body[1:]                                     # class docstring
    return body


def _init_stmts(cls: ast.ClassDef) -> list:
    init = _init_of(cls)
    if init is None:
        return []
    return [s for s in init.body if not isinstance(s, ast.Pass)
            and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]


def merged_source(a: ClassInfo, b: ClassInfo, name: str) -> str:
    """One class holding A's and B's members; constructor params A then B, all defaulted."""
    params = a.params + b.params
    args = ast.arguments(posonlyargs=[], args=[ast.arg("self")] + [ast.arg(p) for p, _ in params],
                         vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None,
                         defaults=[d if d is not None else ast.Constant(None) for _, d in params])
    body = _init_stmts(a.node) + _init_stmts(b.node)
    init = ast.FunctionDef(name="__init__", args=args, body=body or [ast.Pass()],
                           decorator_list=[], returns=None)
    cls = ast.ClassDef(name=name, bases=[], keywords=[], decorator_list=[],
                       body=[init] + _body_without_init(a.node) + _body_without_init(b.node))
    for n in (init, cls):
        if "type_params" in n._fields:                      # Python >= 3.12
            n.type_params = []
    imports = list(dict.fromkeys(a.imports + b.imports))
    mod = ast.Module(body=[ast.parse(i).body[0] for i in imports] + [cls], type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod).strip() + "\n"


class _TestRewriter(ast.NodeTransformer):
    """Constructor calls of A or B -> merged keyword calls; other references renamed."""

    def __init__(self, params: dict, merged: str):
        self.params, self.merged, self.error = params, merged, ""

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Name) and f.id == self.merged and getattr(f, "_ce_from", None):
            names = self.params[f._ce_from]
            if any(isinstance(x, ast.Starred) for x in node.args) or \
                    any(k.arg is None for k in node.keywords):
                self.error = "test calls a constructor with *args/**kwargs"
            elif len(node.args) > len(names):
                self.error = "test passes more positional args than the constructor takes"
            else:
                node.keywords = [ast.keyword(arg=n, value=v)
                                 for n, v in zip(names, node.args)] + node.keywords
                node.args = []
        return node

    def visit_Name(self, node: ast.Name):
        if node.id in self.params:
            new = ast.copy_location(ast.Name(id=self.merged, ctx=node.ctx), node)
            new._ce_from = node.id
            return new
        return node


def merged_test(a: ClassInfo, b: ClassInfo, name: str) -> tuple[str, str]:
    """(test script, error). Union of both suites adapted to the merged class."""
    params = {a.name: [p for p, _ in a.params], b.name: [p for p, _ in b.params]}
    parts = []
    for side in (a, b):
        tree = _strip_main(ast.parse(side.test))
        rw = _TestRewriter(params, name)
        tree = rw.visit(tree)
        if rw.error:
            return "", rw.error
        ast.fix_missing_locations(tree)
        parts.append(ast.unparse(tree))
    imports = list(dict.fromkeys(a.imports + b.imports))
    return wrap_test("\n\n".join(parts), imports), ""
