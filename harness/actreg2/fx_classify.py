"""Post hoc classifiers of a stored generation, used by the factor reports (k_report, s6_report)
for two secondary outcomes (runs_factors/DESIGN.md, "Outcomes per cell"):

  copy-excluded refactor  not an exact copy of the input, not a strict renamed copy of it, and
                          mean LCOM4 reduced (mean_red > 0);
  strict refactor         primary-class LCOM4 reduced (prim_red > 0) AND the output has code
                          (not empty, parses, has a class, no SyntaxError) AND no interface break
                          of the entry class the test uses (entry class present; every member the
                          test uses present; every constructor / method call the test makes binds).

The functions below are copied, unchanged in behaviour, from the classifier code the reports
imported at run time (commit b9865d1 recorded in k_report.json `inputs`), so that this harness
is self-contained; tests/test_fx_classify.py checks on stored records that the outputs are
identical. Only what the two outcomes need is kept: the primary-cause labels other than
"no code", the subcauses and the repetition check are not needed and are left out.

A program's view is what Python sees at run time: top-level classes (last definition of a
name wins), module-level class aliases (`E = Other`), members own or inherited from classes
defined in the same program. The task's view is the original entry class (frozen tasks file)
and what the test uses of it: attributes accessed on names bound to `Entry(...)` (or on
`Entry(...)` itself) that are public members of the original entry class, and every
constructor / method call on such instances.
"""
from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, field

TASKS_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "assets", "exec_bench_v3_tasks.json")


# ----------------------------------------------------------------------------- copies
def class_bodies(code: str) -> list[tuple[str, str]] | None:
    """(name, body text from the first body statement to the class end, whitespace collapsed)
    of every top-level class; None when the code does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    lines, out = code.splitlines(), []
    for n in (x for x in tree.body if isinstance(x, ast.ClassDef)):
        b0 = n.body[0]
        out.append((n.name, " ".join("\n".join(lines[b0.lineno - 1:n.end_lineno])[b0.col_offset:].split())))
    return out


def base_name(name: str) -> str:
    """Helper name mapped back: one leading underscore and a trailing _P<digits> stripped."""
    return re.sub(r"_P\d+$", "", name[1:] if name.startswith("_") else name)


def copy_flags(gen: str, source: str | None) -> tuple[bool, bool]:
    """(strict, loose) renamed copy. strict: every class of gen, its name mapped back by
    `base_name`, has the body of the source class of that name (at least one class); loose:
    some class of gen has the body of some source class. Callers exclude exact copies."""
    g, s = class_bodies(gen), class_bodies(source or "")
    if not g or not s:
        return False, False
    src = dict(s)
    same = [src.get(base_name(n)) == b for n, b in g]
    return all(same), any(b in set(src.values()) for _, b in g)


def is_exact(rec: dict, source: str | None) -> bool:
    """Exact copy of the input: the generation equals the source up to surrounding whitespace."""
    gen = rec.get("gen") or ""
    return bool(source is not None and gen.strip() == source.strip())


def _refac(r: dict) -> bool:
    return r.get("mean_red") is not None and r["mean_red"] > 0


def copy_excluded_refactor(r: dict, source: str | None) -> bool:
    """Copy-excluded refactor of one record (module docstring)."""
    exact = is_exact(r, source)
    strict_copy = (not exact) and copy_flags(r.get("gen") or "", source)[0]
    return not exact and not strict_copy and _refac(r)


# ----------------------------------------------------------------------------- program model
@dataclass
class ClassInfo:
    """What one class body provides: methods (last def wins), class names, self.X, bases."""
    name: str
    methods: dict[str, ast.FunctionDef] = field(default_factory=dict)
    attrs: set[str] = field(default_factory=set)
    self_attrs: set[str] = field(default_factory=set)
    bases: list[str] = field(default_factory=list)
    dataclass_like: bool = False


def _self_assigned(fn: ast.FunctionDef) -> set[str]:
    """Attribute names X of `self.X = / += / : T =` inside a method (self = first parameter)."""
    args = fn.args.posonlyargs + fn.args.args
    if not args:
        return set()
    me, out = args[0].arg, set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            targets = n.targets
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
            targets = [n.target]
        else:
            continue
        for t in targets:
            for e in (t.elts if isinstance(t, ast.Tuple) else [t]):
                if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == me:
                    out.add(e.attr)
    return out


def class_info(node: ast.ClassDef) -> ClassInfo:
    """Methods, class-level names and self.X assignments of one class body."""
    ci = ClassInfo(node.name, bases=[b.id for b in node.bases if isinstance(b, ast.Name)])
    ci.dataclass_like = any("dataclass" in ast.dump(d) for d in node.decorator_list)
    for st in node.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ci.methods[st.name] = st
            ci.self_attrs |= _self_assigned(st)
        elif isinstance(st, ast.Assign):
            ci.attrs |= {t.id for t in st.targets if isinstance(t, ast.Name)}
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            ci.attrs.add(st.target.id)
    return ci


@dataclass
class Module:
    """Top-level classes and class aliases of one program."""
    classes: dict[str, ClassInfo]
    aliases: dict[str, str]

    def resolve(self, name: str) -> ClassInfo | None:
        """The class a module-level name is bound to (following up to 5 aliases)."""
        for _ in range(5):
            if name in self.classes:
                return self.classes[name]
            if name not in self.aliases:
                return None
            name = self.aliases[name]
        return None

    def members(self, ci: ClassInfo, seen: frozenset = frozenset()) -> tuple[dict[str, ast.FunctionDef], set[str]]:
        """(methods, attribute names) of a class including bases defined in the module."""
        methods: dict[str, ast.FunctionDef] = {}
        attrs: set[str] = set()
        for b in ci.bases:
            bi = self.resolve(b)
            if bi is not None and bi.name not in seen and bi.name != ci.name:
                m, a = self.members(bi, seen | {ci.name})
                methods.update(m)
                attrs |= a
        methods.update(ci.methods)
        return methods, attrs | ci.attrs | ci.self_attrs


def module(tree: ast.Module) -> Module:
    """Module view of a parsed program."""
    classes: dict[str, ClassInfo] = {}
    aliases: dict[str, str] = {}
    for st in tree.body:
        if isinstance(st, ast.ClassDef):
            classes[st.name] = class_info(st)
        elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Name):
            aliases.update({t.id: st.value.id for t in st.targets if isinstance(t, ast.Name)})
    return Module(classes, aliases)


def parse(code: str | None) -> ast.Module | None:
    """ast.parse or None."""
    try:
        return ast.parse(code or "")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


# ----------------------------------------------------------------------------- task model
@dataclass
class Call:
    """One call the test makes on the entry class (member None = constructor) or an instance."""
    member: str | None
    n_pos: int
    keywords: tuple[str, ...]
    starred: bool


@dataclass
class Task:
    """The original entry class and what the test uses of it."""
    entry: str
    used: list[str]
    calls: list[Call]


def _call(n: ast.Call, member: str | None) -> Call:
    starred = any(isinstance(a, ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords)
    return Call(member, len(n.args), tuple(k.arg for k in n.keywords if k.arg), starred)


def test_usage(test: str, entry: str) -> tuple[list[str], list[Call]]:
    """Attributes used on entry instances and the constructor / method calls, in source order."""
    tree = ast.parse(test)
    inst: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) \
                and n.value.func.id == entry:
            inst |= {t.id for t in n.targets if isinstance(t, ast.Name)}

    def on_entry(v: ast.AST) -> bool:
        return (isinstance(v, ast.Name) and v.id in inst) or \
            (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == entry)
    nodes = sorted((n for n in ast.walk(tree) if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset))
    used, calls = [], []
    for n in nodes:
        if isinstance(n, ast.Attribute) and on_entry(n.value) and n.attr not in used:
            used.append(n.attr)
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id == entry:
                calls.append(_call(n, None))
            elif isinstance(n.func, ast.Attribute) and on_entry(n.func.value):
                calls.append(_call(n, n.func.attr))
    return used, calls


def task_model(t: dict) -> Task:
    """Task view of one entry of the frozen tasks file."""
    ci = module(ast.parse(t["source"])).resolve(t["entry"])
    methods, attrs = ({}, set()) if ci is None else (ci.methods, ci.attrs | ci.self_attrs)
    members = {m for m in methods if not m.startswith("_")} | {a for a in attrs if not a.startswith("_")}
    used, calls = test_usage(t["test"], t["entry"])
    return Task(t["entry"], [u for u in used if u in members], calls)


_TASKS: dict[str, Task] = {}
_SOURCES: dict[str, str] = {}


def tasks(path: str = TASKS_JSON) -> dict[str, Task]:
    """{task name: Task}, cached; also fills `sources`."""
    if not _TASKS:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)["tasks"]
        _TASKS.update({t["name"]: task_model(t) for t in raw})
        _SOURCES.update({t["name"]: t["source"] for t in raw})
    return _TASKS


def sources() -> dict[str, str]:
    """{task name: original code}."""
    tasks()
    return _SOURCES


# ----------------------------------------------------------------------------- breaks
def binds(fn: ast.FunctionDef | None, c: Call) -> bool:
    """Can the call bind to the method's parameters (self dropped unless staticmethod)?
    fn None = object's no-argument constructor."""
    if c.starred:
        return True
    if fn is None:
        return c.n_pos == 0 and not c.keywords
    a = fn.args
    deco = {d.id for d in fn.decorator_list if isinstance(d, ast.Name)}
    pos = [x.arg for x in a.posonlyargs + a.args]
    if "staticmethod" not in deco and pos:
        pos = pos[1:]
    if c.n_pos > len(pos) and a.vararg is None:
        return False
    named = set(c.keywords)
    required = [p for i, p in enumerate(pos) if c.n_pos <= i < len(pos) - len(a.defaults)]
    req_kw = [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    if any(p not in named for p in required + req_kw):
        return False
    return a.kwarg is not None or named <= set(pos[c.n_pos:]) | {x.arg for x in a.kwonlyargs}


def missing_members(t: Task, mod: Module, ci: ClassInfo) -> list[str]:
    """Used members of the original entry absent from ci (none when ci has __getattr__)."""
    methods, attrs = mod.members(ci)
    if "__getattr__" in methods:
        return []
    have = set(methods) | attrs
    return [u for u in t.used if u not in have]


def signature_breaks(t: Task, mod: Module, ci: ClassInfo) -> list[str]:
    """Distinct test calls that cannot bind: '__init__' or the method name."""
    methods, _ = mod.members(ci)
    out: list[str] = []
    for c in t.calls:
        if c.member is None:
            if ci.dataclass_like or "__new__" in methods:
                continue
            bad, name = not binds(methods.get("__init__"), c), "__init__"
        else:
            bad, name = c.member in methods and not binds(methods[c.member], c), c.member
        if bad and name not in out:
            out.append(name)
    return out


def _no_code(gen: str | None, parses: bool, err: str, tree: ast.Module | None) -> bool:
    """Empty, unparseable, classless or a syntax error at run time."""
    if gen is None or not str(gen).strip():
        return True
    if not parses or tree is None:
        return True
    if not any(isinstance(n, ast.ClassDef) for n in ast.walk(tree)):
        return True
    return "SyntaxError" in err or "IndentationError" in err


def interface_intact(task_id: str, gen: str | None, parses: bool, err: str | None) -> bool:
    """The output has code and no interface break of the entry class the test uses. A task
    missing from the tasks file has no breaks by construction (as in the original)."""
    err = err or ""
    tree = parse(gen) if gen and str(gen).strip() else None
    if _no_code(gen, parses, err, tree):
        return False
    mod = module(tree)
    t = tasks().get(task_id)
    if t is None:
        return True
    ci = mod.resolve(t.entry)
    if ci is None:
        return False
    return not missing_members(t, mod, ci) and not signature_breaks(t, mod, ci)


def strict_refactor(r: dict) -> bool:
    """Strict refactor of one record (module docstring)."""
    if not (r.get("prim_red") is not None and r["prim_red"] > 0):
        return False
    return interface_intact(r["id"], r.get("gen"), bool(r.get("parses")), r.get("test_err"))
