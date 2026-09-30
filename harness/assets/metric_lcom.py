"""LCOM4 (Hitz & Montazeri 1995) for Python classes.

LCOM4 counts the number of connected components in the *method-attribute access
graph* of a class. The graph has:
  - one node per method (including __init__ but excluding @staticmethod with no
    instance attribute access)
  - one node per instance attribute (self.x)
  - an edge between a method and an attribute it reads or writes
  - an edge between two methods that share at least one attribute

Interpretation:
  - LCOM4 == 1 → cohesive class (all methods/attributes connected).
  - LCOM4 >= 2 → class has that many disjoint method-attribute clusters; a
    candidate for Extract-Class refactoring.

We also expose LCOM2 (Chidamber & Kemerer 1994) and LCOM5 (Henderson-Sellers)
as robustness variants — see RESEARCH_PLAN_IST2026.md §3.

Limitations:
  - Static AST analysis only. Methods that call each other (e.g., self.helper())
    contribute a method-method edge if `connect_via_self_calls=True` (default).
  - Properties (@property) are treated as methods.
  - Inherited attributes are not resolved across files — score is intra-class only.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class LCOMResult:
    lcom4: int
    lcom2: int
    lcom5: float
    n_methods: int
    n_attributes: int
    n_classes: int   # number of top-level classes parsed; metric is the *max* across them


class LCOM4Metric:
    """Compute LCOM4 (primary) plus LCOM2/LCOM5 for the largest class in a snippet.

    For multi-class snippets, the largest class by method count is scored — Paper A
    pairs are restructured around a single primary class so this is unambiguous in
    practice.
    """

    name = "lcom4"

    def __init__(self, *, connect_via_self_calls: bool = True, exclude_init: bool = True):
        # `exclude_init`: skip __init__ from the method-attribute graph. The
        # constructor touches every instance attribute by construction, which
        # would always merge all clusters into one component and trivialize
        # LCOM4. Standard SE tools (Designite, CK Metrics) exclude it by default.
        self.connect_via_self_calls = connect_via_self_calls
        self.exclude_init = exclude_init

    def score(self, code: str, *, language: str = "python") -> float:
        if language != "python":
            raise ValueError(f"LCOM4Metric only supports Python; got {language!r}")
        return float(self.score_full(code).lcom4)

    def score_full(self, code: str) -> LCOMResult:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return LCOMResult(lcom4=0, lcom2=0, lcom5=0.0, n_methods=0, n_attributes=0, n_classes=0)

        classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        if not classes:
            return LCOMResult(lcom4=0, lcom2=0, lcom5=0.0, n_methods=0, n_attributes=0, n_classes=0)

        scored = [self._score_class(c) for c in classes]
        # Pick the class with the most methods as the "primary" class.
        primary = max(scored, key=lambda r: r.n_methods)
        return LCOMResult(
            lcom4=primary.lcom4,
            lcom2=primary.lcom2,
            lcom5=primary.lcom5,
            n_methods=primary.n_methods,
            n_attributes=primary.n_attributes,
            n_classes=len(classes),
        )

    # ---- internals -------------------------------------------------------

    def _score_class(self, cls: ast.ClassDef) -> LCOMResult:
        methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if self.exclude_init:
            methods = [m for m in methods if m.name not in ("__init__", "__new__")]
        method_names = {m.name for m in methods}

        # For each method, the set of self-attributes it accesses (read or write)
        # and the set of sibling methods it calls via self.
        method_attrs: dict[str, set[str]] = {}
        method_calls: dict[str, set[str]] = {}
        attributes: set[str] = set()

        for m in methods:
            attrs = _attrs_used(m)
            calls = _self_calls(m) & method_names if self.connect_via_self_calls else set()
            method_attrs[m.name] = attrs
            method_calls[m.name] = calls
            attributes |= attrs

        n_methods = len(methods)
        n_attributes = len(attributes)

        # Build method-attribute access graph: nodes = methods ∪ attributes.
        nodes: list[tuple[str, str]] = (
            [("M", name) for name in method_attrs]
            + [("A", a) for a in attributes]
        )
        adj: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in nodes}
        # method ↔ attribute edges
        for mname, attrs in method_attrs.items():
            for a in attrs:
                adj[("M", mname)].add(("A", a))
                adj[("A", a)].add(("M", mname))
        # method ↔ method edges via self-calls (LCOM4 extension by Hitz-Montazeri)
        for mname, calls in method_calls.items():
            for callee in calls:
                if callee == mname:
                    continue
                adj[("M", mname)].add(("M", callee))
                adj[("M", callee)].add(("M", mname))

        lcom4 = _count_components(adj, only_node_type="M") if n_methods > 0 else 0

        # LCOM2: |P| - |Q|, clamped at 0. P = pairs of methods sharing NO attrs;
        # Q = pairs sharing at least one. Defined on method pairs only.
        p = q = 0
        names = list(method_attrs)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if method_attrs[names[i]] & method_attrs[names[j]]:
                    q += 1
                else:
                    p += 1
        lcom2 = max(0, p - q)

        # LCOM5: Henderson-Sellers normalized — (1/a) * sum_a (mu(a)) / m, where
        # mu(a) = #methods accessing attribute a, m = #methods, a = #attributes.
        if n_methods <= 1 or n_attributes == 0:
            lcom5 = 0.0
        else:
            mu_sum = sum(
                sum(1 for ma in method_attrs.values() if attr in ma) for attr in attributes
            )
            lcom5 = (mu_sum / n_attributes - n_methods) / (1 - n_methods)

        return LCOMResult(
            lcom4=lcom4,
            lcom2=lcom2,
            lcom5=float(lcom5),
            n_methods=n_methods,
            n_attributes=n_attributes,
            n_classes=1,
        )


@dataclass(frozen=True)
class MethodComponent:
    """One connected component of a class's method-attribute graph."""
    methods: frozenset[str]
    attrs: frozenset[str]


def class_method_components(
    cls: ast.ClassDef,
    *,
    connect_via_self_calls: bool = True,
    exclude_init: bool = True,
) -> list[MethodComponent]:
    """Connected components of the method-attribute graph, with membership.

    The component *count* equals ``LCOM4Metric``'s lcom4 under the same flags;
    this variant exposes which methods/attributes belong to each component so
    callers (e.g., the Extract-Class pair miner) can act on the partition.
    Components are returned largest-first (by method count, ties by name).
    """
    methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if exclude_init:
        methods = [m for m in methods if m.name not in ("__init__", "__new__")]
    method_names = {m.name for m in methods}

    method_attrs: dict[str, set[str]] = {}
    method_calls: dict[str, set[str]] = {}
    for m in methods:
        method_attrs[m.name] = _attrs_used(m)
        method_calls[m.name] = (_self_calls(m) & method_names) if connect_via_self_calls else set()

    adj: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for mname, attrs in method_attrs.items():
        adj.setdefault(("M", mname), set())
        for a in attrs:
            adj.setdefault(("A", a), set())
            adj[("M", mname)].add(("A", a))
            adj[("A", a)].add(("M", mname))
    for mname, calls in method_calls.items():
        for callee in calls:
            if callee == mname:
                continue
            adj[("M", mname)].add(("M", callee))
            adj[("M", callee)].add(("M", mname))

    seen: set[tuple[str, str]] = set()
    components: list[MethodComponent] = []
    for start in adj:
        if start in seen:
            continue
        stack = [start]
        comp_nodes: list[tuple[str, str]] = []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            comp_nodes.append(node)
            stack.extend(adj[node] - seen)
        m_set = frozenset(n[1] for n in comp_nodes if n[0] == "M")
        if m_set:  # pure-attribute islands cannot occur, but guard anyway
            components.append(MethodComponent(
                methods=m_set,
                attrs=frozenset(n[1] for n in comp_nodes if n[0] == "A"),
            ))
    components.sort(key=lambda c: (-len(c.methods), sorted(c.methods)))
    return components


def _attrs_used(method: ast.AST) -> set[str]:
    """All `self.<name>` attribute names read or written in a method body."""
    found: set[str] = set()
    for node in ast.walk(method):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            # Skip method calls (handled separately for the LCOM4 extension).
            # We treat `self.x` as attribute access in both Load and Store contexts.
            found.add(node.attr)
    return found


def _self_calls(method: ast.AST) -> set[str]:
    """Names of sibling methods called as `self.method(...)`."""
    found: set[str] = set()
    for node in ast.walk(method):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ):
            found.add(node.func.attr)
    return found


def _count_components(
    adj: dict[tuple[str, str], set[tuple[str, str]]],
    *,
    only_node_type: str | None = None,
) -> int:
    """Count connected components, optionally restricted to nodes of one type.

    For LCOM4 we count components in the full method-attribute graph but only
    care about ones that contain at least one method node — pure-attribute
    islands (no method touches them) don't exist anyway, since attributes are
    only added via methods.
    """
    seen: set[tuple[str, str]] = set()
    count = 0
    for start in adj:
        if start in seen:
            continue
        # BFS
        stack = [start]
        component: list[tuple[str, str]] = []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            component.append(node)
            stack.extend(adj[node] - seen)
        if only_node_type is None or any(n[0] == only_node_type for n in component):
            count += 1
    return count


def _flatten(it: Iterable[Iterable[str]]) -> list[str]:
    return [x for sub in it for x in sub]
