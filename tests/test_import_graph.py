"""Dependency rule: core, wm, nets and samplers import neither tasks nor physics modules (static import graph)."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "nablapo"
RESTRICTED = ("core", "wm", "nets", "samplers")
FORBIDDEN = ("tasks", "physics")


def imports(path):
    tree = ast.parse(path.read_text())
    rel = path.relative_to(PKG).with_suffix("").parts
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(rel[:len(rel) - node.level])
                mod = ".".join(["nablapo", *base] + ([node.module] if node.module else []))
                out.append(mod)
                out += [f"{mod}.{a.name}" for a in node.names]
            elif node.module:
                out.append(node.module)
    return out


def test_core_imports_no_task_or_physics():
    bad = []
    for sub in RESTRICTED:
        for p in (PKG / sub).rglob("*.py"):
            for m in imports(p):
                if any(m == f"nablapo.{f}" or m.startswith(f"nablapo.{f}.") for f in FORBIDDEN):
                    bad.append((p.relative_to(PKG).as_posix(), m))
    assert not bad, bad
