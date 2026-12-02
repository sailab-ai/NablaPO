"""The leak lint passes on the working tree, and its rules catch what they should (CPU). The positive examples are
split into concatenated pieces so that this file itself passes the lint."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_public", ROOT / "tools" / "check_public.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)


def rules_of(text):
    return {r for r, _, _ in cp.check_text(text, [])}


def test_tree_is_clean():
    assert cp.main([]) == 0


def test_rules():
    assert "machine-path" in rules_of("see /" + "home/someone/runs")
    assert "machine-path" not in rules_of("see ~/runs and https://example.org/home/x")
    assert "email" in rules_of("mail someone" + "@lab-domain.org")
    assert "email" not in rules_of("by 123+user@users.noreply.github.com, git@github.com:org/repo")
    assert "email" not in rules_of("@jax.jit and x @ w.T")
    assert "cjk" in rules_of("comment " + chr(0x4E2D) + chr(0x6587))
    assert "coauthor" in rules_of("Co-Authored-By: Bot <bot" + "@tool-domain.com>")
    assert "coauthor" not in rules_of("Co-authored-by: A <1+a@users.noreply.github.com>")
    assert "host-name" in rules_of("ran on n0123" + ".cluster")


def test_size_and_formats():
    hits = cp.check_blob("x/model.pkl", b"\0" * 10, [], [])
    assert any(r == "data-format" for r, _, _ in hits)
    hits = cp.check_blob("x/big.bin", b"\0" * (cp.MAX_BYTES + 1), [], [])
    assert any(r == "size" for r, _, _ in hits)
