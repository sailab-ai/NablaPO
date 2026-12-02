"""Leak lint: checks that files and commit messages contain nothing that must not be published.

Generic rules (this file): absolute machine paths, cluster host names, e-mail addresses other than GitHub noreply
addresses and the contact addresses below, CJK text, co-author trailers with non-noreply addresses, "generated
with/by" lines in commit messages, links to tool sessions, files over 10 MiB, and data formats that must not be in
git. Private names (people, internal projects, hosts, private repositories, commit hashes of private repositories) are
not listed here: a private CI passes them with --names FILE (one regular expression per line, '#' comments), or in
the environment variable NABLAPO_LINT_NAMES (path of such a file).

Needs Python >= 3.9 (the project environment is 3.12, pyproject.toml); the system python3 of older machines will not run it.

Justified exceptions: tools/lint_allow.txt, one per line, "<path glob> <rule> # reason".

  python tools/check_public.py                  # the working tree (tracked and untracked, not ignored files)
  python tools/check_public.py --history        # every blob and commit message reachable from any ref
  python tools/check_public.py --rev A..B       # the commits of a range: their messages and changed files
"""

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
CONTACT = ()  # e-mail addresses that may appear in public files
FORBIDDEN_EXT = {".pkl", ".pickle", ".npy", ".pt", ".pth", ".ckpt", ".h5", ".hdf5", ".bvh", ".fbx", ".parquet",
                 ".safetensors", ".msgpack", ".orbax"}
TEXT_EXT = {".py", ".md", ".toml", ".txt", ".json", ".yml", ".yaml", ".cff", ".sh", ".cfg", ".ini", ".rst", ".diff",
            ".patch", ".args", ".sha256", ".xml", ".html", ".css", ".js", ".svg", ".tex", ".bib", ""}

CJK_RANGES = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF), (0xFF01, 0xFF60))
RULES = {
    "machine-path": re.compile(r"(?<![\w.~])/(?:global|home|Users|scratch|nfs|gpfs|lustre|mnt|clusterfs|work)/"
                               r"[A-Za-z0-9_.-]+"),
    "host-name": re.compile(r"\b(?:n\d{4}\.[a-z][a-z0-9]*|(?:login|compute|gpu)\d+\.[a-z0-9.-]+\.[a-z]{2,})\b"),
    "job-id": re.compile(r"\b(?:slurm-\d{5,}\.out|SLURM_JOB_ID=\d+|job(?:id)?[ =:]+\d{6,})\b", re.I),
    "email": re.compile(r"(?<![\w.+-])[A-Za-z0-9][A-Za-z0-9_.+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    "cjk": re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in CJK_RANGES) + "]"),
    "coauthor": re.compile(r"^\s*co-authored-by:.*$", re.I | re.M),
    "session-link": re.compile(r"https?://\S*/(?:code/)?sessions?[/_]\S+", re.I),
}
MSG_RULES = {"generated-line": re.compile(r"\bgenerated (?:with|by)\b", re.I)}


def ok_email(addr):
    a = addr.lower()
    return (a.endswith("@users.noreply.github.com") or a in CONTACT or a.startswith("git@")
            or a.endswith("@example.com") or a.endswith("@example.org"))


def load_allow(path=ROOT / "tools" / "lint_allow.txt"):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                glob, rule = line.split()
                out.append((glob, rule))
    return out


def load_names(path):
    pats = []
    for p in [path, os.environ.get("NABLAPO_LINT_NAMES")]:
        if p:
            for line in Path(p).read_text().splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    pats.append(re.compile(line, re.I))
    return pats


def allowed(allow, path, rule):
    return any(fnmatch.fnmatch(path, g) and r in (rule, "*") for g, r in allow)


def check_text(text, names, rules=RULES):
    """[(rule, line number, excerpt)] for one text."""
    hits = []
    for rule, rx in rules.items():
        for m in rx.finditer(text):
            s = m.group(0)
            if rule == "email" and ok_email(s):
                continue
            if rule == "coauthor" and re.search(r"@users\.noreply\.github\.com>?\s*$", s):
                continue
            hits.append((rule, text.count("\n", 0, m.start()) + 1, s.strip()[:80]))
    for rx in names:
        for m in rx.finditer(text):
            hits.append(("private-name", text.count("\n", 0, m.start()) + 1, "(private name)"))
    return hits


def check_blob(path, data, names, allow):
    hits = []
    ext = Path(path).suffix.lower()
    if len(data) > MAX_BYTES and not allowed(allow, path, "size"):
        hits.append(("size", 0, f"{len(data) / 2**20:.1f} MiB"))
    if ext in FORBIDDEN_EXT and not allowed(allow, path, "data-format"):
        hits.append(("data-format", 0, ext))
    if ext == ".npz" and not allowed(allow, path, "data-format"):
        hits.append(("data-format", 0, ext))
    if ext in TEXT_EXT or b"\0" not in data[:8192]:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return hits
        for rule, line, s in check_text(text, names):
            if not allowed(allow, path, rule):
                hits.append((rule, line, s))
    for rule, line, s in check_text(path, names):  # the path itself
        if not allowed(allow, path, rule):
            hits.append((rule, 0, f"path: {s}"))
    return hits


def git(*args, binary=False):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode("utf-8", "replace")


def check_message(sha, msg, names):
    rules = {k: v for k, v in RULES.items() if k not in ("machine-path",)} | MSG_RULES
    rules["machine-path"] = RULES["machine-path"]
    return [(f"commit {sha[:10]}", r, ln, s) for r, ln, s in check_text(msg, names, rules)]


def tree_files():
    out = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return [p for p in out.split("\0") if p and (ROOT / p).is_file()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--history", action="store_true", help="every blob and commit message reachable from any ref")
    g.add_argument("--rev", default=None, help="a commit range A..B: its messages and the files it changes")
    ap.add_argument("--names", default=None, help="file of private-name regular expressions")
    args = ap.parse_args(argv)
    names, allow = load_names(args.names), load_allow()
    hits = []
    if args.history or args.rev:
        revs = ["--all"] if args.history else [args.rev]
        for sha in git("rev-list", *revs).split():
            hits += check_message(sha, git("log", "-1", "--format=%B", sha), names)
        if args.history:
            seen = set()
            for line in git("rev-list", "--objects", "--all").splitlines():
                parts = line.split(" ", 1)
                if len(parts) != 2 or parts[0] in seen:
                    continue
                if git("cat-file", "-t", parts[0]).strip() != "blob":
                    continue
                seen.add(parts[0])
                data = git("cat-file", "blob", parts[0], binary=True)
                hits += [(parts[1], *h) for h in check_blob(parts[1], data, names, allow)]
        else:
            for path in git("diff", "--name-only", "--diff-filter=AM", args.rev).split():
                if (ROOT / path).is_file():
                    hits += [(path, *h) for h in check_blob(path, (ROOT / path).read_bytes(), names, allow)]
    else:
        for path in tree_files():
            hits += [(path, *h) for h in check_blob(path, (ROOT / path).read_bytes(), names, allow)]
    for where, rule, line, s in hits:
        print(f"{where}:{line}: [{rule}] {s}")
    print(f"check_public: {len(hits)} finding(s)", file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
