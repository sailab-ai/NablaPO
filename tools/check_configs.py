"""Manifest check of configs/: every TOML file there is approved in configs/MANIFEST.toml and resolves with the public
package alone.

Fails when a TOML file in configs/ has no manifest entry, a manifest entry has no file, an entry lacks its source or
approval fields, a config references a technique block that is not an approved public block (extension names
included), a `base` points outside configs/, or a config does not resolve and validate (no extension installed).
With --release, entries whose approval is still pending fail as well.

With --export-tree, the check runs on the exported snapshot tree: the configs/ paths of tools/export_exclude.txt are
absent, both the files and their manifest entries. The entries of configs that the export leaves out live in
configs/MANIFEST_internal.toml (itself left out), so configs/MANIFEST.toml names only exported configs; the check of
the full repository fails when an entry is in the wrong manifest. In the exported tree (no tools/export_exclude.txt)
--export-tree is the plain check.

  python tools/check_configs.py [--release] [--export-tree]
"""

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
KINDS = {"technique": "tech", "config": None, "protocol": "eval"}
PENDING = ("", "pending")
MANIFESTS = ("MANIFEST.toml", "MANIFEST_internal.toml")  # the second: entries of configs left out of the export
EXPORT_EXCLUDE = ROOT / "tools" / "export_exclude.txt"


def export_excluded():
    """The paths of tools/export_exclude.txt (directories end with '/'); empty when the file is absent."""
    if not EXPORT_EXCLUDE.is_file():
        return []
    lines = (line.split("#", 1)[0].strip() for line in EXPORT_EXCLUDE.read_text().splitlines())
    return [line for line in lines if line]


def is_excluded(rel, excluded):
    """Whether the repository path `rel` is one of the excluded paths or lies under an excluded directory."""
    return any(rel == x or (x.endswith("/") and rel.startswith(x)) for x in excluded)


def toml_files(skip=()):
    return sorted(r for r in (p.relative_to(CONFIGS).as_posix() for p in CONFIGS.rglob("*.toml")
                              if p.name not in MANIFESTS) if r not in skip)


def check(release=False, export_tree=False):
    errors = []
    excluded = export_excluded()
    gone = (lambda rel: is_excluded(f"configs/{rel}", excluded)) if export_tree else (lambda rel: False)
    entries = {}
    for man in MANIFESTS:
        man_path = CONFIGS / man
        if not man_path.exists() or gone(man):
            continue
        manifest = tomllib.loads(man_path.read_text())
        internal = is_excluded(f"configs/{man}", excluded)
        for kind in KINDS:
            for e in manifest.get(kind, []):
                p = e.get("path")
                if not p:
                    errors.append(f"{man}: a [[{kind}]] entry without path")
                    continue
                if gone(p):
                    continue
                if excluded and is_excluded(f"configs/{p}", excluded) != internal:
                    errors.append(f"{man}: {p}: " + ("exported, its entry belongs in MANIFEST.toml" if internal else
                                                     "left out of the export (tools/export_exclude.txt), its entry "
                                                     "belongs in MANIFEST_internal.toml"))
                if p in entries:
                    errors.append(f"{man}: {p} listed twice")
                entries[p] = (kind, e)
                for f in ("source", "approved_by", "approved"):
                    if f not in e:
                        errors.append(f"{man}: {p}: no {f}")
                if release and (e.get("approved_by", "") in PENDING or e.get("approved", "") in PENDING):
                    errors.append(f"{man}: {p}: approval pending")
                if not (CONFIGS / p).is_file():
                    errors.append(f"{man}: {p}: no such file")
    skip = {p for p in toml_files() if gone(p)}
    files = toml_files(skip)
    for p in files:
        if p not in entries:
            errors.append(f"configs/{p}: no manifest entry")
    public_blocks = {tomllib.loads((CONFIGS / p).read_text()).get("name", Path(p).stem)
                     for p, (k, _) in entries.items() if k == "technique" and (CONFIGS / p).is_file()}
    for p in files:
        if entries.get(p, ("",))[0] != "config":
            continue
        data = tomllib.loads((CONFIGS / p).read_text())
        for name in data.get("techniques", []):
            if name not in public_blocks:
                errors.append(f"configs/{p}: technique {name!r} is not an approved public block")
        base = data.get("base")
        if base is not None:
            bp = (CONFIGS / base.removeprefix("nablapo:") if base.startswith("nablapo:")
                  else (CONFIGS / p).parent / base).resolve()
            if not bp.is_relative_to(CONFIGS.resolve()):
                errors.append(f"configs/{p}: base {base!r} points outside configs/")
        try:
            from nablapo.config import load_config
            load_config(CONFIGS / p, extensions=False)
        except Exception as ex:  # noqa: BLE001 - any failure to resolve is reported
            errors.append(f"configs/{p}: does not resolve: {type(ex).__name__}: {ex}")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", action="store_true", help="also fail on entries whose approval is pending")
    ap.add_argument("--export-tree", action="store_true",
                    help="check the exported tree: the configs/ paths of tools/export_exclude.txt are absent")
    args = ap.parse_args(argv)
    errors = check(args.release, args.export_tree)
    for e in errors:
        print(e)
    mode = " (export tree)" if args.export_tree else ""
    print(f"check_configs{mode}: {len(errors)} error(s), {len(toml_files())} file(s)", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
