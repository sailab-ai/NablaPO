"""Data directory lookup and dataset checks. Datasets are never redistributed: the user downloads them (or points at
a local copy), and files are checked against pinned sha256 lists."""

import hashlib
import os
from pathlib import Path


def data_dir():
    """$NABLAPO_DATA, else <$XDG_CACHE_HOME or ~/.cache>/nablapo."""
    d = os.environ.get("NABLAPO_DATA")
    if d:
        return Path(d)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nablapo"


def cache_dir(*parts):
    p = data_dir().joinpath("cache", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def menagerie_dir():
    """The MuJoCo Menagerie checkout of scripts/setup_menagerie.sh: $MENAGERIE_DIR, else <data dir>/mujoco_menagerie."""
    d = os.environ.get("MENAGERIE_DIR")
    return Path(d) if d else data_dir() / "mujoco_menagerie"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    """{file name: sha256} of a `sha256sum` style list ('#' comments)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            digest, name = line.split(maxsplit=1)
            out[name.lstrip("*")] = digest
    return out


MODELS = Path(__file__).with_name("models.toml")
UNPUBLISHED = ("", "unpublished", "pending")  # repository ids of a manifest whose policies are not hosted
NOT_PUBLISHED = ("the released policies are not published yet; they ship in a later release of nablapo "
                 "(nablapo/data/models.toml lists them with the sha256 of each file)")


class PoliciesNotPublished(RuntimeError):
    """The manifest's model repository is not set: its policies cannot be downloaded or verified yet."""


def models(path=MODELS):
    """The released-policy manifest (nablapo/data/models.toml): {"repository": {...}, "policy": [entries]}."""
    import tomllib
    return tomllib.loads(Path(path).read_text())


def policies_published(path=MODELS):
    """Whether the manifest names the model repository that hosts its policies."""
    return models(path).get("repository", {}).get("id", "") not in UNPUBLISHED


def verify_policy(root, name, path=MODELS):
    """Check the files of policy `name` under `root` (the model repository's directory layout) against the sha256 of
    the manifest; returns the list of files that are missing or differ (empty when all match). Raises
    PoliciesNotPublished when the manifest's model repository is not set."""
    if not policies_published(path):
        raise PoliciesNotPublished(NOT_PUBLISHED)
    entry = next((p for p in models(path)["policy"] if p["name"] == name), None)
    if entry is None:
        raise KeyError(f"no policy {name!r} in {path}")
    bad = []
    for rel, digest in entry["files"].items():
        f = Path(root) / rel
        if not f.is_file() or sha256(f) != digest:
            bad.append(rel)
    return bad
