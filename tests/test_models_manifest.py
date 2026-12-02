"""The released-policy manifest (nablapo/data/models.toml) parses, its entries are complete, and verify_policy checks
file digests, or raises while the policies are not published (CPU)."""

import re

import pytest

from nablapo import data

KEYS = {"name", "task", "config", "library_version", "revision", "actor", "training_data", "evaluation", "files"}


def test_entries_complete():
    m = data.models()
    names = [p["name"] for p in m["policy"]]
    assert len(names) == len(set(names)) == 17
    for p in m["policy"]:
        assert KEYS <= set(p), p["name"]
        assert {f.split("/")[-1] for f in p["files"]} == {"actor.npz", "policy_spec.json"}, p["name"]
        assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in p["files"].values()), p["name"]
        assert all(f.startswith(p["name"] + "/") for f in p["files"]), p["name"]


def test_unpublished(tmp_path):
    assert not data.policies_published()
    with pytest.raises(data.PoliciesNotPublished, match="not published yet; they ship in a later release"):
        data.verify_policy(tmp_path, "joystick_early_g1")


def test_verify_policy(tmp_path):
    man = tmp_path / "models.toml"
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "actor.npz").write_bytes(b"weights")
    (tmp_path / "p" / "policy_spec.json").write_bytes(b"{}")
    digest = data.sha256(tmp_path / "p" / "actor.npz")
    man.write_text(f'[repository]\nid = "org/models"\n[[policy]]\nname = "p"\n[policy.files]\n'
                   f'"p/actor.npz" = "{digest}"\n"p/policy_spec.json" = "{"0" * 64}"\n')
    assert data.policies_published(man)
    assert data.verify_policy(tmp_path, "p", man) == ["p/policy_spec.json"]
