# Contributing to NablaPO

Thank you for contributing. Everything in this repository is public, so every change follows the rules below.

## Rules

1. Only code, configs and docs that may be published as they are. Code, configs and techniques that may not be
   published belong in an extension package (`docs/api.md`, extensions), never in this repository.
2. A technique block or config enters `configs/` only when a public paper states it, with an entry in
   `configs/MANIFEST.toml` approved by a maintainer. Public configs reference only approved public technique blocks.
3. No machine paths, host names, user names, job ids or private commit hashes in code, docs, configs, results or
   commit messages. Results record repository-relative paths and provenance.
4. No generated-by lines, tool co-author trailers or links to tool sessions in commits, pull requests or files.
5. English only. Help texts and docs say what something computes, its unit and range; report measured numbers only,
   with provenance (library version, config, data version, GPU, date).
6. No file over 10 MiB, and no checkpoints, logs, datasets or dataset derivatives in git.
7. Every new option has a type, a default and a help text, is documented in `docs/configuration.md` with whether it
   changes results bitwise, and is off unless a config turns it on.
8. Add a line under "Unreleased" in `CHANGELOG.md` for every user-visible change.

## Before you push

```bash
pip install -e ".[checks]"
python -m pytest                      # CPU tests
python tools/check_public.py          # leak lint over the working tree
python tools/check_configs.py         # configs/ against configs/MANIFEST.toml
ruff check .
```

GPU changes are checked with `python verify/run.py` (one pass/fail exit status, a JSON report).

## Pull requests

Pull requests are reviewed and merged as submitted, without rewriting authorship. Describe what changes, how it was
tested, and whether results change bitwise.
