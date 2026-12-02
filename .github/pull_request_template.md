## What changes

## How it was tested

- [ ] `python -m pytest`
- [ ] `python tools/check_public.py`
- [ ] `python tools/check_configs.py`
- [ ] GPU: `python verify/run.py` (if the change touches training, physics or evaluation)

## Results

Do results change bitwise? If they change, which measurements show the effect (with provenance)?

## Checklist

- [ ] CHANGELOG line under "Unreleased" for user-visible changes
- [ ] new options documented in `docs/configuration.md`
- [ ] no machine paths, private names, data or files over 10 MiB
