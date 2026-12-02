# Policy format

A released policy is a directory with `actor.npz` (flat parameter names `enc/<i>/w`, `enc/<i>/b`, `dec/<i>/w`, ...)
and `policy_spec.json` (format `nablapo.policy/1`): task, robot (model identifier, joint names, PD gains, effort
limits, default pose), control (timestep, action mode, action origin and scale, control range), observation (the
serialised `ObsLayout`), network (family, sizes, activation, precision) and provenance (weights sha256, update count,
which actor, library version). It holds no reward, DR, schedule or optimizer fields.

```python
import nablapo.policy
pol = nablapo.policy.load("release_dir")     # NumPy only
a = pol.act(history, goal)                    # (..., hist_dim), (..., goal_dim) -> (..., action_dim)
q = pol.targets(a, base=next_ref_joints)      # joint setpoints (base only for residual actions)
```

The trainer writes `policy_spec.json` next to its light checkpoints; `nablapo-export-policy RUN --out DIR [--update U]`
writes a release directory. Motion-tracking policies trained on LAFAN1 are not released (non-commercial data); they
are reproduced from `configs/`.

## Released policies

The released policies (the joystick base and the 16 bench policies) are not published yet; they follow in a later
release. `nablapo/data/models.toml` already lists them (`nablapo.data.models()`), each with its config, evaluation and
the sha256 of each file, with the model repository and revisions `"unpublished"`. Until the repository is set,
`nablapo.data.verify_policy` raises `nablapo.data.PoliciesNotPublished` and `tools/check_bench_policies.py` skips with
the same message.
