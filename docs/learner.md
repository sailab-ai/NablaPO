# The learner

`nablapo.core` holds what every task shares; its settings are the `[learner]` section (`docs/configuration.md`).

| Piece | Module | Config group |
|---|---|---|
| BPTT windows: H-step rollouts from replay states, the discounted return with the critic bootstrapped at the window end and at truncations (not at terminations), episode ends inside a window, per-step action-cotangent clipping per sample relative to the batch median, the optional termination penalty | `windows.py` | `learner.window` |
| Action targets: a + eta dJ/da with eta set by a target RMS step in task action units (with its cosine floor), M regression minibatch steps over the last K windows | `targets.py` | `learner.targets` |
| Critic: TD(lambda) targets from the windows, fit on the pre- or post-transition state, optional value bound, running input normaliser | `critic.py` | `learner.critic` |
| Collector and replay: collector envs running the noisy policy and the reset sampler, a FIFO replay of states, updates-to-data ratio | `collector.py` | `learner.collector` |
| Polyak average of the actor, with warmup; evaluation and export read it | `ema.py` | `learner.ema` |
| Adam behind global-norm and element-wise clipping; Muon on the actor's hidden matrices with an RMS-matched step and muP step multipliers (`learner.optim.muon_rms`, `mup_scale`) | `optim/adam.py`, `optim/muon.py` | `learner.optim` |
| Networks: encoder-decoder actor or MLP, critic; muP or orthogonal initialisation, ELU / SiLU, LayerNorm / RMSNorm, bf16 matrix products | `nablapo.nets` | `learner.actor`, `learner.critic` |
| Optional mirror-symmetry loss in the action-target regression; per-row-group batch statistics of the clip and the target step | `targets.py`, `windows.py` | `learner.targets.mirror_loss`, `learner.window.group_stats` |
| Auxiliary models fit once per update on the window records, read by task rewards through the tables | `aux.py` | `learner.aux` |
| Warmup + cosine and held-then-cosine schedules of every learning rate and of the target step, with an early boost, a late drop and a separate critic floor | `schedules.py` | `learner.schedule` |
| Checkpoints: npz dictionaries of arrays with a version field; full (resume) and light (the actor) | `checkpoint.py` | `[run]` intervals |

The core reads a task only through the interface of `docs/tasks.md`, and imports no task or physics module (a CPU test
checks the import graph). `Trainer(cfg, task, out)` wires them.
