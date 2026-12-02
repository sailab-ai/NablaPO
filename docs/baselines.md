# Baselines

The baselines of the papers' comparisons live in `baselines/`, outside the package (they are scripts with their own
configs, not part of the public API).

| Baseline | Entry point | Configs | What |
|---|---|---|---|
| SHAC (Xu et al. 2022) | `python baselines/shac.py CONFIG --out DIR` (= `nablapo-train`) | `shac.toml`, `shac_mjw.toml`, `shac_guard_changes.toml`, `shac_guard_changes_mjw.toml` | the library learner with SHAC's settings: windows of 32 steps continued across updates, one Adam step on the actor's window gradient, no action targets or per-sample clipping, the actor's inputs normalised by running statistics (`learner.actor.input_ema`), SHAC's exploding-gradient guard (`learner.optim.halt_grad_norm`); the `guard_changes` variants skip non-finite updates instead and clip element-wise at 0.1 |
| PPO (Schulman et al. 2017) | `python baselines/ppo.py train CONFIG --out DIR`, `python baselines/ppo.py eval RUN` | `ppo_beyondmimic.toml`, `ppo_supermimic_style.toml` | rsl_rl's PPO with the BeyondMimic / mjlab motion-tracking settings on a library task (`task_config`, the environment of `configs/paper/nablamimic_arxiv_v1/lafan1_absolute.toml`), forward physics only; BeyondMimic's adaptive failure sampling or the library's return-weighted reset sampler |

```bash
export LAFAN1_G1_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false
python baselines/shac.py baselines/configs/shac.toml --out runs/shac_s0
python baselines/ppo.py train baselines/configs/ppo_beyondmimic.toml --out runs/ppo_s0 --set ppo.seed=1
python baselines/ppo.py eval runs/ppo_s0 --protocol lafan1_nominal_v1
```

SHAC runs are library runs: `nablapo-eval` and `nablapo-export-policy` read them. PPO runs write light checkpoints of
the library's actor format (`ckpt/actor_<iteration>.npz`, the mean action); `baselines/ppo.py eval` evaluates them with
the task's evaluator, and `ppo.json` records the PPO settings.
