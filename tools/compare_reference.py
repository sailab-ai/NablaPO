"""Compares a run's evaluation curve with a reference of docs/results/reference/: at every evaluated update inside
the reference's range, the reference seeds' values (linearly interpolated in updates) give a band [min, max]; the run
is inside when its value lies in the band widened by --tol.

  python tools/compare_reference.py RUN/eval_lafan1_nominal_v1.json \
      --ref docs/results/reference/nablamimic_arxiv_v1_lafan1.json --curve residual [--until-hours 1] [--json OUT]

First-below mode (no reference needed): the first evaluated update whose METRIC is below THRESHOLD, e.g. the BONES-SEED
headline, the first checkpoint with fewer than 20 failed motions; with --s-per-update S (the run's measured seconds per
update on the card that sets the time scale, start-up excluded) also its equivalent minutes, update x S / 60, and with
--return-at MIN the full_norm_return at that many equivalent minutes (linear in updates):

  python tools/compare_reference.py RUN/eval_bones_seed_full_raw.json --first-below failed_clips 20 \
      --s-per-update 0.208 --return-at 15
"""

import argparse
import json
import sys

import numpy as np


def band(ref, curve, metric_col=2, cset="curves"):
    seeds = ref[cset][curve]["seeds"]
    out = {}
    for s, rows in seeds.items():
        a = np.asarray(rows, float)
        out[s] = (a[:, 0], a[:, metric_col], a[:, 1])
    return out


def first_crossing(xs, vs, level):
    """First x where the piecewise-linear curve (xs, vs) reaches level (None if never)."""
    for i in range(len(vs)):
        if vs[i] >= level:
            if i == 0:
                return float(xs[0])
            x0, x1, v0, v1 = xs[i - 1], xs[i], vs[i - 1], vs[i]
            return float(x0 + (level - v0) / (v1 - v0) * (x1 - x0))
    return None


def levels(eval_json, ref_json, curve, lv, cset="curves"):
    """Updates and minutes to each level: the run vs every reference seed (first crossing, linear interpolation)."""
    ev = json.load(open(eval_json))["results"]
    us = sorted(int(k) for k in ev)
    vs = [ev[str(u)]["full_norm_return"] for u in us]
    ms = [ev[str(u)]["wall_s"] / 60 for u in us]
    ref = json.load(open(ref_json))[cset][curve]["seeds"]
    out = {}
    for level in lv:
        rs = {s: (first_crossing([r[0] for r in rows], [r[2] for r in rows], level),
                  first_crossing([r[1] * 60 for r in rows], [r[2] for r in rows], level)) for s, rows in ref.items()}
        ru = [v[0] for v in rs.values() if v[0] is not None]
        rm = [v[1] for v in rs.values() if v[1] is not None]
        u, m = first_crossing(us, vs, level), first_crossing(ms, vs, level)
        out[str(level)] = {"updates": u and round(u), "minutes": m and round(m, 2),
                           "ref_updates": [round(min(ru)), round(max(ru))] if ru else None,
                           "ref_minutes": [round(min(rm), 2), round(max(rm), 2)] if rm else None,
                           "inside_updates": bool(ru and u is not None and min(ru) <= u <= max(ru)),
                           "ref_seeds_reaching": len(ru)}
    return out


def compare(eval_json, ref_json, curve, until_hours=None, until_update=None, tol=0.0, cset="curves"):
    ev = json.load(open(eval_json))
    ref = json.load(open(ref_json))
    b = band(ref, curve, cset=cset)
    lo_u = max(u[0] for u, _, _ in b.values())
    hi_u = min(u[-1] for u, _, _ in b.values())
    rows = []
    for k, rec in sorted(ev["results"].items(), key=lambda kv: int(kv[0])):
        u = int(k)
        if u < lo_u or u > hi_u:
            continue
        if until_update is not None and u > until_update:
            continue
        if until_hours is not None:
            # the reference seeds' hours at this update; stop after the first hour of the reference
            h = np.mean([np.interp(u, uu, hh) for uu, _, hh in b.values()])
            if h > until_hours:
                continue
        vals = [float(np.interp(u, uu, vv)) for uu, vv, _ in b.values()]
        v = rec["full_norm_return"]
        rows.append({"update": u, "value": round(v, 4), "ref_min": round(min(vals), 4),
                     "ref_max": round(max(vals), 4), "ref_mean": round(float(np.mean(vals)), 4),
                     "failed_clips": rec.get("failed_clips"), "wall_s": round(rec.get("wall_s", 0.0), 1),
                     "inside": bool(min(vals) - tol <= v <= max(vals) + tol)})
    return rows


def first_below(eval_json, metric, threshold, s_per_update=None, return_at=None):
    """{update, value, minutes} of the first evaluated update with metric < threshold (update None if none), and the
    full_norm_return at return_at equivalent minutes."""
    ev = json.load(open(eval_json))["results"]
    us = sorted(int(k) for k in ev)
    out = {"metric": metric, "threshold": threshold, "update": None, "evaluated": len(us)}
    for u in us:
        v = ev[str(u)][metric]
        if v < threshold:
            out.update(update=u, value=v)
            if s_per_update:
                out["minutes"] = round(u * s_per_update / 60, 2)
            break
    if return_at is not None and s_per_update:
        u = return_at * 60 / s_per_update
        if us and us[0] <= u <= us[-1]:
            out[f"return_at_{return_at:g}min"] = round(float(np.interp(
                u, us, [ev[str(x)]["full_norm_return"] for x in us])), 5)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("eval_json")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--curve", default=None)
    ap.add_argument("--first-below", nargs=2, default=None, metavar=("METRIC", "THRESHOLD"),
                    help="report the first evaluated update with METRIC < THRESHOLD instead of comparing")
    ap.add_argument("--s-per-update", type=float, default=None, help="first-below: seconds per update (minutes)")
    ap.add_argument("--return-at", type=float, default=None, help="first-below: full_norm_return at these minutes")
    ap.add_argument("--set", default="curves", help="curve set of the reference file (curves, curves_origin)")
    ap.add_argument("--until-hours", type=float, default=None, help="only updates the reference reached by then")
    ap.add_argument("--until-update", type=int, default=None)
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--levels", type=float, nargs="+", default=None, help="also report the updates / minutes to these levels")
    a = ap.parse_args(argv)
    if a.first_below:
        res = first_below(a.eval_json, a.first_below[0], float(a.first_below[1]), a.s_per_update, a.return_at)
        print(json.dumps(res))
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)
        return 0 if res["update"] is not None else 1
    if not (a.ref and a.curve):
        ap.error("--ref and --curve (or --first-below)")
    rows = compare(a.eval_json, a.ref, a.curve, a.until_hours, a.until_update, a.tol, a.set)
    for r in rows:
        print(f"{r['update']:6d}  {r['value']:.4f}  ref [{r['ref_min']:.4f}, {r['ref_max']:.4f}] mean "
              f"{r['ref_mean']:.4f}  failed {r['failed_clips']}  {'inside' if r['inside'] else 'OUTSIDE'}")
    n_in = sum(r["inside"] for r in rows)
    print(f"{n_in} of {len(rows)} evaluated updates inside the reference band")
    if a.levels:
        for k, v in levels(a.eval_json, a.ref, a.curve, a.levels, a.set).items():
            print(f"level {k}: {v}")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    return 0 if rows and n_in == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
