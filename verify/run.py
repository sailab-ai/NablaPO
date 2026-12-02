"""GPU verification suite: runs every registered check, writes one JSON report with provenance and exits 0 only when
every check passed.

  python verify/run.py [--out REPORT.json] [--only NAME ...] [--list]

A check is a function in verify/checks.py named check_<name>; it returns a dict of measured values and raises
(AssertionError or any exception) when it fails. Checks that need hardware or data the machine lacks raise
verify.Skip, which is reported and counts as neither pass nor failure unless --strict is given.
"""

import argparse
import importlib.util
import json
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class Skip(Exception):
    """A check that cannot run here (no GPU, no data)."""


def provenance():
    import importlib.metadata

    import nablapo
    rec = {"library": nablapo.__version__, "python": platform.python_version(),
           "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        rec["nablaengine"] = importlib.metadata.version("nablaengine")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        import jax
        rec["jax"] = jax.__version__
        rec["devices"] = [d.device_kind for d in jax.devices()]
    except Exception as e:  # noqa: BLE001 - provenance is best effort
        rec["jax"] = f"unavailable: {type(e).__name__}"
    return rec


def load_checks():
    spec = importlib.util.spec_from_file_location("verify_checks", HERE / "checks.py")
    mod = importlib.util.module_from_spec(spec)
    mod.Skip = Skip
    spec.loader.exec_module(mod)
    return {k[len("check_"):]: getattr(mod, k) for k in dir(mod) if k.startswith("check_")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="report path (default: print only)")
    ap.add_argument("--only", nargs="+", default=None, help="run only these checks")
    ap.add_argument("--list", action="store_true", help="list the checks and exit")
    ap.add_argument("--strict", action="store_true", help="a skipped check fails the suite")
    args = ap.parse_args(argv)
    checks = load_checks()
    if args.list:
        print("\n".join(sorted(checks)))
        return 0
    names = args.only or sorted(checks)
    unknown = sorted(set(names) - set(checks))
    if unknown:
        ap.error(f"unknown checks: {unknown}")
    report = {"format": "nablapo.verify/1", "provenance": provenance(), "checks": {}}
    failed = skipped = 0
    for name in names:
        t0 = time.time()
        try:
            values = checks[name]() or {}
            rec = {"status": "pass", "values": values}
        except Skip as e:
            rec = {"status": "skip", "reason": str(e)}
            skipped += 1
        except Exception as e:  # noqa: BLE001 - every failure is reported
            rec = {"status": "fail", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=8)}
            failed += 1
        rec["seconds"] = round(time.time() - t0, 2)
        report["checks"][name] = rec
        print(f"{name}: {rec['status']} ({rec['seconds']} s){'' if rec['status'] == 'pass' else ': ' + rec.get('error', rec.get('reason', ''))}",
              flush=True)
    ok = failed == 0 and (skipped == 0 or not args.strict)
    report["passed"] = ok
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"verify: {'PASS' if ok else 'FAIL'} ({len(names) - failed - skipped} passed, {failed} failed, "
          f"{skipped} skipped)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
