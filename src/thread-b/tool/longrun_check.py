"""Run PRISM or Storm on the long-run (mean wait) models and compare with our solver.

Usage:
  python longrun_check.py MODEL_DIR --checker prism --cmd /path/to/bin/prism
  python longrun_check.py MODEL_DIR --checker storm --cmd "docker run --rm -v DIR:/data -w /data movesrwth/storm:stable storm"
Values are compared with a relative tolerance (default 1e-4): both tools solve the long-run
average iteratively.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--checker", choices=["prism", "storm"], required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--extra", default="", help="extra arguments for the checker")
    args = ap.parse_args()
    manifest = json.load(open(os.path.join(args.model_dir, "longrun_manifest.json")))
    failed = 0
    for m in manifest:
        n = m["name"]
        if args.checker == "prism":
            cmd = shlex.split(args.cmd) + ["-importtrans", n + ".tra", "-importlabels", n + ".lab",
                                           "-importstaterewards", n + ".srew", "-dtmc", "meanwait.props"]
            pattern = r"^Result:\s*([-+0-9.eE]+)"
        else:
            cmd = shlex.split(args.cmd) + ["--explicit", n + ".storm.tra", n + ".storm.lab",
                                           "--staterew", n + ".storm.rew", "--prop", "R=? [ LRA ]"]
            pattern = r"Result[^:\n]*:\s*([-+0-9.eE]+)"
        cmd += shlex.split(args.extra)
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, cwd=args.model_dir)
        hit = re.search(pattern, out.stdout, flags=re.MULTILINE)
        if not hit:
            failed += 1
            print(f"ERROR {n}: no result.\n{out.stdout[-1500:]}\n{out.stderr[-600:]}")
            continue
        value = float(hit.group(1).rstrip("."))
        ok = abs(value - m["expected"]) <= args.rtol * abs(m["expected"])
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {n:22s} {args.checker} {value:.8f}  expected {m['expected']:.8f}")
    print("ALL PASS" if not failed else f"{failed} model(s) did not match")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
