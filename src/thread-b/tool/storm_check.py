"""Check the exported models with the Storm model checker and compare with our solver.

Requires Storm (https://www.stormchecker.org). NOT yet run by the authors of this script:
the Storm command line and its output format are assumed, see parse_result below.

Usage:
    python storm_check.py MODEL_DIR [--storm storm] [--tol 1e-6]

For each model in MODEL_DIR/manifest.json this runs
    storm --explicit NAME.tra NAME.lab --prop 'PROPERTY'
and reports PASS when Storm's value is within the tolerance of the expected value.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys


def parse_result(text):
    """Storm prints a line such as 'Result (for initial states): 0.484018'."""
    m = re.search(r"Result[^:\n]*:\s*([-+0-9.eE]+)", text)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--storm", default="storm", help="Storm command (may include arguments)")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.model_dir, "manifest.json")))
    failed = 0
    for m in manifest:
        base = os.path.join(args.model_dir, m["name"])
        cmd = shlex.split(args.storm) + ["--explicit", base + ".tra", base + ".lab", "--prop", m["property"]]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except FileNotFoundError:
            sys.exit(f"Storm not found: {args.storm!r}. Install Storm or pass --storm.")
        value = parse_result(out.stdout)
        if value is None:
            failed += 1
            print(f"ERROR {m['name']}: could not read a result from Storm.\n{out.stdout[-600:]}\n{out.stderr[-600:]}")
            continue
        ok = abs(value - m["expected"]) <= args.tol
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {m['name']:28s} storm {value:.8f}  expected {m['expected']:.8f}")
    print("ALL PASS" if not failed else f"{failed} model(s) did not match")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
