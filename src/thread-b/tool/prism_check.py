"""Check the exported models with the PRISM model checker and compare with our solver.

Requires PRISM (https://www.prismmodelchecker.org) and Java. NOT yet run by the authors of this
script: PRISM's output line "Result: <value> ..." is assumed, see parse_result below.

Usage:
    python prism_check.py MODEL_DIR [--prism prism] [--tol 1e-6]

For each model in MODEL_DIR/manifest.json this runs
    prism -importtrans NAME.tra -importlabels NAME.lab -dtmc PROPERTIES.props
and reports PASS when PRISM's value is within the tolerance of the expected value.
"""
import argparse
import json
import os
import re
import subprocess
import sys


def parse_result(text):
    m = re.search(r"^Result:\s*([-+0-9.eE]+)", text, flags=re.MULTILINE)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prism", default="prism", help="path to bin/prism (or bin\\prism.bat on Windows)")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.model_dir, "manifest.json")))
    failed = 0
    for m in manifest:
        cmd = [args.prism, "-importtrans", m["name"] + ".tra", "-importlabels", m["name"] + ".lab",
               "-dtmc", m["properties_file"]]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=args.model_dir,
                                 shell=(os.name == "nt"))
        except FileNotFoundError:
            sys.exit(f"PRISM not found: {args.prism!r}. Pass its location with --prism.")
        value = parse_result(out.stdout)
        if value is None:
            failed += 1
            print(f"ERROR {m['name']}: could not read a result from PRISM.\n{out.stdout[-800:]}\n{out.stderr[-400:]}")
            continue
        ok = abs(value - m["expected"]) <= args.tol
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {m['name']:28s} prism {value:.8f}  expected {m['expected']:.8f}")
    print("ALL PASS" if not failed else f"{failed} model(s) did not match")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
