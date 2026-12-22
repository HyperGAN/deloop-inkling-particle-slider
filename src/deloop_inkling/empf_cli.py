"""Launch fresh Joint2 checks or an explicitly requested historical experiment."""

import argparse
import os
import sys
from importlib.resources import files


def launch(name):
    # Core binds the response module's import identity in every FULL checkpoint.
    # Always execute this runner the same way as the original training run.
    script = files("deloop_inkling.empf").joinpath(name)
    os.execv(sys.executable, [sys.executable, str(script), *sys.argv[1:]])


def historical():
    launch("run_empf.py")


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--formulation")
    args, _ = parser.parse_known_args()
    if args.formulation in {"paired", "legacy"}:
        return historical()
    launch("run_anima_joint2.py")
