#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify multicall `vx` symlink dispatch (vx-serve, vx-spec, vx-tier, vx-prefill)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_check(bin_path: Path, args: list[str], expect_rc: int, expect_substr: str) -> None:
    if not bin_path.exists():
        raise AssertionError(f"missing multicall link: {bin_path}")
    if not bin_path.is_symlink():
        raise AssertionError(f"expected relative symlink at {bin_path}, found regular file")
    target = os.readlink(bin_path)
    if target != "vx":
        raise AssertionError(f"expected {bin_path} -> 'vx', got {target!r}")
    proc = subprocess.run(
        [str(bin_path), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    combined = proc.stdout + proc.stderr
    if proc.returncode != expect_rc:
        raise AssertionError(
            f"{bin_path.name} {' '.join(args)} returned {proc.returncode} (expected {expect_rc})\n{combined}"
        )
    if expect_substr and expect_substr not in combined:
        raise AssertionError(
            f"{bin_path.name} {' '.join(args)} missing expected text {expect_substr!r}\n{combined}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    bin_dir = Path(args.bin_dir)
    vx_bin = bin_dir / "vx"
    if not vx_bin.is_file() or vx_bin.is_symlink():
        raise AssertionError(f"expected real executable at {vx_bin}")

    run_check(bin_dir / "vx-serve", ["--help"], 0, "serve")
    run_check(bin_dir / "vx-spec", ["--help"], 0, "vx-spec")
    run_check(bin_dir / "vx-spec", ["selftest"], 0, "")
    if args.cuda:
        run_check(bin_dir / "vx-tier", ["--help"], 0, "vx-tier")
        run_check(bin_dir / "vx-prefill", ["--help"], 0, "vx-prefill")

    print(f"test_multicall_links: PASS (cuda={args.cuda})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
