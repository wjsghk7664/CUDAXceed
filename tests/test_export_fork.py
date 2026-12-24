#!/usr/bin/env python3
"""Self-test for scripts/export_fork.py (verifies lean Dense export + MoE profile export)."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    exporter = root / "scripts" / "export_fork.py"
    assert exporter.is_file(), f"Missing {exporter}"

    with tempfile.TemporaryDirectory(prefix="cx_export_test_") as td:
        out_root = Path(td)
        # 1. Test lean Dense export (voltaxceed-dense)
        dst_vxd = out_root / "VoltaXceed-Dense"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "voltaxceed-dense", "--dest", str(dst_vxd)],
            check=True,
        )
        assert (dst_vxd / "CMakeLists.txt").is_file()
        assert (dst_vxd / "src" / "cli" / "axd_main.cpp").is_file()
        assert (dst_vxd / "src" / "cli" / "vx_dense_only_main.cpp").is_file()
        assert (dst_vxd / "src" / "engine" / "tp2_engine.cu").is_file()
        assert (dst_vxd / "src" / "engine" / "pp_engine.cu").is_file()
        assert (dst_vxd / "src" / "arch" / "arch_pack_dense_stub.cpp").is_file()
        assert (dst_vxd / ".github" / "workflows" / "ci.yml").is_file()
        # Must NOT contain MoE dead weight
        assert not (dst_vxd / "src" / "ds41").exists()
        assert not (dst_vxd / "src" / "mistral5").exists()
        assert not (dst_vxd / "src" / "gemma4").exists()
        files_vxd = [p for p in dst_vxd.rglob("*") if p.is_file()]
        assert 100 <= len(files_vxd) <= 220, f"Unexpected lean dense file count: {len(files_vxd)}"

        # 2. Test AdaXceed-Dense lean export
        dst_adx = out_root / "AdaXceed-Dense"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "adaxceed-dense", "--dest", str(dst_adx)],
            check=True,
        )
        cm_adx = (dst_adx / "CMakeLists.txt").read_text(encoding="utf-8")
        assert "project(AdaXceedDense VERSION 1.0.0" in cm_adx
        assert "add_executable(adx " in cm_adx

        # 3. Test BlackwellXceed-Dense ARM64 sm_121a + CI
        dst_bxd = out_root / "BlackwellXceed-Dense"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "blackwellxceed-dense", "--dest", str(dst_bxd)],
            check=True,
        )
        ci_bxd = (dst_bxd / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "build-linux-arm64-sm121a" in ci_bxd

        # 4. Test MoE profile export (amperexceed)
        dst_ax = out_root / "AmpereXceed"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "amperexceed", "--dest", str(dst_ax)],
            check=True,
        )
        prof_ax = (dst_ax / "fork" / "profile.cmake").read_text(encoding="utf-8")
        assert 'CX_BRAND_NAME "AmpereXceed"' in prof_ax
        assert 'CX_FORK_VERSION "1.0.0"' in prof_ax

    print("test_export_fork: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
