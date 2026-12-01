"""Compile Trackflow's shared pure-Rust core to WebAssembly for ``web/``.

Builds ``rust/`` with ``--target wasm32-unknown-unknown --features wasm`` (zero external
CLI tools beyond ``rustup target add wasm32-unknown-unknown``) and writes the optimized
binary to ``web/trackflow_core.wasm``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "web" / "trackflow_core.wasm"


def build_wasm(out_path: Path = DEFAULT_OUT, *, profile: str = "wasm-release") -> Path:
    cmd = [
        "cargo",
        "build",
        "--manifest-path",
        str(ROOT / "Cargo.toml"),
        "--target",
        "wasm32-unknown-unknown",
        "--no-default-features",
        "--features",
        "wasm",
        "--profile",
        profile,
    ]
    subprocess.run(cmd, check=True)
    built = ROOT / "target" / "wasm32-unknown-unknown" / profile / "_native.wasm"
    if not built.is_file():
        raise FileNotFoundError(f"Expected compiled WASM artifact at {built}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Destination path for compiled .wasm binary (default: web/trackflow_core.wasm).",
    )
    parser.add_argument(
        "--profile",
        default="wasm-release",
        help="Cargo profile to build (default: wasm-release).",
    )
    args = parser.parse_args()
    dest = build_wasm(args.out, profile=args.profile)
    size_kb = dest.stat().st_size / 1024.0
    print(f"Built {dest.relative_to(ROOT)} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
