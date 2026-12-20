"""Build or verify `azazo1/balatro` Rust headless rule engine Python bindings (`balatro_engine`)."""
from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUST_PY_MANIFEST = _REPO_ROOT / "external_refs" / "azazo1_balatro" / "impls" / "py" / "Cargo.toml"
_RUST_ENGINE_MANIFEST = _REPO_ROOT / "external_refs" / "azazo1_balatro" / "impls" / "engine" / "Cargo.toml"


def check_toolchain() -> dict[str, str | None]:
    return {
        "cargo": shutil.which("cargo"),
        "rustc": shutil.which("rustc"),
        "maturin": shutil.which("maturin"),
        "manifest_exists": str(_RUST_PY_MANIFEST.is_file()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build azazo1/balatro Rust engine Python bindings (balatro_engine)")
    parser.add_argument("--check", action="store_true", help="Only inspect toolchain and availability")
    parser.add_argument("--test-engine", action="store_true", help="Also run cargo test on impls/engine")
    args = parser.parse_args()

    tc = check_toolchain()
    print("Toolchain status:", tc)

    try:
        mod = importlib.import_module("balatro_engine")
        print(f"balatro_engine already installed: build_version={getattr(mod, 'build_version', 'unknown')}")
        if args.check:
            return 0
    except ImportError:
        if args.check:
            print("balatro_engine not installed in current Python environment.")

    if not _RUST_PY_MANIFEST.is_file():
        print(
            f"[ERROR] Missing Rust manifest at {_RUST_PY_MANIFEST}.\n"
            "Please sparse-clone azazo1/balatro into balatro_ai/external_refs/azazo1_balatro first.",
            file=sys.stderr,
        )
        return 1

    if not tc["cargo"] or not tc["rustc"]:
        print(
            "[UNAVAILABLE] Rust toolchain (cargo / rustc) is not installed on this machine.\n"
            "  - Windows: install rustup from https://rustup.rs/ (with MSVC Build Tools), then `pip install maturin`\n"
            "  - Colab / Linux:\n"
            "      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\n"
            "      source ~/.cargo/env && pip install -q maturin\n"
            f"      python -m balatro_ai.tools.build_rust_engine",
        )
        return 0 if args.check else 2

    if not tc["maturin"]:
        print("[INFO] maturin not found; installing via pip...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "maturin"], check=True)

    if args.test_engine and _RUST_ENGINE_MANIFEST.is_file():
        print("[BUILD] Running cargo test on azazo1/balatro Rust engine...")
        subprocess.run(
            ["cargo", "test", "--manifest-path", str(_RUST_ENGINE_MANIFEST), "--no-fail-fast"],
            check=True,
        )

    print(f"[BUILD] Building balatro_engine wheel via maturin from {_RUST_PY_MANIFEST}...")
    subprocess.run(
        ["maturin", "develop", "--release", "--manifest-path", str(_RUST_PY_MANIFEST)],
        check=True,
    )
    mod = importlib.import_module("balatro_engine")
    print(f"[OK] Installed balatro_engine (build_version={getattr(mod, 'build_version', 'unknown')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
