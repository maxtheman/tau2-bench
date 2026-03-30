#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORKSPACE = REPO_ROOT.parent
DEFAULT_LOCAL_FORKS = DEFAULT_WORKSPACE / "local_forks"
DEFAULT_MLX_REF = "pr-3328"
DEFAULT_MLX_LM_REF = "pr-1067"


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _has_metal_tool() -> bool:
    return shutil.which("xcrun") is not None and subprocess.run(
        ["xcrun", "--find", "metal"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _ensure_git_checkout(path: Path, repo_url: str, ref: str) -> None:
    if not path.exists():
        _run(["git", "clone", repo_url, str(path)])
    _run(["git", "fetch", "origin"], cwd=path)
    _run(["git", "checkout", ref], cwd=path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install local TurboQuant-enabled MLX/MLX-LM forks into a target venv."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help="Workspace root containing local_forks/ and tau2-bench-src/.venv",
    )
    parser.add_argument(
        "--venv-python",
        type=Path,
        default=DEFAULT_WORKSPACE / "tau2-bench-src/.venv/bin/python",
        help="Python executable inside the target virtualenv",
    )
    parser.add_argument(
        "--mlx-ref",
        default=DEFAULT_MLX_REF,
        help="Git ref to use for the local MLX fork",
    )
    parser.add_argument(
        "--mlx-lm-ref",
        default=DEFAULT_MLX_LM_REF,
        help="Git ref to use for the local MLX-LM fork",
    )
    parser.add_argument(
        "--skip-mlx",
        action="store_true",
        help="Skip installing the local MLX core fork",
    )
    parser.add_argument(
        "--skip-mlx-lm",
        action="store_true",
        help="Skip installing the local MLX-LM fork",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace = args.workspace.expanduser().resolve()
    local_forks = workspace / "local_forks"
    local_forks.mkdir(parents=True, exist_ok=True)

    mlx_path = local_forks / "mlx"
    mlx_lm_path = local_forks / "mlx-lm"

    _ensure_git_checkout(
        mlx_path,
        "https://github.com/ml-explore/mlx.git",
        args.mlx_ref,
    )
    _ensure_git_checkout(
        mlx_lm_path,
        "https://github.com/ml-explore/mlx-lm.git",
        args.mlx_lm_ref,
    )

    venv_python = args.venv_python.expanduser().resolve()
    if not venv_python.exists():
        raise FileNotFoundError(f"Virtualenv python not found: {venv_python}")

    pip_cmd = [str(venv_python), "-m", "pip", "install", "-e"]

    if not args.skip_mlx:
        if _has_metal_tool():
            _run(pip_cmd + [str(mlx_path)])
        else:
            print(
                "Skipping local MLX core install because xcrun cannot find the Metal compiler. "
                "Install full Xcode and set xcode-select to it, then rerun without --skip-mlx."
            )

    if not args.skip_mlx_lm:
        _run(pip_cmd + [str(mlx_lm_path)])


if __name__ == "__main__":
    main()
