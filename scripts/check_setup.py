#!/usr/bin/env python3
"""Lightweight repository smoke checks that do not load ML models.

This script is intended for quick validation before pushing the project to GitHub.
It checks the production layout, required artifacts, importable source syntax, and
README content without importing `driver_monitoring_alert.api` because importing
that module loads PyTorch/YOLO model weights.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PATHS = [
    "README.md",
    ".gitignore",
    "pyproject.toml",
    "requirements.txt",
    "src/driver_monitoring_alert/__init__.py",
    "src/driver_monitoring_alert/api.py",
    "web/index.html",
    "web/alert.mp3",
    "assets/alert.mp3",
    "models/PretrainCNN_99.75.pth",
    "models/PretrainCNNSVM.pkl",
    "models/yolov8m.pt",
    "notebooks/CNN+SVM.ipynb",
    "notebooks/Data_Preprocessing.ipynb",
    "docs/PROJECT_AUDIT.md",
]
README_REQUIRED_PHRASES = [
    "Driver Monitoring Alert",
    "Quick Start",
    "Project Structure",
    "API Endpoints",
    "Limitations",
]


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    raise SystemExit(1)


def check_required_paths() -> None:
    for relative in REQUIRED_PATHS:
        path = REPO_ROOT / relative
        if not path.exists():
            fail(f"Missing required path: {relative}")
        if path.is_file() and path.stat().st_size == 0:
            fail(f"Required file is empty: {relative}")
    print(f"[OK] Required project files present ({len(REQUIRED_PATHS)} paths)")


def check_python_syntax() -> None:
    for path in (REPO_ROOT / "src").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for path in (REPO_ROOT / "scripts").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print("[OK] Python syntax checks passed")


def check_readme() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in README_REQUIRED_PHRASES:
        if phrase not in readme:
            fail(f"README is missing required phrase/section: {phrase}")
    print("[OK] README contains required showcase sections")


def check_packaging_metadata() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    expected_snippets = [
        'name = "driver-monitoring-alert"',
        'requires-python = ">=3.10"',
        'where = ["src"]',
    ]
    for snippet in expected_snippets:
        if snippet not in pyproject:
            fail(f"pyproject.toml missing expected metadata: {snippet}")
    print("[OK] Packaging metadata looks consistent with src layout")


def check_legacy_clutter_removed() -> None:
    forbidden = [
        REPO_ROOT / "live_track" / "__pycache__",
        REPO_ROOT / "src" / "driver_monitoring_alert" / "__pycache__",
    ]
    for path in forbidden:
        if path.exists():
            fail(f"Generated cache should not be present: {path.relative_to(REPO_ROOT)}")
    print("[OK] Generated Python caches are absent")


def main() -> int:
    check_required_paths()
    check_python_syntax()
    check_readme()
    check_packaging_metadata()
    check_legacy_clutter_removed()
    print("\nAll setup checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
