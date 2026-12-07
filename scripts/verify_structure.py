"""Verify that the AURA repository scaffold matches the documented architecture.

This script is intentionally dependency-free (standard library only) so it can run before any
virtual environment is created. It checks the required directory tree, the required top-level
files, that ``pyproject.toml`` parses and declares the expected project metadata, and that the
git-ignore rules actually exclude data and secrets.

Exit codes:
    0 -- every check passed
    1 -- one or more checks failed (details are printed)
"""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRECTORIES: tuple[str, ...] = (
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "src/analysis",
    "src/ingestion",
    "src/preprocessing",
    "src/features",
    "src/models",
    "src/evaluation",
    "src/explainability",
    "src/monitoring",
    "api",
    "frontend",
    "pipelines/airflow",
    "pipelines/spark",
    "tests/unit",
    "tests/integration",
    "configs",
    "docker",
    "docs",
    "docs/reports",
    "scripts",
    ".github/workflows",
)

REQUIRED_FILES: tuple[str, ...] = (
    "README.md",
    "AGENTS.md",
    ".gitignore",
    ".env.example",
    "pyproject.toml",
    "docs/ARCHITECTURE.md",
    "docs/DEVELOPMENT_PLAN.md",
    "src/ingestion/loader.py",
    "src/ingestion/schema.py",
    "src/ingestion/validator.py",
    "src/ingestion/manifest.py",
    "src/ingestion/quality_report.py",
    "scripts/download_data.py",
    "scripts/generate_reports.py",
    "src/analysis/descriptive.py",
    "src/analysis/stats.py",
    "notebooks/01_eda.ipynb",
    "notebooks/02_statistics.ipynb",
    "docs/DATA_NOTES.md",
    "configs/split.yaml",
    "configs/features.yaml",
    "configs/models.yaml",
    "configs/thresholds.yaml",
    "configs/tuning.yaml",
    "src/preprocessing/split.py",
    "src/preprocessing/preprocessor.py",
    "src/preprocessing/validation.py",
    "src/features/spec.py",
    "src/features/build.py",
    "scripts/build_features.py",
    "src/evaluation/metrics.py",
    "src/evaluation/report.py",
    "src/evaluation/threshold.py",
    "src/evaluation/calibration.py",
    "src/models/base.py",
    "src/models/config.py",
    "src/models/baseline.py",
    "src/models/trainer.py",
    "src/models/persistence.py",
    "src/models/tuning.py",
    "src/models/optimization.py",
    "src/explainability/explainer.py",
    "scripts/train_models.py",
    "scripts/optimize_models.py",
    "scripts/evaluate_test.py",
)

# Files that must never be tracked, with the ignore rule that covers them.
IGNORED_PATHS: tuple[tuple[str, str], ...] = (
    (".env", ".env"),
    ("data/raw/creditcard.csv", "data/raw/"),
    ("data/processed/train.parquet", "data/processed/"),
    ("artifacts/model.joblib", "artifacts/"),
    ("mlruns/0/meta.yaml", "mlruns/"),
    ("frontend/node_modules/.package-lock.json", "node_modules/"),
)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single check."""

    name: str
    ok: bool
    detail: str


def _check_directories(root: Path) -> list[CheckResult]:
    return [
        CheckResult(
            name=f"directory:{path}",
            ok=(root / path).is_dir(),
            detail="" if (root / path).is_dir() else "missing directory",
        )
        for path in REQUIRED_DIRECTORIES
    ]


def _check_files(root: Path) -> list[CheckResult]:
    return [
        CheckResult(
            name=f"file:{path}",
            ok=(root / path).is_file(),
            detail="" if (root / path).is_file() else "missing file",
        )
        for path in REQUIRED_FILES
    ]


def _read_ignore_patterns(root: Path) -> list[str]:
    ignore_file = root / ".gitignore"
    if not ignore_file.is_file():
        return []
    patterns: list[str] = []
    for raw_line in ignore_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            patterns.append(line)
    return patterns


def is_ignored(relative_path: str, patterns: list[str]) -> bool:
    """Return ``True`` when ``relative_path`` is matched by at least one gitignore pattern.

    This is a deliberately small subset of gitignore semantics: directory prefixes
    (``data/raw/``), bare names (``.env``) and suffix globs (``*.csv``). It is enough to protect
    the repository from committing data or secrets, and it is unit-tested.

    Args:
        relative_path: POSIX-style path relative to the repository root.
        patterns: Non-comment pattern lines read from ``.gitignore``.

    Returns:
        Whether the path would be ignored.
    """
    normalised = relative_path[2:] if relative_path.startswith("./") else relative_path
    parts = normalised.split("/")
    for pattern in patterns:
        if pattern.endswith("/"):
            # A bare directory name matches at any depth, like gitignore does.
            directory = pattern.rstrip("/")
            if directory in parts:
                return True
            if normalised == directory or normalised.startswith(directory + "/"):
                return True
        elif pattern.startswith("*."):
            if normalised.endswith(pattern[1:]):
                return True
        elif "/" not in pattern:
            if pattern in parts:
                return True
        elif normalised == pattern or normalised.startswith(pattern + "/"):
            return True
    return False


def _check_ignore_rules(root: Path) -> list[CheckResult]:
    patterns = _read_ignore_patterns(root)
    results: list[CheckResult] = []
    for path, expected_rule in IGNORED_PATHS:
        results.append(
            CheckResult(
                name=f"ignored:{path}",
                ok=is_ignored(path, patterns),
                detail=f"expected a rule such as {expected_rule!r} in .gitignore",
            )
        )
    return results


def _check_pyproject(root: Path) -> list[CheckResult]:
    pyproject = root / "pyproject.toml"
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return [CheckResult(name="pyproject:parse", ok=False, detail=str(exc))]

    project = data.get("project", {})
    extra_names = set(project.get("optional-dependencies", {}))
    results = [
        CheckResult("pyproject:parse", True, ""),
        CheckResult(
            "pyproject:name",
            project.get("name") == "aura-fraud-intelligence",
            f"unexpected name {project.get('name')!r}",
        ),
        CheckResult(
            "pyproject:requires-python",
            project.get("requires-python") == ">=3.12,<3.14",
            f"unexpected requires-python {project.get('requires-python')!r}",
        ),
        CheckResult(
            "pyproject:extras",
            {"core", "ml", "api", "spark", "streaming", "download", "analysis", "dev"}
            <= extra_names,
            "missing one or more dependency extras "
            "(core, ml, api, spark, streaming, download, analysis, dev)",
        ),
    ]
    return results


def run_checks(root: Path = REPO_ROOT) -> list[CheckResult]:
    """Run every scaffold check against ``root``.

    Args:
        root: Repository root to inspect.

    Returns:
        Flat list of check results, in a stable order.
    """
    return [
        *_check_directories(root),
        *_check_files(root),
        *_check_pyproject(root),
        *_check_ignore_rules(root),
    ]


def main() -> int:
    """Run the checks, print a summary and return a process exit code."""
    results = run_checks()
    failures = [result for result in results if not result.ok]

    for result in results:
        if not result.ok:
            print(f"FAIL  {result.name}: {result.detail}")

    total = len(results)
    if failures:
        print(f"\n{len(failures)} of {total} checks failed.")
        return 1

    print(f"All {total} scaffold checks passed (root: {REPO_ROOT}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
