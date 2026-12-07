"""Tests for the safe download helper (no network access)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from scripts import download_data


@pytest.mark.unit
def test_absent_target_may_be_written(tmp_path: Path) -> None:
    assert download_data.should_write(
        tmp_path / "creditcard.csv", overwrite=False, assume_yes=False
    )


@pytest.mark.unit
def test_existing_target_is_never_overwritten_implicitly(tmp_path: Path) -> None:
    target = tmp_path / "creditcard.csv"
    target.write_text("original", encoding="utf-8")

    assert not download_data.should_write(target, overwrite=False, assume_yes=False)
    assert target.read_text(encoding="utf-8") == "original"


@pytest.mark.unit
def test_overwrite_requires_confirmation(tmp_path: Path) -> None:
    target = tmp_path / "creditcard.csv"
    target.write_text("original", encoding="utf-8")

    assert download_data.should_write(target, overwrite=True, assume_yes=True)
    assert download_data.should_write(
        target, overwrite=True, assume_yes=False, confirm_fn=lambda _: True
    )
    assert not download_data.should_write(
        target, overwrite=True, assume_yes=False, confirm_fn=lambda _: False
    )


@pytest.mark.unit
def test_main_prints_manual_instructions(capsys: pytest.CaptureFixture[str]) -> None:
    assert download_data.main(["--instructions"]) == 0
    output = capsys.readouterr().out
    assert "manual download" in output.lower()
    assert "creditcardfraud" in output
    assert "data/raw/creditcard.csv" in output


@pytest.mark.unit
def test_main_is_idempotent_when_the_file_already_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "creditcard.csv"
    target.write_text("existing-data", encoding="utf-8")
    monkeypatch.setattr(download_data, "kaggle_cli", lambda: None)

    code = download_data.main(["--destination", str(tmp_path)])

    assert code == 0
    assert "already exists" in capsys.readouterr().out
    assert target.read_text(encoding="utf-8") == "existing-data"


@pytest.mark.unit
def test_missing_cli_exits_with_unavailable_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(download_data, "kaggle_cli", lambda: None)

    code = download_data.main(["--destination", str(tmp_path)])

    assert code == download_data.EXIT_UNAVAILABLE
    assert "Kaggle CLI not found" in capsys.readouterr().out


@pytest.mark.unit
def test_download_uses_the_expected_cli_arguments(tmp_path: Path) -> None:
    recorded: list[list[str]] = []

    def fake_runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        recorded.append(command)
        (tmp_path / "creditcard.csv").write_text("Time,Class\n0,0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    result = download_data.download_with_kaggle(tmp_path, cli="kaggle", runner=fake_runner)

    assert result == tmp_path / "creditcard.csv"
    assert recorded[0][:6] == [
        "kaggle",
        "datasets",
        "download",
        "-d",
        "mlg-ulb/creditcardfraud",
        "-p",
    ]
    assert "--unzip" in recorded[0]


@pytest.mark.unit
def test_download_failure_raises_actionable_error(tmp_path: Path) -> None:
    def failing_runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="401 Unauthorized")

    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        download_data.download_with_kaggle(tmp_path, cli="kaggle", runner=failing_runner)


@pytest.mark.unit
def test_script_runs_as_a_file(tmp_path: Path) -> None:
    """The documented invocation `python scripts/download_data.py` must import cleanly."""
    script = Path(download_data.__file__).resolve()
    completed = subprocess.run(
        [sys.executable, str(script), "--instructions"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "creditcardfraud" in completed.stdout
    assert not (tmp_path / "creditcard.csv").exists()
