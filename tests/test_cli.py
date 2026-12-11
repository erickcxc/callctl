from typer.testing import CliRunner

from callctl import __version__
from callctl.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_doctor_never_prints_values(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-value-123")
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "not-a-real-value-123" not in result.stdout
    assert "GEMINI_API_KEY" in result.stdout
