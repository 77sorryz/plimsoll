import json
import subprocess
import sys
from pathlib import Path


def run(*args, cwd):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONPATH": str(Path(cwd) / "src")}
    return subprocess.run(
        [sys.executable, "-m", "plimsoll", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    for item in Path("src/plimsoll").glob("*.py"):
        (root / "src" / "plimsoll").mkdir(exist_ok=True)
        (root / "src" / "plimsoll" / item.name).write_text(item.read_text())
    return root


def test_check_prints_a_report(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "200", "--lr", "0.3", "--json", cwd=root)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["verdict"] in {"safe", "caution", "overload"}
    assert payload["loss"]["steps"] == 200


def test_check_text_mode_mentions_the_verdict(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "100", "--lr", "0.3", cwd=root)
    assert result.returncode == 0, result.stderr
    assert "numerical health" in result.stdout


def test_strict_mode_fails_a_diverging_run(tmp_path):
    root = project(tmp_path)
    result = run("check", "--steps", "40", "--lr", "20", "--strict", cwd=root)
    assert result.returncode == 1
    assert "OVERLOAD" in result.stdout


def test_gradcheck_exits_zero_when_gradients_agree(tmp_path):
    root = project(tmp_path)
    result = run("gradcheck", "--json", cwd=root)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["params"]
