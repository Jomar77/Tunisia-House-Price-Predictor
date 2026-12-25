"""#17: one Python version everywhere, a pinned base image and a health check."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "3.12"


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_dockerfile_uses_the_chosen_python_pinned_by_digest():
    (line,) = [l for l in _read("Dockerfile").splitlines() if l.startswith("FROM ")]
    assert re.fullmatch(rf"FROM python:{VERSION}-slim@sha256:[0-9a-f]{{64}}", line)


def test_ci_uses_the_same_python():
    versions = set(re.findall(r'python-version:\s*"([\d.]+)"', _read(".github/workflows/ci.yml")))
    assert versions == {VERSION}


def test_lock_files_are_compiled_for_the_same_python():
    for name in ["requirements.in", "requirements.txt", "requirements-ml.in", "requirements-ml.txt"]:
        assert f"--python-version {VERSION}" in _read(name), name


def test_claude_md_names_the_same_python():
    text = _read("CLAUDE.md")
    assert f"Python {VERSION}" in text
    assert "3.11" not in text


def test_image_has_a_stdlib_health_check_on_the_readiness_route():
    dockerfile = _read("Dockerfile")
    (check,) = re.findall(r"HEALTHCHECK.*?CMD (.+)", dockerfile, flags=re.S)
    assert "urllib.request" in check and "/api/v1/health" in check
    assert "curl" not in check and "wget" not in check
    assert "MPLCONFIGDIR" not in dockerfile


def test_ci_starts_the_image_and_waits_for_healthy():
    ci = _read(".github/workflows/ci.yml")
    assert "docker run" in ci and ".State.Health.Status" in ci
