"""#23: the docs point at files that exist and hold no template text."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_relative_links_resolve():
    links = re.findall(r"\]\(([^)#\s]+)", README)
    missing = [l for l in links if not l.startswith(("http", "mailto:")) and not (ROOT / l).exists()]
    assert missing == []


def test_readme_paths_in_backticks_exist():
    paths = re.findall(r"`((?:ml|backend|frontend|artifacts|docs|tests|deploy)/[\w./-]+)`", README)
    assert [p for p in paths if not (ROOT / p).exists()] == []


def test_plan_has_no_template_examples():
    plan = (ROOT / "PLAN.md").read_text(encoding="utf-8")
    assert "Example:" not in plan
    assert "Delete these examples" not in plan


def test_claude_md_has_the_linux_commands():
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "python -m ml.train" in claude
    assert "python3.12 -m venv" in claude
