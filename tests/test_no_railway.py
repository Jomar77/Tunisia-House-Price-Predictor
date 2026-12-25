"""#20: the API runs on the homelab now, so nothing in the repo should point at Railway."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_file_mentions_railway():
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    hits = []
    for name in tracked:
        if not name or name == "tests/test_no_railway.py":
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if "railway" in text.lower():
            hits.append(name)
    assert not (ROOT / "railway.toml").exists()
    assert hits == []
