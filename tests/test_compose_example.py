"""#18: deploy/compose.example.yml shows how the homelab runs the API."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy" / "compose.example.yml"


@pytest.fixture(scope="module")
def service():
    if not shutil.which("docker"):
        pytest.skip("docker CLI not installed")
    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
        pytest.skip("docker compose plugin not installed")
    out = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    config = json.loads(out)
    (svc,) = config["services"].values()
    svc["_networks"] = config.get("networks", {})
    return svc


def test_image_tag_is_pinned(service):
    image = service["image"]
    assert ":" in image and not image.endswith(":latest")


def test_hardened(service):
    assert service["restart"] == "unless-stopped"
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert any(t.startswith("/tmp") for t in service["tmpfs"])
    assert service["mem_limit"] and service["cpus"]


def test_health_check_uses_readiness_and_follows_port(service):
    command = " ".join(service["healthcheck"]["test"])
    assert "/api/v1/health" in command
    assert "PORT" in command


def test_only_on_the_external_edge_network_with_no_published_ports(service):
    assert list(service["networks"]) == ["edge"]
    assert service["_networks"]["edge"]["external"] is True
    assert "ports" not in service
