"""Phase 13 production readiness tests: Docker configs, docs, and secret hygiene."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def test_production_files_and_docs_exist() -> None:
    expected = [
        ".dockerignore",
        "Dockerfile.backend",
        "Dockerfile.frontend",
        "docker-compose.yml",
        "frontend/requirements.txt",
        "deploy/cloudflare/worker.ts",
        "deploy/cloudflare/wrangler.toml.example",
        "docs/architecture.md",
        "docs/annotation_guideline.md",
        "docs/dataset_limitations.md",
        "docs/model_limitations.md",
        "README.md",
    ]
    for rel in expected:
        p = ROOT / rel
        assert p.is_file(), f"Missing production artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty production artifact: {rel}"


def test_dockerignore_excludes_secrets_and_weights() -> None:
    content = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".env", ".venv/", "data/raw/", "models/weights/"):
        assert pattern in content


def test_docker_compose_schema_and_no_hardcoded_secrets() -> None:
    compose_raw = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    parsed = yaml.safe_load(compose_raw)
    assert "services" in parsed
    assert "backend" in parsed["services"]
    assert "frontend" in parsed["services"]
    assert parsed["services"]["frontend"]["environment"]["AD_ADDER_BACKEND_URL"] == "http://backend:8000"

    # Scan production configs/docs for accidental credentials
    for rel in (
        "docker-compose.yml",
        "Dockerfile.backend",
        "Dockerfile.frontend",
        "deploy/cloudflare/worker.ts",
        "deploy/cloudflare/wrangler.toml.example",
        "docs/architecture.md",
        "README.md",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "AQ.Ab8" not in txt
        assert "cfut_" not in txt

    if shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "compose", "config", "-q"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

