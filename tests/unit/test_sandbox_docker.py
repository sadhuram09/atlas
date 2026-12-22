"""
tests/unit/test_sandbox_docker.py

How DockerSandbox calls Docker. Docker itself is faked, so CI does not need it.
"""

import subprocess
from types import SimpleNamespace

import pytest

from atlas.tools.sandbox import DockerSandbox, SandboxError


@pytest.fixture
def docker(monkeypatch):
    """Record docker commands. Set .image_exists, .build_ok or .hang per test."""
    fake = SimpleNamespace(calls=[], image_exists=False, build_ok=True, hang=False)

    def run(cmd, **kwargs):
        fake.calls.append(cmd)
        if cmd[1] == "image":
            return SimpleNamespace(returncode=0 if fake.image_exists else 1)
        if cmd[1] == "build":
            return SimpleNamespace(returncode=0 if fake.build_ok else 1, stderr="no internet")
        if cmd[1] == "run" and fake.hang:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=0, stdout="1 passed", stderr="")

    monkeypatch.setattr("atlas.tools.sandbox.subprocess.run", run)
    monkeypatch.setattr(DockerSandbox, "_image_ready", False)
    fake.kinds = lambda: [c[1] for c in fake.calls]
    return fake


def test_image_is_built_once(docker, tmp_path):
    for _ in range(2):
        DockerSandbox()._run_in_docker(tmp_path, "test_solution.py")
    assert docker.kinds() == ["image", "build", "run", "run"]


def test_existing_image_is_reused(docker, tmp_path):
    docker.image_exists = True
    DockerSandbox()._run_in_docker(tmp_path, "test_solution.py")
    assert docker.kinds() == ["image", "run"]


def test_run_has_no_network_and_installs_nothing(docker, tmp_path):
    DockerSandbox()._run_in_docker(tmp_path, "test_solution.py")
    run = docker.calls[-1]
    assert run[run.index("--network") + 1] == "none"
    assert "pip" not in " ".join(run)


def test_failed_build_is_reported_and_code_is_not_run(docker, tmp_path):
    docker.build_ok = False
    with pytest.raises(SandboxError, match="no internet"):
        DockerSandbox()._run_in_docker(tmp_path, "test_solution.py")
    assert "run" not in docker.kinds()


def test_timeout_removes_the_container(docker, tmp_path):
    docker.hang = True
    result = DockerSandbox()._run_in_docker(tmp_path, "test_solution.py")
    run, cleanup = docker.calls[-2:]
    assert result["exit_code"] == 124
    assert cleanup == ["docker", "rm", "-f", run[run.index("--name") + 1]]
