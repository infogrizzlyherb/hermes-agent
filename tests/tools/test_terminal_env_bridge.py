"""Regression tests for immutable terminal config/environment snapshots.

Processes that skip launcher bridges must still consume ``terminal.*`` from
``config.yaml``.  The terminal chokepoint therefore projects one read-only
config generation into a copied environment; it must never mutate
``os.environ`` or leave a reusable process-global bridge generation behind.
"""

import os

import pytest

import tools.terminal_tool as terminal_tool
from hermes_constants import get_hermes_home


@pytest.fixture(autouse=True)
def _reset_bridge_state(monkeypatch):
    """Each test starts without explicit terminal environment overrides."""
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    monkeypatch.delenv("TERMINAL_DOCKER_IMAGE", raising=False)
    # The config layer caches by (path, mtime, size); leave it alone — each
    # test writes its own config.yaml which changes the signature.
    yield


def _write_config(text: str) -> None:
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text)


def test_unset_terminal_env_projects_backend_without_global_mutation():
    """Config reaches the snapshot without becoming process-global state."""
    _write_config(
        "terminal:\n"
        "  backend: docker\n"
        "  docker_image: custom/image:1\n"
    )

    config = terminal_tool._get_env_config()

    assert config["env_type"] == "docker"
    assert config["docker_image"] == "custom/image:1"
    assert os.environ.get("TERMINAL_ENV") is None


def test_explicit_terminal_env_wins_over_config(monkeypatch):
    """An explicit env choice (launcher bridge or .env) is never overridden —
    honor explicit choice vs accidental fallback."""
    _write_config("terminal:\n  backend: docker\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")

    config = terminal_tool._get_env_config()

    assert config["env_type"] == "local"


def test_each_snapshot_loads_exactly_one_config_generation(monkeypatch):
    """Each snapshot gets one fresh generation rather than a global cache bit."""
    calls = []

    import hermes_cli.config as config_mod

    real = config_mod.load_config_readonly

    def _counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(config_mod, "load_config_readonly", _counting)
    _write_config("{}\n")

    terminal_tool._get_env_config()
    terminal_tool._get_env_config()

    assert len(calls) == 2


def test_process_global_terminal_bridge_is_not_exposed():
    assert not hasattr(terminal_tool, "_ensure_terminal_env_bridged")
    assert not hasattr(terminal_tool, "_terminal_config_bridge_attempted")
