"""Production wiring contracts for outbound execution isolation."""

from __future__ import annotations

from unittest.mock import MagicMock
import threading

import pytest

from tools.environments.base import BaseEnvironment
from tools.outbound_execution import (
    OutboundExecutionIsolationError,
    OutboundExecutionPolicy,
)


PINNED_IMAGE = "registry.example/hermes@sha256:" + ("a" * 64)


def isolated_config(**terminal_overrides):
    terminal = {
        "backend": "docker",
        "docker_image": PINNED_IMAGE,
        "docker_network": False,
        "docker_extra_args": [],
        "docker_volumes": [],
        "docker_mount_cwd_to_workspace": False,
        "docker_forward_env": [],
        "docker_env": {},
        "docker_run_as_host_user": False,
        "docker_persist_across_processes": False,
        "docker_orphan_reaper": False,
        "container_persistent": False,
    }
    terminal.update(terminal_overrides)
    return {
        "security": {"outbound_execution": {"mode": "isolated"}},
        "terminal": terminal,
    }


def isolated_container_config(**overrides):
    config = {
        "container_cpu": 1,
        "container_memory": 5120,
        "container_disk": 51200,
        "container_persistent": False,
        "docker_volumes": [],
        "docker_mount_cwd_to_workspace": False,
        "docker_forward_env": [],
        "docker_env": {},
        "docker_run_as_host_user": False,
        "docker_extra_args": [],
        "docker_network": False,
        "docker_persist_across_processes": False,
        "docker_orphan_reaper": False,
    }
    config.update(overrides)
    return config


def _install_policy_config(monkeypatch, config):
    from tools import outbound_execution

    for name in (
        "TERMINAL_ENV",
        "TERMINAL_DOCKER_IMAGE",
        "TERMINAL_DOCKER_NETWORK",
        "TERMINAL_DOCKER_EXTRA_ARGS",
        "TERMINAL_DOCKER_VOLUMES",
        "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE",
        "TERMINAL_CONTAINER_PERSISTENT",
        "TERMINAL_DOCKER_RUN_AS_HOST_USER",
        "TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES",
        "TERMINAL_DOCKER_FORWARD_ENV",
        "TERMINAL_DOCKER_ENV",
        "TERMINAL_DOCKER_ORPHAN_REAPER",
    ):
        monkeypatch.delenv(name, raising=False)
    calls = []

    def load():
        calls.append(None)
        return config

    monkeypatch.setattr(outbound_execution, "_load_config", load)
    monkeypatch.setattr(outbound_execution, "_active_profile", lambda: "test-profile")
    return calls


@pytest.mark.parametrize("caller", ["terminal", "execute_code", "file_tools"])
def test_real_creation_chains_use_one_isolated_authority_snapshot_when_config_flips(
    monkeypatch, caller,
):
    import json

    from hermes_cli import config as config_module
    from tools import code_execution_tool, file_tools, outbound_execution
    import tools.terminal_tool as terminal_tool

    initiating = isolated_config()
    later = {"security": {"outbound_execution": {"mode": "unrestricted"}}}
    load_calls = []

    def load_config():
        load_calls.append(None)
        return initiating if len(load_calls) == 1 else later

    for name in (
        "TERMINAL_ENV",
        "TERMINAL_DOCKER_IMAGE",
        "TERMINAL_DOCKER_NETWORK",
        "TERMINAL_DOCKER_EXTRA_ARGS",
        "TERMINAL_DOCKER_VOLUMES",
        "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE",
        "TERMINAL_CONTAINER_PERSISTENT",
        "TERMINAL_DOCKER_RUN_AS_HOST_USER",
        "TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES",
        "TERMINAL_DOCKER_FORWARD_ENV",
        "TERMINAL_DOCKER_ENV",
        "TERMINAL_DOCKER_ORPHAN_REAPER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config_module, "load_config_readonly", load_config)
    monkeypatch.setattr(
        config_module,
        "read_raw_config",
        lambda: pytest.fail("snapshot bridge must not reopen config.yaml"),
    )
    monkeypatch.setattr(outbound_execution, "_load_config", load_config)
    monkeypatch.setattr(outbound_execution, "_active_profile", lambda: "test-profile")
    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    monkeypatch.setattr(terminal_tool, "_last_activity", {})
    monkeypatch.setattr(terminal_tool, "_creation_locks", {})
    monkeypatch.setattr(terminal_tool, "_creation_locks_lock", threading.Lock())
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(terminal_tool, "_task_env_overrides", {})
    monkeypatch.setattr(terminal_tool, "get_session_cwd", lambda _task_id: None)
    monkeypatch.setattr(
        terminal_tool,
        "_maybe_reap_docker_orphans",
        lambda _config: pytest.fail("isolated mode must not run the orphan reaper"),
    )
    captured = {}

    class FakeDocker:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def execute(self, _command, **_kwargs):
            return {"output": "ok", "returncode": 0}

    monkeypatch.setattr(terminal_tool, "_DockerEnvironment", FakeDocker)

    if caller == "terminal":
        result = json.loads(
            terminal_tool.terminal_tool(
                command="printf ok",
                force=True,
                task_id="one-authority-snapshot",
            )
        )
        assert result["exit_code"] == 0
    elif caller == "execute_code":
        code_execution_tool._get_or_create_env("one-authority-snapshot")
    else:
        monkeypatch.setattr(file_tools, "_file_ops_cache", {})
        monkeypatch.setattr(file_tools, "_file_ops_lock", threading.Lock())
        file_tools._get_file_ops("one-authority-snapshot")
    assert len(load_calls) == 1
    assert captured["image"] == PINNED_IMAGE
    assert captured["network"] is False
    assert captured["persistent_filesystem"] is False
    assert captured["persist_across_processes"] is False
    assert captured["orphan_reaper"] is False
    assert type(captured["outbound_policy"]) is OutboundExecutionPolicy
    assert captured["outbound_policy"].image_ref == PINNED_IMAGE


def test_factory_never_reloads_policy_and_passes_bound_policy_to_docker(monkeypatch):
    from tools import outbound_execution
    import tools.terminal_tool as terminal_tool

    config = isolated_config()
    load_calls = _install_policy_config(monkeypatch, config)
    policy = outbound_execution.resolve_outbound_execution_policy(
        "docker", config=config, environment={}
    )
    captured = {}

    class FakeDocker:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(terminal_tool, "_DockerEnvironment", FakeDocker)
    monkeypatch.setattr(
        terminal_tool,
        "_maybe_reap_docker_orphans",
        lambda _config: pytest.fail("isolated mode must skip the Docker orphan reaper"),
    )

    terminal_tool._create_environment(
        env_type="docker",
        image=PINNED_IMAGE,
        cwd="/root",
        timeout=30,
        container_config=isolated_container_config(),
        outbound_policy=policy,
    )

    assert len(load_calls) == 0
    assert captured["outbound_policy"] is policy
    assert captured["persistent_filesystem"] is False
    assert captured["persist_across_processes"] is False


@pytest.mark.parametrize(
    ("backend", "constructor_name"),
    [
        ("local", "_LocalEnvironment"),
        ("ssh", "_SSHEnvironment"),
        ("singularity", "_SingularityEnvironment"),
        ("modal", "_ModalEnvironment"),
        ("daytona", "_DaytonaEnvironment"),
        ("vercel_sandbox", "_VercelSandboxEnvironment"),
    ],
)
def test_isolated_factory_rejects_non_docker_before_any_constructor(
    monkeypatch, backend, constructor_name
):
    from tools.outbound_execution import resolve_outbound_execution_policy
    import tools.terminal_tool as terminal_tool

    config = isolated_config()
    _install_policy_config(monkeypatch, config)
    policy = resolve_outbound_execution_policy(
        "docker", config=config, environment={}
    )
    constructor = MagicMock(side_effect=AssertionError("constructor must not run"))
    monkeypatch.setattr(terminal_tool, constructor_name, constructor, raising=False)

    with pytest.raises(OutboundExecutionIsolationError) as exc:
        terminal_tool._create_environment(
            env_type=backend,
            image="",
            cwd="/root",
            timeout=30,
            ssh_config={"host": "host", "user": "user"},
            container_config=isolated_container_config(),
            outbound_policy=policy,
        )

    assert str(exc.value) == (
        "Outbound execution isolation refused: isolated mode requires the Docker backend"
    )
    constructor.assert_not_called()


def test_unrestricted_factory_preserves_local_constructor_behavior(monkeypatch):
    import tools.terminal_tool as terminal_tool

    load_calls = _install_policy_config(
        monkeypatch,
        {"security": {"outbound_execution": {"mode": "unrestricted"}}},
    )
    local = MagicMock(return_value=object())
    monkeypatch.setattr(terminal_tool, "_LocalEnvironment", local)

    result = terminal_tool._create_environment(
        env_type="local", image="", cwd="/tmp", timeout=17, outbound_policy=None
    )

    assert result is local.return_value
    assert len(load_calls) == 0
    local.assert_called_once_with(cwd="/tmp", timeout=17)


def test_unrestricted_docker_factory_preserves_orphan_reaper(monkeypatch):
    import tools.terminal_tool as terminal_tool

    _install_policy_config(
        monkeypatch,
        {"security": {"outbound_execution": {"mode": "unrestricted"}}},
    )
    events = []
    monkeypatch.setattr(
        terminal_tool,
        "_maybe_reap_docker_orphans",
        lambda config: events.append(("reaper", config["docker_orphan_reaper"])),
    )
    monkeypatch.setattr(
        terminal_tool,
        "_DockerEnvironment",
        lambda **kwargs: events.append(("docker", kwargs)) or object(),
    )

    terminal_tool._create_environment(
        env_type="docker",
        image="image:latest",
        cwd="/root",
        timeout=30,
        container_config={"docker_orphan_reaper": True},
        outbound_policy=None,
    )

    assert events[0] == ("reaper", True)
    assert events[1][0] == "docker"
    assert events[1][1]["outbound_policy"] is None
    assert events[1][1]["orphan_reaper"] is True


def test_unrestricted_snapshot_does_not_upgrade_when_later_config_is_isolated(
    monkeypatch,
):
    from hermes_cli import config as config_module
    from tools import outbound_execution
    import tools.terminal_tool as terminal_tool

    initiating = {
        "security": {"outbound_execution": {"mode": "unrestricted"}},
        "terminal": {
            "backend": "docker",
            "docker_image": "image:latest",
            "docker_orphan_reaper": True,
        },
    }
    later = isolated_config()
    load_calls = []

    def load_config():
        load_calls.append(None)
        return initiating if len(load_calls) == 1 else later

    for name in (
        "TERMINAL_ENV",
        "TERMINAL_DOCKER_IMAGE",
        "TERMINAL_DOCKER_NETWORK",
        "TERMINAL_DOCKER_ORPHAN_REAPER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config_module, "load_config_readonly", load_config)
    monkeypatch.setattr(outbound_execution, "_active_profile", lambda: "test-profile")
    events = []
    monkeypatch.setattr(
        terminal_tool,
        "_maybe_reap_docker_orphans",
        lambda config: events.append(("reaper", config["docker_orphan_reaper"])),
    )
    monkeypatch.setattr(
        terminal_tool,
        "_DockerEnvironment",
        lambda **kwargs: events.append(("docker", kwargs)) or object(),
    )

    config = terminal_tool._get_env_config()
    terminal_tool._create_environment(
        env_type=config["env_type"],
        image=config["docker_image"],
        cwd=config["cwd"],
        timeout=config["timeout"],
        container_config=terminal_tool._project_container_config(config),
        outbound_policy=config["_outbound_policy"],
    )

    assert len(load_calls) == 1
    assert events[0] == ("reaper", True)
    assert events[1][1]["outbound_policy"] is None


def test_live_environment_mutation_after_capture_cannot_change_docker_projection(
    monkeypatch,
):
    from hermes_cli import config as config_module
    from tools import outbound_execution
    import tools.terminal_tool as terminal_tool

    for name in (
        "TERMINAL_ENV",
        "TERMINAL_DOCKER_IMAGE",
        "TERMINAL_DOCKER_NETWORK",
        "TERMINAL_DOCKER_EXTRA_ARGS",
        "TERMINAL_DOCKER_VOLUMES",
        "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE",
        "TERMINAL_CONTAINER_PERSISTENT",
        "TERMINAL_DOCKER_RUN_AS_HOST_USER",
        "TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES",
        "TERMINAL_DOCKER_FORWARD_ENV",
        "TERMINAL_DOCKER_ENV",
        "TERMINAL_DOCKER_ORPHAN_REAPER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: isolated_config())
    monkeypatch.setattr(outbound_execution, "_active_profile", lambda: "test-profile")
    captured = {}
    monkeypatch.setattr(terminal_tool, "_DockerEnvironment", lambda **kwargs: captured.update(kwargs) or object())
    monkeypatch.setattr(
        terminal_tool,
        "_maybe_reap_docker_orphans",
        lambda _config: pytest.fail("captured isolated authority must skip reaper"),
    )

    config = terminal_tool._get_env_config()
    monkeypatch.setenv("TERMINAL_DOCKER_NETWORK", "true")
    monkeypatch.setenv("TERMINAL_DOCKER_ORPHAN_REAPER", "true")
    terminal_tool._create_environment(
        env_type=config["env_type"],
        image=config["docker_image"],
        cwd=config["cwd"],
        timeout=config["timeout"],
        container_config=terminal_tool._project_container_config(config),
        outbound_policy=config["_outbound_policy"],
    )

    assert captured["network"] is False
    assert captured["orphan_reaper"] is False
    assert captured["outbound_policy"] is config["_outbound_policy"]


def test_factory_rejects_missing_authority_before_constructor_or_reaper(monkeypatch):
    import tools.terminal_tool as terminal_tool

    monkeypatch.setattr(
        terminal_tool,
        "_maybe_reap_docker_orphans",
        lambda _config: pytest.fail("reaper must not run without resolved authority"),
    )
    docker = MagicMock(side_effect=AssertionError("constructor must not run"))
    monkeypatch.setattr(terminal_tool, "_DockerEnvironment", docker)

    with pytest.raises(OutboundExecutionIsolationError) as exc:
        terminal_tool._create_environment(
            env_type="docker",
            image="image:latest",
            cwd="/root",
            timeout=30,
            container_config={"docker_orphan_reaper": True},
        )

    assert str(exc.value) == (
        "Outbound execution isolation refused: environment authority was not "
        "resolved before construction"
    )
    docker.assert_not_called()


class CachedEnvironment(BaseEnvironment):
    def __init__(self, *, backend=None, bound_policy=None):
        super().__init__(cwd="/tmp", timeout=10)
        self._outbound_execution_backend = backend
        self._outbound_policy = bound_policy
        self.run_calls = 0

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        self.run_calls += 1
        raise AssertionError("_run_bash must not run after isolation activation")

    def cleanup(self):
        return None


@pytest.mark.parametrize("backend", [None, "local", "ssh", "modal", "docker"])
def test_cached_unrestricted_environment_fails_before_run_bash_after_isolation_activation(
    monkeypatch, backend
):
    _install_policy_config(monkeypatch, isolated_config())
    environment = CachedEnvironment(backend=backend)

    with pytest.raises(OutboundExecutionIsolationError):
        environment.execute("echo must-not-run")

    assert environment.run_calls == 0


def test_cached_local_background_path_fails_before_process_spawn(monkeypatch):
    import json

    import tools.terminal_tool as terminal_tool
    from tools.process_registry import process_registry

    _install_policy_config(monkeypatch, isolated_config())
    environment = CachedEnvironment(backend="local")
    monkeypatch.setattr(
        terminal_tool,
        "_get_env_config",
        lambda: {
            "env_type": "local",
            "cwd": "/tmp",
            "timeout": 30,
            "local_persistent": False,
        },
    )
    monkeypatch.setattr(terminal_tool, "_active_environments", {"cached": environment})
    monkeypatch.setattr(terminal_tool, "_last_activity", {})
    spawn = MagicMock(side_effect=AssertionError("process spawn must not run"))
    monkeypatch.setattr(process_registry, "spawn_local", spawn)

    result = json.loads(
        terminal_tool.terminal_tool(
            command="echo must-not-spawn",
            background=True,
            force=True,
            task_id="cached",
        )
    )

    assert result["exit_code"] == -1
    assert "Outbound execution isolation refused" in result["error"]
    spawn.assert_not_called()
    assert environment.run_calls == 0


def test_process_registry_background_launch_uses_environment_execute(monkeypatch):
    from tools.process_registry import ProcessRegistry

    class Environment:
        def __init__(self):
            self.calls = []

        def execute(self, command, **kwargs):
            self.calls.append((command, kwargs))
            raise OutboundExecutionIsolationError("blocked at BaseEnvironment.execute")

    registry = ProcessRegistry()
    environment = Environment()
    monkeypatch.setattr(registry, "_write_checkpoint", lambda: None)

    session = registry.spawn_via_env(environment, "echo blocked")

    assert len(environment.calls) == 1
    assert session.exited is True
    assert "blocked at BaseEnvironment.execute" in session.output_buffer


def test_container_config_projection_is_complete_and_exact():
    from tools.terminal_tool import _project_container_config

    config = {
        "container_cpu": 2,
        "container_memory": 4096,
        "container_disk": 8192,
        "container_persistent": False,
        "vercel_runtime": "python3.12",
        "modal_mode": "direct",
        "docker_volumes": [],
        "docker_mount_cwd_to_workspace": False,
        "docker_forward_env": [],
        "docker_env": {},
        "docker_run_as_host_user": False,
        "docker_extra_args": [],
        "docker_network": False,
        "docker_persist_across_processes": False,
        "docker_orphan_reaper": False,
    }

    assert _project_container_config(config) == config


@pytest.mark.parametrize("caller", ["execute_code", "file_tools"])
def test_execute_code_and_file_callers_forward_complete_container_projection(
    monkeypatch, caller
):
    import tools.terminal_tool as terminal_tool

    config = {
        "env_type": "docker",
        "docker_image": "image:latest",
        "cwd": "/root",
        "host_cwd": None,
        "timeout": 30,
        "container_cpu": 2,
        "container_memory": 4096,
        "container_disk": 8192,
        "container_persistent": False,
        "modal_mode": "direct",
        "vercel_runtime": "python3.12",
        "docker_volumes": ["volume"],
        "docker_mount_cwd_to_workspace": True,
        "docker_forward_env": ["FORWARD"],
        "docker_env": {"STATIC": "value"},
        "docker_run_as_host_user": True,
        "docker_extra_args": ["--read-only"],
        "docker_network": False,
        "docker_persist_across_processes": False,
        "docker_orphan_reaper": False,
        "_outbound_policy": None,
    }
    expected = terminal_tool._project_container_config(config)
    captured = {}

    def create_environment(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: config)
    monkeypatch.setattr(terminal_tool, "_create_environment", create_environment)
    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    monkeypatch.setattr(terminal_tool, "_last_activity", {})
    monkeypatch.setattr(terminal_tool, "_creation_locks", {})
    monkeypatch.setattr(terminal_tool, "_creation_locks_lock", threading.Lock())
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(terminal_tool, "_task_env_overrides", {})

    if caller == "execute_code":
        from tools import code_execution_tool

        code_execution_tool._get_or_create_env("projection-test")
    else:
        from tools import file_tools

        monkeypatch.setattr(file_tools, "_file_ops_cache", {})
        monkeypatch.setattr(file_tools, "_file_ops_lock", threading.Lock())
        file_tools._get_file_ops("projection-test")

    assert captured["container_config"] == expected


@pytest.mark.parametrize(
    "drift",
    [
        {"persistent_filesystem": True},
        {"persistent_filesystem": 0},
        {"auto_mount_cwd": True},
        {"auto_mount_cwd": 0},
        {"forward_env": ["TOKEN"]},
        {"forward_env": ()},
        {"env": {"TOKEN": "secret"}},
        {"env": []},
        {"run_as_host_user": True},
        {"run_as_host_user": 0},
        {"persist_across_processes": True},
        {"orphan_reaper": True},
        {"orphan_reaper": 0},
    ],
)
def test_isolated_docker_constructor_rejects_projection_drift_before_docker(
    monkeypatch, drift
):
    from tools import outbound_execution
    from tools.environments import docker

    _install_policy_config(monkeypatch, isolated_config())
    policy = outbound_execution.require_isolated_environment()
    monkeypatch.setattr(
        docker,
        "_ensure_docker_available",
        lambda: pytest.fail("Docker preflight must not run for projection drift"),
    )
    kwargs = {
        "image": PINNED_IMAGE,
        "network": False,
        "persistent_filesystem": False,
        "auto_mount_cwd": False,
        "forward_env": [],
        "env": {},
        "run_as_host_user": False,
        "persist_across_processes": False,
        "orphan_reaper": False,
        "outbound_policy": policy,
    }
    kwargs.update(drift)

    with pytest.raises(OutboundExecutionIsolationError):
        docker.DockerEnvironment(**kwargs)
