from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.parametrize(
    ("env_type", "kwargs", "expects_container_config"),
    [
        ("local", {}, False),
        ("docker", {"task_id": "docker-task"}, True),
        ("modal", {"task_id": "modal-task"}, True),
    ],
)
def test_create_environment_routes_supported_backends_through_frozen_factory(
    env_type, kwargs, expects_container_config
):
    from mini_swe_runner import create_environment

    policy = object()
    config = {
        "_outbound_policy": policy,
        "host_cwd": "/host/project",
        "local_persistent": True,
    }
    projected = {"projected": env_type}
    environment = object()

    with (
        patch("tools.terminal_tool._get_env_config", return_value=config) as get_config,
        patch(
            "tools.terminal_tool._project_container_config", return_value=projected
        ) as project_config,
        patch(
            "tools.terminal_tool._create_environment", return_value=environment
        ) as canonical_factory,
        patch("tools.environments.local.LocalEnvironment") as direct_local,
        patch("tools.environments.docker.DockerEnvironment") as direct_docker,
        patch("tools.environments.modal.ModalEnvironment") as direct_modal,
    ):
        result = create_environment(
            env_type=env_type,
            image="explicit:image",
            cwd="/explicit/cwd",
            timeout=37,
            **kwargs,
        )

    assert result is environment
    get_config.assert_called_once_with()
    if expects_container_config:
        project_config.assert_called_once_with(config)
    else:
        project_config.assert_not_called()
    canonical_factory.assert_called_once_with(
        env_type=env_type,
        image="explicit:image",
        cwd="/explicit/cwd",
        timeout=37,
        container_config=projected if expects_container_config else None,
        local_config={"persistent": True} if env_type == "local" else None,
        task_id=kwargs.get("task_id", "default"),
        host_cwd="/host/project",
        outbound_policy=policy,
    )
    direct_local.assert_not_called()
    direct_docker.assert_not_called()
    direct_modal.assert_not_called()


def test_create_environment_rejects_isolated_backend_mismatch_before_construction():
    from mini_swe_runner import create_environment
    from tools.outbound_execution import OutboundExecutionIsolationError

    config = {
        "_outbound_policy": SimpleNamespace(backend="docker"),
        "host_cwd": None,
        "local_persistent": False,
    }
    with (
        patch("tools.terminal_tool._get_env_config", return_value=config),
        patch("tools.terminal_tool._LocalEnvironment") as canonical_local,
        patch("tools.environments.local.LocalEnvironment") as direct_local,
    ):
        with pytest.raises(
            OutboundExecutionIsolationError, match="isolated mode requires the Docker backend"
        ):
            create_environment(env_type="local")

    canonical_local.assert_not_called()
    direct_local.assert_not_called()


def test_create_environment_preserves_supported_docker_options():
    from mini_swe_runner import create_environment

    policy = object()
    config = {"_outbound_policy": policy, "host_cwd": None}
    projected = {"container_cpu": 1, "docker_network": True}
    expected = {
        "container_cpu": 2.5,
        "docker_network": False,
        "container_memory": 2048,
        "container_disk": 4096,
        "container_persistent": False,
        "docker_volumes": ["named-volume:/workspace"],
        "docker_forward_env": ["LANG"],
        "docker_env": {"MODE": "test"},
        "docker_mount_cwd_to_workspace": False,
        "docker_run_as_host_user": False,
        "docker_extra_args": ["--read-only"],
        "docker_persist_across_processes": False,
        "docker_orphan_reaper": False,
    }

    with (
        patch("tools.terminal_tool._get_env_config", return_value=config),
        patch("tools.terminal_tool._project_container_config", return_value=projected),
        patch("tools.terminal_tool._create_environment") as canonical_factory,
    ):
        create_environment(
            env_type="docker",
            cpu=2.5,
            memory=2048,
            disk=4096,
            persistent_filesystem=False,
            volumes=["named-volume:/workspace"],
            forward_env=["LANG"],
            env={"MODE": "test"},
            network=False,
            auto_mount_cwd=False,
            run_as_host_user=False,
            extra_args=["--read-only"],
            persist_across_processes=False,
            orphan_reaper=False,
        )

    assert canonical_factory.call_args.kwargs["container_config"] == expected
    assert canonical_factory.call_args.kwargs["outbound_policy"] is policy


def test_create_environment_preserves_supported_modal_options():
    from mini_swe_runner import create_environment

    policy = object()
    config = {"_outbound_policy": policy, "host_cwd": None}
    projected = {"container_cpu": 1, "container_persistent": True}

    with (
        patch("tools.terminal_tool._get_env_config", return_value=config),
        patch("tools.terminal_tool._project_container_config", return_value=projected),
        patch("tools.terminal_tool._create_environment") as canonical_factory,
    ):
        create_environment(
            env_type="modal",
            persistent_filesystem=False,
            modal_sandbox_kwargs={"cpu": 3, "memory": 3072, "ephemeral_disk": 8192},
        )

    assert canonical_factory.call_args.kwargs["container_config"] == {
        "container_cpu": 3,
        "container_memory": 3072,
        "container_disk": 8192,
        "container_persistent": False,
    }
    assert canonical_factory.call_args.kwargs["outbound_policy"] is policy


def test_run_task_kimi_omits_temperature():
    """Kimi models should NOT have client-side temperature overrides.

    The Kimi gateway selects the correct temperature server-side.
    """
    with patch("openai.OpenAI") as mock_openai:
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=[]))]
        )
        mock_openai.return_value = client

        from mini_swe_runner import MiniSWERunner

        runner = MiniSWERunner(
            model="kimi-for-coding",
            base_url="https://api.kimi.com/coding/v1",
            api_key="test-key",
            env_type="local",
            max_iterations=1,
        )
        runner._create_env = MagicMock()
        runner._cleanup_env = MagicMock()

        result = runner.run_task("2+2")

    assert result["completed"] is True
    assert "temperature" not in client.chat.completions.create.call_args.kwargs


def test_run_task_public_moonshot_kimi_k2_5_omits_temperature():
    """kimi-k2.5 on the public Moonshot API should not get a forced temperature."""
    with patch("openai.OpenAI") as mock_openai:
        client = MagicMock()
        client.base_url = "https://api.moonshot.ai/v1"
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=[]))]
        )
        mock_openai.return_value = client

        from mini_swe_runner import MiniSWERunner

        runner = MiniSWERunner(
            model="kimi-k2.5",
            base_url="https://api.moonshot.ai/v1",
            api_key="test-key",
            env_type="local",
            max_iterations=1,
        )
        runner._create_env = MagicMock()
        runner._cleanup_env = MagicMock()

        result = runner.run_task("2+2")

    assert result["completed"] is True
    assert "temperature" not in client.chat.completions.create.call_args.kwargs
