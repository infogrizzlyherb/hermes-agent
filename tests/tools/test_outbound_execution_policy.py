"""Behavior contracts for the outbound execution isolation primitive."""

from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError, fields, replace

import pytest


PINNED_IMAGE = "registry.example/hermes@sha256:" + ("a" * 64)
POLICY_ENV_NAMES = (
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
)


@pytest.fixture(autouse=True)
def clear_policy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in POLICY_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def isolated_config(**terminal_overrides):
    terminal = {
        "backend": "docker",
        "docker_network": False,
        "docker_image": PINNED_IMAGE,
        "docker_extra_args": [],
        "docker_volumes": [],
        "docker_mount_cwd_to_workspace": False,
        "container_persistent": False,
        "docker_run_as_host_user": False,
        "docker_persist_across_processes": False,
        "docker_forward_env": [],
        "docker_env": {},
        "docker_orphan_reaper": False,
    }
    terminal.update(terminal_overrides)
    return {
        "security": {"outbound_execution": {"mode": "isolated"}},
        "terminal": terminal,
    }


def load_policy(monkeypatch: pytest.MonkeyPatch, config=None):
    from tools import outbound_execution

    monkeypatch.setattr(
        outbound_execution,
        "_load_config",
        lambda: isolated_config() if config is None else config,
    )
    monkeypatch.setattr(outbound_execution, "_active_profile", lambda: "test-profile")
    return outbound_execution.require_isolated_environment()


def valid_receipt_values(policy):
    from tools import outbound_execution

    return {
        "policy": policy,
        "container_id": "container-123",
        "generation": 1,
        "image_digest": policy.image_digest,
        "network_mode": "none",
        "labels": {
            outbound_execution.POLICY_LABEL: policy.policy_digest,
            outbound_execution.IMAGE_LABEL: policy.image_digest,
            outbound_execution.PROFILE_LABEL: policy.profile,
            outbound_execution.GENERATION_LABEL: "1",
        },
    }


def direct_receipt(policy, **overrides):
    from tools import outbound_execution

    values = {
        "mode": policy.mode,
        "policy_digest": policy.policy_digest,
        "backend": policy.backend,
        "image_digest": policy.image_digest,
        "container_id": "container-123",
        "generation": 1,
        "network_mode": policy.network_mode,
        "profile": policy.profile,
        "attested_at": outbound_execution.time.time(),
    }
    values.update(overrides)
    return outbound_execution.OutboundExecutionReceipt(**values)


class IdentityMixin:
    """Test backend exposing the narrow identity protocol without dict authority."""

    def snapshot_outbound_isolation_identity(self):
        from tools import outbound_execution

        return outbound_execution.OutboundExecutionIdentity(
            container_id=getattr(self, "_container_id", None),
            generation=getattr(self, "_container_generation", 1),
        )


def test_default_config_keeps_outbound_execution_unrestricted():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["security"]["outbound_execution"] == {"mode": "unrestricted"}


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"security": {}},
        {"security": {"outbound_execution": None}},
    ],
)
def test_missing_policy_is_backward_compatible(monkeypatch, config):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", lambda: config)

    assert outbound_execution.require_isolated_environment() is None


@pytest.mark.parametrize(
    "drifted_config",
    [
        {},
        {"security": {}},
        {"security": {"outbound_execution": {"mode": "unrestricted"}}},
    ],
)
def test_bound_policy_digest_rejects_unrestricted_or_missing_policy(
    monkeypatch, drifted_config
):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)
    monkeypatch.setattr(outbound_execution, "_load_config", lambda: drifted_config)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_isolated_environment(
            expected_policy_digest=policy.policy_digest
        )

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "active policy digest differs from the bound process receipt"
    )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ([], "config.yaml did not load as a mapping"),
        ({"security": []}, "security config must be a mapping"),
        ({"security": {"outbound_execution": []}}, "security.outbound_execution must be a mapping"),
        ({"security": {"outbound_execution": {"mode": None}}}, "mode must be unrestricted or isolated"),
        ({"security": {"outbound_execution": {"mode": "ISOLATED"}}}, "mode must be unrestricted or isolated"),
        ({"security": {"outbound_execution": {"mode": "isolated "}}}, "mode must be unrestricted or isolated"),
        ({"security": {"outbound_execution": {"mode": "strict"}}}, "mode must be unrestricted or isolated"),
    ],
)
def test_malformed_policy_never_aliases_into_isolated_mode(monkeypatch, config, message):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", lambda: config)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError, match=message):
        outbound_execution.require_isolated_environment()


@pytest.mark.parametrize("mode", [None, False, 0, 1.5, [], {}, ()])
def test_non_string_policy_mode_fails_with_stable_isolation_error(monkeypatch, mode):
    from tools import outbound_execution

    monkeypatch.setattr(
        outbound_execution,
        "_load_config",
        lambda: {"security": {"outbound_execution": {"mode": mode}}},
    )

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_isolated_environment()

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "security.outbound_execution.mode must be unrestricted or isolated"
    )


def test_isolated_policy_is_command_independent_immutable_and_content_free(monkeypatch):
    policy = load_policy(monkeypatch)

    assert policy.backend == "docker"
    assert policy.image_digest == "sha256:" + ("a" * 64)
    assert policy.network_mode == "none"
    assert policy.profile == "test-profile"
    assert len(policy.policy_digest) == 64
    assert {field.name for field in fields(policy)}.isdisjoint({"command", "code", "prompt", "approval", "force"})
    assert set(inspect.signature(__import__("tools.outbound_execution", fromlist=["require_isolated_environment"]).require_isolated_environment).parameters) == {"expected_policy_digest"}
    with pytest.raises(FrozenInstanceError):
        policy.backend = "local"


@pytest.mark.parametrize("backend", [None, "", "local", "ssh", "singularity", "modal", "daytona", "unknown", "Docker"])
def test_isolated_policy_rejects_every_unattested_backend(monkeypatch, backend):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", lambda: isolated_config(backend=backend))

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError, match="isolated mode requires the Docker backend"):
        outbound_execution.require_isolated_environment()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"docker_network": True}, "docker_network must be false"),
        ({"docker_network": "false"}, "literal false"),
        ({"docker_network": 0}, "docker_network must be false"),
        ({"docker_network": None}, "docker_network must be false"),
        ({"docker_image": None}, "pinned by sha256 digest"),
        ({"docker_image": "python:3.11"}, "name@sha256"),
        ({"docker_image": "python@sha256:abc"}, "name@sha256"),
        ({"docker_image": "python@sha256:" + ("A" * 64)}, "name@sha256"),
        ({"docker_extra_args": "--read-only"}, "list of strings"),
        ({"docker_extra_args": [1]}, "list of strings"),
        ({"docker_volumes": "/safe:/safe"}, "list of strings"),
        ({"docker_volumes": [1]}, "list of strings"),
        ({"docker_volumes": ["/safe:/safe"]}, "host mounts"),
        ({"docker_mount_cwd_to_workspace": True}, "host mounts"),
        ({"docker_mount_cwd_to_workspace": 0}, "must be false"),
        ({"container_persistent": True}, "host mounts"),
        ({"container_persistent": 0}, "must be false"),
        ({"docker_persist_across_processes": True}, "cross-process persistence"),
        ({"docker_persist_across_processes": None}, "cross-process persistence"),
        ({"docker_persist_across_processes": 0}, "cross-process persistence"),
        ({"docker_run_as_host_user": True}, "must be false"),
        ({"docker_run_as_host_user": "false"}, "must be a boolean"),
        ({"docker_forward_env": ["TOKEN"]}, "must be empty"),
        ({"docker_forward_env": "TOKEN"}, "list of strings"),
        ({"docker_env": {"TOKEN": "secret"}}, "must be empty"),
        ({"docker_env": []}, "string mapping"),
        ({"docker_orphan_reaper": True}, "must be false"),
        ({"docker_orphan_reaper": 0}, "must be false"),
        ({"fallback_backend": "local"}, "fallback is forbidden"),
        ({"fallback_backend": 0}, "fallback is forbidden"),
    ],
)
def test_isolated_policy_rejects_missing_malformed_or_weakened_config(monkeypatch, overrides, message):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", lambda: isolated_config(**overrides))

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError, match=message):
        outbound_execution.require_isolated_environment()


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--network", "none"],
        ["--network=none"],
        ["--net=bridge"],
        ["--privileged"],
        ["--cap-add=NET_ADMIN"],
        ["--device", "/dev/net/tun"],
        ["--pid=host"],
        ["--ipc", "host"],
        ["--uts=host"],
        ["--userns=host"],
        ["--cgroupns=host"],
        ["--security-opt=no-new-privileges"],
        ["-v"],
        ["--volume=/safe:/safe"],
        ["--mount", "type=bind,src=/safe,dst=/safe"],
        ["-v", "/var/run/docker.sock:/var/run/docker.sock"],
        ["--mount", "type=bind,src=/run/podman/podman.sock,dst=/sock"],
        ["-v", "/run/containerd/containerd.sock:/tmp/runtime"],
        ["-v", "//./pipe/docker_engine:/tmp/runtime"],
        ["-v", "/tmp/ssh-agent.sock:/tmp/agent.sock"],
        ["-v", "/tmp/custom.sock:/tmp/custom.sock"],
        ["--read-only"],
        ["--env-file=/tmp/secrets"],
        ["--entrypoint=/bin/sh"],
        ["--label=hermes-outbound-policy=forged"],
        ["-e", "TOKEN=secret"],
    ],
)
def test_isolated_policy_rejects_collision_capable_docker_args(monkeypatch, extra_args):
    from tools import outbound_execution

    monkeypatch.setattr(
        outbound_execution,
        "_load_config",
        lambda: isolated_config(docker_extra_args=extra_args),
    )

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError, match="docker_extra_args"):
        outbound_execution.require_isolated_environment()


@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [
        ("TERMINAL_ENV", "local"),
        ("TERMINAL_DOCKER_IMAGE", "other@sha256:" + ("b" * 64)),
        ("TERMINAL_DOCKER_NETWORK", "true"),
        ("TERMINAL_DOCKER_NETWORK", "not-a-bool"),
        ("TERMINAL_DOCKER_EXTRA_ARGS", '["--read-only"]'),
        ("TERMINAL_DOCKER_EXTRA_ARGS", "not-json"),
        ("TERMINAL_DOCKER_VOLUMES", '["/safe:/safe"]'),
        ("TERMINAL_DOCKER_VOLUMES", "not-json"),
        ("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true"),
        ("TERMINAL_CONTAINER_PERSISTENT", "true"),
        ("TERMINAL_DOCKER_RUN_AS_HOST_USER", "true"),
        ("TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES", "true"),
        ("TERMINAL_DOCKER_FORWARD_ENV", '["TOKEN"]'),
        ("TERMINAL_DOCKER_ENV", '{"TOKEN":"secret"}'),
        ("TERMINAL_DOCKER_ORPHAN_REAPER", "true"),
    ],
)
def test_config_is_authoritative_over_environment(monkeypatch, env_name, env_value):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", isolated_config)
    monkeypatch.setenv(env_name, env_value)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError, match="disagrees with config.yaml"):
        outbound_execution.require_isolated_environment()


@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [
        ("TERMINAL_ENV", " Docker "),
        ("TERMINAL_DOCKER_IMAGE", PINNED_IMAGE),
        ("TERMINAL_DOCKER_NETWORK", "false"),
        ("TERMINAL_DOCKER_NETWORK", "0"),
        ("TERMINAL_DOCKER_NETWORK", "no"),
        ("TERMINAL_DOCKER_EXTRA_ARGS", "[]"),
        ("TERMINAL_DOCKER_VOLUMES", "[]"),
        ("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "false"),
        ("TERMINAL_CONTAINER_PERSISTENT", "no"),
        ("TERMINAL_DOCKER_RUN_AS_HOST_USER", "no"),
        ("TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES", "0"),
        ("TERMINAL_DOCKER_FORWARD_ENV", "[]"),
        ("TERMINAL_DOCKER_ENV", "{}"),
        ("TERMINAL_DOCKER_ORPHAN_REAPER", "false"),
    ],
)
def test_equivalent_environment_aliases_do_not_create_false_drift(monkeypatch, env_name, env_value):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", isolated_config)
    monkeypatch.setenv(env_name, env_value)

    assert outbound_execution.require_isolated_environment() is not None


def test_policy_digest_is_canonical_deterministic_and_drift_sensitive(monkeypatch):
    from tools import outbound_execution

    first = load_policy(monkeypatch)
    second = load_policy(monkeypatch)
    changed = load_policy(
        monkeypatch,
        isolated_config(docker_image="other@sha256:" + ("b" * 64)),
    )

    assert first.policy_digest == second.policy_digest
    assert first.policy_digest != changed.policy_digest
    with pytest.raises(
        outbound_execution.OutboundExecutionIsolationError,
        match="active policy digest differs from the bound process receipt",
    ):
        outbound_execution.require_isolated_environment(expected_policy_digest="0" * 64)


def test_receipt_is_immutable_content_free_and_policy_bound(monkeypatch):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)
    receipt = outbound_execution.OutboundExecutionReceipt.create(**valid_receipt_values(policy))

    assert receipt.policy_digest == policy.policy_digest
    assert receipt.container_id == "container-123"
    assert receipt.generation == 1
    assert {field.name for field in fields(receipt)}.isdisjoint({"command", "code", "prompt", "approval", "force"})
    with pytest.raises(FrozenInstanceError):
        receipt.container_id = "changed"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"container_id": ""}, "container ID"),
        ({"container_id": None}, "container ID"),
        ({"generation": False}, "generation"),
        ({"generation": 0}, "generation"),
        ({"generation": -1}, "generation"),
        ({"generation": 1.5}, "generation"),
        ({"image_digest": "sha256:" + ("b" * 64)}, "image digest"),
        ({"network_mode": "bridge"}, "NetworkMode=bridge"),
        ({"network_mode": ""}, "NetworkMode=missing"),
        ({"labels": None}, "labels must be a mapping"),
        ({"labels": {}}, "policy-digest label"),
        ({"labels": {"hermes-outbound-policy": "wrong", "hermes-outbound-image": "sha256:" + ("a" * 64)}}, "policy-digest label"),
    ],
)
def test_receipt_rejects_malformed_or_drifted_inspect_data(monkeypatch, changes, message):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)
    values = valid_receipt_values(policy)
    values.update(changes)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError, match=message):
        outbound_execution.OutboundExecutionReceipt.create(**values)


def test_require_receipt_is_noop_when_unrestricted(monkeypatch):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", lambda: {})

    assert outbound_execution.require_receipt(object()) is None


def test_require_receipt_demands_fresh_typed_backend_attestation(monkeypatch):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class Environment(IdentityMixin):
        def __init__(self):
            self.calls = 0
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            self.calls += 1
            assert received_policy == policy
            return outbound_execution.OutboundExecutionReceipt.create(**valid_receipt_values(policy))

    environment = Environment()
    receipt = outbound_execution.require_receipt(environment, expected_policy_digest=policy.policy_digest)

    assert receipt.policy_digest == policy.policy_digest
    assert environment.calls == 1


@pytest.mark.parametrize("current_container_id", [None, "", "   ", 123])
def test_require_receipt_rejects_missing_or_malformed_backend_container_id(
    monkeypatch, current_container_id
):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class Environment(IdentityMixin):
        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return direct_receipt(policy)

    environment = Environment()
    if current_container_id is not None:
        environment._container_id = current_container_id

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(environment)

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


def test_require_receipt_rejects_forged_container_id_not_owned_by_backend(
    monkeypatch,
):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "current-container"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return direct_receipt(policy, container_id="forged-container")

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


def test_require_receipt_rejects_container_swap_during_attestation(monkeypatch):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "old-container"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            self._container_id = "new-container"
            return direct_receipt(policy, container_id="new-container")

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


def test_require_receipt_rejects_old_new_old_aba_via_generation(monkeypatch):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "old-container"
            self._container_generation = 1

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            self._container_id = "new-container"
            self._container_generation += 1
            self._container_id = "old-container"
            self._container_generation += 1
            return direct_receipt(policy, container_id="old-container", generation=1)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError):
        outbound_execution.require_receipt(Environment())


def test_require_receipt_never_inspects_environment_dict(monkeypatch):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class HostileDict(dict):
        def get(self, *args, **kwargs):
            raise AssertionError("environment.__dict__ must not be authority")

    class Environment:
        def snapshot_outbound_isolation_identity(self):
            return outbound_execution.OutboundExecutionIdentity("container-123", 1)

        def attest_outbound_isolation(self, received_policy):
            return direct_receipt(received_policy)

    environment = Environment()
    object.__setattr__(environment, "__dict__", HostileDict(environment.__dict__))

    assert outbound_execution.require_receipt(environment).generation == 1


def test_require_receipt_rejects_missing_snapshot_api(monkeypatch):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)

    class Environment:
        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return direct_receipt(policy)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


@pytest.mark.parametrize(
    ("field_name", "forged_value"),
    [
        ("mode", "unrestricted"),
        ("policy_digest", "0" * 64),
        ("backend", "local"),
        ("image_digest", "sha256:" + ("b" * 64)),
        ("container_id", ""),
        ("container_id", "   "),
        ("container_id", None),
        ("container_id", 123),
        ("generation", False),
        ("generation", 0),
        ("generation", 2),
        ("network_mode", "bridge"),
        ("profile", "other-profile"),
    ],
)
def test_require_receipt_rejects_direct_constructor_field_forgeries(
    monkeypatch, field_name, forged_value
):
    from tools import outbound_execution

    policy = load_policy(monkeypatch)
    forged = replace(direct_receipt(policy), **{field_name: forged_value})

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return forged

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


def test_require_receipt_rejects_receipt_bound_to_prior_policy(monkeypatch):
    from tools import outbound_execution

    prior_policy = load_policy(monkeypatch)
    prior_receipt = direct_receipt(prior_policy)
    current_config = isolated_config(
        docker_image="other@sha256:" + ("b" * 64)
    )
    monkeypatch.setattr(outbound_execution, "_load_config", lambda: current_config)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy.policy_digest != prior_policy.policy_digest
            return prior_receipt

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


@pytest.mark.parametrize(
    "attested_at",
    [None, False, "1000.0", float("nan"), float("inf"), float("-inf")],
)
def test_require_receipt_rejects_malformed_attestation_time(
    monkeypatch, attested_at
):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution.time, "time", lambda: 1000.0)
    policy = load_policy(monkeypatch)
    forged = direct_receipt(policy, attested_at=attested_at)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return forged

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


@pytest.mark.parametrize("attested_at", [994.999, 1000.001])
def test_require_receipt_rejects_stale_or_future_attestation(
    monkeypatch, attested_at
):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution.time, "time", lambda: 1000.0)
    policy = load_policy(monkeypatch)
    forged = direct_receipt(policy, attested_at=attested_at)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return forged

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


def test_require_receipt_rejects_replayed_attestation_after_freshness_window(
    monkeypatch,
):
    from tools import outbound_execution

    clock = [1000.0]
    monkeypatch.setattr(outbound_execution.time, "time", lambda: clock[0])
    policy = load_policy(monkeypatch)
    receipt = direct_receipt(policy)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return receipt

    assert outbound_execution.require_receipt(Environment()) is receipt

    clock[0] = 1005.001
    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_receipt(Environment())

    assert str(exc.value) == (
        "Outbound execution isolation refused: "
        "backend returned an invalid outbound isolation receipt"
    )


@pytest.mark.parametrize("attested_at", [995.0, 1000.0])
def test_require_receipt_accepts_attestation_freshness_boundaries(
    monkeypatch, attested_at
):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution.time, "time", lambda: 1000.0)
    policy = load_policy(monkeypatch)
    receipt = direct_receipt(policy, attested_at=attested_at)

    class Environment(IdentityMixin):
        def __init__(self):
            self._container_id = "container-123"

        def attest_outbound_isolation(self, received_policy):
            assert received_policy == policy
            return receipt

    assert outbound_execution.require_receipt(Environment()) is receipt


@pytest.mark.parametrize("environment", [object(), type("BadEnvironment", (), {"attest_outbound_isolation": lambda self, policy: None})()])
def test_require_receipt_rejects_missing_or_invalid_attestation(monkeypatch, environment):
    from tools import outbound_execution

    load_policy(monkeypatch)

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError):
        outbound_execution.require_receipt(environment)


def test_receipt_validation_cannot_be_bypassed_by_force_or_approval_keywords():
    from tools import outbound_execution

    assert set(inspect.signature(outbound_execution.require_receipt).parameters) == {
        "environment",
        "expected_policy_digest",
    }
    assert "force" not in inspect.signature(outbound_execution.OutboundExecutionReceipt.create).parameters
    assert "approved" not in inspect.signature(outbound_execution.OutboundExecutionReceipt.create).parameters


def test_error_text_is_stable_and_contains_no_execution_content(monkeypatch):
    from tools import outbound_execution

    monkeypatch.setattr(outbound_execution, "_load_config", lambda: isolated_config(backend="local"))

    with pytest.raises(outbound_execution.OutboundExecutionIsolationError) as exc:
        outbound_execution.require_isolated_environment()

    assert str(exc.value) == (
        "Outbound execution isolation refused: isolated mode requires the Docker backend"
    )
    assert "command" not in str(exc.value).lower()
    assert "code" not in str(exc.value).lower()
