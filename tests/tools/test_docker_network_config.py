"""Regression tests for the Docker terminal network toggle.

Ported from NanoClaw PR #2713's opt-in egress lockdown idea. Hermes already
has DockerEnvironment(network=False), but the terminal config path did not
expose it, so operators could not request networkless Docker execution from
config.yaml.
"""

import json
import logging
import subprocess

import pytest

import tools.terminal_tool as terminal_tool
from tools.environments import docker as docker_env
from tools.outbound_execution import (
    GENERATION_LABEL,
    IMAGE_LABEL,
    POLICY_LABEL,
    PROFILE_LABEL,
    OutboundExecutionIsolationError,
    OutboundExecutionPolicy,
)


def test_terminal_env_config_reads_docker_network_toggle(monkeypatch):
    monkeypatch.setenv("TERMINAL_DOCKER_NETWORK", "false")

    config = terminal_tool._get_env_config()

    assert config["docker_network"] is False



def _reuse_guard_harness(monkeypatch, *, existing_mode: str, network: bool):
    """Drive DockerEnvironment through the cross-process reuse path with a
    fake existing container whose NetworkMode is *existing_mode*.

    Returns the list of docker commands issued.
    """
    commands = []

    def fake_run(cmd, *args, **kwargs):
        commands.append(cmd)

        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        if len(cmd) > 1 and cmd[1] == "ps":
            # Matches the egress-aware reuse probe: with egress off the
            # format string is ID\tState\tEgressLabel and docker renders a
            # missing label as "<no value>".
            Result.stdout = "existing-container-id\trunning\t<no value>\n"
        elif len(cmd) > 1 and cmd[1] == "inspect":
            Result.stdout = f"{existing_mode}\n"
        elif len(cmd) > 1 and cmd[1] == "run":
            Result.stdout = "fresh-container-id\n"
        return Result()

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", fake_run)
    monkeypatch.setattr(docker_env.DockerEnvironment, "_storage_opt_supported", lambda self: False)

    docker_env.DockerEnvironment(
        image="python:3.11",
        cwd="/workspace",
        timeout=60,
        task_id="reuse-guard-test",
        network=network,
        persist_across_processes=True,
    )
    return commands


def test_reuse_rejects_networked_container_when_lockdown_requested(monkeypatch):
    commands = _reuse_guard_harness(monkeypatch, existing_mode="bridge", network=False)

    assert any(cmd[1:3] == ["rm", "-f"] for cmd in commands), (
        "bridge-networked container must be removed when docker_network=false"
    )
    run_cmd = next(cmd for cmd in commands if len(cmd) > 2 and cmd[1:3] == ["run", "-d"])
    assert "--network=none" in run_cmd


def test_reuse_keeps_airgapped_container_when_lockdown_requested(monkeypatch):
    commands = _reuse_guard_harness(monkeypatch, existing_mode="none", network=False)

    assert not any(cmd[1] == "rm" for cmd in commands)
    assert not any(cmd[1] == "run" for cmd in commands), "matching container must be reused"


def test_reuse_skips_inspect_when_network_enabled(monkeypatch):
    commands = _reuse_guard_harness(monkeypatch, existing_mode="none", network=True)

    # Default-network config never churns containers, even air-gapped ones
    # (operators may have created them via docker_extra_args).
    assert not any(cmd[1] == "inspect" for cmd in commands)
    assert not any(cmd[1] == "rm" for cmd in commands)
    assert not any(cmd[1] == "run" for cmd in commands)


def _isolated_policy():
    image_digest = "sha256:" + ("a" * 64)
    return OutboundExecutionPolicy(
        mode="isolated",
        policy_digest="d" * 64,
        backend="docker",
        image_ref=f"registry.example/hermes@{image_digest}",
        image_digest=image_digest,
        network_mode="none",
        profile="default",
        docker_extra_args=(),
        docker_volumes=(),
        docker_persist_across_processes=False,
    )


def _isolated_inspect_payload(policy, *, binds=None, mounts=None):
    return [{
        "Id": "isolated-cid",
        "Image": "sha256:" + ("b" * 64),
        "State": {"Running": True},
        "HostConfig": {"NetworkMode": "none", "Binds": [] if binds is None else binds},
        "Mounts": ([
            {"Type": "tmpfs", "Source": "", "Destination": "/workspace"},
            {"Type": "tmpfs", "Source": "", "Destination": "/root"},
        ] if mounts is None else mounts),
        "Config": {
            "Image": policy.image_ref,
            "Labels": {
                POLICY_LABEL: policy.policy_digest,
                IMAGE_LABEL: policy.image_digest,
                PROFILE_LABEL: policy.profile,
                GENERATION_LABEL: "1",
            },
        },
    }]


def _isolated_run_harness(monkeypatch, *, inspect_payload=None):
    policy = _isolated_policy()
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(list(cmd))
        if cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, "null\n", "")
        if cmd[1:3] == ["run", "--rm"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1:3] == ["run", "-d"]:
            return subprocess.CompletedProcess(cmd, 0, "isolated-cid\n", "")
        if cmd[1] == "inspect" and "--format" not in cmd:
            payload = inspect_payload
            if callable(payload):
                payload = payload()
            if payload is None:
                payload = _isolated_inspect_payload(policy)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", fake_run)
    monkeypatch.setattr(
        docker_env,
        "require_isolated_environment",
        lambda *, expected_policy_digest=None: policy,
    )
    monkeypatch.setattr(docker_env, "_cgroup_limits_ok", None)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    monkeypatch.setattr(
        docker_env.DockerEnvironment, "_storage_opt_supported", lambda self: False
    )
    return policy, commands


def test_isolated_construction_airgaps_probes_and_container_before_image(monkeypatch):
    policy, commands = _isolated_run_harness(monkeypatch)

    env = docker_env.DockerEnvironment(
        image=policy.image_ref,
        cwd="/workspace",
        task_id="isolated",
        network=False,
        persist_across_processes=False,
        outbound_policy=policy,
    )

    image_runs = [cmd for cmd in commands if cmd[1] == "run"]
    assert image_runs
    for cmd in image_runs:
        assert cmd.index("--network=none") < cmd.index(policy.image_ref)
    probe = next(cmd for cmd in image_runs if cmd[1:3] == ["run", "--rm"])
    assert probe.index("--entrypoint") < probe.index(policy.image_ref)
    run_cmd = next(cmd for cmd in image_runs if cmd[1:3] == ["run", "-d"])
    assert "-v" not in run_cmd
    assert not any(arg == "-e" or "PROXY" in arg or "API_KEY" in arg for arg in run_cmd)
    assert f"{POLICY_LABEL}={policy.policy_digest}" in run_cmd
    assert f"{IMAGE_LABEL}={policy.image_digest}" in run_cmd
    assert f"{GENERATION_LABEL}=1" in run_cmd
    assert env.outbound_execution_receipt.generation == 1


def test_isolated_construction_never_discovers_automatic_host_mounts(
    monkeypatch, tmp_path, caplog,
):
    policy, commands = _isolated_run_harness(monkeypatch)
    credential = tmp_path / "credential.json"
    credential.write_text("secret", encoding="utf-8")
    skills = tmp_path / "skills"
    skills.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    calls = []

    def credential_mounts():
        calls.append("credential")
        return [{
            "host_path": str(credential),
            "container_path": "/root/.hermes/credential.json",
        }]

    def skills_mounts():
        calls.append("skills")
        return [{"host_path": str(skills), "container_path": "/root/.hermes/skills"}]

    def cache_mounts():
        calls.append("cache")
        return [{"host_path": str(cache), "container_path": "/root/.hermes/cache"}]

    monkeypatch.setattr(
        "tools.credential_files.get_credential_file_mounts", credential_mounts,
    )
    monkeypatch.setattr(
        "tools.credential_files.get_skills_directory_mount", skills_mounts,
    )
    monkeypatch.setattr(
        "tools.credential_files.get_cache_directory_mounts", cache_mounts,
    )

    with caplog.at_level(logging.INFO):
        docker_env.DockerEnvironment(
            image=policy.image_ref,
            cwd="/workspace",
            task_id="isolated-no-host-mount-discovery",
            network=False,
            persist_across_processes=False,
            outbound_policy=policy,
        )

    assert calls == []
    run_cmd = next(cmd for cmd in commands if cmd[1:3] == ["run", "-d"])
    assert not any(arg in {"-v", "--volume", "--mount"} for arg in run_cmd)
    assert [
        run_cmd[index + 1]
        for index, arg in enumerate(run_cmd[:-1])
        if arg == "--tmpfs"
    ]
    log_text = caplog.text
    assert str(credential) not in log_text
    assert str(skills) not in log_text
    assert str(cache) not in log_text


def test_isolated_construction_revalidates_policy_before_session_init(monkeypatch):
    policy, _commands = _isolated_run_harness(monkeypatch)
    events = []

    def _require_policy(*, expected_policy_digest=None):
        assert expected_policy_digest == policy.policy_digest
        events.append("policy")
        return policy

    monkeypatch.setattr(docker_env, "require_isolated_environment", _require_policy)
    monkeypatch.setattr(
        docker_env.DockerEnvironment,
        "init_session",
        lambda self: events.append("init"),
    )

    docker_env.DockerEnvironment(
        image=policy.image_ref,
        cwd="/workspace",
        task_id="isolated-policy-refresh",
        network=False,
        persist_across_processes=False,
        outbound_policy=policy,
    )

    assert events == ["policy", "init"]


@pytest.mark.parametrize("payload", ["malformed", [], [{}], [{"Id": "other"}]])
def test_isolated_attestation_rejects_malformed_inspect(monkeypatch, payload):
    policy, _commands = _isolated_run_harness(monkeypatch, inspect_payload=payload)

    with pytest.raises(OutboundExecutionIsolationError):
        docker_env.DockerEnvironment(
            image=policy.image_ref,
            cwd="/workspace",
            task_id="isolated-malformed",
            network=False,
            persist_across_processes=False,
            outbound_policy=policy,
        )


@pytest.mark.parametrize(
    ("binds", "mounts"),
    [
        (["/host/secret:/run/secret:ro"], []),
        ([], [{"Type": "bind", "Source": "/host/secret", "Destination": "/run/secret"}]),
    ],
)
def test_isolated_attestation_rejects_host_mounts_with_matching_labels(
    monkeypatch, binds, mounts,
):
    policy = _isolated_policy()
    payload = _isolated_inspect_payload(policy, binds=binds, mounts=mounts)
    policy, _commands = _isolated_run_harness(monkeypatch, inspect_payload=payload)

    with pytest.raises(OutboundExecutionIsolationError, match="mount"):
        docker_env.DockerEnvironment(
            image=policy.image_ref,
            cwd="/workspace",
            task_id="isolated-host-mount",
            network=False,
            persist_across_processes=False,
            outbound_policy=policy,
        )


@pytest.mark.parametrize(
    ("binds", "mounts"),
    [
        (None, []),
        ("", []),
        ([], None),
        ([], {}),
        ([], ["tmpfs"]),
        ([], [{"Type": "volume", "Source": "named", "Destination": "/workspace"}]),
        ([], [{"Type": "npipe", "Source": "pipe", "Destination": "/run/pipe"}]),
        ([], [{"Type": "tmpfs", "Source": "/host", "Destination": "/workspace"}]),
        ([], [{"Type": "tmpfs", "Source": "", "Destination": "workspace"}]),
    ],
)
def test_isolated_attestation_rejects_malformed_or_host_sourced_mount_state(
    monkeypatch, binds, mounts,
):
    policy = _isolated_policy()
    payload = _isolated_inspect_payload(policy, binds=binds, mounts=mounts)
    if binds is None:
        payload[0]["HostConfig"]["Binds"] = None
    if mounts is None:
        payload[0]["Mounts"] = None
    policy, _commands = _isolated_run_harness(monkeypatch, inspect_payload=payload)

    with pytest.raises(OutboundExecutionIsolationError, match="mount"):
        docker_env.DockerEnvironment(
            image=policy.image_ref,
            cwd="/workspace",
            task_id="isolated-malformed-mount-state",
            network=False,
            persist_across_processes=False,
            outbound_policy=policy,
        )


def test_isolated_attestation_rejects_duplicate_tmpfs_destination(monkeypatch):
    policy = _isolated_policy()
    duplicate_mounts = [
        {"Type": "tmpfs", "Source": "", "Destination": "/workspace"},
        {"Type": "tmpfs", "Source": "", "Destination": "/workspace"},
    ]
    payload = _isolated_inspect_payload(policy, mounts=duplicate_mounts)
    policy, _commands = _isolated_run_harness(monkeypatch, inspect_payload=payload)

    with pytest.raises(OutboundExecutionIsolationError, match="mount"):
        docker_env.DockerEnvironment(
            image=policy.image_ref,
            cwd="/workspace",
            task_id="isolated-duplicate-mount",
            network=False,
            persist_across_processes=False,
            outbound_policy=policy,
        )


def test_isolated_attestation_detects_mount_aba_without_changing_identity(monkeypatch):
    policy = _isolated_policy()
    valid = _isolated_inspect_payload(policy)
    host_bind = _isolated_inspect_payload(
        policy,
        mounts=[{
            "Type": "bind",
            "Source": "/host/secret",
            "Destination": "/run/secret",
        }],
    )
    payloads = [valid, host_bind, valid]
    policy, _commands = _isolated_run_harness(
        monkeypatch, inspect_payload=lambda: payloads.pop(0),
    )
    env = docker_env.DockerEnvironment(
        image=policy.image_ref,
        cwd="/workspace",
        task_id="isolated-mount-aba",
        network=False,
        persist_across_processes=False,
        outbound_policy=policy,
    )
    identity = env.snapshot_outbound_isolation_identity()

    with pytest.raises(OutboundExecutionIsolationError, match="mount"):
        env.attest_outbound_isolation(policy)
    recovered = env.attest_outbound_isolation(policy)

    assert env.snapshot_outbound_isolation_identity() == identity
    assert recovered.container_id == identity.container_id
    assert recovered.generation == identity.generation
    assert payloads == []


def test_isolated_recovery_rejects_new_container_when_mount_state_changes(monkeypatch):
    policy, _commands = _isolated_run_harness(monkeypatch)
    env = docker_env.DockerEnvironment(
        image=policy.image_ref,
        cwd="/workspace",
        task_id="isolated-recovery-mount-change",
        network=False,
        persist_across_processes=False,
        outbound_policy=policy,
    )
    init_calls = []
    removed = []
    env.init_session = lambda: init_calls.append("init")

    def recovery_run(cmd, **kwargs):
        if cmd[1:3] == ["run", "-d"]:
            return subprocess.CompletedProcess(cmd, 0, "recovered-cid\n", "")
        if cmd[1] == "inspect" and "--format" not in cmd:
            assert env._outbound_lock._is_owned()
            payload = _isolated_inspect_payload(
                policy,
                mounts=[{
                    "Type": "bind",
                    "Source": "/host/changed",
                    "Destination": "/workspace",
                }],
            )
            payload[0]["Id"] = "recovered-cid"
            payload[0]["Config"]["Labels"][GENERATION_LABEL] = "3"
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        if cmd[1:3] == ["rm", "-f"]:
            removed.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(docker_env.subprocess, "run", recovery_run)

    assert env._recreate_container() is False
    assert env.snapshot_outbound_isolation_identity() == docker_env.OutboundExecutionIdentity(
        container_id=None,
        generation=4,
    )
    assert removed == ["recovered-cid"]
    assert init_calls == []


def test_isolated_construction_rejects_reuse_mounts_env_and_persistence(monkeypatch):
    policy, _commands = _isolated_run_harness(monkeypatch)

    for overrides in (
        {"persist_across_processes": True},
        {"volumes": ["/host:/workspace"]},
        {"auto_mount_cwd": True, "host_cwd": "/host"},
        {"forward_env": ["TOKEN"]},
        {"env": {"TOKEN": "secret"}},
        {"run_as_host_user": True},
        {"extra_args": ["--read-only"]},
    ):
        with pytest.raises(OutboundExecutionIsolationError):
            docker_env.DockerEnvironment(
                image=policy.image_ref,
                cwd="/workspace",
                task_id="isolated-reject",
                network=False,
                outbound_policy=policy,
                **overrides,
            )
