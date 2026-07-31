"""Fail-closed policy and receipts for arbitrary outbound execution.

The policy is deliberately command-independent: encoded or dynamically generated
shell, Python, or Node content is governed by the execution environment rather
than lexical classification. In isolated mode the trusted computing base is the
host and Docker daemon; only a live Docker attestation can authorize execution.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

POLICY_LABEL = "hermes-outbound-policy"
IMAGE_LABEL = "hermes-outbound-image"
PROFILE_LABEL = "hermes-profile"
GENERATION_LABEL = "hermes-outbound-generation"

_IMAGE_RE = re.compile(r"^.+@(?P<digest>sha256:[0-9a-f]{64})$")
_FORBIDDEN_FLAGS = {
    "--network",
    "--net",
    "--privileged",
    "--cap-add",
    "--device",
    "--pid",
    "--ipc",
    "--uts",
    "--userns",
    "--cgroupns",
    "--security-opt",
}
_MOUNT_FLAGS = {"-v", "--volume", "--mount"}
_SOCKET_MARKERS = (
    ".sock",
    "docker.sock",
    "docker_engine",
    "podman.sock",
    "containerd.sock",
    "ssh_auth_sock",
    "ssh-agent",
)
_RECEIPT_MAX_AGE_SECONDS = 5.0


class OutboundExecutionIsolationError(RuntimeError):
    """The configured or live execution boundary cannot prove isolation."""


def _load_config() -> dict[str, Any]:
    from hermes_cli.config import load_config_readonly

    return load_config_readonly()


def _active_profile() -> str:
    try:
        from hermes_cli.profiles import get_active_profile_name

        return get_active_profile_name() or "default"
    except Exception:
        return "default"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _fail(message: str) -> None:
    raise OutboundExecutionIsolationError(
        f"Outbound execution isolation refused: {message}"
    )


def _mode(config: Mapping[str, Any]) -> str:
    security = config.get("security", {})
    if not isinstance(security, Mapping):
        _fail("security config must be a mapping")
    outbound = security.get("outbound_execution", {})
    if outbound is None:
        outbound = {}
    if not isinstance(outbound, Mapping):
        _fail("security.outbound_execution must be a mapping")
    mode = outbound.get("mode", "unrestricted")
    if not isinstance(mode, str) or mode not in {"unrestricted", "isolated"}:
        _fail("security.outbound_execution.mode must be unrestricted or isolated")
    return mode


def _parse_env_json(name: str, environment: Mapping[str, str]) -> Any:
    try:
        return json.loads(environment[name])
    except (TypeError, ValueError):
        _fail(f"{name} is malformed and disagrees with config.yaml")


def _parse_env_bool(name: str, environment: Mapping[str, str]) -> bool:
    raw = environment[name].strip().lower()
    if raw in {"true", "1", "yes"}:
        return True
    if raw in {"false", "0", "no"}:
        return False
    _fail(f"{name} is malformed and disagrees with config.yaml")


def _reject_env_drift(
    terminal: Mapping[str, Any], environment: Mapping[str, str]
) -> None:
    comparisons = (
        ("TERMINAL_ENV", "backend", lambda raw: raw.strip().lower()),
        ("TERMINAL_DOCKER_IMAGE", "docker_image", str),
        (
            "TERMINAL_DOCKER_NETWORK",
            "docker_network",
            lambda _raw: _parse_env_bool("TERMINAL_DOCKER_NETWORK", environment),
        ),
        (
            "TERMINAL_DOCKER_EXTRA_ARGS",
            "docker_extra_args",
            lambda _raw: _parse_env_json("TERMINAL_DOCKER_EXTRA_ARGS", environment),
        ),
        (
            "TERMINAL_DOCKER_VOLUMES",
            "docker_volumes",
            lambda _raw: _parse_env_json("TERMINAL_DOCKER_VOLUMES", environment),
        ),
        (
            "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE",
            "docker_mount_cwd_to_workspace",
            lambda _raw: _parse_env_bool(
                "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", environment
            ),
        ),
        (
            "TERMINAL_CONTAINER_PERSISTENT",
            "container_persistent",
            lambda _raw: _parse_env_bool("TERMINAL_CONTAINER_PERSISTENT", environment),
        ),
        (
            "TERMINAL_DOCKER_RUN_AS_HOST_USER",
            "docker_run_as_host_user",
            lambda _raw: _parse_env_bool("TERMINAL_DOCKER_RUN_AS_HOST_USER", environment),
        ),
        (
            "TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES",
            "docker_persist_across_processes",
            lambda _raw: _parse_env_bool(
                "TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES", environment
            ),
        ),
        (
            "TERMINAL_DOCKER_FORWARD_ENV",
            "docker_forward_env",
            lambda _raw: _parse_env_json("TERMINAL_DOCKER_FORWARD_ENV", environment),
        ),
        (
            "TERMINAL_DOCKER_ENV",
            "docker_env",
            lambda _raw: _parse_env_json("TERMINAL_DOCKER_ENV", environment),
        ),
        (
            "TERMINAL_DOCKER_ORPHAN_REAPER",
            "docker_orphan_reaper",
            lambda _raw: _parse_env_bool("TERMINAL_DOCKER_ORPHAN_REAPER", environment),
        ),
    )
    for env_name, key, parser in comparisons:
        if env_name not in environment:
            continue
        actual = parser(environment[env_name])
        if actual != terminal.get(key):
            _fail(f"{env_name} disagrees with config.yaml terminal.{key}")


def _mount_is_socket(value: str) -> bool:
    lowered = value.lower()
    return any(marker in lowered for marker in _SOCKET_MARKERS)


def _reject_forbidden_extra_args(extra_args: Any) -> tuple[str, ...]:
    if not isinstance(extra_args, list) or not all(
        isinstance(item, str) for item in extra_args
    ):
        _fail("terminal.docker_extra_args must be a list of strings")
    args = tuple(extra_args)
    for index, arg in enumerate(args):
        flag = arg.split("=", 1)[0]
        if flag in _FORBIDDEN_FLAGS:
            _fail(
                "terminal.docker_extra_args contains forbidden isolation "
                f"override {flag}"
            )
        if flag not in _MOUNT_FLAGS:
            continue
        value = (
            arg.split("=", 1)[1]
            if "=" in arg
            else (args[index + 1] if index + 1 < len(args) else "")
        )
        if not value:
            _fail(f"terminal.docker_extra_args has incomplete mount flag {flag}")
        if _mount_is_socket(value):
            _fail("terminal.docker_extra_args may not mount Unix or runtime sockets")
        _fail("terminal.docker_extra_args may not add host mounts")
    if args:
        _fail("terminal.docker_extra_args must be empty in isolated mode")
    return args


def _reject_socket_volumes(volumes: Any) -> tuple[str, ...]:
    if not isinstance(volumes, list) or not all(
        isinstance(item, str) for item in volumes
    ):
        _fail("terminal.docker_volumes must be a list of strings")
    if any(_mount_is_socket(item) for item in volumes):
        _fail("terminal.docker_volumes may not mount Unix or runtime sockets")
    if volumes:
        _fail("terminal.docker_volumes may not add host mounts")
    return tuple(volumes)


@dataclass(frozen=True)
class OutboundExecutionPolicy:
    mode: str
    policy_digest: str
    backend: str
    image_ref: str
    image_digest: str
    network_mode: str
    profile: str
    docker_extra_args: tuple[str, ...]
    docker_volumes: tuple[str, ...]
    docker_persist_across_processes: bool
    docker_mount_cwd_to_workspace: bool = False
    container_persistent: bool = False
    docker_forward_env: tuple[str, ...] = ()
    docker_env: tuple[tuple[str, str], ...] = ()
    docker_run_as_host_user: bool = False
    docker_orphan_reaper: bool = False


@dataclass(frozen=True)
class OutboundExecutionIdentity:
    """Narrow backend-owned identity snapshot; never command-use authority."""

    container_id: str
    generation: int


@dataclass(frozen=True)
class OutboundExecutionReceipt:
    """Immutable, content-free proof of one live container attestation."""

    mode: str
    policy_digest: str
    backend: str
    image_digest: str
    container_id: str
    generation: int
    network_mode: str
    profile: str
    attested_at: float

    @classmethod
    def create(
        cls,
        *,
        policy: OutboundExecutionPolicy,
        container_id: str,
        generation: int,
        image_digest: str,
        network_mode: str,
        labels: Mapping[str, str],
    ) -> OutboundExecutionReceipt:
        if not isinstance(container_id, str) or not container_id.strip():
            _fail("Docker inspect did not return a container ID")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
            _fail("Docker inspect did not return a positive integer generation")
        if network_mode != "none":
            _fail(
                "Docker inspect reported "
                f"NetworkMode={network_mode or 'missing'}, expected none"
            )
        if image_digest != policy.image_digest:
            _fail("Docker inspect image digest does not match the pinned policy image")
        if not isinstance(labels, Mapping):
            _fail("Docker inspect labels must be a mapping")
        if labels.get(POLICY_LABEL) != policy.policy_digest:
            _fail("Docker inspect policy-digest label is missing or mismatched")
        if labels.get(IMAGE_LABEL) != policy.image_digest:
            _fail("Docker inspect image-digest label is missing or mismatched")
        if labels.get(PROFILE_LABEL) != policy.profile:
            _fail("Docker inspect profile label is missing or mismatched")
        if labels.get(GENERATION_LABEL) != str(generation):
            _fail("Docker inspect generation label is missing or mismatched")
        return cls(
            mode=policy.mode,
            policy_digest=policy.policy_digest,
            backend=policy.backend,
            image_digest=policy.image_digest,
            container_id=container_id,
            generation=generation,
            network_mode=network_mode,
            profile=policy.profile,
            attested_at=time.time(),
        )


def resolve_outbound_execution_policy(
    backend: str | None,
    *,
    config: Mapping[str, Any] | None = None,
    environment: Mapping[str, str] | None = None,
    expected_policy_digest: str | None = None,
) -> OutboundExecutionPolicy | None:
    """Resolve one config snapshot into the policy for *backend*.

    ``None`` is returned only for unrestricted mode. Isolated mode is valid
    only for Docker selected by both config and the concrete execution path.
    The supplied snapshot is never reloaded.
    """

    if config is None:
        config = _load_config()
    if environment is None:
        environment = os.environ
    if not isinstance(config, Mapping):
        _fail("config.yaml did not load as a mapping")
    mode = _mode(config)
    if mode == "unrestricted":
        if expected_policy_digest is not None:
            _fail("active policy digest differs from the bound process receipt")
        return None

    terminal = config.get("terminal")
    if not isinstance(terminal, Mapping):
        _fail("isolated mode requires a terminal mapping")
    _reject_env_drift(terminal, environment)

    configured_backend = terminal.get("backend")
    if configured_backend != "docker" or backend != "docker":
        _fail("isolated mode requires the Docker backend")
    docker_network = terminal.get("docker_network")
    if docker_network is not False:
        if isinstance(docker_network, str):
            _fail("terminal.docker_network must be literal false, not a string")
        _fail("terminal.docker_network must be false")
    fallback = terminal.get("fallback_backend")
    if fallback is not None and fallback != "" and fallback is not False:
        _fail("terminal fallback is forbidden in isolated mode")

    image_ref = terminal.get("docker_image")
    if not isinstance(image_ref, str):
        _fail("terminal.docker_image must be pinned by sha256 digest")
    image_match = _IMAGE_RE.fullmatch(image_ref)
    if image_match is None:
        _fail("terminal.docker_image must use name@sha256:<64 lowercase hex>")
    image_digest = image_match.group("digest")

    extra_args = _reject_forbidden_extra_args(terminal.get("docker_extra_args", []))
    volumes = _reject_socket_volumes(terminal.get("docker_volumes", []))
    mount_cwd = terminal.get("docker_mount_cwd_to_workspace", False)
    if mount_cwd is not False:
        _fail("terminal.docker_mount_cwd_to_workspace must be false (no host mounts)")
    persistent = terminal.get("container_persistent", False)
    if persistent is not False:
        _fail("terminal.container_persistent must be false (no host mounts)")
    persist_across_processes = terminal.get("docker_persist_across_processes")
    if persist_across_processes is not False:
        _fail(
            "terminal.docker_persist_across_processes must be false "
            "(no cross-process persistence)"
        )
    run_as_host_user = terminal.get("docker_run_as_host_user", False)
    if not isinstance(run_as_host_user, bool):
        _fail("terminal.docker_run_as_host_user must be a boolean")
    if run_as_host_user is not False:
        _fail("terminal.docker_run_as_host_user must be false in isolated mode")

    forward_env = terminal.get("docker_forward_env", [])
    if not isinstance(forward_env, list) or not all(
        isinstance(item, str) for item in forward_env
    ):
        _fail("terminal.docker_forward_env must be a list of strings")
    if forward_env:
        _fail("terminal.docker_forward_env must be empty in isolated mode")
    docker_env = terminal.get("docker_env", {})
    if not isinstance(docker_env, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in docker_env.items()
    ):
        _fail("terminal.docker_env must be a string mapping")
    if docker_env:
        _fail("terminal.docker_env must be empty in isolated mode")
    orphan_reaper = terminal.get("docker_orphan_reaper")
    if orphan_reaper is not False:
        _fail("terminal.docker_orphan_reaper must be false in isolated mode")

    profile = _active_profile()
    canonical = {
        "schema": 2,
        "mode": mode,
        "backend": configured_backend,
        "image_digest": image_digest,
        "network_mode": "none",
        "profile": profile,
        "docker_extra_args": list(extra_args),
        "docker_volumes": list(volumes),
        "docker_mount_cwd_to_workspace": mount_cwd,
        "container_persistent": persistent,
        "docker_persist_across_processes": persist_across_processes,
        "docker_run_as_host_user": run_as_host_user,
        "docker_forward_env": list(forward_env),
        "docker_env": dict(sorted(docker_env.items())),
        "docker_orphan_reaper": orphan_reaper,
    }
    digest = hashlib.sha256(_canonical_json(canonical).encode("utf-8")).hexdigest()
    if expected_policy_digest is not None and expected_policy_digest != digest:
        _fail("active policy digest differs from the bound process receipt")
    return OutboundExecutionPolicy(
        mode=mode,
        policy_digest=digest,
        backend=configured_backend,
        image_ref=image_ref,
        image_digest=image_digest,
        network_mode="none",
        profile=profile,
        docker_extra_args=extra_args,
        docker_volumes=volumes,
        docker_persist_across_processes=persist_across_processes,
        docker_mount_cwd_to_workspace=mount_cwd,
        container_persistent=persistent,
        docker_forward_env=tuple(forward_env),
        docker_env=tuple(sorted(docker_env.items())),
        docker_run_as_host_user=run_as_host_user,
        docker_orphan_reaper=orphan_reaper,
    )


def require_isolated_environment(
    *,
    expected_policy_digest: str | None = None,
) -> OutboundExecutionPolicy | None:
    """Return the current Docker isolation policy, or ``None`` unrestricted."""

    return resolve_outbound_execution_policy(
        "docker",
        expected_policy_digest=expected_policy_digest,
    )


def validate_environment_policy_binding(
    backend: str | None,
    bound_policy: Any,
) -> OutboundExecutionPolicy | None:
    """Fail closed unless the live config exactly matches the backend binding."""

    policy = resolve_outbound_execution_policy(backend)
    if policy is None:
        if bound_policy is not None:
            _fail("active policy digest differs from the bound process receipt")
        return None
    if type(bound_policy) is not OutboundExecutionPolicy or bound_policy != policy:
        _fail("active isolated policy is not bound to this execution environment")
    return policy


def authorize_environment_execution(environment: Any, backend: str | None) -> None:
    """Authorize a cached/duck-typed environment before a non-execute spawn."""

    authorize = getattr(environment, "authorize_outbound_execution", None)
    if callable(authorize):
        authorize()
        return
    validate_environment_policy_binding(
        backend,
        getattr(environment, "_outbound_policy", None),
    )


def require_receipt(
    environment: Any,
    *,
    expected_policy_digest: str | None = None,
) -> OutboundExecutionReceipt | None:
    """Validate a fresh narrow backend snapshot and attestation.

    This helper does not authorize later command use.  Only the Docker backend
    can hold its own identity lock continuously through attestation and exec.
    """

    policy = require_isolated_environment(
        expected_policy_digest=expected_policy_digest
    )
    if policy is None:
        return None
    attest = getattr(environment, "attest_outbound_isolation", None)
    snapshot = getattr(environment, "snapshot_outbound_isolation_identity", None)
    if not callable(attest) or not callable(snapshot):
        _fail("backend returned an invalid outbound isolation receipt")
    before = snapshot()
    receipt = attest(policy)
    after = snapshot()
    if (
        not isinstance(before, OutboundExecutionIdentity)
        or not isinstance(after, OutboundExecutionIdentity)
        or not isinstance(receipt, OutboundExecutionReceipt)
    ):
        _fail("backend returned an invalid outbound isolation receipt")
    for identity in (before, after):
        if (
            not isinstance(identity.container_id, str)
            or not identity.container_id.strip()
            or isinstance(identity.generation, bool)
            or not isinstance(identity.generation, int)
            or identity.generation <= 0
        ):
            _fail("backend returned an invalid outbound isolation receipt")
    if (
        receipt.mode != "isolated"
        or receipt.mode != policy.mode
        or receipt.policy_digest != policy.policy_digest
        or receipt.backend != "docker"
        or receipt.backend != policy.backend
        or receipt.image_digest != policy.image_digest
        or receipt.network_mode != "none"
        or receipt.network_mode != policy.network_mode
        or receipt.profile != policy.profile
        or not isinstance(receipt.container_id, str)
        or not receipt.container_id.strip()
        or isinstance(receipt.generation, bool)
        or not isinstance(receipt.generation, int)
        or receipt.generation <= 0
        or before != after
        or receipt.container_id != before.container_id
        or receipt.generation != before.generation
    ):
        _fail("backend returned an invalid outbound isolation receipt")
    attested_at = receipt.attested_at
    if (
        isinstance(attested_at, bool)
        or not isinstance(attested_at, (int, float))
        or (isinstance(attested_at, float) and not math.isfinite(attested_at))
    ):
        _fail("backend returned an invalid outbound isolation receipt")
    now = time.time()
    if attested_at > now or now - attested_at > _RECEIPT_MAX_AGE_SECONDS:
        _fail("backend returned an invalid outbound isolation receipt")
    return receipt
