"""Helper functions for multi-model serving tests.

Consolidates pod-exec V2 protocol helpers and utility functions
used across E2E, negative, NFR, and upgrade test modules.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from typing import Any

import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import ResourceNotFoundError
from kubernetes.dynamic.resource import ResourceField
from ocp_resources.config_map import ConfigMap
from ocp_resources.inference_service import InferenceService
from ocp_resources.node import Node
from ocp_resources.pod import Pod

from tests.model_serving.model_runtime.mlserver.constant import LOCALHOST_URL
from tests.model_serving.model_runtime.mlserver.multi_model.constant import (
    FLEET_CAPACITY_MARGIN,
    FLEET_POLL_INTERVAL_SEC,
    FLEET_RATIO,
    FLEET_READY_TIMEOUT_SEC,
    FLEET_SIDECAR_CPU_OVERHEAD_M,
    FLEET_SIDECAR_MEM_OVERHEAD_MIB,
    FLEET_SINGLE_MAX,
    FLEET_SINGLE_MIN,
)
from tests.model_serving.model_runtime.mlserver.utils import exec_curl_in_pod
from utilities.constants import Containers, Ports
from utilities.infra import get_pods_by_isvc_label

LOGGER = structlog.get_logger(name=__name__)

# Container name constant shared across multi-model tests; aliased to the
# suite-wide definition so log reads and execs resolve the same container.
KSERVE_CONTAINER: str = Containers.KSERVE_CONTAINER_NAME

# Sustained-running window used to distinguish a serving container from a
# doomed startup that runs briefly before exiting. Expressed in seconds so
# the sample count scales with the caller-supplied poll interval.
SUSTAINED_RUNNING_SEC: int = 30

# Static-profile environment defaults recorded per RHAI-49122
STATIC_PROFILE_ENV_VARS: list[str] = [
    "CHECK_REPOSITORY_POPULATED",
    "MLSERVER_STRICT_READINESS",
    "MLSERVER_EMPTY_REGISTRY_READINESS",
    "MLSERVER_LOAD_MODELS_AT_STARTUP",
    "MLSERVER_MODELS_DIR",
    "MLSERVER_PARALLEL_WORKERS",
]


def load_baseline_from_configmap(
    client: DynamicClient,
    namespace: str,
    cm_name: str = "upgrade-test-baseline",
) -> dict[str, Any]:
    """Load the pre-upgrade baselines saved in a namespace's ConfigMap.

    Args:
        client: Kubernetes client with admin privileges.
        namespace: Namespace where pre-upgrade saved the ConfigMap.
        cm_name: Name of the baseline ConfigMap.

    Returns:
        The saved baselines, keyed by name.

    Raises:
        AssertionError: If the ConfigMap or its baseline data is missing.
    """
    cm = ConfigMap(client=client, name=cm_name, namespace=namespace)
    if not cm.exists:
        raise AssertionError(
            f"Baseline ConfigMap '{cm_name}' not found in namespace '{namespace}'. "
            "Ensure pre-upgrade tests ran successfully."
        )
    raw = (cm.instance.data or {}).get("baseline")
    if not raw:
        raise AssertionError(f"Baseline ConfigMap '{cm_name}' has no 'baseline' key in data.")
    return json.loads(raw)


def record_pod_image(pod: Pod) -> dict[str, str]:
    """Extract container image reference (repository, tag, digest) from a pod.

    Satisfies RHAI-49122 image traceability requirement.

    Args:
        pod: Running Kubernetes pod.

    Returns:
        Dictionary with repository, tag, digest, and full image string.
    """
    containers = pod.instance.spec.get("containers", [])
    if not containers:
        return {"image": "", "repository": "", "tag": "", "digest": ""}

    image: str = containers[0].get("image", "")
    repository = image
    tag = ""
    digest = ""

    if "@" in image:
        repository, digest = image.rsplit("@", 1)
    if ":" in repository:
        repository, tag = repository.rsplit(":", 1)

    # Also capture imageID from status for the digest that was actually pulled
    container_statuses = pod.instance.status.get("containerStatuses", [])
    if container_statuses:
        image_id = container_statuses[0].get("imageID", "")
        if "@" in image_id and not digest:
            digest = image_id.rsplit("@", 1)[1]

    return {"image": image, "repository": repository, "tag": tag, "digest": digest}


def record_static_profile_env(pod: Pod) -> dict[str, str | None]:
    """Record static-profile environment variable defaults from a deployed pod.

    Args:
        pod: Running Kubernetes pod.

    Returns:
        Dictionary mapping env var names to their values (None if unset).
    """
    env_values: dict[str, str | None] = {}
    containers = pod.instance.spec.get("containers", [])
    if not containers:
        return env_values

    env_list = containers[0].get("env", [])
    env_map = {e.get("name"): e.get("value") for e in env_list}
    for var_name in STATIC_PROFILE_ENV_VARS:
        env_values[var_name] = env_map.get(var_name)

    return env_values


def json_safe(value: Any) -> Any:
    """Recursively convert Kubernetes API field objects to plain JSON-serializable built-ins.

    ``kubernetes.dynamic`` returns ``ResourceField`` objects for status fields.
    They are not dicts and the structlog JSON file-renderer cannot serialize
    them: its fallback handler calls ``obj.__structlog__()``, which
    ResourceField resolves to None through its permissive ``__getattr__``
    (raising TypeError and dropping the log line). Console output is
    unaffected; wrapping keeps the JSON log file intact.

    Args:
        value: Any value; ResourceField is converted via its recursive
            ``to_dict()``, containers are converted recursively, and unknown
            types fall back to ``str``.

    Returns:
        A JSON-serializable copy of the value.
    """
    if isinstance(value, ResourceField):
        return json_safe(value=value.to_dict())
    if isinstance(value, dict):
        return {key: json_safe(value=item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(value=item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def get_fleet_sizes(
    admin_client: DynamicClient,
    nodes: list[Node],
    single_resources: dict[str, dict[str, str]],
    multi_resources: dict[str, dict[str, str]],
    resource_profile: str,
) -> tuple[int, int]:
    """Plan deployable (single, multi) fleet sizes from measured free capacity.

    Free capacity is node allocatable minus the summed requests of unique
    active (Running/Pending) pods, measured with a single cluster-wide LIST
    via the wrapper's ``raw=True`` mode (no per-pod API calls). Each fleet's
    scheduling footprint uses its own request plus the kube-rbac-proxy sidecar
    overhead. Fails loudly (never skips) when the measured capacity cannot
    host the minimum fleet.

    Args:
        admin_client: Kubernetes dynamic client.
        nodes: Cluster nodes (the session-scoped ``nodes`` fixture).
        single_resources: Requests/limits for one single-model fleet ISVC.
        multi_resources: Requests/limits for one multi-model fleet ISVC.
        resource_profile: Active profile name, recorded with the capacity plan.

    Returns:
        Tuple of (single_model_count, multi_model_count).
    """
    # Fleet pods carry no tolerations: capacity planning only sees nodes they
    # can actually use — cordoned or tainted (NoSchedule/NoExecute) nodes are
    # excluded, together with the pods already placed on them.
    usable_node_names: set[str] = set()
    total_cpu_millicores = 0
    total_memory_mib = 0
    for node in nodes:
        spec = node.instance.spec or {}
        taints = spec.get("taints", []) or []
        if spec.get("unschedulable", False) or any(
            taint.get("effect") in ("NoSchedule", "NoExecute") for taint in taints
        ):
            continue
        usable_node_names.add(node.name)
        allocatable = node.instance.status.allocatable or {}
        total_cpu_millicores += parse_cpu_millicores(value=allocatable.get("cpu", "0"))
        total_memory_mib += parse_memory_mib(value=allocatable.get("memory", "0"))

    used_cpu_millicores = 0
    used_memory_mib = 0
    active_pods = 0
    seen_uids: set[str] = set()
    for pod in Pod.get(client=admin_client, raw=True):
        if pod.metadata is None or pod.status is None or pod.spec is None:
            continue
        uid = pod.metadata.uid or pod.metadata.name
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        if pod.status.phase not in ("Running", "Pending"):
            continue
        # Unscheduled Pending pods have no nodeName yet and will consume usable
        # capacity once placed; pods on excluded nodes consume none of it.
        pod_node = pod.spec.nodeName
        if pod_node is not None and pod_node not in usable_node_names:
            continue
        for container in pod.spec.containers or []:
            requests = (container.resources.requests if container.resources is not None else None) or {}
            used_cpu_millicores += parse_cpu_millicores(value=requests.get("cpu", "0"))
            used_memory_mib += parse_memory_mib(value=requests.get("memory", "0"))
        active_pods += 1

    free_cpu_millicores = int((total_cpu_millicores - used_cpu_millicores) * FLEET_CAPACITY_MARGIN)
    free_memory_mib = int((total_memory_mib - used_memory_mib) * FLEET_CAPACITY_MARGIN)
    single_cpu = parse_cpu_millicores(value=single_resources["requests"]["cpu"]) + FLEET_SIDECAR_CPU_OVERHEAD_M
    single_mem = parse_memory_mib(value=single_resources["requests"]["memory"]) + FLEET_SIDECAR_MEM_OVERHEAD_MIB
    multi_cpu = parse_cpu_millicores(value=multi_resources["requests"]["cpu"]) + FLEET_SIDECAR_CPU_OVERHEAD_M
    multi_mem = parse_memory_mib(value=multi_resources["requests"]["memory"]) + FLEET_SIDECAR_MEM_OVERHEAD_MIB

    # Ratio-first allocation: preserve the AC-18 single:multi comparison shape
    # (FLEET_RATIO:1) at whatever scale free capacity allows, instead of
    # maximizing single-model ISVCs and letting the multi side collapse. The
    # floor-division bound makes the pair fit by construction; multi is
    # derived from the achieved single count so the shape stays proportional
    # down to the minimum fleet.
    single_count = min(
        FLEET_SINGLE_MAX,
        (free_cpu_millicores * FLEET_RATIO) // (FLEET_RATIO * single_cpu + multi_cpu),
        (free_memory_mib * FLEET_RATIO) // (FLEET_RATIO * single_mem + multi_mem),
    )
    multi_count = max(1, min(FLEET_SINGLE_MAX // FLEET_RATIO, single_count // FLEET_RATIO))
    # Safety shrink (defensive; the bound above fits by construction).
    while (
        single_count * single_cpu + multi_count * multi_cpu > free_cpu_millicores
        or single_count * single_mem + multi_count * multi_mem > free_memory_mib
    ) and single_count > FLEET_SINGLE_MIN:
        single_count -= 1
        multi_count = max(1, min(FLEET_SINGLE_MAX // FLEET_RATIO, single_count // FLEET_RATIO))

    if single_count < FLEET_SINGLE_MIN:
        pytest.fail(
            f"Cluster cannot host the minimum TC-NFR-002 fleet at the "
            f"'{resource_profile}' profile: {FLEET_SINGLE_MIN} single-model "
            f"({single_cpu}m CPU / {single_mem}Mi incl. sidecar) + 1 multi-model "
            f"({multi_cpu}m / {multi_mem}Mi) ISVCs, but measured free capacity is "
            f"{free_cpu_millicores}m CPU / {free_memory_mib}Mi "
            f"(allocatable {total_cpu_millicores}m / {total_memory_mib}Mi, "
            f"{active_pods} active pods request {used_cpu_millicores}m / {used_memory_mib}Mi, "
            f"margin {FLEET_CAPACITY_MARGIN:.0%}). Use a larger cluster, or set "
            f"FLEET_RESOURCE_PROFILE=compact for measured-need sizing."
        )
    LOGGER.info(
        "Fleet capacity plan",
        resource_profile=resource_profile,
        nodes=len(nodes),
        active_pods=active_pods,
        allocatable_cpu_millicores=total_cpu_millicores,
        used_cpu_millicores=used_cpu_millicores,
        free_cpu_millicores=free_cpu_millicores,
        planning_margin=FLEET_CAPACITY_MARGIN,
        single_footprint_cpu_millicores=single_cpu,
        multi_footprint_cpu_millicores=multi_cpu,
        deployable_isvcs=single_count + multi_count,
        single_model_count=single_count,
        multi_model_count=multi_count,
        achieved_ratio=f"{single_count}:{multi_count}",
    )
    return single_count, multi_count


def _isvc_ready(isvc: InferenceService) -> bool:
    """Return True when the ISVC Ready condition is True."""
    conditions = (isvc.instance.get("status", {}) or {}).get("conditions", []) or []
    ready = next((condition for condition in conditions if condition.get("type") == "Ready"), None)
    return bool(ready and ready.get("status") == "True")


def _capture_fleet_state(admin_client: DynamicClient, isvcs: list[InferenceService]) -> list[dict[str, Any]]:
    """Capture per-ISVC readiness state for failure reporting."""
    states: list[dict[str, Any]] = []
    for isvc in isvcs:
        conditions = (isvc.instance.get("status", {}) or {}).get("conditions", []) or []
        ready = next((condition for condition in conditions if condition.get("type") == "Ready"), None)
        entry: dict[str, Any] = {
            "isvc": isvc.name,
            "ready": ready.get("status") if ready else None,
            "reason": ready.get("reason") if ready else None,
            "pods": [],
        }
        try:
            pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc)
        except ResourceNotFoundError:
            pods = []
        for pod in pods:
            pod_state: dict[str, Any] = {
                "pod": pod.name,
                "phase": pod.instance.status.get("phase"),
                "containers": [],
            }
            for container_status in pod.instance.status.get("containerStatuses", []) or []:
                waiting = (container_status.get("state", {}) or {}).get("waiting", {}) or {}
                pod_state["containers"].append({
                    "name": container_status.get("name"),
                    "waiting_reason": waiting.get("reason"),
                    "waiting_message": str(waiting.get("message", ""))[:200],
                })
            entry["pods"].append(pod_state)
        states.append(entry)
    return states


def wait_for_fleet_ready(
    admin_client: DynamicClient,
    namespace: str,
    label_selector: str,
    planned_count: int,
) -> None:
    """Wait until every planned fleet ISVC reports Ready; fail loudly otherwise.

    All fleet ISVCs are created without per-ISVC waits and awaited as a batch
    through this helper. It fails fast when any predictor container enters
    CrashLoopBackOff, and on timeout it captures per-ISVC state (Ready
    condition, pod phases, container waiting reasons) and fails with the
    full summary — never a silent skip.

    Args:
        admin_client: Kubernetes dynamic client.
        namespace: Namespace holding the fleet.
        label_selector: Label selector matching the fleet ISVCs.
        planned_count: Number of ISVCs expected to be Ready.
    """
    deadline = time.monotonic() + FLEET_READY_TIMEOUT_SEC
    while time.monotonic() < deadline:
        isvcs = list(InferenceService.get(client=admin_client, namespace=namespace, label_selector=label_selector))
        not_ready = [isvc for isvc in isvcs if not _isvc_ready(isvc=isvc)]
        if len(isvcs) >= planned_count and not not_ready:
            return

        state = _capture_fleet_state(admin_client=admin_client, isvcs=not_ready)
        LOGGER.info(
            "Fleet readiness poll",
            ready=len(isvcs) - len(not_ready),
            planned=planned_count,
            not_ready=len(not_ready),
        )
        crash_loops = [
            entry
            for entry in state
            for pod in entry["pods"]
            for container in pod["containers"]
            if container["waiting_reason"] == "CrashLoopBackOff"
        ]
        if crash_loops:
            pytest.fail(f"Fleet has terminally failing ISVCs (CrashLoopBackOff): {json_safe(crash_loops)}")
        time.sleep(FLEET_POLL_INTERVAL_SEC)

    isvcs = list(InferenceService.get(client=admin_client, namespace=namespace, label_selector=label_selector))
    not_ready = [isvc for isvc in isvcs if not _isvc_ready(isvc=isvc)]
    state = _capture_fleet_state(admin_client=admin_client, isvcs=not_ready)
    pytest.fail(
        f"Fleet readiness timeout: {planned_count - len(not_ready)}/{planned_count} ISVCs Ready within "
        f"{FLEET_READY_TIMEOUT_SEC}s. Not-ready state: {json_safe(state)}"
    )


def get_isvc_pod(admin_client: DynamicClient, isvc: InferenceService) -> Pod:
    """Return the first pod for the given InferenceService."""
    pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc)
    if not pods:
        raise RuntimeError(f"No pods found for InferenceService {isvc.name}")
    return pods[0]


def wait_for_isvc_container(
    admin_client: DynamicClient,
    isvc: InferenceService,
    wait_timeout: int,
    sleep: int,
    container_name: str = KSERVE_CONTAINER,
) -> tuple[Pod | None, dict[str, Any]]:
    """Wait until a named container of the ISVC predictor pod settles.

    Samples the pod state until the container is running or until it
    settles into CrashLoopBackOff. Never raises on timeout; the last
    observed state is returned so callers can characterize degraded
    pods instead of crashing on the first failed exec. Pods that do not
    exist yet (TC-NEG-003 and TC-NEG-007 disable the fixture waits) are
    treated as an empty observation so the wait budget is used.

    The sustained-running window and the returned state track the pod
    identity and the container incarnation (restart count): a
    replacement pod or a container restart starts its own window, and a
    pod observed without the named container resets the state so it
    never describes a different pod than the one returned.

    Args:
        admin_client: Kubernetes dynamic client.
        isvc: InferenceService whose predictor pod is sampled.
        wait_timeout: Total wait budget in seconds.
        sleep: Poll interval in seconds.
        container_name: Container to observe.

    Returns:
        Tuple of (pod, state). ``pod`` is None when no pod was seen.
        ``state`` has keys running, ready, restart_count, waiting_reason,
        terminated_reason, container_observed and settled. ``settled`` is
        True only when the sustained running window completed or
        CrashLoopBackOff was observed; a running container at timeout has
        ``settled=False``, so callers can distinguish a settled serving
        state from an unsettled startup that ran out of budget.
    """
    state: dict[str, Any] = {
        "running": False,
        "ready": False,
        "restart_count": 0,
        "waiting_reason": None,
        "terminated_reason": None,
        "container_observed": False,
        "settled": False,
    }
    pod: Pod | None = None
    consecutive_running = 0
    # A doomed startup runs briefly before exiting, so require a sustained
    # running window before treating the container as serving. The sample
    # count is derived from the poll interval so the window holds for any
    # caller-supplied cadence.
    sustained_samples = max(2, math.ceil(SUSTAINED_RUNNING_SEC / sleep))
    last_pod_uid: str | None = None
    last_restart_count: int | None = None
    deadline = time.monotonic() + wait_timeout
    while time.monotonic() < deadline:
        try:
            pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc) or []
        except ResourceNotFoundError:
            # get_pods_by_isvc_label raises instead of returning an empty
            # list while the predictor pod has not been created yet.
            pods = []
        if pods:
            pod = pods[0]
            pod_uid = getattr(pod.instance.metadata, "uid", None)
            pod_replaced = last_pod_uid is not None and pod_uid != last_pod_uid
            last_pod_uid = pod_uid or last_pod_uid
            statuses = {status.get("name"): status for status in pod.instance.status.get("containerStatuses", [])}
            container_status = statuses.get(container_name)
            if container_status:
                container_state = container_status.get("state", {}) or {}
                waiting = container_state.get("waiting") or {}
                terminated = container_state.get("terminated") or {}
                running = bool(container_state.get("running"))
                restart_count = container_status.get("restartCount", 0)
                state = {
                    "running": running,
                    "ready": bool(container_status.get("ready")),
                    "restart_count": restart_count,
                    "waiting_reason": waiting.get("reason"),
                    "terminated_reason": None if running else terminated.get("reason"),
                    "container_observed": True,
                    "settled": False,
                }
                # A replacement pod or a container restart starts its own
                # window; the earlier streak did not come from this attempt.
                if pod_replaced or (last_restart_count is not None and restart_count != last_restart_count):
                    consecutive_running = 0
                last_restart_count = restart_count
                consecutive_running = consecutive_running + 1 if running else 0
                if consecutive_running >= sustained_samples or state["waiting_reason"] == "CrashLoopBackOff":
                    state["settled"] = True
                    break
            else:
                # The named container is not on this pod (new pod mid
                # creation, or a spec change): the previous state described
                # a different pod and must not leak to callers.
                state = {
                    "running": False,
                    "ready": False,
                    "restart_count": 0,
                    "waiting_reason": None,
                    "terminated_reason": None,
                    "container_observed": False,
                    "settled": False,
                }
                consecutive_running = 0
        else:
            # No pod observed (not created yet, or between pod replacements).
            # The counter must not carry a previous pod's running streak into
            # its replacement, or the sustained window can be satisfied early.
            consecutive_running = 0
        time.sleep(sleep)
    return pod, state


def exec_in_pod(pod: Pod, command: list[str]) -> str:
    """Execute a command in the pod's kserve container and return stdout.

    The raw-deployment predictor pod carries a kube-rbac-proxy sidecar, so
    the target container is pinned explicitly rather than relying on exec
    defaulting to the first container.
    """
    return pod.execute(command=command, container=KSERVE_CONTAINER)


def v2_infer(pod: Pod, model_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Send an in-pod V2 inference request and return the status and parsed body.

    Uses the shared ``exec_curl_in_pod`` helper (container-pinned, bounded by
    ``--max-time``). Raises RuntimeError when the HTTP status code cannot be
    parsed, so callers never confuse a transport failure with a server response.
    """
    http_code, body_str = exec_curl_in_pod(
        pod=pod,
        url=f"{LOCALHOST_URL}:{Ports.REST_PORT}/v2/models/{model_name}/infer",
        method="POST",
        data=json.dumps(payload),
    )
    try:
        body = json.loads(body_str) if body_str else {}
    except json.JSONDecodeError:
        body = {"raw": body_str}
    return {"http_code": http_code, "body": body}


def v2_health(pod: Pod, endpoint: str) -> int:
    """Query an in-pod V2 health endpoint and return the HTTP status code.

    Uses the shared ``exec_curl_in_pod`` helper. Raises RuntimeError when the
    HTTP status code cannot be parsed, so callers never confuse a transport
    failure with a real probe result.
    """
    http_code, _ = exec_curl_in_pod(pod=pod, url=f"{LOCALHOST_URL}:{Ports.REST_PORT}{endpoint}")
    return http_code


def v2_repository_index(pod: Pod) -> list[dict[str, Any]]:
    """Query the V2 repository index and return the model list.

    Raises RuntimeError when the HTTP status is not 200 or the response
    is not a JSON list, so callers never confuse an error response with
    a valid (possibly empty) repository.
    """
    http_code, body_str = exec_curl_in_pod(
        pod=pod,
        url=f"{LOCALHOST_URL}:{Ports.REST_PORT}/v2/repository/index",
        method="POST",
        data="{}",
    )
    if http_code != 200:
        raise RuntimeError(f"Repository index returned HTTP {http_code}: {body_str!r}")
    if not body_str:
        raise RuntimeError("Repository index returned HTTP 200 with empty body")
    try:
        parsed = json.loads(body_str)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Repository index returned invalid JSON: {body_str!r}") from exc
    if not isinstance(parsed, list):
        raise TypeError(f"Repository index returned {type(parsed).__name__}, expected list: {body_str!r}")
    for i, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise TypeError(f"Repository index entry {i} is {type(entry).__name__}, expected dict: {entry!r}")
    return parsed


# ---------------------------------------------------------------------------
# Helpers consolidated from test modules
# ---------------------------------------------------------------------------


def v2_infer_timed(pod: Pod, model_name: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Send a V2 inference request and return (result, server_latency_seconds).

    Uses curl's %{time_total} to measure server-side latency, excluding
    the Kubernetes exec session overhead.  ``--max-time 30`` bounds the
    in-pod curl so it completes before the Pod.execute timeout (60s),
    preventing ExecOnPodError from aborting the benchmark.  Curl timeouts
    emit HTTP code ``000`` which is returned as ``http_code=0``.
    """
    url = f"{LOCALHOST_URL}:{Ports.REST_PORT}/v2/models/{model_name}/infer"
    result = exec_in_pod(
        pod=pod,
        command=[
            "curl",
            "-s",
            "--max-time",
            "30",
            "-w",
            "\n%{time_total}\n%{http_code}",
            "-X",
            "POST",
            url,
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps(payload),
        ],
    )
    parts = result.strip().rsplit("\n", 2)
    if len(parts) == 3:
        body_str, time_total_str, http_code_str = parts
    elif len(parts) == 2:
        # Curl timeout: empty body stripped away, leaving only time + code
        body_str = ""
        time_total_str, http_code_str = parts
    else:
        raise RuntimeError(f"Unparseable curl output for timed infer: {result!r}")
    if not http_code_str.isdigit():
        raise RuntimeError(f"Unparseable HTTP status from timed infer: {result!r}")
    http_code = int(http_code_str)
    try:
        latency = float(time_total_str)
    except ValueError:
        raise RuntimeError(f"Unparseable time_total from timed infer: {time_total_str!r}")
    try:
        body = json.loads(body_str) if body_str else {}
    except json.JSONDecodeError:
        body = {"raw": body_str}
    return {"http_code": http_code, "body": body}, latency


def exec_curl_external(
    url: str,
    method: str = "POST",
    data: str | None = None,
) -> dict[str, Any]:
    """Execute a curl command from the test runner (external to cluster).

    Args:
        url: Target URL.
        method: HTTP method.
        data: Optional request body.

    Returns:
        Dictionary with http_code, returncode, and stderr.
    """
    curl_cmd: list[str] = [
        "curl",
        "-s",
        "-S",
        "-o",
        "/dev/null",
        "-w",
        "%{http_code}",
        "-X",
        method,
        "-H",
        "Content-Type: application/json",
        "--insecure",
        "--max-time",
        "10",
    ]
    if data:
        curl_cmd.extend(["-d", data])
    curl_cmd.append(url)

    try:
        result = subprocess.run(
            curl_cmd,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        code_str = result.stdout.strip()
        http_code = int(code_str) if code_str.isdigit() else 0
        return {
            "http_code": http_code,
            "returncode": result.returncode,
            "stderr": result.stderr.strip(),
        }
    except (subprocess.TimeoutExpired, ValueError) as exc:
        LOGGER.error("External curl failed", error=str(exc))
        return {"http_code": 0, "returncode": -1, "stderr": str(exc)}


def parse_cpu_millicores(value: str) -> int:
    """Convert a Kubernetes CPU string to integer millicores."""
    if value.endswith("m"):
        return int(value[:-1])
    return int(float(value) * 1000)


def parse_memory_mib(value: str) -> int:
    """Convert a Kubernetes memory string to integer MiB."""
    if value.endswith("Gi"):
        return int(float(value[:-2]) * 1024)
    if value.endswith("Mi"):
        return int(float(value[:-2]))
    if value.endswith("Ki"):
        return int(float(value[:-2]) / 1024)
    return int(int(value) / (1024 * 1024))


def collect_fleet_resource_requests(
    admin_client: DynamicClient,
    fleet: list[InferenceService],
) -> dict[str, Any]:
    """Collect aggregate resource requests for a fleet of ISVCs.

    Uses ``get_pods_by_isvc_label`` per ISVC instead of a label selector,
    because KServe raw-mode overwrites the ``app`` label on predictor pods.
    """
    metrics: dict[str, Any] = {
        "pod_count": 0,
        "total_cpu_millicores": 0,
        "total_memory_mib": 0,
    }
    for isvc in fleet:
        pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc)
        metrics["pod_count"] += len(pods)
        for pod in pods:
            containers = pod.instance.spec.get("containers", [])
            for container in containers:
                requests = container.get("resources", {}).get("requests", {})
                cpu_str = requests.get("cpu", "0")
                mem_str = requests.get("memory", "0")
                metrics["total_cpu_millicores"] += parse_cpu_millicores(cpu_str)
                metrics["total_memory_mib"] += parse_memory_mib(mem_str)
    return metrics


def collect_pod_resource_requests(
    admin_client: DynamicClient,
    namespace: str,
    label_selector: str,
) -> dict[str, Any]:
    """Collect CPU and memory resource requests for pods matching a label.

    Args:
        admin_client: Kubernetes dynamic client.
        namespace: Namespace to query.
        label_selector: Label selector string.

    Returns:
        Dictionary with per-pod resources and aggregate totals.
    """
    pods = list(
        Pod.get(
            client=admin_client,
            namespace=namespace,
            label_selector=label_selector,
        )
    )
    metrics: dict[str, Any] = {
        "pod_count": len(pods),
        "total_cpu_millicores": 0,
        "total_memory_mib": 0,
    }
    for pod in pods:
        containers = pod.instance.spec.get("containers", [])
        for container in containers:
            requests = container.get("resources", {}).get("requests", {})
            cpu_str = requests.get("cpu", "0")
            mem_str = requests.get("memory", "0")
            metrics["total_cpu_millicores"] += parse_cpu_millicores(cpu_str)
            metrics["total_memory_mib"] += parse_memory_mib(mem_str)
    return metrics
