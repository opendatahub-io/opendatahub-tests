import base64
import os
import re
import uuid
from typing import Any

import structlog
from kubernetes.client.exceptions import ApiException
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import NotFoundError, ResourceNotFoundError
from ocp_resources.cluster_operator import ClusterOperator
from ocp_resources.deployment import Deployment
from ocp_resources.inference_graph import InferenceGraph
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.pod import Pod
from ocp_resources.resource import Resource
from timeout_sampler import TimeoutExpiredError, TimeoutSampler, retry
from urllib3.exceptions import HTTPError

import utilities.infra
from utilities.constants import MODELMESH_SERVING, Annotations, KServeDeploymentType
from utilities.exceptions import ResourceValueMismatch, UnexpectedResourceCountError
from utilities.image_constants import SharedImages

# Constants for image validation
SHA256_DIGEST_PATTERN = r"@sha256:[a-f0-9]{64}$"

LOGGER = structlog.get_logger(name=__name__)

# ANSI stripping functionality
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[?!>]?[0-9;:]*[A-Za-z]|\][^\x07]*(?:\x07|\x1b\\)|[()][A-B0-2]|[=>NODMHc78])")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from a string."""
    return _ANSI_ESCAPE_RE.sub(repl="", string=text)


def get_s3_secret_dict(
    aws_access_key: str,
    aws_secret_access_key: str,
    aws_s3_bucket: str,
    aws_s3_endpoint: str,
    aws_s3_region: str | None = None,
    aws_default_region: str | None = None,
) -> dict[str, str]:
    """
    Returns a dictionary of s3 secret values

    Args:
        aws_access_key (str): AWS access key
        aws_secret_access_key (str): AWS secret key
        aws_s3_bucket (str): AWS S3 bucket
        aws_s3_endpoint (str): AWS S3 endpoint
        aws_s3_region (str): AWS S3 region
        aws_default_region (str): AWS default region

    Returns:
        dict[str, str]: A dictionary of s3 secret encoded values

    """
    region = aws_default_region or aws_s3_region or "us-east-1"
    return {
        "AWS_ACCESS_KEY_ID": b64_encoded_string(string_to_encode=aws_access_key),
        "AWS_SECRET_ACCESS_KEY": b64_encoded_string(string_to_encode=aws_secret_access_key),
        "AWS_S3_BUCKET": b64_encoded_string(string_to_encode=aws_s3_bucket),
        "AWS_S3_ENDPOINT": b64_encoded_string(string_to_encode=aws_s3_endpoint),
        "AWS_DEFAULT_REGION": b64_encoded_string(string_to_encode=region),
    }


def b64_encoded_string(string_to_encode: str) -> str:
    """Returns openshift compliant base64 encoding of a string

    encodes the input string to bytes-like, encodes the bytes-like to base 64,
    decodes the b64 to a string and returns it. This is needed for openshift
    resources expecting b64 encoded values in the yaml.

    Args:
        string_to_encode: The string to encode in base64

    Returns:
        A base64 encoded string that is compliant with openshift's yaml format
    """
    return base64.b64encode(string_to_encode.encode()).decode()


def namespace_fs_group(client: DynamicClient, namespace: str) -> int | None:
    """Return fsGroup from the namespace's effective OpenShift SCC group range."""
    ns = Namespace(client=client, name=namespace)
    if not ns.exists:
        return None
    annotations = ns.instance.metadata.annotations or {}
    group_range = annotations.get("openshift.io/sa.scc.supplemental-groups")
    if group_range is None:
        group_range = annotations.get("openshift.io/sa.scc.uid-range")
    if not group_range:
        return None
    first_block = group_range.split(",")[0]
    return int(first_block.split("/")[0].split("-")[0])


def download_model_data(
    client: DynamicClient,
    model_namespace: str,
    credentials_secret_name: str,
    model_pvc_name: str,
    bucket_name: str,
    aws_endpoint_url: str,
    aws_default_region: str,
    model_path: str,
    use_sub_path: bool = False,
    restricted_scc_init: bool = False,
    node_selector: dict[str, str] | None = None,
) -> str:
    """
    Downloads the model data from the bucket to the PVC

    Args:
        client (DynamicClient): Admin client
        model_namespace (str): Namespace of the model
        credentials_secret_name (str): Name of the Secret in model_namespace containing
            AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY
        model_pvc_name (str): Name of the PVC
        bucket_name (str): Name of the bucket
        aws_endpoint_url (str): AWS endpoint URL
        aws_default_region (str): AWS default region
        model_path (str): Path to the model
        use_sub_path (bool): Whether to use a sub path
        restricted_scc_init (bool): Use OpenShift restricted-SCC-safe init (no chmod,
            fsGroup from namespace, init container mounts full PVC when use_sub_path).
        node_selector (dict[str, str] | None): Optional nodeSelector for the download pod.

    Returns:
        str: Path to the model path

    """
    volume_mount = {"mountPath": "/mnt/models/", "name": model_pvc_name}
    if use_sub_path:
        volume_mount["subPath"] = model_path

    pvc_model_path = f"/mnt/models/{model_path}"
    if restricted_scc_init and use_sub_path:
        init_volume_mount: dict[str, str] = {"mountPath": "/mnt/models/", "name": model_pvc_name}
        init_command: list[str] = ["mkdir", "-p", pvc_model_path]
        init_container_args: list[str] = []
        download_destination = "/mnt/models/"
    elif restricted_scc_init:
        init_volume_mount = volume_mount
        init_command = ["mkdir", "-p", pvc_model_path]
        init_container_args = []
        download_destination = pvc_model_path
    else:
        init_volume_mount = volume_mount
        init_command = ["sh"]
        init_container_args = [
            "-c",
            'mkdir -p "$1" && chmod -R 777 "$1"',
            "init-container",
            pvc_model_path,
        ]
        download_destination = pvc_model_path

    restricted_security_context = {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
        "runAsNonRoot": True,
        "seccompProfile": {"type": "RuntimeDefault"},
    }

    init_container: dict[str, Any] = {
        "name": "init-container",
        "image": SharedImages.UBI_MINIMAL,
        "command": init_command,
        "args": init_container_args,
        "volumeMounts": [init_volume_mount],
    }
    downloader_container: dict[str, Any] = {
        "name": "model-downloader",
        "resources": {"requests": {"cpu": "2", "memory": "8Gi"}, "limits": {"cpu": "4", "memory": "16Gi"}},
        "image": utilities.infra.get_kserve_storage_initialize_image(client=client),
        "args": [
            f"s3://{bucket_name}/{model_path}/",
            download_destination,
        ],
        "env": [
            {
                "name": "AWS_ACCESS_KEY_ID",
                "valueFrom": {
                    "secretKeyRef": {"name": credentials_secret_name, "key": "AWS_ACCESS_KEY_ID"},
                },
            },
            {
                "name": "AWS_SECRET_ACCESS_KEY",
                "valueFrom": {
                    "secretKeyRef": {"name": credentials_secret_name, "key": "AWS_SECRET_ACCESS_KEY"},
                },
            },
            {"name": "S3_USE_HTTPS", "value": "1"},
            {"name": "AWS_ENDPOINT_URL", "value": aws_endpoint_url},
            {"name": "AWS_DEFAULT_REGION", "value": aws_default_region},
            {"name": "S3_VERIFY_SSL", "value": "false"},
            {"name": "awsAnonymousCredential", "value": "false"},
            {"name": "AWS_MAX_ATTEMPTS", "value": "10"},
            {"name": "AWS_RETRY_MODE", "value": "adaptive"},
        ],
        "volumeMounts": [volume_mount],
    }

    if restricted_scc_init:
        init_container["securityContext"] = restricted_security_context
        downloader_container["securityContext"] = restricted_security_context

    init_containers = [init_container]
    containers = [downloader_container]
    volumes = [{"name": model_pvc_name, "persistentVolumeClaim": {"claimName": model_pvc_name}}]

    pod_kwargs: dict[str, Any] = {
        "client": client,
        "namespace": model_namespace,
        "name": "download-model-data",
        "init_containers": init_containers,
        "containers": containers,
        "volumes": volumes,
        "restart_policy": "Never",
    }
    if restricted_scc_init and (fs_group := namespace_fs_group(client=client, namespace=model_namespace)) is not None:
        pod_kwargs["security_context"] = {
            "fsGroup": fs_group,
            "seccompProfile": {"type": "RuntimeDefault"},
        }
    if node_selector:
        pod_kwargs["node_selector"] = node_selector

    with Pod(**pod_kwargs) as pod:
        LOGGER.info("Waiting for model download to complete")
        pod.wait_for_status(status=Pod.Status.SUCCEEDED, timeout=25 * 60)

    return model_path


def create_isvc_label_selector_str(isvc: InferenceService, resource_type: str, runtime_name: str | None = None) -> str:
    """
    Creates a label selector string for the given InferenceService.

    Args:
        isvc (InferenceService): InferenceService object
        resource_type (str): Type of the resource: service or other for model mesh
        runtime_name (str): ServingRuntime name

    Returns:
        str: Label selector string

    Raises:
        ValueError: If the deployment mode is not supported

    """
    deployment_mode = isvc.instance.metadata.annotations.get(Annotations.KserveIo.DEPLOYMENT_MODE)
    if (
        deployment_mode == KServeDeploymentType.SERVERLESS
        or deployment_mode in KServeDeploymentType.RAW_DEPLOYMENT_MODES
    ):
        return f"{isvc.ApiGroup.SERVING_KSERVE_IO}/inferenceservice={isvc.name}"

    elif deployment_mode == KServeDeploymentType.MODEL_MESH:
        if resource_type == "service":
            return f"modelmesh-service={MODELMESH_SERVING}"
        else:
            return f"name={MODELMESH_SERVING}-{runtime_name}"

    else:
        raise ValueError(f"Unknown deployment mode {deployment_mode}")


def validate_image_format(image: str) -> tuple[bool, str]:
    """Validate image format according to requirements.

    Args:
        image: The image string to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not image.startswith(Resource.ApiGroup.IMAGE_REGISTRY):
        return False, f"Image {image} is not from {Resource.ApiGroup.IMAGE_REGISTRY}"

    if not re.search(SHA256_DIGEST_PATTERN, image):
        return False, f"Image {image} does not use sha256 digest"

    return True, ""


@retry(
    wait_timeout=60,
    sleep=5,
    exceptions_dict={ResourceNotFoundError: [], UnexpectedResourceCountError: []},
)
def wait_for_pods_by_labels(
    admin_client: DynamicClient,
    namespace: str,
    label_selector: str,
    expected_num_pods: int,
) -> list[Pod]:
    """
    Get pods by label selector in a namespace.

    Args:
        admin_client: The admin client to use for pod retrieval
        namespace: The namespace to search in
        label_selector: The label selector to filter pods
        expected_num_pods: The expected number of pods to be found
    Returns:
        List of matching pods

    Raises:
        ResourceNotFoundError: If no pods are found
    """
    pods = list(
        Pod.get(
            client=admin_client,
            namespace=namespace,
            label_selector=label_selector,
        )
    )
    if not pods:
        raise ResourceNotFoundError(f"No pods found with label selector {label_selector} in namespace {namespace}")
    if len(pods) != expected_num_pods:
        raise UnexpectedResourceCountError(f"Expected {expected_num_pods} pods, found {len(pods)}")
    return pods


def validate_container_images(
    pod: Pod,
    valid_image_refs: set[str],
    skip_patterns: list[str] | None = None,
    skip_container_names: set[str] | None = None,
) -> list[str]:
    """
    Validate all container images in a pod against a set of valid image references.

    Args:
        pod: The pod whose images to validate
        valid_image_refs: Set of valid image references to check against
        skip_patterns: List of image substrings to skip (for example an injected mesh image path)
        skip_container_names: Container names to skip, such as an injected istio-proxy sidecar

    Returns:
        List of validation error messages, empty if all validations pass
    """
    validation_errors = []
    skip_patterns = skip_patterns or []
    skip_container_names = skip_container_names or set()
    containers = list(pod.instance.spec.containers)
    if pod.instance.spec.initContainers:
        containers.extend(pod.instance.spec.initContainers)

    for container in containers:
        if container.name in skip_container_names:
            LOGGER.warning(f"Skipping container {container.name} on pod {pod.name}")
            continue
        image = container.image
        # Skip images matching any skip patterns
        if any(pattern in image for pattern in skip_patterns):
            LOGGER.warning(f"Skipping image {image} as it matches skip patterns")
            continue

        # Validate image format
        is_valid, error_msg = validate_image_format(image=image)
        if not is_valid:
            validation_errors.append(
                f"Pod {pod.name} in namespace: {pod.namespace} image validation failed: {error_msg}"
            )

        # Check if image is in valid references
        if image not in valid_image_refs:
            validation_errors.append(
                f"Pod {pod.name}, namespace: {pod.namespace} image {image} is not in valid image references"
            )

    return validation_errors


def create_ig_pod_label_selector_str(ig: InferenceGraph) -> str:
    """
    Creates a pod label selector string for the given InferenceGraph.

    Args:
        ig (InferenceGraph): InferenceGraph object

    Returns:
        str: Label selector string for fetching IG pods

    """
    return f"serving.kserve.io/inferencegraph={ig.name}"


def generate_random_name(prefix: str = "", length: int = 8) -> str:
    """
    Generates a name with a required prefix and a random suffix derived from a UUID.

    The length of the random suffix can be controlled, defaulting to 8 characters.
    The suffix is taken from the beginning of a V4 UUID's hex representation.

    Args:
        prefix (str): The required prefix for the generated name.
        length (int, optional): The desired length for the UUID-derived suffix.
                               Defaults to 8. Must be between 1 and 32.

    Returns:
        str: A string in the format "prefix-uuid_suffix".

    Raises:
        ValueError: If prefix is empty, or if length is not between 1 and 32.
    """
    if not isinstance(length, int) or not (1 <= length <= 32):
        raise ValueError("suffix_length must be an integer between 1 and 32.")
    # Generate a new random UUID (version 4)
    random_uuid = uuid.uuid4()
    # Use the first 'length' characters of the hexadecimal representation of the UUID as the suffix.
    # random_uuid.hex is 32 characters long.
    suffix = random_uuid.hex[:length]
    return f"{prefix}-{suffix}" if prefix else suffix


def wait_for_container_status(
    pod: Pod, container_name: str, expected_status: str, timeout: int = 15, sleep: int = 1
) -> bool:
    """
    Wait for a container to be in the expected status.

    Args:
        pod: The pod to wait for
        container_name: The name of the container to wait for
        expected_status: The expected status
        timeout: The maximum time in second to wait for the container
        sleep: The number of seconds to sleep between checks

    Returns:
        bool: True if the container is in the expected status, False otherwise

    Raises:
        ResourceValueMismatch: If the container is not in the expected status
    """

    @retry(
        wait_timeout=timeout,
        sleep=sleep,
        exceptions_dict={ResourceValueMismatch: [], ResourceNotFoundError: [], NotFoundError: []},
    )
    def get_matching_container_status(_pod: Pod, _container_name: str, _expected_status: str) -> bool:
        container_status = None
        for cs in _pod.instance.status.get("containerStatuses", []):
            if cs.name == _container_name:
                container_status = cs
                break
        if container_status is None:
            raise ResourceValueMismatch(f"Container {_container_name} not found in pod {_pod.name}")

        if container_status.state.waiting:
            reason = container_status.state.waiting.reason
        elif container_status.state.terminated:
            reason = container_status.state.terminated.reason
        elif container_status.state.running:
            # Running container does not have a reason
            reason = "Running"
        else:
            raise ResourceValueMismatch(
                f"{_container_name} in {_pod.name} is in an unrecognized or "
                f"transitional state: {container_status.state}"
            )

        if reason == expected_status:
            LOGGER.info(f"Container {_container_name} is in the expected status {_expected_status}")
            return True
        raise ResourceValueMismatch(
            f"Container {_container_name} is not in the expected status {container_status.state}"
        )

    return get_matching_container_status(_pod=pod, _container_name=container_name, _expected_status=expected_status)


def get_pod_container_error_status(pod: Pod) -> str | None:
    """
    Check container error status for a given pod and if any containers is in waiting state, return that information
    """
    pod_instance_status = pod.instance.status
    for container_status in pod_instance_status.get("containerStatuses", []):
        if waiting_container := container_status.get("state", {}).get("waiting"):
            return waiting_container["reason"] if waiting_container.get("reason") else waiting_container
    return ""


def get_not_running_pods(pods: list[Pod]) -> list[dict[str, Any]]:
    # Gets all the non-running pods from a given namespace.
    # Note: We need to keep track of pods marked for deletion as not running. This would ensure any
    # pod that was spun up in place of pod marked for deletion, are not ignored
    pods_not_running = []
    try:
        for pod in pods:
            pod_instance = pod.instance
            if container_status_error := get_pod_container_error_status(pod=pod):
                pods_not_running.append({pod.name: container_status_error})

            if pod_instance.metadata.get("deletionTimestamp") or pod_instance.status.phase not in (
                pod.Status.RUNNING,
                pod.Status.SUCCEEDED,
            ):
                pods_not_running.append({pod.name: pod.status})
    except (ResourceNotFoundError, NotFoundError) as exc:
        LOGGER.warning(
            "Ignoring pod '%s' that disappeared during cluster sanity check: %s", pod.name, type(exc).__name__
        )
    return pods_not_running


def wait_for_pods_running(
    admin_client: DynamicClient,
    namespace_name: str,
    number_of_consecutive_checks: int = 1,
) -> bool | None:
    """
    Waits for all pods in a given namespace to reach Running/Completed state. To avoid catching all pods in running
    state too soon, use number_of_consecutive_checks with appropriate values.
    """
    samples = TimeoutSampler(
        wait_timeout=180,
        sleep=5,
        func=lambda: get_not_running_pods(pods=list(Pod.get(client=admin_client, namespace=namespace_name))),
        exceptions_dict={NotFoundError: [], ResourceNotFoundError: []},
    )
    sample = None
    try:
        current_check = 0
        for sample in samples:
            if not sample:
                current_check += 1
                if current_check >= number_of_consecutive_checks:
                    return True
            else:
                current_check = 0
    except TimeoutExpiredError:
        if sample:
            LOGGER.error(
                f"timeout waiting for all pods in namespace {namespace_name} to reach "
                f"running state, following pods are in not running state: {sample}"
            )
            raise
    return None


def wait_for_oauth_openshift_deployment(client: DynamicClient) -> None:
    """Wait for the oauth-openshift deployment to pick up an OAuth edit.

    The authentication operator re-renders the deployment some time after the
    edit, so a settled deployment may still run the old configuration: first
    wait for the rollout to start (generation bump or the transient
    ReplicaSetUpdated reason), then for the deployment to settle again. A
    rollout that never starts raises TimeoutExpiredError.

    A finished deployment rollout does not mean authentication works again
    yet: the kube-apiserver authenticators keep failing TokenReview for a
    short window after the oauth-openshift pods are updated (until the
    authentication ClusterOperator reports Progressing=False and
    Available=True again). Wait for that too, so callers do not race the
    reconvergence with requests whose auth depends on TokenReview.
    """
    deployment_obj = Deployment(
        client=client, name="oauth-openshift", namespace="openshift-authentication", ensure_exists=True
    )

    def _progressing_reason() -> str | None:
        for condition in deployment_obj.instance.status.conditions or []:
            if condition.type == "Progressing":
                return condition.reason
        return None

    def _settled() -> bool:
        instance = deployment_obj.instance
        status = instance.status
        return (
            status is not None
            and status.observedGeneration == instance.metadata.generation
            and _progressing_reason() == "NewReplicaSetAvailable"
        )

    entry_generation = deployment_obj.instance.metadata.generation

    def _rollout_started() -> bool:
        return deployment_obj.instance.metadata.generation > entry_generation or _progressing_reason() == (
            "ReplicaSetUpdated"
        )

    sampler = TimeoutSampler(wait_timeout=240, sleep=5, func=_rollout_started)
    for sample in sampler:
        if sample:
            break

    sampler = TimeoutSampler(wait_timeout=240, sleep=5, func=_settled)
    for sample in sampler:
        if sample:
            break

    _wait_for_authentication_clusteroperator(client=client)


def _wait_for_authentication_clusteroperator(client: DynamicClient) -> None:
    """Wait until the authentication ClusterOperator is Available and not Progressing."""

    def _auth_reconciled() -> bool:
        conditions = {
            condition.get("type"): condition.get("status")
            for condition in cluster_operator.instance.status.conditions or []
        }
        return conditions.get("Progressing") == "False" and conditions.get("Available") == "True"

    cluster_operator = ClusterOperator(client=client, name="authentication", ensure_exists=True)
    sampler = TimeoutSampler(wait_timeout=240, sleep=5, func=_auth_reconciled)
    for sample in sampler:
        if sample:
            LOGGER.info("authentication ClusterOperator reconciled (Available=True, Progressing=False)")
            return


def collect_pod_information(pod: Pod) -> None:
    """Save pod YAML and regular/init container logs without interrupting cleanup.

    Args:
        pod: Pod whose diagnostics should be saved to the artifact directory.
    """
    # Import here to avoid circular import (must_gather_collector -> infra -> general)
    from utilities.must_gather_collector import get_base_dir, get_must_gather_collector_dir

    try:
        base_dir_name = get_must_gather_collector_dir() or get_base_dir()
        LOGGER.info(f"Collecting pod information for {pod.name}: {base_dir_name}")
        os.makedirs(base_dir_name, exist_ok=True)
        instance = pod.instance
        yaml_file_path = os.path.join(base_dir_name, f"{pod.name}.yaml")
        with open(yaml_file_path, "w") as fd:
            fd.write(instance.to_str())
        containers = [
            container["name"] for container in instance.spec.containers + (instance.spec.get("initContainers") or [])
        ]
        for container in containers:
            try:
                logs = pod.log(container=container, timestamps=True, _request_timeout=30)
                file_path = os.path.join(base_dir_name, f"{pod.name}_{container}.log")
                with open(file_path, "w") as fd:
                    fd.write(logs)
            except ApiException, HTTPError, OSError:
                LOGGER.warning(f"For pod: {pod.name} container: {container} log collection failed.")
    except Exception:  # noqa: BLE001
        LOGGER.warning(f"For pod: {pod.name} information gathering failed.")


def wait_for_deployment_rollout(
    deployment: Deployment,
    previous_generation: int,
) -> None:
    """Wait for a new Deployment generation to replace all previous replicas.

    Require a newer observed generation and matching total, updated, available,
    and ready replica counts so old surge replicas cannot still receive traffic.

    Args:
        deployment: Deployment being rolled out.
        previous_generation: Deployment generation observed before the rollout.
    """
    for instance in TimeoutSampler(
        wait_timeout=240,
        sleep=2,
        func=lambda: deployment.instance,
    ):
        generation = int(instance.metadata.generation or 0)
        desired_replicas = int(instance.spec.replicas or 0)
        status = instance.status

        if (
            generation > previous_generation
            and int(status.observedGeneration or 0) >= generation
            and int(status.replicas or 0) == desired_replicas
            and int(status.updatedReplicas or 0) == desired_replicas
            and int(status.availableReplicas or 0) == desired_replicas
            and int(status.readyReplicas or 0) == desired_replicas
        ):
            return
