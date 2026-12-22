import os
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import requests
import structlog
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import ResourceNotFoundError
from ocp_resources.pod import Pod
from ogx_client import APIConnectionError, InternalServerError, OgxClient
from ogx_client.types.file import File
from ogx_client.types.vector_stores.vector_store_file import VectorStoreFile
from timeout_sampler import retry

from tests.ogx.constants import OGX_CORE_POD_FILTER, POSTGRES_IMAGE, ModelInfo
from tests.ogx.datasets import Dataset
from utilities.exceptions import UnexpectedResourceCountError
from utilities.path_utils import resolve_repo_path
from utilities.resources.ogx_server import OgxServer

LOGGER = structlog.get_logger(name=__name__)


def _assert_file_uploaded(uploaded_file: File, expected_purpose: str) -> None:
    """Validate that the Files API response indicates a successful upload."""
    assert uploaded_file.id, f"Uploaded file has no id: {uploaded_file}"
    assert uploaded_file.bytes > 0, f"Uploaded file reports 0 bytes: {uploaded_file}"
    assert uploaded_file.filename, f"Uploaded file has no filename: {uploaded_file}"
    assert uploaded_file.purpose == expected_purpose, (
        f"Expected purpose '{expected_purpose}', got '{uploaded_file.purpose}'"
    )
    LOGGER.info(
        f"File uploaded successfully: id={uploaded_file.id}, "
        f"filename={uploaded_file.filename}, bytes={uploaded_file.bytes}"
    )


def _assert_vector_store_file_attached(
    filename: str,
    vs_file: VectorStoreFile,
    vector_store_id: str,
    *,
    attributes: dict[str, str | int | float | bool] | None = None,
) -> None:
    """Validate that the vector store file was attached successfully.

    Per the OpenAI Vector Store Files API, status may be in_progress (processing)
    or completed (ready for use). We require that the file is not failed or cancelled.
    """
    assert vs_file.id, f"Vector store file has no id: {vs_file}"
    assert vs_file.vector_store_id == vector_store_id, (
        f"Vector store file vector_store_id {vs_file.vector_store_id!r} does not match expected {vector_store_id!r}"
    )
    assert vs_file.status != "failed", (
        f"Vector store file is failed: filename={filename} id={vs_file.id}, last_error={vs_file.last_error!r}"
    )
    assert vs_file.status != "cancelled", f"Vector store file was cancelled: filename={filename} id={vs_file.id}"
    if attributes:
        assert vs_file.attributes, f"Expected attributes on vector store file {vs_file.id} but got none"
        for key, expected in attributes.items():
            actual = vs_file.attributes.get(key)
            assert actual == expected, (
                f"Attribute mismatch on file {vs_file.id}: {key!r} expected {expected!r}, got {actual!r}"
            )
    LOGGER.info(
        f"File attached to vector store: filename={filename} id={vs_file.id}, "
        f"vector_store_id={vs_file.vector_store_id}, status={vs_file.status}"
    )


def vector_store_create_and_poll(
    ogx_client: OgxClient,
    vector_store_id: str,
    file_id: str,
    *,
    attributes: dict[str, str | int | float | bool] | None = None,
    poll_interval_sec: float = 5.0,
    wait_timeout: float = 300.0,
) -> VectorStoreFile:
    """Attach a file to a vector store and poll until processing finishes.

    Mirrors the OpenAI Python SDK create_and_poll pattern: create the vector store
    file, then repeatedly retrieve until status is completed, failed, or cancelled.

    Args:
        ogx_client: The configured OgxClient.
        vector_store_id: The vector store to attach the file to.
        file_id: The file ID (from files.create) to attach.
        attributes: Optional attributes to associate with the file.
        poll_interval_sec: Seconds to wait between poll attempts.
        wait_timeout: Total seconds to wait for a terminal status before raising.

    Returns:
        The final VectorStoreFile (caller should check status and last_error).

    Raises:
        TimeoutError: If wait_timeout is reached while status is still in_progress.
    """
    start = time.monotonic()
    request_timeout = max(1, int(wait_timeout - (time.monotonic() - start)))
    vs_file = ogx_client.vector_stores.files.create(
        vector_store_id=vector_store_id,
        file_id=file_id,
        timeout=request_timeout,
        attributes=dict(attributes) if attributes else attributes,
        chunking_strategy={
            "type": "static",
            "static": {
                "max_chunk_size_tokens": 384,
                "chunk_overlap_tokens": 64,
            },
        },
    )
    terminal_statuses = ("completed", "failed", "cancelled")
    deadline = start + wait_timeout

    while vs_file.status == "in_progress":
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Vector store file {vs_file.id} still in_progress after {wait_timeout}s")
        time.sleep(poll_interval_sec)
        vs_file = ogx_client.vector_stores.files.retrieve(file_id=vs_file.id, vector_store_id=vector_store_id)

    if vs_file.status not in terminal_statuses:
        LOGGER.warning(f"Unexpected vector store file status {vs_file.status!r}, treating as terminal")
    return vs_file


@contextmanager
def create_ogx_server(
    client: DynamicClient,
    name: str,
    namespace: str,
    config: dict[str, Any],
    teardown: bool = True,
) -> Generator[OgxServer, Any, Any]:
    """Context manager to create and optionally delete an OGX Server.

    Args:
        client: Kubernetes dynamic client.
        name: Name for the OGXServer resource.
        namespace: Target namespace.
        config: OGXServerSpec configuration dict as returned by ``build_ogx_server_config``
            (keys: distribution, workload, tls, etc.) or
            ``build_genai_playground_server_config`` (keys: distribution,
            overrideConfig, workload, network). When ``overrideConfig`` is set,
            the referenced ConfigMap must already exist in the namespace.
        teardown: Whether to delete the resource on exit.
    """

    with OgxServer(
        client=client,
        name=name,
        namespace=namespace,
        distribution=config["distribution"],
        base_config=config.get("baseConfig"),
        disabled_apis=config.get("disabledAPIs"),
        monitoring=config.get("monitoring"),
        network=config.get("network"),
        override_config=config.get("overrideConfig"),
        praxis_mode=config.get("praxis_mode"),
        tls=config.get("tls"),
        workload=config.get("workload"),
        wait_for_resource=True,
        teardown=teardown,
    ) as ogx_server:
        yield ogx_server


@retry(
    wait_timeout=240,
    sleep=5,
    exceptions_dict={ResourceNotFoundError: [], UnexpectedResourceCountError: []},
)
def wait_for_unique_ogx_pod(client: DynamicClient, namespace: str) -> Pod:
    """Wait until exactly one active OgxServer pod is found in the
    namespace (multiple pods may indicate known bug RHAIENG-1819)."""
    pods = list(
        Pod.get(
            client=client,
            namespace=namespace,
            label_selector=OGX_CORE_POD_FILTER,
            raw=True,
        )
    )
    active_pods = [pod for pod in pods if not getattr(pod.metadata, "deletionTimestamp", None)]
    if not active_pods:
        raise ResourceNotFoundError(
            f"No active pods found with label selector {OGX_CORE_POD_FILTER} in namespace {namespace}"
        )
    if len(active_pods) != 1:
        raise UnexpectedResourceCountError(
            f"Expected exactly 1 active pod with label selector {OGX_CORE_POD_FILTER} "
            f"in namespace {namespace}, found {len(active_pods)}. "
            f"(possibly due to known bug RHAIENG-1819)"
        )
    return Pod(client=client, namespace=namespace, name=active_pods[0].metadata.name)


@retry(wait_timeout=90, sleep=5)
def wait_for_ogx_client_ready(client: OgxClient) -> bool:
    """Wait for OGX client to be ready by checking health, version, and database access."""
    try:
        client.inspect.health()
        version = client.inspect.version()
        models = client.models.list()
        vector_stores = client.vector_stores.list()
        files = client.files.list()
        LOGGER.info(
            f"OGX server is available! "
            f"(version:{version.version} "
            f"models:{len(models.data)} "
            f"vector_stores:{len(vector_stores.data)} "
            f"files:{len(files.data)})"
        )

    except (APIConnectionError, InternalServerError) as error:
        LOGGER.debug(f"OGX server not ready yet: {error}")
        LOGGER.debug(f"Base URL: {client.base_url}, Error type: {type(error)}, Error details: {error!s}")
        return False

    except Exception as e:  # noqa: BLE001
        LOGGER.warning(f"Unexpected error checking OGX readiness: {e}")
        return False

    else:
        return True


def vector_store_create_file_from_url(url: str, ogx_client: OgxClient, vector_store: Any) -> VectorStoreFile:
    """
    Downloads a file from URL to a temporally file and uploads it to the files provider (files.create)
    and to the vector_store (vector_stores.files.create)

    Args:
        url: The URL to download the file from
        ogx_client: The configured OgxClient
        vector_store: The vector store to upload the file to

    Returns:
        The vector store file after processing completes. Raises on failure.
    """
    temp_file_path = None
    try:
        LOGGER.info(f"Downloading remote file (url={url})")
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        path_part = url.rsplit("/", maxsplit=1)[-1].split("?", maxsplit=1)[0]

        if content_type == "application/pdf" or path_part.lower().endswith(".pdf"):
            file_suffix = ".pdf"
        elif path_part.lower().endswith(".rst"):
            file_suffix = "_" + path_part.replace(".rst", ".txt")
        else:
            file_suffix = "_" + (path_part or "document.txt")

        with tempfile.NamedTemporaryFile(mode="wb", suffix=file_suffix, delete=False) as temp_file:
            temp_file.write(response.content)
            temp_file_path = Path(temp_file.name)  # noqa: FCN001
            LOGGER.info(f"Stored remote file (url={url}) into temporal file (temp_file_path={temp_file_path})")
            return vector_store_create_file_from_path(
                file_path=temp_file_path, ogx_client=ogx_client, vector_store=vector_store
            )

    except (requests.exceptions.RequestException, Exception) as e:
        LOGGER.warning(f"Failed to download remote file (url={url}) and attach it to vector store: {e}")
        raise
    finally:
        if temp_file_path is not None:
            os.unlink(temp_file_path)


def vector_store_create_file_from_path(
    file_path: Path,
    ogx_client: OgxClient,
    vector_store: Any,
    *,
    attributes: dict[str, str | int | float | bool] | None = None,
) -> VectorStoreFile:
    """
    Uploads a local file to the files provider (files.create) and adds it to the
    vector store (vector_stores.files.create).

    Args:
        file_path: Path to the local file to upload
        ogx_client: The configured OgxClient
        vector_store: The vector store to add the file to
        attributes: Optional attributes to associate with the vector-store file.

    Returns:
        The vector store file after processing completes.

    Raises:
        FileNotFoundError: If the file does not exist
        Exception: If the upload fails
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    LOGGER.info(f"Uploading local file {file_path.name} to the ogx files provider")
    with open(file_path, "rb") as file_to_upload:
        uploaded_file = ogx_client.files.create(file=file_to_upload, purpose="assistants")
        _assert_file_uploaded(uploaded_file=uploaded_file, expected_purpose="assistants")
    LOGGER.info(f"Uploaded {file_path.name} (file_id={uploaded_file.id}) to the ogx files provider")

    LOGGER.info(f"Adding uploaded file (filename{uploaded_file.filename} to vector store {vector_store.id}")
    vs_file = vector_store_create_and_poll(
        ogx_client=ogx_client,
        vector_store_id=vector_store.id,
        file_id=uploaded_file.id,
        attributes=attributes,
    )
    _assert_vector_store_file_attached(
        filename=uploaded_file.filename, vs_file=vs_file, vector_store_id=vector_store.id, attributes=attributes
    )
    LOGGER.info(f"Added uploaded file (filename{uploaded_file.filename} to vector store {vector_store.id}")
    return vs_file


def vector_store_upload_doc_sources(
    doc_sources: list[str],
    ogx_client: OgxClient,
    vector_store: Any,
    vector_io_provider: str,
) -> None:
    """Upload document sources (URLs and repo-local paths) to a vector store.

    Resolves each local path via ``resolve_repo_path`` and re-resolves directory entries
    to avoid symlink escape outside the repository.

    Args:
        doc_sources: List of URL or path strings (repo-relative or absolute under repo root).
        ogx_client: Client used for file and vector store APIs.
        vector_store: Target vector store (must expose ``id``).
        vector_io_provider: Provider id for log context only.

    Raises:
        ValueError: If a local path resolves outside the repo root.
        FileNotFoundError: If a file or non-empty directory source is missing.
    """
    LOGGER.info(
        f"Uploading doc_sources to vector_store (provider_id={vector_io_provider}, id={vector_store.id}): {doc_sources}"
    )
    for source in doc_sources:
        if source.startswith(("http://", "https://")):
            vector_store_create_file_from_url(
                url=source,
                ogx_client=ogx_client,
                vector_store=vector_store,
            )
            continue
        source_path = resolve_repo_path(source=source)

        if source_path.is_dir():
            files = sorted(source_path.iterdir())
            if not files:
                raise FileNotFoundError(f"No files found in directory: {source_path}")
            for file_path in files:
                file_path_resolved = resolve_repo_path(source=file_path)
                if not file_path_resolved.is_file():
                    continue
                vector_store_create_file_from_path(
                    file_path=file_path_resolved,
                    ogx_client=ogx_client,
                    vector_store=vector_store,
                )
        elif source_path.is_file():
            vector_store_create_file_from_path(
                file_path=source_path,
                ogx_client=ogx_client,
                vector_store=vector_store,
            )
        else:
            raise FileNotFoundError(f"Document source not found: {source_path}")


def vector_store_upload_dataset(
    dataset: Dataset,
    ogx_client: OgxClient,
    vector_store: Any,
) -> None:
    """Upload all documents from a ``Dataset`` to a vector store.

    Each ``DatasetDocument`` is uploaded via the Files API and attached to
    the vector store.  When a document carries non-empty ``attributes``,
    they are set on the resulting vector-store file.

    Args:
        dataset: Dataset whose ``documents`` will be uploaded.
        ogx_client: Client used for file and vector store APIs.
        vector_store: Target vector store (must expose ``id``).
    """
    LOGGER.info(f"Uploading dataset ({len(dataset.documents)} document(s)) to vector_store (id={vector_store.id})")
    for doc in dataset.documents:
        source_path = resolve_repo_path(source=doc.path)
        vector_store_create_file_from_path(
            file_path=source_path,
            ogx_client=ogx_client,
            vector_store=vector_store,
            attributes=doc.attributes,
        )


def _is_vision_model(model_id: str) -> bool:
    model_id_lower = model_id.lower()
    return "vision" in model_id_lower or "-vl-" in model_id_lower or model_id_lower.endswith("-vl")


def select_ogx_model(
    models: list[Any],
    providers: list[Any],
    configured_model: str = "",
) -> ModelInfo:
    """Select the appropriate LLM and embedding model from OGX client response objects."""
    llm_models = [model for model in models if model.custom_metadata.get("model_type") == "llm"]
    if not llm_models:
        raise ValueError("No LLM models found in OGX client")

    selected_llm = None
    if configured_model:
        selected_llm = next(
            (model for model in llm_models if model.id == configured_model),
            None,
        )
        if not selected_llm:
            selected_llm = next(
                (model for model in llm_models if configured_model in model.id),
                None,
            )
        if not selected_llm:
            LOGGER.warning(
                f"Configured OGX_CORE_INFERENCE_MODEL='{configured_model}' "
                f"not found in registered models: {[m.id for m in llm_models]}"
            )

    if not selected_llm:
        selected_llm = next(
            (model for model in llm_models if "qwen" in model.id.lower() and not _is_vision_model(model.id)),
            None,
        )
    if not selected_llm:
        selected_llm = next(
            (model for model in llm_models if not _is_vision_model(model.id)),
            llm_models[0],
        )

    model_id = selected_llm.id

    provider_ids = [p.provider_id for p in providers]
    if "sentence-transformers" in provider_ids:
        target_provider_id = "sentence-transformers"
    elif "vllm-embedding" in provider_ids:
        target_provider_id = "vllm-embedding"
    else:
        raise ValueError("No embedding provider found")

    embedding_model = next(
        (
            model
            for model in models
            if model.custom_metadata.get("model_type") == "embedding"
            and model.custom_metadata.get("provider_id") == target_provider_id
        ),
        None,
    )
    if embedding_model is None:
        raise ValueError(f"No embedding model found for provider: {target_provider_id}")
    embedding_dimension = int(embedding_model.custom_metadata["embedding_dimension"])

    LOGGER.info(f"Detected model: {model_id}")
    LOGGER.info(f"Detected embedding_model: {embedding_model.id}")
    LOGGER.info(f"Detected embedding_dimension: {embedding_dimension}")

    return ModelInfo(
        model_id=model_id,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
    )


def resolve_embedding_dimension(ogx_client: OgxClient, model_info: ModelInfo) -> ModelInfo:
    """Verify the embedding dimension against the server's actual embedding output.

    The server registers embedding models with an ``embedding_dimension`` in their custom
    metadata, but that value can disagree with what the provider actually returns (e.g. the
    ``vllm-embedding`` provider reports the distribution default 768 while the remote
    OpenAI-compatible model ``text-embedding-3-small`` returns 1536). A vector store created
    with the stale metadata dimension then fails search and file-search requests with HTTP 500
    because the embedded vectors do not match the index dimension.

    Args:
        ogx_client: The configured OgxClient.
        model_info: Model info returned by ``select_ogx_model``.

    Returns:
        ModelInfo whose ``embedding_dimension`` matches the server's embedding output.
    """
    response = ogx_client.embeddings.create(
        model=model_info.embedding_model.id,
        input="embedding dimension probe",
        encoding_format="float",
    )
    actual_dimension = len(response.data[0].embedding)
    if actual_dimension != model_info.embedding_dimension:
        LOGGER.warning(
            f"Server-reported embedding_dimension {model_info.embedding_dimension} of "
            f"{model_info.embedding_model.id} does not match the actual embedding length "
            f"{actual_dimension}; using {actual_dimension} for vector store creation"
        )
        return model_info._replace(embedding_dimension=actual_dimension)
    LOGGER.info(f"Verified embedding_dimension: {model_info.embedding_dimension}")
    return model_info


def dummy_vector_io_factory(provider_name: str) -> list[dict[str, str]]:
    """Dummy factory returning sample vector I/O environment variables.

    Args:
        provider_name: Name of the vector I/O provider.

    Returns:
        List of environment variable dicts for vector I/O provider.
    """
    return [{"name": "VECTOR_IO_ENV", "value": provider_name}]


def dummy_files_factory(provider_name: str) -> list[dict[str, str]]:
    """Dummy factory returning sample files provider environment variables.

    Args:
        provider_name: Name of the files provider.

    Returns:
        List of environment variable dicts for files provider.
    """
    return [{"name": "FILES_ENV", "value": provider_name}]


def get_postgres_deployment_template(app_label: str, database: str) -> dict[str, Any]:
    """Return a Kubernetes pod template for a PostgreSQL deployment.

    Credentials are sourced from the ``ogx-distribution-secret``, so every
    Postgres instance built from this template shares the same user and password.

    Args:
        app_label: Value of the pod's ``app`` label. Must match both the owning
            Deployment's selector and the Service's selector.
        database: Name of the database created when the instance first starts.

    Returns:
        Pod template dict suitable for a Deployment's ``template`` field.
    """
    return {
        "metadata": {"labels": {"app": app_label}},
        "spec": {
            "containers": [
                {
                    "name": "postgres",
                    "image": POSTGRES_IMAGE,
                    "ports": [{"containerPort": 5432}],
                    "env": [
                        {"name": "POSTGRESQL_DATABASE", "value": database},
                        {
                            "name": "POSTGRESQL_USER",
                            "valueFrom": {"secretKeyRef": {"name": "ogx-distribution-secret", "key": "postgres-user"}},
                        },
                        {
                            "name": "POSTGRESQL_PASSWORD",
                            "valueFrom": {
                                "secretKeyRef": {"name": "ogx-distribution-secret", "key": "postgres-password"}
                            },
                        },
                    ],
                    "volumeMounts": [{"name": "postgresdata", "mountPath": "/var/lib/pgsql/data"}],
                },
            ],
            "volumes": [{"name": "postgresdata", "emptyDir": {}}],
        },
    }
