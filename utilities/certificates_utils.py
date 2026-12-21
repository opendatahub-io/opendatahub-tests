import base64
import os
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from functools import cache
from typing import Any

import certifi
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.ingress_controller import IngressController
from ocp_resources.secret import Secret
from pytest_testconfig import config as py_config

from utilities.constants import (
    OPENSHIFT_CA_BUNDLE_FILENAME,
)
from utilities.infra import is_managed_cluster

LOGGER = structlog.get_logger(name=__name__)


def _get_router_cert_secret_name(client: DynamicClient) -> str:
    """
    Get the router certificate secret name from the default IngressController.

    If a custom certificate is configured via spec.defaultCertificate, returns that
    secret name. Otherwise falls back to "router-certs-default".
    """
    ingress_controller = IngressController(
        client=client,
        name="default",
        namespace="openshift-ingress-operator",
    )
    default_cert = ingress_controller.instance.spec.get("defaultCertificate", {})
    secret_name = default_cert.get("name", "router-certs-default")
    LOGGER.info(f"Using router certificate secret: {secret_name}")
    return secret_name


def create_ca_bundle_file(client: DynamicClient) -> str:
    """
    Creates a ca bundle file from the router certificate secret.

    Queries the default IngressController to determine the correct secret name,
    supporting both default and custom ingress certificates. Appends the system
    trust store (certifi): REQUESTS_CA_BUNDLE replaces rather than extends
    requests' default verification, so a router-only bundle would break public
    HTTPS endpoints.

    Args:
        client (DynamicClient): DynamicClient object
    Returns:
        str: The path to the ca bundle file.

    Raises:
        NotFoundError: If the router certificate secret does not exist in the cluster.
    """
    secret_name = _get_router_cert_secret_name(client=client)

    certs_secret = Secret(
        client=client,
        name=secret_name,
        namespace="openshift-ingress",
    )

    filename = OPENSHIFT_CA_BUNDLE_FILENAME
    bundle = base64.b64decode(certs_secret.instance.data["tls.crt"]).decode()
    filepath = os.path.join(py_config["tmp_base_dir"], filename)

    with open(filepath, "w") as fd:
        fd.write(bundle)

    with open(certifi.where(), encoding="utf-8") as system_bundle, open(filepath, "a", encoding="utf-8") as fd:
        fd.write("\n" + system_bundle.read())

    return filepath


@cache
def get_ca_bundle(client: DynamicClient) -> str:
    """
    Get the CA bundle for TLS verification.

    On managed clusters, no CA bundle is needed (returns empty string).
    On self-managed clusters, creates a CA bundle file.

    Args:
        client (DynamicClient): DynamicClient object

    Returns:
        str: The path to the ca bundle file, or empty string if not needed or not found.
    """
    if is_managed_cluster(client):
        LOGGER.info("Running on managed cluster, not using ca bundle")
        return ""

    return create_ca_bundle_file(client=client)


def create_k8s_secret(
    client: DynamicClient,
    namespace: str,
    name: str,
    file_path: str,
    key_name: str,
) -> Secret:
    """
    Creates a Kubernetes secret from a file.

    Args:
        client: The admin client to create the ConfigMap
        namespace: The namespace of the model registry
        name: The name of the secret
        file_path: The path to the file to create the secret from
        key_name: The key name to use for the secret

    Returns:
        Secret: The created secret
    """
    with open(file_path, "rb") as f:
        file_content_raw_bytes = f.read()
        file_content_b64_string = base64.b64encode(file_content_raw_bytes).decode("utf-8")
        data = {key_name: file_content_b64_string}
    secret = Secret(
        client=client,
        name=name,
        namespace=namespace,
        data_dict=data,
        wait_for_resource=True,
    )
    secret.create()
    return secret


def create_ca_bundle_with_router_cert(
    client: DynamicClient,
    namespace: str,
    ca_bundle_path: str,
    cert_name: str,
) -> None:
    """
    Creates a CA bundle file by fetching the CA bundle from a ConfigMap and appending the router CA from a Secret.

    Args:
        client: The client to get the CA bundle from a ConfigMap and append the router CA from a Secret.
        namespace: The namespace of the ConfigMap and Secret.
        ca_bundle_path: The path to the CA bundle file.
        cert_name: The name of the certificate in the ConfigMap.

    Returns:
        None
    """
    cm = ConfigMap(client=client, name="odh-trusted-ca-bundle", namespace=namespace, ensure_exists=True)
    ca_bundle_content = cm.instance.data.get(cert_name)
    with open(ca_bundle_path, "w", encoding="utf-8") as f:
        f.write(ca_bundle_content)

    router_secret = Secret(client=client, name="router-ca", namespace="openshift-ingress-operator", ensure_exists=True)
    router_ca_b64 = router_secret.instance.data.get("tls.crt")
    if router_ca_b64:
        router_ca_content = base64.b64decode(router_ca_b64).decode("utf-8")
        with open(ca_bundle_path, encoding="utf-8") as bundle:
            bundle_content = bundle.read()
        if router_ca_content not in bundle_content:
            with open(ca_bundle_path, "a", encoding="utf-8") as bundle_append:
                bundle_append.write("\n" + router_ca_content)


@contextmanager
def router_ca_bundle_env(client: DynamicClient) -> Generator[str, Any]:
    """Export the router CA bundle through REQUESTS_CA_BUNDLE for the suite.

    Gateway Route certificates are signed by the cluster's router CA, which is
    not in the runner's trust store; without this, requests-based inference
    against gateway Routes fails TLS verification. Honors an explicit
    TENANT_EXTERNAL_MODEL_CA_BUNDLE override; yields the bundle path, or ""
    when none is needed or available (managed clusters). Restores the previous
    environment state on exit. Resolution is retried (3 attempts): a transient
    API error must not leave a session-scoped consumer without the router CA.

    Setting REQUESTS_CA_BUNDLE replaces requests' whole trust store, so the
    exported file is the resolved/overridden bundle extended with the default
    store (certifi): default-verify calls to public HTTPS endpoints in the
    same session (e.g. catalog schema fetches) keep working.
    """
    previous = os.environ.get("REQUESTS_CA_BUNDLE")
    bundle = os.environ.get("TENANT_EXTERNAL_MODEL_CA_BUNDLE", "")
    if bundle and not os.path.isfile(bundle):
        # Fail fast on a misconfigured override: exporting a nonexistent path
        # would silently break every TLS verification in the session.
        raise FileNotFoundError(f"TENANT_EXTERNAL_MODEL_CA_BUNDLE={bundle!r} does not exist or is not a readable file")
    if not bundle:
        # Fixed 3 attempts: a transient API error must not leave a
        # session-scoped consumer without the router CA, and a deterministic
        # attempt count keeps the retry budget independent of timing.
        last_error: Exception | None = None
        for _attempt in range(3):
            try:
                bundle = get_ca_bundle(client=client)
                last_error = None
                break
            except Exception as error:  # ruff: ignore[catch-exception-or-base-exception] - resolution is best-effort
                last_error = error
                # Space the attempts out: fast API errors during a short
                # outage would otherwise burn all three attempts before the
                # API recovers. No delay after the final attempt.
                if _attempt < 2:
                    time.sleep(5)
        if last_error is not None:
            LOGGER.warning(
                "Failed to resolve the OpenShift router CA bundle after 3 attempts; "
                "gateway inference falls back to the system trust store",
                error=str(last_error),
            )
            bundle = ""
    exported: str | None = None
    if bundle:
        exported = combined_ca_bundle_path(bundle_path=bundle)
        os.environ["REQUESTS_CA_BUNDLE"] = exported
    else:
        # An inherited REQUESTS_CA_BUNDLE would be picked up by per-request
        # verify paths (e.g. infer_external_chat) and could verify against an
        # unsuitable bundle; clear it so inference really does fall back to
        # the system trust store, as the warning above states.
        os.environ.pop("REQUESTS_CA_BUNDLE", None)
    try:
        yield bundle
    finally:
        try:
            if exported is not None:
                # The temp file may already be gone (e.g. a /tmp cleanup); a
                # missing file is fine, but any other deletion error must not
                # skip the environment restoration below.
                try:
                    os.unlink(exported)
                except FileNotFoundError:
                    pass
        finally:
            if previous is None:
                os.environ.pop("REQUESTS_CA_BUNDLE", None)
            else:
                os.environ["REQUESTS_CA_BUNDLE"] = previous


def combined_ca_bundle_path(*, bundle_path: str) -> str:
    """Return a temp-file path to *bundle_path* extended with the default trust store.

    requests replaces its entire trust store when REQUESTS_CA_BUNDLE points at
    a file, so a cluster/router-only bundle would break default-verify calls to
    public HTTPS endpoints; appending the default store's roots keeps both
    usable. The caller owns the returned file's lifetime.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix="-combined-ca.pem", delete=False, encoding="utf-8") as combined:
        try:
            with open(file=bundle_path, encoding="utf-8") as cluster_bundle:
                combined.write(cluster_bundle.read())
            with open(file=certifi.where(), encoding="utf-8") as default_bundle:
                combined.write("\n")
                combined.write(default_bundle.read())
        except BaseException:
            # A partially written bundle must not linger on disk; it is only
            # ever consumed through REQUESTS_CA_BUNDLE, so delete it and let
            # the construction failure propagate.
            combined.close()
            try:
                os.unlink(combined.name)
            except OSError:
                pass
            raise
    return combined.name
