import datetime
import logging
import os
import pathlib
import re
import shutil
import traceback
from typing import Any

import pytest
import shortuuid
from _pytest.nodes import Node
from _pytest.reports import TestReport
from _pytest.runner import CallInfo
from _pytest.terminal import TerminalReporter
from kubernetes.dynamic import DynamicClient
from ocp_resources.cluster_service_version import ClusterServiceVersion
from ocp_resources.node import Node as OcpNode
from ocp_resources.resource import get_client
from pytest import (
    Collector,
    CollectReport,
    Config,
    FixtureDef,
    FixtureRequest,
    Item,
    Parser,
    Session,
)
from pytest_testconfig import config as py_config

from utilities.constants import KServeDeploymentType, OCIRegistry
from utilities.database import Database
from utilities.image_constants import SharedImages
from utilities.infra import get_dsci_applications_namespace, get_operator_distribution
from utilities.logger import separator, setup_logging
from utilities.must_gather_collector import (
    collect_rhoai_must_gather,
    get_base_dir,
    get_must_gather_collector_dir,
    set_must_gather_collector_directory,
    set_must_gather_collector_values,
)
from utilities.resources.cluster_policy_kyverno_io import ClusterPolicy as KyvernoClusterPolicy

LOGGER = logging.getLogger(name=__name__)
BASIC_LOGGER = logging.getLogger(name="basic")

# Add support to mark tests that does not have specific marking already, with tier2 marker
EXCLUDE_MARKERS_FROM_DEFAULT_TIER2: set[str] = {"smoke", "tier1", "tier2", "tier3", "pre_upgrade", "post_upgrade"}
# To include a component for default marking please add the component path to this list
DEFAULT_TIER2_MARKER_TEST_PATHS: tuple[str, ...] = (
    "tests/ai_hub",
    "tests/ai_safety",
    "tests/ai_gateway/models_as_a_service",
)


def pytest_addoption(parser: Parser) -> None:
    aws_group = parser.getgroup(name="AWS")
    buckets_group = parser.getgroup(name="Buckets")
    runtime_group = parser.getgroup(name="Runtime details")
    upgrade_group = parser.getgroup(name="Upgrade options")
    must_gather_group = parser.getgroup(name="MustGather")
    cluster_sanity_group = parser.getgroup(name="ClusterSanity")
    serving_arguments_group = parser.getgroup(name="Serving arguments")
    model_validation_automation_group = parser.getgroup(name="Model Validation Automation")
    hf_group = parser.getgroup(name="Hugging Face")
    model_registry_group = parser.getgroup(name="Model Registry options")
    # AWS config and credentials options
    aws_group.addoption(
        "--aws-secret-access-key",
        default=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        help="AWS secret access key",
    )
    aws_group.addoption(
        "--aws-access-key-id",
        default=os.environ.get("AWS_ACCESS_KEY_ID"),
        help="AWS access key id",
    )

    # Buckets options
    buckets_group.addoption(
        "--ci-s3-bucket-name",
        default=os.environ.get("CI_S3_BUCKET_NAME"),
        help="Ci S3 bucket name",
    )
    buckets_group.addoption(
        "--ci-s3-bucket-region",
        default=os.environ.get("CI_S3_BUCKET_REGION"),
        help="Ci S3 bucket region",
    )

    buckets_group.addoption(
        "--ci-s3-bucket-endpoint",
        default=os.environ.get("CI_S3_BUCKET_ENDPOINT"),
        help="Ci S3 bucket endpoint",
    )

    buckets_group.addoption(
        "--models-s3-bucket-name",
        default=os.environ.get("MODELS_S3_BUCKET_NAME"),
        help="Models S3 bucket name",
    )
    buckets_group.addoption(
        "--models-s3-bucket-region",
        default=os.environ.get("MODELS_S3_BUCKET_REGION"),
        help="Models S3 bucket region",
    )

    buckets_group.addoption(
        "--models-s3-bucket-endpoint",
        default=os.environ.get("MODELS_S3_BUCKET_ENDPOINT"),
        help="Models S3 bucket endpoint",
    )
    # Runtime options
    runtime_group.addoption(
        "--supported-accelerator-type",
        default=os.environ.get("SUPPORTED_ACCELERATOR_TYPE"),
        help="Supported accelerator type: nvidia, amd, gaudi, spyre, cpu_x86, cpu_power, cpu_z",
    )
    runtime_group.addoption(
        "--model-pvc-storage-class",
        default=os.environ.get("MODEL_PVC_STORAGE_CLASS"),
        help=(
            "StorageClass for model PVCs. Defaults to the cluster default storage class, "
            "except on amd where it defaults to lvms-vg1"
        ),
    )
    runtime_group.addoption(
        "--vllm-runtime-image",
        default=os.environ.get("VLLM_RUNTIME_IMAGE"),
        help="Specify the runtime image to use for the tests",
    )
    runtime_group.addoption(
        "--mlserver-runtime-image",
        default=os.environ.get("MLSERVER_RUNTIME_IMAGE"),
        help="Specify the runtime image to use for the tests",
    )
    runtime_group.addoption(
        "--triton-runtime-image",
        default=os.environ.get("TRITON_RUNTIME_IMAGE"),
        help="Specify the runtime image to use for the tests",
    )
    runtime_group.addoption(
        "--ovms-runtime-image",
        default=os.environ.get("OVMS_RUNTIME_IMAGE"),
        help="Specify the OVMS runtime image to use for the tests",
    )
    runtime_group.addoption(
        "--vllm-omni-runtime-image",
        default=os.environ.get("VLLM_OMNI_RUNTIME_IMAGE"),
        help="Specify the vLLM-Omni runtime image to use for tests (overrides template default)",
    )

    # OCI Registry options (vLLM modelcar)
    from tests.model_serving.model_runtime.vllm.modelcar.pytest_options import (
        register_modelcar_registry_pull_secret_options,
    )

    register_modelcar_registry_pull_secret_options(parser=parser)

    # Serving arguments options
    serving_arguments_group.addoption(
        "--serving-argument",
        default=os.environ.get("SERVING_ARGUMENTS"),
        help="Serving arguments to use for the tests",
    )

    # Model Validation Automation options
    model_validation_automation_group.addoption(
        "--model_car_yaml_path",
        default=os.environ.get("MODEL_YAML_PATH"),
        help="Path to the modelcar yaml file",
    )

    # Upgrade options
    upgrade_group.addoption(
        "--pre-upgrade",
        action="store_true",
        help="Run pre-upgrade tests",
    )
    upgrade_group.addoption(
        "--post-upgrade",
        action="store_true",
        help="Run post-upgrade tests",
    )
    upgrade_group.addoption(
        "--delete-pre-upgrade-resources",
        action="store_true",
        help="Delete pre-upgrade resources; useful when debugging pre-upgrade tests",
    )
    upgrade_group.addoption(
        "--upgrade-deployment-modes",
        help="Coma-separated str; specify inference service deployment modes tests to run in upgrade tests. "
        "If not set, all will be tested.",
    )
    must_gather_group.addoption(
        "--collect-must-gather",
        help="Indicate if must-gather should be collected on failure.",
        action="store_true",
        default=False,
    )

    # Cluster sanity options
    cluster_sanity_group.addoption(
        "--cluster-sanity-skip-check",
        help="Skip cluster_sanity check",
        action="store_true",
    )
    cluster_sanity_group.addoption(
        "--cluster-sanity-skip-rhoai-check",
        help="Skip RHOAI/ODH-related resources (DSCI and DSC) checks",
        action="store_true",
    )

    # KServe health check options
    kserve_health_group = parser.getgroup(name="KServe Health")
    kserve_health_group.addoption(
        "--skip-kserve-health-check",
        help="Skip KServe component health check",
        action="store_true",
    )

    # LLMD health check options
    llmd_health_group = parser.getgroup(name="LLMD Health")
    llmd_health_group.addoption(
        "--skip-llmd-health-check",
        help="Skip LLMD infrastructure dependency health check",
        action="store_true",
    )

    # HuggingFace options
    hf_group.addoption("--hf-access-token", default=os.environ.get("HF_ACCESS_TOKEN"), help="HF access token")
    # Model Registry options
    model_registry_group.addoption(
        "--custom-namespace",
        default=False,
        action="store_true",
        help="Indicates if the model registry tests are to be run against custom namespace",
    )


def _oci_image_volumes_supported() -> bool:
    """Return True if CRI-O >= 1.33 is present on the cluster (OCP 4.20+).

    OCI image volume subPath support (required by KServe modelcar) was added in CRI-O 1.33
    via https://github.com/cri-o/cri-o/pull/9050. On CRI-O 1.32 (OCP 4.19) image volumes
    are accepted by the API server but silently not mounted.
    """
    node = next(OcpNode.get(client=get_client()), None)
    if not node:
        return False
    runtime: str = node.instance.status.nodeInfo.containerRuntimeVersion  # e.g. "cri-o://1.32.13-..."
    match = re.search(r"cri-o://(\d+)\.(\d+)", runtime)
    if match:
        return (int(match.group(1)), int(match.group(2))) >= (1, 33)
    return False


def pytest_cmdline_main(config: Any) -> None:
    config.option.basetemp = py_config["tmp_base_dir"] = f"{config.option.basetemp}-{shortuuid.uuid()}"


def _kyverno_replace_image_registry_policy_exists() -> bool:
    """Return True if the Kyverno replace-image-registry ClusterPolicy is active on the cluster."""
    try:
        return KyvernoClusterPolicy(client=get_client(), name="replace-image-registry").exists
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(session: Session, config: Config, items: list[Item]) -> None:
    """
    Pytest fixture to filter or re-order the items in-place.

    Filters upgrade tests based on '--pre-upgrade' / '--post-upgrade' option and marker.
    If `--upgrade-deployment-modes` option is set, only tests with the specified deployment modes will be added.
    """

    def _add_upgrade_test(_item: Item, _upgrade_deployment_modes: list[str]) -> bool:
        """
        Add upgrade test to the list of tests to run.

        Args:
            _item (Item): The test item.
            _upgrade_deployment_modes (list[str]): The deployment modes to test.

        Returns:
            True if the test should be added, False otherwise.

        """
        if not _upgrade_deployment_modes:
            return True

        return any(keyword for keyword in _item.keywords if keyword in _upgrade_deployment_modes)

    pre_upgrade_tests: list[Item] = []
    post_upgrade_tests: list[Item] = []
    non_upgrade_tests: list[Item] = []
    upgrade_deployment_modes: list[str] = []

    run_pre_upgrade_tests: str | None = config.getoption(name="pre_upgrade")
    run_post_upgrade_tests: str | None = config.getoption(name="post_upgrade")
    if config_upgrade_deployment_modes := config.getoption(name="upgrade_deployment_modes"):
        upgrade_deployment_modes = config_upgrade_deployment_modes.split(",")

    for item in items:
        if "pre_upgrade" in item.keywords and _add_upgrade_test(
            _item=item, _upgrade_deployment_modes=upgrade_deployment_modes
        ):
            pre_upgrade_tests.append(item)
            # Add support to be able to reuse tests in both upgrade and fresh install scenarios
            if "install" in item.keywords:
                non_upgrade_tests.append(item)
            if "post_upgrade" in item.keywords:
                post_upgrade_tests.append(item)
        elif "post_upgrade" in item.keywords and _add_upgrade_test(
            _item=item, _upgrade_deployment_modes=upgrade_deployment_modes
        ):
            post_upgrade_tests.append(item)
            # Add support to be able to reuse tests in both upgrade and fresh install scenarios
            if "install" in item.keywords:
                non_upgrade_tests.append(item)
            if "pre_upgrade" in item.keywords:
                pre_upgrade_tests.append(item)
        else:
            non_upgrade_tests.append(item)

    original_items = list(items)

    if run_pre_upgrade_tests and run_post_upgrade_tests:
        items[:] = list(dict.fromkeys(pre_upgrade_tests + post_upgrade_tests))
    elif run_pre_upgrade_tests:
        items[:] = pre_upgrade_tests
    elif run_post_upgrade_tests:
        items[:] = post_upgrade_tests
    else:
        items[:] = non_upgrade_tests

    remaining_set = set(items)
    deselected = [item for item in original_items if item not in remaining_set]
    if deselected:
        config.hook.pytest_deselected(items=deselected)

    if not config.getoption("--collect-only") and not config.getoption("--setup-plan"):
        if not _oci_image_volumes_supported():
            oci_deselected = [item for item in items if "requires_oci_image_volumes" in item.keywords]
            if oci_deselected:
                items[:] = [item for item in items if "requires_oci_image_volumes" not in item.keywords]
                config.hook.pytest_deselected(items=oci_deselected)
        if _kyverno_replace_image_registry_policy_exists():
            mirroring_deselected = [item for item in items if "no_image_registry_mirroring" in item.keywords]
            if mirroring_deselected:
                items[:] = [item for item in items if "no_image_registry_mirroring" not in item.keywords]
                config.hook.pytest_deselected(items=mirroring_deselected)

    _add_default_tier2_marker(items=items)


def _add_default_tier2_marker(items: list[Item]) -> None:
    """Add tier2 marker to tests that lack any tier/smoke/upgrade marker, for specific components."""
    for item in items:
        if not any(item.nodeid.startswith(path) for path in DEFAULT_TIER2_MARKER_TEST_PATHS):
            continue

        item_markers = {mark.name for mark in item.iter_markers()}
        if not item_markers & EXCLUDE_MARKERS_FROM_DEFAULT_TIER2:
            item.add_marker(marker=pytest.mark.tier2)


def pytest_sessionstart(session: Session) -> None:
    log_file = session.config.getoption(name="log_file") or "pytest-tests.log"
    tests_log_file = os.path.join(get_base_dir(), log_file)
    thread_name = os.environ.get("PYTEST_XDIST_WORKER", "")

    # Get log level and convert to integer if it's a string
    log_cli_level = session.config.getoption(name="log_cli_level")
    if log_cli_level and isinstance(log_cli_level, str):
        log_level = getattr(logging, log_cli_level.upper(), logging.INFO)
    else:
        log_level = log_cli_level or logging.INFO

    # Clean up old log file BEFORE setting up logging
    if os.path.exists(tests_log_file):
        pathlib.Path(tests_log_file).unlink()

    # Default behavior: enable console unless explicitly disabled
    enable_console_value = True  # Default to console enabled

    # Check for explicit -o log_cli option in command line overrides
    try:
        overrides = getattr(session.config.option, "override_ini", []) or []
        log_cli_override = next((override for override in overrides if override.startswith("log_cli=")), None)

        if log_cli_override:
            value = log_cli_override.split("=", 1)[1].lower()
            enable_console_value = value not in ("false", "0", "no", "off")

    except Exception as e:  # noqa: BLE001
        # If there's any issue with option detection, fall back to default behavior
        LOGGER.error(f"Error detecting log_cli option: {e}")
        enable_console_value = True

    # Setup logging before any other operations
    session.config.option.log_listener = setup_logging(
        log_file=tests_log_file,
        log_level=log_level,
        thread_name=thread_name,
        enable_console=enable_console_value,
    )

    # Now safe to log after configuration is applied (only to file when console disabled)
    LOGGER.info(f"Writing tests log to {tests_log_file}")

    if session.config.getoption("--collect-must-gather"):
        session.config.option.must_gather_db = Database()
    must_gather_dict = set_must_gather_collector_values()
    shutil.rmtree(
        path=must_gather_dict["must_gather_base_directory"],
        ignore_errors=True,
    )

    # Swap the SeaweedFS and OCI registry images to their ppc64le-capable variants on Power clusters.
    if session.config.getoption("--collect-only") or session.config.getoption("--setup-plan"):
        return

    # Since clusters are not heterogeneous, all nodes share the same architecture
    nodes = list(OcpNode.get(client=get_client()))
    if nodes:
        cluster_architecture = nodes[0].instance.status.nodeInfo.architecture
        py_config["cluster_architecture"] = cluster_architecture
        if cluster_architecture == "ppc64le":
            LOGGER.info(f"{cluster_architecture} cluster detected, using ppc64le SeaweedFS and OCI registry images")
            SharedImages.SEAWEEDFS = SharedImages.SEAWEEDFS_PPC64LE
            OCIRegistry.PodConfig.REGISTRY_IMAGE = SharedImages.DISTRIBUTION_REGISTRY_PPC64LE


def pytest_collection_finish(session: Session) -> None:
    config = session.config
    if config.getoption("--collect-only") or config.getoption("--setup-plan"):
        LOGGER.info("Skipping global config update for collect-only or setup-plan")
        return
    if session.items:
        for item in session.items:
            item_markers = {mark.name for mark in item.iter_markers()}
            if "cluster_health" not in item_markers or item_markers & {"operator_health", "component_health"}:
                break
        else:
            LOGGER.info("Skipping global config update for cluster_health-only run (DSC not required)")
            return
    updated_global_config(admin_client=get_client(), config=config)


def updated_global_config(admin_client: DynamicClient, config: Config) -> None:
    """
    Updates the global config with the distribution, applications namespace, and model registry namespace.
    Args:
        admin_client: The admin client to use to get resources.
    Returns:
        None
    """
    distribution = get_operator_distribution(client=admin_client)
    if distribution == "Open Data Hub":
        py_config["distribution"] = "upstream"
        # override the operator namespace
        py_config["operator_namespace"] = "opendatahub-operators"

    elif distribution.startswith("OpenShift AI"):
        py_config["distribution"] = "downstream"
    else:
        pytest.exit(f"Unknown distribution: {distribution}")

    py_config["applications_namespace"] = get_dsci_applications_namespace(client=admin_client)


def pytest_fixture_setup(fixturedef: FixtureDef[Any], request: FixtureRequest) -> None:
    LOGGER.info(f"Executing {fixturedef.scope} fixture: {fixturedef.argname}")


def pytest_runtest_setup(item: Item) -> None:
    """
    Performs the following actions:
    1. Updates global config (`updated_global_config`)
    2. Adds `fail_if_missing_dependent_operators` fixture for Serverless tests.
    3. Adds fixtures to enable KServe/model mesh in DSC for model server tests.
    """
    BASIC_LOGGER.info(f"\n{separator(symbol_='-', val=item.name)}")
    BASIC_LOGGER.info(f"{separator(symbol_='-', val='SETUP')}")
    if item.config.getoption("--collect-must-gather"):
        # set must-gather collection directory:
        set_must_gather_collector_directory(item=item, directory_path=get_must_gather_collector_dir())

        # At the begining of setup work, insert current epoch time into the database to indicate test
        # start time

        try:
            db = item.config.option.must_gather_db
            db.insert_test_start_time(
                test_name=f"{item.fspath}::{item.name}",
                start_time=int(datetime.datetime.now().timestamp()),
            )
        except Exception as db_exception:  # noqa: BLE001
            LOGGER.error(f"Database error: {db_exception}. Must-gather collection may not be accurate")

    if KServeDeploymentType.RAW_DEPLOYMENT.lower() in item.keywords:
        item.fixturenames.insert(0, "enabled_kserve_in_dsc")

    elif KServeDeploymentType.MODEL_MESH.lower() in item.keywords:
        item.fixturenames.insert(0, "enabled_modelmesh_in_dsc")


def pytest_runtest_call(item: Item) -> None:
    BASIC_LOGGER.info(f"{separator(symbol_='-', val='CALL')}")


def pytest_runtest_teardown(item: Item) -> None:
    BASIC_LOGGER.info(f"{separator(symbol_='-', val='TEARDOWN')}")
    # reset must-gather collector after each tests
    py_config["must_gather_collector"]["collector_directory"] = py_config["must_gather_collector"][
        "must_gather_base_directory"
    ]


def pytest_report_teststatus(report: CollectReport, config: Config) -> None:
    test_name = report.head_line
    when = report.when
    call_str = "call"
    if report.passed:
        if when == call_str:
            BASIC_LOGGER.info(f"\nTEST: {test_name} STATUS: \033[0;32mPASSED\033[0m")

    elif report.skipped:
        BASIC_LOGGER.info(f"\nTEST: {test_name} STATUS: \033[1;33mSKIPPED\033[0m")

    elif report.failed:
        if when != call_str:
            BASIC_LOGGER.info(f"\nTEST: {test_name} [{when}] STATUS: \033[0;31mERROR\033[0m")
        else:
            BASIC_LOGGER.info(f"\nTEST: {test_name} STATUS: \033[0;31mFAILED\033[0m")


def pytest_sessionfinish(session: Session, exitstatus: int) -> None:
    session.config.option.log_listener.stop()
    if session.config.option.setupplan or session.config.option.collectonly:
        return
    if session.config.getoption("--collect-must-gather"):
        db = session.config.option.must_gather_db
        file_path = db.database_file_path
        LOGGER.info(f"Removing database file path {file_path}")
        if os.path.exists(file_path):
            os.remove(file_path)
        # clean up the empty folders
    collector_directory = py_config["must_gather_collector"]["must_gather_base_directory"]
    if os.path.exists(collector_directory):
        for root, dirs, files in os.walk(collector_directory, topdown=False):
            for _dir in dirs:
                dir_path = os.path.join(root, _dir)
                if not os.listdir(dir_path):
                    shutil.rmtree(path=dir_path, ignore_errors=True)
    LOGGER.info(f"Deleting pytest base dir {session.config.option.basetemp}")
    shutil.rmtree(path=session.config.option.basetemp, ignore_errors=True)

    reporter: TerminalReporter | None = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter:
        reporter.summary_stats()


def calculate_must_gather_timer(test_start_time: int) -> int:
    default_duration = 300
    if test_start_time > 0:
        duration = int(datetime.datetime.now().timestamp()) - test_start_time
        return duration if duration > 60 else default_duration
    else:
        LOGGER.warning(f"Could not get start time of test. Collecting must-gather for last {default_duration}s")
        return default_duration


def get_all_node_markers(node: Node) -> list[str]:
    return [mark.name for mark in list(node.iter_markers())]


def is_skip_must_gather(node: Node) -> bool:
    return "skip_must_gather" in get_all_node_markers(node=node)


def pytest_exception_interact(node: Item | Collector, call: CallInfo[Any], report: TestReport | CollectReport) -> None:
    LOGGER.error(report.longreprtext)
    if node.config.getoption("--collect-must-gather") and not is_skip_must_gather(node=node):
        test_name = f"{node.fspath}::{node.name}"
        LOGGER.info(f"Must-gather collection is enabled for {test_name}.")

        try:
            db = node.config.option.must_gather_db
            test_start_time = db.get_test_start_time(test_name=test_name)
        except Exception as db_exception:  # noqa: BLE001
            test_start_time = 0
            LOGGER.warning(f"Error: {db_exception} in accessing database.")

        try:
            collect_rhoai_must_gather(
                base_file_name=f"mg-{test_start_time}",
                since=calculate_must_gather_timer(test_start_time=test_start_time),
                target_dir=os.path.join(get_must_gather_collector_dir(), "pytest_exception_interact"),
            )

        except Exception as current_exception:  # noqa: BLE001
            LOGGER.warning(f"Failed to collect logs: {test_name}: {current_exception} {traceback.format_exc()}")


@pytest.fixture(scope="package")
def fail_if_missing_dependent_operators(admin_client: DynamicClient) -> None:
    if dependent_operators := py_config.get("dependent_operators"):
        missing_operators: list[str] = []

        for operator_name in dependent_operators.split(","):
            csvs = list(
                ClusterServiceVersion.get(
                    client=admin_client,
                    namespace=py_config["applications_namespace"],
                )
            )

            LOGGER.info(f"Verifying if {operator_name} is installed")
            for csv in csvs:
                if csv.name.startswith(operator_name):
                    if csv.status == csv.Status.SUCCEEDED:
                        break

                    else:
                        missing_operators.append(
                            f"Operator {operator_name} is installed but CSV is not in {csv.Status.SUCCEEDED} state"
                        )

            else:
                missing_operators.append(f"{operator_name} is not installed")

        if missing_operators:
            pytest.fail(str(missing_operators))

    else:
        LOGGER.info("No dependent operators to verify")
