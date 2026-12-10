# TLS scanner configuration, mirroring the openshift/release tls-scanner-run step
# (ci-operator/step-registry/tls/scanner/run/) used by the opendatahub-operator
# RHOAI E2E job.

from tests.ai_hub.image_constants import AiHubImages

# Registered in AiHubImages so scripts/generate_image_manifest.py includes it
# in the image manifest used by disconnected clusters for mirroring.
TLS_SCANNER_IMAGE: str = AiHubImages.TLS_SCANNER_TOOL
SCANNER_BINARY: str = "/usr/local/bin/tls-scanner"
SCANNER_DEFAULT_JOBS: int = 4

RESULTS_DIR: str = "/results"
RESULTS_JSON_FILE_NAME: str = "results.json"
RESULTS_CSV_FILE_NAME: str = "results.csv"
RESULTS_JUNIT_FILE_NAME: str = "junit_tls_scan.xml"
RESULTS_LOG_FILE_NAME: str = "scan.log"
RESULTS_OUTPUT_LOG_FILE_NAME: str = "output.log"
RESULTS_SCAN_DONE_FILE_NAME: str = "scan.done"
# Full in-container paths consumed by the conftest fixture; kept consistent
# with the *_FILE_NAME constants by TestResultsFilePaths.
RESULTS_JSON_FILE: str = f"{RESULTS_DIR}/{RESULTS_JSON_FILE_NAME}"
RESULTS_JUNIT_FILE: str = f"{RESULTS_DIR}/{RESULTS_JUNIT_FILE_NAME}"
RESULTS_SCAN_DONE_FILE: str = f"{RESULTS_DIR}/{RESULTS_SCAN_DONE_FILE_NAME}"
RESULTS_VOLUME_NAME: str = "results"

# Post-quantum cryptography readiness checks (TLS 1.3 and mlkem/mlkem25519).
PQC_CHECK: bool = True

SCANNER_CONTAINER_NAME: str = "scanner"
SCANNER_POD_NAME: str = "tls-scanner"
SCANNER_NAMESPACE_NAME: str = "ai-hub-tls-scanner"
SCANNER_POST_SCAN_KEEPALIVE: int = 120  # seconds the pod stays alive for artifact collection
SCANNER_TERMINAL_STATE_TIMEOUT: tuple[int, int] = (14400, 60)  # 4 hours, 60 seconds interval
SCANNER_FINAL_TERMINAL_STATE_TIMEOUT: tuple[int, int] = (300, 15)  # 5 minutes, 15 seconds interval

# Cluster-wide RBAC changes may take a moment to propagate.
RBAC_PROPAGATION_WAIT: int = 10  # seconds, same as the reference step

# Container waiting reasons that mean the scanner will never start scanning.
SCANNER_FATAL_WAITING_REASONS: tuple[str, ...] = (
    "ImagePullBackOff",
    "ErrImagePull",
    "CrashLoopBackOff",
    "CreateContainerConfigError",
)
