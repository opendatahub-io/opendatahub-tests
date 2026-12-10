import pytest

from tests.ai_hub.tls_scanner.utils import ScannerRun


@pytest.mark.tier1
@pytest.mark.tls
class TestTlsScanner:
    def test_ai_hub_pods_tls_compliant(self, tls_scanner_run: ScannerRun):
        """Verify AI Hub namespace pods pass TLS scanning, including PQC readiness."""
        tls_scanner_run.assert_compliant()
