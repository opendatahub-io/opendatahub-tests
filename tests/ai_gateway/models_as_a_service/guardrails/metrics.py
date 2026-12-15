"""Read live Praxis and echo-model counters without adding a recording backend."""

import re
from collections import Counter
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from typing import Any

import portforward
import pytest
import requests
from kubernetes.dynamic import DynamicClient
from ocp_resources.deployment import Deployment
from ocp_resources.pod import Pod
from timeout_sampler import TimeoutSampler

from tests.ai_gateway.models_as_a_service.guardrails.constants import ECHO_SIM_PORT
from tests.ai_gateway.models_as_a_service.praxis.constants import LEGACY_IPP_POST_PROCESSING_NAME_BASE
from utilities.constants import MAAS_GATEWAY_NAMESPACE
from utilities.resources.llm_inference_service import LLMInferenceService

ATTEMPTS = "praxis_ai_guardrail_callout_attempts_total"
RESULTS = "praxis_ai_guardrail_callout_results_total"
MODEL_REQUESTS = "vllm:e2e_request_latency_seconds_count"


def _samples(exposition: str, metric: str) -> Generator[tuple[dict[str, str], int]]:
    """Read integer counters with the labels used by these two exporters."""
    for match in re.finditer(rf"^{re.escape(metric)}\{{([^\n]*)\}}[ \t]+(\S+)", exposition, re.MULTILINE):
        labels = dict(re.findall(r'(\w+)="([^"]*)"', match[1]))
        value = float(match[2])
        assert value.is_integer() and value >= 0, f"Invalid counter value for {metric}: {value}"
        yield labels, int(value)


@dataclass
class GuardrailTraffic:
    """Compare counters around one request on an otherwise idle MaaS gateway."""

    client: DynamicClient
    session: requests.Session
    model: LLMInferenceService
    metrics_token: str = field(repr=False)

    def _scrape(self, pod: Pod, port: int, scheme: str, authenticated: bool = False) -> str:
        pod_name, namespace = pod.name, pod.namespace
        assert pod_name and namespace, "Metrics scrape requires a named pod and namespace"
        with portforward.forward(
            pod_or_service=pod_name,
            namespace=namespace,
            from_port=0,
            to_port=port,
            waiting=20,
        ) as forwarder:
            response = self.session.get(
                url=f"{scheme}://localhost:{forwarder.from_port}/metrics",
                headers={"Authorization": f"Bearer {self.metrics_token}"} if authenticated else {},
                timeout=15,
            )
            response.raise_for_status()
            return response.text

    def _extproc_pods(self, selector: str) -> list[Pod]:
        return list(Pod.get(client=self.client, namespace=MAAS_GATEWAY_NAMESPACE, label_selector=selector))

    def _snapshot(self, *, before_request: bool = False) -> dict[tuple[str, int], Counter[tuple[str, ...]]]:
        deployment = Deployment(
            client=self.client, name=LEGACY_IPP_POST_PROCESSING_NAME_BASE, namespace=MAAS_GATEWAY_NAMESPACE
        ).instance
        selector = ",".join(f"{key}={value}" for key, value in deployment.spec.selector.matchLabels.items())
        # Deployment availability can precede the previous pods finishing their drain.
        # Only wait before sending: never retry a measured chat or hide a mid-request rollout.
        if before_request:
            for extproc_pods in TimeoutSampler(wait_timeout=120, sleep=2, func=self._extproc_pods, selector=selector):
                if len(extproc_pods) == deployment.spec.replicas and all(
                    not pod.instance.metadata.get("deletionTimestamp")
                    and any(
                        condition.type == "Ready" and condition.status == "True"
                        for condition in pod.instance.status.conditions or []
                    )
                    for pod in extproc_pods
                ):
                    break
        else:
            extproc_pods = self._extproc_pods(selector=selector)
        assert extproc_pods and len(extproc_pods) == deployment.spec.replicas, "ExtProc pod set is not stable"
        metrics_port = next(
            port.containerPort
            for container in deployment.spec.template.spec.containers
            for port in container.ports or []
            if port.name == "metrics"
        )
        snapshot: dict[tuple[str, int], Counter[tuple[str, ...]]] = {}
        uninstrumented_pods = []
        for pod in extproc_pods:
            instance = pod.instance
            exposition = self._scrape(pod=pod, port=metrics_port, scheme="http", authenticated=True)
            attempts = {
                labels["phase"]: value
                for labels, value in _samples(exposition, ATTEMPTS)
                if labels.get("provider") == "nemo"
            }
            if not attempts:
                uninstrumented_pods.append(pod.name)
                continue
            assert set(attempts) == {"request", "response"}, f"Incomplete NeMo attempt series: {attempts}"
            counters: Counter[tuple[str, ...]] = Counter({
                (ATTEMPTS, phase): value for phase, value in attempts.items()
            })
            counters.update({
                (RESULTS, labels["phase"], labels["result"]): value
                for labels, value in _samples(exposition, RESULTS)
                if labels.get("provider") == "nemo"
            })
            restarts = sum(status.restartCount for status in instance.status.containerStatuses)
            snapshot[(instance.metadata.uid, restarts)] = counters

        if before_request and len(uninstrumented_pods) == len(extproc_pods):
            pytest.skip("Praxis ExtProc does not export the seeded NeMo counters from praxis-proxy/ai#2378")
        assert not uninstrumented_pods, f"Missing NeMo counters from ExtProc pods: {uninstrumented_pods}"

        model_pods = [
            pod
            for pod in Pod.get(
                client=self.client,
                namespace=self.model.namespace,
                label_selector=(
                    f"app.kubernetes.io/part-of=llminferenceservice,app.kubernetes.io/name={self.model.name}"
                ),
            )
            if any(container.name == "main" for container in pod.instance.spec.containers)
        ]
        assert len(model_pods) == 1, "Expected exactly one echo-model pod"
        model_pod = model_pods[0]
        instance = model_pod.instance
        exposition = self._scrape(pod=model_pod, port=ECHO_SIM_PORT, scheme="https")
        restarts = sum(status.restartCount for status in instance.status.containerStatuses)
        model_samples = list(_samples(exposition, MODEL_REQUESTS))
        assert model_samples, f"Echo model did not expose {MODEL_REQUESTS}; run a successful chat before measuring"
        model_counts: Counter[tuple[str, ...]] = Counter()
        model_counts[(MODEL_REQUESTS,)] = sum(value for _, value in model_samples)
        snapshot[(instance.metadata.uid, restarts)] = model_counts
        return snapshot

    def post(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        nemo: Mapping[str, str | frozenset[str]],
        model_requests: int,
    ) -> requests.Response:
        """Send one chat and verify the exact NeMo outcomes and model request count.

        Args:
            url: MaaS chat completions URL.
            headers: Client request headers and API key.
            payload: Chat completions body.
            nemo: Expected callout result(s) by phase. Omitted phases must have zero attempts.
            model_requests: Number of expected echo-model requests.

        Returns:
            The gateway response.
        """
        before = self._snapshot(before_request=True)
        response = self.session.post(url=url, headers=headers, json=payload, timeout=60)
        after = self._snapshot()
        assert before.keys() == after.keys(), "Cannot compare guardrail counters across pod replacements or restarts"

        observed: Counter[tuple[str, ...]] = Counter()
        for pod, counters in after.items():
            assert before[pod] <= counters, "A counter reset during the request"
            observed.update(counters - before[pod])

        expected: Counter[tuple[str, ...]] = Counter()
        expected[(MODEL_REQUESTS,)] = model_requests
        for phase, result in nemo.items():
            expected[(ATTEMPTS, phase)] = 1
            if isinstance(result, str):
                expected[(RESULTS, phase, result)] = 1
            else:
                matching_results = [(RESULTS, phase, label) for label in result if observed[(RESULTS, phase, label)]]
                assert len(matching_results) == 1, f"Expected one of {sorted(result)} for {phase}; got {observed}"
                expected[matching_results[0]] = 1
        assert observed == expected, f"Unexpected chat counter deltas: {observed}; expected {expected}"
        return response
