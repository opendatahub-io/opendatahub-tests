"""Estimated prefix cache configuration for single-node LLMInferenceService."""

import yaml

from .config_models import GraniteHfSpyreConfig, TinyLlamaS3GpuConfig


class EstimatedPrefixCacheConfig(TinyLlamaS3GpuConfig):
    """Single-node estimated prefix cache — TinyLlama via S3, 2 GPU replicas."""

    enable_auth = True
    validate_aws_config = True
    name = "llmisvc-estimated-prefix"
    replicas = 2
    min_gpus_per_node = 2

    # 2 single-node replicas, both are InferencePool members
    expected_vllm_pod_count = 2
    expected_inference_pool_pod_count = 2

    block_size = 64
    hash_algo = "sha256"
    hash_seed = "42"

    @classmethod
    def container_env(cls):
        return [
            {"name": "MODEL_NAME", "value": cls.model_name},
            {"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"},
            {"name": "PYTHONHASHSEED", "value": cls.hash_seed},
            {
                "name": "VLLM_ADDITIONAL_ARGS",
                "value": (
                    f"--prefix-caching-hash-algo {cls.hash_algo} --block-size {cls.block_size}"
                    " --enable-auto-tool-choice --tool-call-parser hermes"
                ),
            },
        ]

    @classmethod
    def _scheduler_config(cls):
        """EndpointPickerConfig — estimated prefix cache scorer plugin."""
        return {
            "apiVersion": "inference.networking.x-k8s.io/v1alpha1",
            "kind": "EndpointPickerConfig",
            "plugins": [
                {
                    "type": "prefix-cache-scorer",
                    "parameters": {
                        "blockSize": cls.block_size,
                        "maxPrefixBlocksToMatch": 256,
                        "lruCapacityPerServer": 31250,
                    },
                }
            ],
            "schedulingProfiles": [
                {
                    "name": "default",
                    "plugins": [{"pluginRef": "prefix-cache-scorer", "weight": 5.0}],
                }
            ],
        }

    @classmethod
    def router_config(cls):
        return {
            "scheduler": {
                "template": {
                    "containers": [
                        {
                            "name": "main",
                            "args": [
                                "--v=4",
                                "--pool-name",
                                "{{ ChildName .ObjectMeta.Name `-inference-pool` }}",
                                "--pool-namespace",
                                "{{ .ObjectMeta.Namespace }}",
                                "--pool-group",
                                "inference.networking.k8s.io",
                                "--zap-encoder",
                                "json",
                                "--grpc-port",
                                "9002",
                                "--grpc-health-port",
                                "9003",
                                "--secure-serving",
                                "--model-server-metrics-scheme",
                                "https",
                                "--cert-path",
                                "/var/run/kserve/tls",
                                "--config-text",
                                yaml.dump(cls._scheduler_config()),
                            ],
                        }
                    ],
                }
            },
            "route": {},
            "gateway": {},
        }


class EstimatedPrefixCacheSpyreConfig(GraniteHfSpyreConfig, EstimatedPrefixCacheConfig):
    """Single-node estimated prefix cache on IBM Spyre — Granite 3.3 8B via HuggingFace, 2 replicas.

    Model, storage, accelerator and resources come from GraniteHfSpyreConfig; the scheduler
    EndpointPickerConfig and cache parameters come from EstimatedPrefixCacheConfig. Auth is off
    because RHCL/Kuadrant is not available on ppc64le clusters.
    """

    enable_auth = False
    name = "llmisvc-estimated-prefix-spyre"
    # Each replica takes 1 Spyre card; replicas may land on different nodes.
    min_gpus_per_node = 1
    min_total_gpus = 2
    # vllm-spyre recomputes prompts even when the block manager finds cached blocks
    # ("0 reusable blocks in cache") and never increments prefix_cache_hits_total, so only routing is verifiable.
    verify_cache_hits = False

    @classmethod
    def _scheduler_config(cls):
        """Add the explicit profile handler and picker plugins required by the Spyre scheduler."""
        config = super()._scheduler_config()
        config["plugins"] = [{"type": "single-profile-handler"}, *config["plugins"], {"type": "max-score-picker"}]
        config["schedulingProfiles"][0]["plugins"].append({"pluginRef": "max-score-picker"})
        return config

    @classmethod
    def router_config(cls):
        router = super().router_config()
        router["scheduler"]["template"]["containers"][0]["ports"] = [
            {"name": "grpc", "containerPort": 9002, "protocol": "TCP"},
            {"name": "grpc-health", "containerPort": 9003, "protocol": "TCP"},
            {"name": "metrics", "containerPort": 9090, "protocol": "TCP"},
        ]
        return router

    @classmethod
    def container_env(cls):
        return [
            {"name": "MODEL_NAME", "value": cls.model_name},
            {"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"},
            {"name": "PYTHONHASHSEED", "value": cls.hash_seed},
            {
                "name": "VLLM_ADDITIONAL_ARGS",
                "value": (
                    f"{cls.vllm_args} --enable-prefix-caching "
                    f"--prefix-caching-hash-algo {cls.hash_algo} --block-size {cls.block_size}"
                ),
            },
        ]
