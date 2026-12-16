DEFAULT_INPUT = [
            {
                "name": "Func/StatefulPartitionedCall/input/_0:0",
                "shape": [1, 30],
                "datatype": "FP32",
                "data": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30],
            }
        ]

INFER_ENDPOINT = "v2/models/$model_name/infer"
RESPONSE_FIELD_MAP = {
        "response_output": "output",
    }
# Matches any JSON serialization of a number in [0, 1]: signed zero (-0.0), exact
# one (1, 1.0, 1e-03), proper fractions (0.25, 0.5e-2) and scaled mantissas
# (1e-05, 2.5e-05). Out-of-range values (2.0, -0.25, 1.0002) and values pushed
# beyond 1 by a positive exponent (0.5e+1, 1e05) do not match.
PROBABILITY_PATTERN = (
    r"(?:"
    r"-?0(?:\.0+)?(?:[eE][-+]?\d+)?"  # zero, including -0.0
    r"|1(?:\.0+)?(?:[eE](?:-\d+|\+?0+))?"  # exactly one, including 1.0 and 1e-03
    r"|0\.\d+(?:[eE](?:-\d+|\+?0+))?"  # 0.xxx, exponents may not exceed 1
    r"|[1-9](?:\.\d+)?[eE]-\d*[1-9]\d*"  # mantissa >= 1 scaled below 1 (1e-05)
    r")"
)
DEFAULT_HTTP_QUERY = {
    "endpoint": INFER_ENDPOINT,
    "header": "Content-type:application/json",
    "body": '{"inputs": $query_input}',
    "response_fields_map": RESPONSE_FIELD_MAP,
}
DEFAULT_FORM_QUERY = {
                "endpoint": INFER_ENDPOINT,
                "header": "application/x-www-form-urlencoded",
                "body": '$query_input',
                "response_fields_map": RESPONSE_FIELD_MAP,
            }

OPENVINO_INFERENCE_CONFIG = {
    "support_multi_default_queries": True,
    "default_query_model": {
        "infer": {
            "query_input": DEFAULT_INPUT,
            "query_output": {
                "response_output": r'{"model_name":"${model_name}__isvc-[0-9a-z]+","model_version":"1",'
                r'"outputs":\[{"name":"Func/StatefulPartitionedCall/output/_13:0","datatype":"FP32",'
                r'"shape":\[1,1\],"data":\[0\]}]}',
            },
            "use_regex": True
        },
        "infer-vehicle-detection": {
            "query_input": "@utilities/manifests/openvino/vehicle-detection-inputs.txt",
            "query_output": r'{"model_name":"${model_name}__isvc-[0-9a-z]+","model_version":"1","outputs":\[{"name":"detection_out","datatype":"FP32","shape":\[1,1,200,7\],"data":\[.*\]}\]}',
            "use_regex": True
        },
        "infer-mnist": {
            "query_input": "@utilities/manifests/openvino/mnist-input.json",
            "query_output": r'{"model_name":"${model_name}","model_version":"1","outputs":\[{"name":"Plus214_Output_0","shape":\[1,10\],"datatype":"FP32","data":\[.*\]}\]}',
            "use_regex": True
        },
        "age-gender-recognition": {
            "query_input": "@utilities/manifests/openvino/age-gender-input.json",
            # Field order inside each output object is not significant in JSON, and
            # probabilities may serialize as 1.0, 0.1234 or 1e-05, so each output
            # object is validated with order-agnostic lookaheads scoped to the object
            # (no nested braces inside an output object) and a generic float pattern.
            "query_output": (
                r'{"model_name":".*","model_version":".*","outputs":\['
                r'(?=.*\{(?=[^{}]*"name":"age_conv3")(?=[^{}]*"shape":\[1,1,1,1\])'
                r'(?=[^{}]*"datatype":"FP32")(?=[^{}]*"data":\[\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\])'
                r'[^{}]*\})'
                r'(?=.*\{(?=[^{}]*"name":"prob")(?=[^{}]*"shape":\[1,2,1,1\])'
                r'(?=[^{}]*"datatype":"FP32")'
                r'(?=[^{}]*"data":\[' + PROBABILITY_PATTERN + r',' + PROBABILITY_PATTERN + r'\])'
                r'[^{}]*\})'
                r'.*\]\}'
            ),
            "use_regex": True
        },

    },
    "infer": {
        "http": DEFAULT_HTTP_QUERY,
    },
    "infer-vehicle-detection":
        {
            "http": DEFAULT_FORM_QUERY,
        },
    "infer-mnist": {
            "http": {
                "endpoint": "v2/models/$model_name/infer",
                "header": "application/x-www-form-urlencoded",
                "body": '$query_input',
                "response_fields_map": {
                    "response_output": "output",
                },
            },
        },
    "age-gender-recognition":
        {
            "http": {
                "endpoint": "v2/models/$model_name/infer",
                "header": "Content-type:application/json",
                "body": '$query_input',
                "response_fields_map": {
                    "response_output": "output",
                },
            },
        }
}

OPENVINO_KSERVE_INFERENCE_CONFIG = {
    "default_query_model": {
        "query_input": DEFAULT_INPUT,
        "query_output": {
            "response_output": '{"model_name":"$model_name","model_version":"1",'
            '"outputs":[{"name":"Func/StatefulPartitionedCall/output/_13:0","shape":[1,1],'
            '"datatype":"FP32","data":[0.0]}]}',
        },
    },
    "infer": {
        "http": DEFAULT_HTTP_QUERY,
    },
}
