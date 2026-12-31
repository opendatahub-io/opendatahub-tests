"""Regression tests for the age-gender-recognition v2 infer response matcher.

The matcher is a regex: these tests pin its behavior without needing a cluster.
"""

import json
import re

import pytest

from utilities.manifests import openvino

pytestmark = [pytest.mark.tier3]

AGE_GENDER_QUERY_OUTPUT: str = openvino.OPENVINO_INFERENCE_CONFIG["default_query_model"]["age-gender-recognition"][
    "query_output"
]


def _response(prob_data_json: str) -> str:
    """Serialize a v2 infer response whose ``prob`` data array is inserted verbatim.

    Args:
        prob_data_json: JSON text of the ``prob`` output data array, inserted without
            normalization so exact number serializations are preserved.

    Returns:
        JSON text in the compact form the inference utils compare against.
    """
    response = json.dumps({
        "model_name": "age-gender-recognition__isvc-abc12",
        "model_version": "1",
        "outputs": [
            {"name": "age_conv3", "datatype": "FP32", "shape": [1, 1, 1, 1], "data": [25.0]},
            {"name": "prob", "datatype": "FP32", "shape": [1, 2, 1, 1], "data": "@@PROB_DATA@@"},
        ],
    }).replace(" ", "")
    return response.replace('"@@PROB_DATA@@"', prob_data_json)


def _assert_response_accepted(accepted: bool, prob_data_json: str) -> None:
    """Assert the matcher decision for a response carrying the given ``prob`` data.

    Args:
        accepted: Expected matcher decision.
        prob_data_json: JSON text of the ``prob`` output data array.
    """
    matched = re.search(AGE_GENDER_QUERY_OUTPUT, _response(prob_data_json)) is not None
    assert matched is accepted


@pytest.mark.parametrize(
    "prob_data_json",
    [
        pytest.param("[1.0,0.0]", id="test_exact_one_and_zero"),
        pytest.param("[0.9412,0.0588]", id="test_fractional_probabilities"),
        pytest.param("[1e-05,0.99999]", id="test_scientific_notation"),
        pytest.param("[-0.0,1.0]", id="test_signed_zero"),
        pytest.param("[0,1]", id="test_plain_integer_zero_and_one"),
        pytest.param("[1.0e-03,0.999]", id="test_one_scaled_down_by_exponent"),
        pytest.param("[2.5e-05,0.999975]", id="test_mantissa_scaled_below_one"),
    ],
)
def test_probabilities_in_range_accepted(prob_data_json: str) -> None:
    """Given a response whose prob tensor holds values in [0, 1], the matcher accepts it.

    Verifies every serialization a model server may emit for valid probabilities:
    exact zero and one, fractions, scientific notation and signed zero.
    """
    _assert_response_accepted(accepted=True, prob_data_json=prob_data_json)


@pytest.mark.parametrize(
    "prob_data_json",
    [
        pytest.param("[2.0,0.0]", id="test_probability_above_one"),
        pytest.param("[-0.5,1.5]", id="test_negative_probability"),
        pytest.param("[1.0002,0.0]", id="test_one_plus_epsilon"),
        pytest.param("[5,0.0]", id="test_integer_above_one"),
        pytest.param("[0.5e+1,0.0]", id="test_fraction_scaled_above_one_by_exponent"),
        pytest.param("[1e05,0.0]", id="test_one_scaled_above_one_by_exponent"),
        pytest.param("[9.9e-0,0.1]", id="test_mantissa_with_zero_exponent"),
        pytest.param("[10,0.0]", id="test_two_digit_above_one"),
    ],
)
def test_probabilities_out_of_range_rejected(prob_data_json: str) -> None:
    """Given a response whose prob tensor holds values outside [0, 1], the matcher rejects it.

    Covers values above one, negative values and in-range mantissas pushed out of
    range by a positive exponent.
    """
    _assert_response_accepted(accepted=False, prob_data_json=prob_data_json)


def test_output_field_order_not_significant() -> None:
    """Given a response whose output objects use a different field order, the matcher accepts it.

    JSON object field order is not significant; the matcher must validate each output
    object through order-agnostic lookaheads.
    """
    response = (
        '{"model_name":"age-gender-recognition__isvc-abc12","model_version":"1","outputs":['
        '{"data":[25.0],"shape":[1,1,1,1],"name":"age_conv3","datatype":"FP32"},'
        '{"datatype":"FP32","data":[0.0588,0.9412],"shape":[1,2,1,1],"name":"prob"}]}'
    )
    assert re.search(AGE_GENDER_QUERY_OUTPUT, response)
