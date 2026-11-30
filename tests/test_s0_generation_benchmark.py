import runpy
from pathlib import Path

import pytest


namespace = runpy.run_path(str(
    Path(__file__).resolve().parents[1]
    / "scripts/s0_generation_benchmark.py"
))


def test_prompt_repeat_preserves_text_order():
    result = namespace["build_prompt_text"]("Java ", 3)
    assert result == "Java Java Java "


def test_prompt_repeat_rejects_zero():
    with pytest.raises(ValueError, match="prompt-repeat"):
        namespace["build_prompt_text"]("Java ", 0)


def test_calculate_median_uses_measurement_center():
    records = [
        {
            "ttft_seconds": 1.0,
            "decode_seconds": 2.0,
            "decode_tokens_per_second": 10.0,
            "total_seconds": 3.0,
        },
        {
            "ttft_seconds": 2.0,
            "decode_seconds": 4.0,
            "decode_tokens_per_second": 20.0,
            "total_seconds": 6.0,
        },
        {
            "ttft_seconds": 3.0,
            "decode_seconds": 6.0,
            "decode_tokens_per_second": 30.0,
            "total_seconds": 9.0,
        },
    ]

    result = namespace["calculate_median"](records)

    assert result == {
        "ttft_seconds": 2.0,
        "decode_seconds": 4.0,
        "decode_tokens_per_second": 20.0,
        "total_seconds": 6.0,
    }


def test_calculate_median_rejects_empty_records():
    with pytest.raises(ValueError, match="不能为空"):
        namespace["calculate_median"]([])


@pytest.mark.parametrize(
    "options",
    [
        (0, 64, 2, 5, 4096),
        (1, 0, 2, 5, 4096),
        (1, 64, -1, 5, 4096),
        (1, 64, 2, 0, 4096),
        (1, 64, 2, 5, 0),
    ],
)
def test_validate_options_rejects_invalid_values(options):
    with pytest.raises(ValueError):
        namespace["validate_options"](*options)
