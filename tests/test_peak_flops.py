import pytest

from zeroband.utils import get_peak_flops


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("NVIDIA A100-SXM4-80GB", 312e12),
        ("NVIDIA H100 80GB HBM3", 989e12),
        ("NVIDIA H100 PCIe", 756e12),
        ("NVIDIA H100 NVL", 835e12),
        ("AMD Instinct MI300X", 1300e12),
        ("AMD Instinct MI300A", 1300e12),
        ("AMD Instinct MI250X", 383e12),
        ("AMD Instinct MI210", 181e12),
        ("AMD Instinct MI100", 184.6e12),
    ],
)
def test_get_peak_flops_known_devices(device_name: str, expected: float):
    assert get_peak_flops(device_name) == expected


def test_get_peak_flops_unknown_defaults_to_a100():
    assert get_peak_flops("Some Unknown GPU") == 312e12
