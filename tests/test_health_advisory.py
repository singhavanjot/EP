"""Tests for Module 5: AQI-to-category mapping and health advisories."""

import pytest

from src.data_ingestion import calculate_cpcb_aqi
from src.health_advisory import aqi_to_category, get_category_color, get_recommended_action


@pytest.mark.parametrize(
    "aqi,expected_category",
    [
        (0, "Good"),
        (50, "Good"),
        (51, "Moderate"),
        (100, "Moderate"),
        (101, "Poor"),
        (150, "Poor"),
        (151, "Unhealthy"),
        (200, "Unhealthy"),
        (201, "Severe"),
        (300, "Severe"),
        (301, "Hazardous"),
        (500, "Hazardous"),
    ],
)
def test_aqi_to_category_boundaries(aqi, expected_category):
    """Verify exact AQI category boundary thresholds map as expected."""
    assert aqi_to_category(aqi) == expected_category


def test_aqi_to_category_rejects_negative_and_nan():
    """Negative or NaN AQI values should raise ValueError."""
    with pytest.raises(ValueError):
        aqi_to_category(-1)
    with pytest.raises(ValueError):
        aqi_to_category(float("nan"))


def test_advisory_and_color_lookup():
    """Every AQI category has a non-empty advisory and hex color."""
    for cat in ("Good", "Moderate", "Poor", "Unhealthy", "Severe", "Hazardous"):
        assert get_category_color(cat).startswith("#")
        assert len(get_recommended_action(cat)) > 10


def test_calculate_cpcb_aqi_breakpoints():
    """Verify CPCB linear interpolation formula for PM2.5 and PM10 sub-indices."""
    assert calculate_cpcb_aqi(pm25=0) == 0.0
    assert calculate_cpcb_aqi(pm25=30) == 50.0
    # PM2.5 = 100 ug/m3 -> ((300 - 201) / (120 - 90)) * (100 - 90) + 201 = 234.0
    assert calculate_cpcb_aqi(pm25=100) == 234.0
    # Overall AQI takes max of PM2.5 and PM10 sub-indices
    assert calculate_cpcb_aqi(pm25=30, pm10=250) == 200.0
    assert calculate_cpcb_aqi() is None
