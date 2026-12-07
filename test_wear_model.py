import pytest

from wear_model import (
    COMPONENT_BASELINES_MILES,
    TripLog,
    VehicleHealthState,
    WearModelConfig,
    apply_trip,
    simulate_trips,
)


def test_city_aggressive_trips_wear_brakes_faster_than_highway():
    city_state = simulate_trips([
        TripLog("2026-01-01", 100, "city", "aggressive"),
    ])
    highway_state = simulate_trips([
        TripLog("2026-01-01", 100, "highway", "normal"),
    ])

    assert city_state.brake_pad_pct < highway_state.brake_pad_pct


def test_health_cannot_drop_below_zero():
    state = simulate_trips([
        TripLog("2026-01-01", 100000, "city", "aggressive"),
    ])

    assert state.oil_life_pct >= 0
    assert state.brake_pad_pct >= 0
    assert state.tire_tread_pct >= 0


def test_negative_miles_are_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        apply_trip(VehicleHealthState(), TripLog("2026-01-01", -10))


@pytest.mark.parametrize("miles", [float("nan"), float("inf")])
def test_non_finite_miles_are_rejected(miles):
    with pytest.raises(ValueError, match="finite number"):
        apply_trip(VehicleHealthState(), TripLog("2026-01-01", miles))


def test_custom_baseline_changes_component_wear():
    config = WearModelConfig(
        component_baselines_miles={
            **COMPONENT_BASELINES_MILES,
            "oil": 15000.0,
        }
    )

    state = simulate_trips(
        [TripLog("2026-01-01", 100, "mixed", "normal")],
        config=config,
    )

    assert state.oil_life_pct == pytest.approx(100 - (100 / 15000 * 100), abs=0.01)


def test_custom_multiplier_changes_component_wear():
    config = WearModelConfig(
        trip_multipliers={
            **WearModelConfig().trip_multipliers,
            "city": {"oil": 2.0, "brakes": 1.5, "tires": 1.25},
        }
    )

    state = simulate_trips(
        [TripLog("2026-01-01", 100, "city", "normal")],
        config=config,
    )

    assert state.oil_life_pct == pytest.approx(100 - (100 * 2 / 7500 * 100), abs=0.01)


def test_non_positive_custom_baseline_is_rejected():
    with pytest.raises(ValueError, match="positive finite"):
        WearModelConfig(
            component_baselines_miles={
                **COMPONENT_BASELINES_MILES,
                "oil": 0.0,
            }
        )
