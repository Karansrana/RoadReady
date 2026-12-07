import pytest

from wear_model import TripLog, VehicleHealthState, apply_trip, simulate_trips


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
