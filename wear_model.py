from dataclasses import dataclass, field
import math
from typing import List, Dict


@dataclass
class TripLog:
    date: str
    miles: float
    trip_type: str = "mixed"          # "city", "highway", "mixed"
    condition: str = "normal"          # "normal", "aggressive", "towing_mountain", "wet_rough"


@dataclass
class VehicleHealthState:
    oil_life_pct: float = 100.0
    brake_pad_pct: float = 100.0
    tire_tread_pct: float = 100.0
    total_actual_miles: float = 0.0
    total_effective_miles: float = 0.0
    history: List[Dict] = field(default_factory=list)


# Baseline lifespans in "standard effective miles" (at 1.0x wear)
COMPONENT_BASELINES_MILES = {
    "oil": 7500.0,
    "brakes": 40000.0,
    "tires": 50000.0,
}

# Trip type multipliers (city stop-and-go accelerates oil & brake wear ~1.3x - 1.5x vs highway)
TRIP_MULTIPLIERS = {
    "highway": {"oil": 0.85, "brakes": 0.70, "tires": 0.90},
    "mixed":   {"oil": 1.00, "brakes": 1.00, "tires": 1.00},
    "city":    {"oil": 1.35, "brakes": 1.50, "tires": 1.25},
}

# Driving condition multipliers
CONDITION_MULTIPLIERS = {
    "normal":          {"oil": 1.00, "brakes": 1.00, "tires": 1.00},
    "aggressive":      {"oil": 1.25, "brakes": 1.45, "tires": 1.35},
    "towing_mountain": {"oil": 1.45, "brakes": 1.55, "tires": 1.25},
    "wet_rough":       {"oil": 1.05, "brakes": 1.15, "tires": 1.30},
}


def calculate_severity_multiplier(trip: TripLog, component: str) -> float:
    trip_key = trip.trip_type.lower().strip()
    cond_key = trip.condition.lower().strip()

    trip_mult = TRIP_MULTIPLIERS.get(trip_key, TRIP_MULTIPLIERS["mixed"])[component]
    cond_mult = CONDITION_MULTIPLIERS.get(cond_key, CONDITION_MULTIPLIERS["normal"])[component]

    # Combined multiplier clamped to a sane range
    return round(max(0.4, min(3.0, trip_mult * cond_mult)), 3)


def apply_trip(state: VehicleHealthState, trip: TripLog) -> VehicleHealthState:
    if not isinstance(trip.miles, (int, float)) or not math.isfinite(trip.miles):
        raise ValueError("Trip miles must be a finite number.")
    if trip.miles < 0:
        raise ValueError("Trip miles cannot be negative.")

    oil_mult = calculate_severity_multiplier(trip, "oil")
    brake_mult = calculate_severity_multiplier(trip, "brakes")
    tire_mult = calculate_severity_multiplier(trip, "tires")

    oil_drop = (trip.miles * oil_mult / COMPONENT_BASELINES_MILES["oil"]) * 100.0
    brake_drop = (trip.miles * brake_mult / COMPONENT_BASELINES_MILES["brakes"]) * 100.0
    tire_drop = (trip.miles * tire_mult / COMPONENT_BASELINES_MILES["tires"]) * 100.0

    state.oil_life_pct = max(0.0, round(state.oil_life_pct - oil_drop, 2))
    state.brake_pad_pct = max(0.0, round(state.brake_pad_pct - brake_drop, 2))
    state.tire_tread_pct = max(0.0, round(state.tire_tread_pct - tire_drop, 2))

    # Overall severity index for logging/display
    avg_mult = round((oil_mult + brake_mult + tire_mult) / 3.0, 2)
    state.total_actual_miles = round(state.total_actual_miles + trip.miles, 1)
    state.total_effective_miles = round(state.total_effective_miles + (trip.miles * avg_mult), 1)

    state.history.append({
        "date": trip.date,
        "miles": trip.miles,
        "trip_type": trip.trip_type,
        "condition": trip.condition,
        "severity_mult": avg_mult,
        "oil_life_pct": state.oil_life_pct,
        "brake_pad_pct": state.brake_pad_pct,
        "tire_tread_pct": state.tire_tread_pct,
    })
    return state


def simulate_trips(trips: List[TripLog], initial_state: VehicleHealthState = None) -> VehicleHealthState:
    state = initial_state or VehicleHealthState()
    for trip in trips:
        apply_trip(state, trip)
    return state


def print_health_report(state: VehicleHealthState) -> None:
    print("=" * 52)
    print("VEHICLE COMPONENT HEALTH REPORT")
    print("=" * 52)
    print(f"Actual Miles Driven:    {state.total_actual_miles:,.1f} mi")
    print(f"Effective Wear Miles:   {state.total_effective_miles:,.1f} mi")
    print("-" * 52)
    print(f"Engine Oil Life:        {state.oil_life_pct:6.2f}%")
    print(f"Brake Pad Health:       {state.brake_pad_pct:6.2f}%")
    print(f"Tire Tread Health:      {state.tire_tread_pct:6.2f}%")
    print("=" * 52)


if __name__ == "__main__":
    sample_trips = [
        TripLog("2026-11-01", 120, "highway", "normal"),
        TripLog("2026-11-03", 45,  "city",    "aggressive"),
        TripLog("2026-11-05", 210, "highway", "normal"),
        TripLog("2026-11-08", 80,  "city",    "wet_rough"),
        TripLog("2026-11-12", 150, "mixed",   "towing_mountain"),
    ]
    final_state = simulate_trips(sample_trips)
    print_health_report(final_state)