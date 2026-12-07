from dataclasses import dataclass, field
import math
from copy import deepcopy
from typing import Dict, List, Optional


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


@dataclass
class WearModelConfig:
    component_baselines_miles: Dict[str, float] = field(
        default_factory=lambda: COMPONENT_BASELINES_MILES.copy()
    )
    trip_multipliers: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: deepcopy(TRIP_MULTIPLIERS)
    )
    condition_multipliers: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: deepcopy(CONDITION_MULTIPLIERS)
    )

    def __post_init__(self) -> None:
        validate_wear_model_config(self)


def validate_wear_model_config(config: WearModelConfig) -> None:
    components = set(COMPONENT_BASELINES_MILES)
    if set(config.component_baselines_miles) != components:
        raise ValueError("Model config must define baselines for oil, brakes, and tires.")

    for component, baseline in config.component_baselines_miles.items():
        if not math.isfinite(baseline) or baseline <= 0:
            raise ValueError(f"{component} baseline must be a positive finite number.")

    for name, multipliers, expected_labels in (
        ("Trip", config.trip_multipliers, set(TRIP_MULTIPLIERS)),
        ("Condition", config.condition_multipliers, set(CONDITION_MULTIPLIERS)),
    ):
        if set(multipliers) != expected_labels:
            raise ValueError(f"{name} multipliers must define every supported option.")
        for label, component_values in multipliers.items():
            if set(component_values) != components:
                raise ValueError(
                    f"{name} multipliers for {label} must define oil, brakes, and tires."
                )
            for component, multiplier in component_values.items():
                if not math.isfinite(multiplier) or multiplier <= 0:
                    raise ValueError(
                        f"{name} multiplier for {label}/{component} "
                        "must be a positive finite number."
                    )


def calculate_severity_multiplier(
    trip: TripLog,
    component: str,
    config: Optional[WearModelConfig] = None,
) -> float:
    config = config or WearModelConfig()
    trip_key = trip.trip_type.lower().strip()
    cond_key = trip.condition.lower().strip()

    trip_mult = config.trip_multipliers.get(
        trip_key, config.trip_multipliers["mixed"]
    )[component]
    cond_mult = config.condition_multipliers.get(
        cond_key, config.condition_multipliers["normal"]
    )[component]

    # Combined multiplier clamped to a sane range
    return round(max(0.4, min(3.0, trip_mult * cond_mult)), 3)


def apply_trip(
    state: VehicleHealthState,
    trip: TripLog,
    config: Optional[WearModelConfig] = None,
) -> VehicleHealthState:
    if not isinstance(trip.miles, (int, float)) or not math.isfinite(trip.miles):
        raise ValueError("Trip miles must be a finite number.")
    if trip.miles < 0:
        raise ValueError("Trip miles cannot be negative.")
    config = config or WearModelConfig()
    validate_wear_model_config(config)

    oil_mult = calculate_severity_multiplier(trip, "oil", config)
    brake_mult = calculate_severity_multiplier(trip, "brakes", config)
    tire_mult = calculate_severity_multiplier(trip, "tires", config)

    oil_drop = (trip.miles * oil_mult / config.component_baselines_miles["oil"]) * 100.0
    brake_drop = (trip.miles * brake_mult / config.component_baselines_miles["brakes"]) * 100.0
    tire_drop = (trip.miles * tire_mult / config.component_baselines_miles["tires"]) * 100.0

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


def simulate_trips(
    trips: List[TripLog],
    initial_state: Optional[VehicleHealthState] = None,
    config: Optional[WearModelConfig] = None,
) -> VehicleHealthState:
    state = initial_state or VehicleHealthState()
    config = config or WearModelConfig()
    validate_wear_model_config(config)
    for trip in trips:
        apply_trip(state, trip, config)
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