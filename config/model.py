"""Immutable SI inputs. The JSON file retains the origin of each input group."""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite, pi
from pathlib import Path

import numpy as np

DEMO = Path(__file__).with_name("hypothetical.json")


def finite(value: float, name: str) -> float:
    """Reject missing, infinite and nonnumeric physical inputs."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def positive(value: float, name: str) -> float:
    if finite(value, name) <= 0:
        raise ValueError(f"{name} must be positive.")
    return float(value)


def count(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


@dataclass(frozen=True)
class Coil:
    """Turn centreline radii in metres; all turns carry the same series current."""
    radii_m: tuple[float, ...]
    wire_diameter_m: float

    def __post_init__(self) -> None:
        positive(self.wire_diameter_m, "wire diameter")
        if not self.radii_m:
            raise ValueError("A coil needs at least one turn.")
        for radius in self.radii_m:
            positive(radius, "turn radius")
        if min(self.radii_m) <= self.wire_diameter_m / 2:
            raise ValueError("The wire must fit around the innermost turn.")
        if np.any(np.diff(sorted(self.radii_m)) < self.wire_diameter_m * (1 - 1e-12)):
            raise ValueError("Turn centrelines must be at least one wire diameter apart.")

    @classmethod
    def from_spec(cls, spec: dict) -> Coil:
        """Use explicit radii OR outer centreline diameter, turn count and radial pitch."""
        spec = dict(spec)
        wire = spec.pop("wire_diameter_m")
        if "radii_m" in spec:
            radii = tuple(spec.pop("radii_m"))
        else:
            outer = positive(spec.pop("diameter_m"), "outer diameter") / 2
            n = count(spec.pop("turns"), "turn count")
            pitch = positive(spec.pop("spacing_m"), "radial pitch")
            radii = tuple(outer - i * pitch for i in range(n))
        if spec:
            raise ValueError(f"Unknown or conflicting coil inputs: {', '.join(spec)}")
        return cls(radii, wire)

    @property
    def length_m(self) -> float:
        return 2 * pi * sum(self.radii_m)

    def dc_resistance(self, resistivity_ohm_m: float) -> float:
        area = pi * (self.wire_diameter_m / 2) ** 2
        return positive(resistivity_ohm_m, "copper resistivity") * self.length_m / area


@dataclass(frozen=True)
class Pose:
    """World coordinates of the receiver centre and orientation of its normal."""
    distance_m: float = 0.0
    x_m: float = 0.0
    y_m: float = 0.0
    tilt_rad: float = 0.0
    azimuth_rad: float = 0.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            finite(value, name)
        if self.distance_m < 0:
            raise ValueError("Axial centre separation must be nonnegative.")


@dataclass(frozen=True)
class Resonator:
    l_h: float
    c_f: float
    r_ac_ohm: float
    resistance_table: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("l_h", "c_f", "r_ac_ohm"):
            positive(getattr(self, name), name)
        previous = 0.0
        for frequency, resistance in self.resistance_table:
            positive(frequency, "table frequency")
            positive(resistance, "tabulated AC resistance")
            if frequency <= previous:
                raise ValueError("Resistance table frequencies must increase.")
            previous = frequency

    def resistance(self, frequency_hz: float) -> float:
        positive(frequency_hz, "frequency")
        if not self.resistance_table:
            return self.r_ac_ohm
        frequencies, resistances = zip(*self.resistance_table)
        if not frequencies[0] <= frequency_hz <= frequencies[-1]:
            raise ValueError("Operating frequency is outside the AC resistance table.")
        return float(np.interp(frequency_hz, frequencies, resistances))


@dataclass(frozen=True)
class Conversion:
    """Optional separately characterized DC/AC converter factors."""
    driver_efficiency: float | None = None
    rectifier_efficiency: float | None = None
    source_rms_per_dc_v: float | None = None

    def __post_init__(self) -> None:
        for name in ("driver_efficiency", "rectifier_efficiency"):
            value = getattr(self, name)
            if value is not None and not 0 < finite(value, name) <= 1:
                raise ValueError(f"{name} must be a fraction in (0, 1].")
        if self.source_rms_per_dc_v is not None:
            positive(self.source_rms_per_dc_v, "driver AC RMS / DC voltage ratio")

    def ac_voltage(self, input_v_dc: float) -> float:
        """Fundamental link-terminal RMS voltage from an explicitly specified ZVS gain."""
        if finite(input_v_dc, "ZVS DC input voltage") < 0:
            raise ValueError("ZVS DC input voltage must be nonnegative.")
        if self.source_rms_per_dc_v is None:
            raise ValueError("Enter the ZVS voltage gain in V RMS per V DC.")
        return finite(input_v_dc * self.source_rms_per_dc_v, "converted AC voltage")


@dataclass(frozen=True)
class Model:
    tx: Coil
    rx: Coil
    pose: Pose
    primary: Resonator
    secondary: Resonator
    frequency_hz: float
    source_v_rms: float | None
    load_ohm: float
    resistivity_ohm_m: float
    segments: int
    conversion: Conversion = Conversion()
    zvs_input_v_dc: float | None = None

    @property
    def link_v_rms(self) -> float:
        """The single source amplitude used by the AC circuit and its power balance."""
        if self.zvs_input_v_dc is not None:
            return self.conversion.ac_voltage(self.zvs_input_v_dc)
        return finite(self.source_v_rms, "AC source RMS voltage")

    def __post_init__(self) -> None:
        positive(self.frequency_hz, "frequency")
        if (self.source_v_rms is None) == (self.zvs_input_v_dc is None):
            raise ValueError("Specify exactly one voltage input: AC link RMS or ZVS supply DC.")
        if self.link_v_rms < 0:
            raise ValueError("Source RMS magnitude must be nonnegative.")
        positive(self.load_ohm, "equivalent AC load")
        positive(self.resistivity_ohm_m, "resistivity")
        count(self.segments, "segments per turn", 8)


def load_model(document: dict) -> Model:
    """Parse a JSON object; component values have no implicit fallback."""
    if not isinstance(document, dict) or not isinstance(document.get("provenance"), dict) or not document["provenance"]:
        raise ValueError("Include a provenance object describing the origins of inputs.")
    try:
        parts = dict(document)
        del parts["provenance"]
        for name in ("tx", "rx"):
            parts[name] = Coil.from_spec(parts[name])
        parts["pose"] = Pose(**parts["pose"])
        for name in ("primary", "secondary"):
            values = dict(parts[name])
            values["resistance_table"] = tuple(tuple(row) for row in values.get("resistance_table", []))
            parts[name] = Resonator(**values)
        parts["conversion"] = Conversion(**parts.get("conversion", {}))
        parts.setdefault("source_v_rms", None)
        return Model(**parts)
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid model configuration: {error}") from error


def read_config(path: Path = DEMO) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
