"""Sinusoidal steady state for a linear, air-core, series–series equivalent link."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.model import Model, Resonator, positive
from physics.mutual import coupling


def resonance_hz(branch: Resonator) -> float:
    return float(1 / (2 * np.pi * np.sqrt(branch.l_h * branch.c_f)))


def impedance(branch: Resonator, frequency_hz: float) -> complex:
    omega = 2 * np.pi * positive(frequency_hz, "frequency")
    return complex(branch.resistance(frequency_hz), omega * branch.l_h - 1 / (omega * branch.c_f))


def optimal_resistances(model: Model, mutual_h: float) -> tuple[float, float]:
    """Positive real AC loads maximizing delivered power and link efficiency, in that order."""
    coupling(mutual_h, model.primary.l_h, model.secondary.l_h)
    if model.link_v_rms == 0 or mutual_h == 0:
        return np.nan, np.nan
    z1 = impedance(model.primary, model.frequency_hz)
    z2 = impedance(model.secondary, model.frequency_hz)  # secondary without its load
    mutual_reactance = 2*np.pi*model.frequency_hz*mutual_h
    # For a purely resistive load, maximum power is at |Z_Thevenin|.
    power_load = abs(z2 + mutual_reactance**2 / z1)
    # Differentiating P_load / P_input yields this positive root, also off resonance.
    efficiency_load = np.hypot(abs(z2), mutual_reactance*np.sqrt(z2.real/z1.real))
    return float(power_load), float(efficiency_load)


@dataclass(frozen=True)
class Phasors:
    z1: complex
    z2: complex
    zin: complex
    i1: complex
    i2: complex
    vload: complex


def solve(model: Model, mutual_h: float) -> Phasors:
    """Positive currents follow increasing loop angle; source phase is zero."""
    coupling(mutual_h, model.primary.l_h, model.secondary.l_h)
    z1 = impedance(model.primary, model.frequency_hz)
    z2 = impedance(model.secondary, model.frequency_hz) + model.load_ohm
    jwm = 2j * np.pi * model.frequency_hz * mutual_h
    matrix = np.array([[z1, jwm], [jwm, z2]], dtype=complex)
    i1, i2 = np.linalg.solve(matrix, [model.link_v_rms, 0])
    return Phasors(z1, z2, z1 - jwm**2 / z2, i1, i2, i2 * model.load_ohm)
