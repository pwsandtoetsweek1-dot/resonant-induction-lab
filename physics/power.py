"""Active power at the link terminals, including the two effective branch losses."""
from __future__ import annotations

import numpy as np

from config.model import Model
from physics.circuit import Phasors


def powers(model: Model, p: Phasors) -> dict[str, float]:
    pin = float(np.real(model.link_v_rms * np.conj(p.i1)))
    pout = float(abs(p.i2)**2 * model.load_ohm)
    loss1 = float(abs(p.i1)**2 * model.primary.resistance(model.frequency_hz))
    loss2 = float(abs(p.i2)**2 * model.secondary.resistance(model.frequency_hz))
    accounted = pout + loss1 + loss2
    if not np.isfinite(accounted) or not np.isclose(pin, accounted, rtol=2e-10, atol=1e-25):
        raise ArithmeticError(f"Power balance failed: input {pin:g} W, accounted {accounted:g} W.")
    efficiency = 100 * pout / pin if pin > 0 else np.nan
    if pin < 0 or (pin > 0 and not 0 <= efficiency <= 100):
        raise ArithmeticError("Passive-link power or efficiency is outside its physical range.")
    return {"input_w": pin, "output_w": pout, "loss1_w": loss1, "loss2_w": loss2,
            "balance_w": pin - accounted, "efficiency_pct": efficiency}


def phase_deg(value: complex) -> float:
    """Phase relative to the source; undefined for a zero phasor."""
    return float(np.angle(value, deg=True)) if value != 0 else np.nan
