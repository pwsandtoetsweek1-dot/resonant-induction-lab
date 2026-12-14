"""Offline command-line entry point for reproducible PWS calculations."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.measurements import METRICS, compare, read_measurements, scores, summarize
from config.model import DEMO, load_model, read_config
from simulations.study import AXES, MAPS, QUANTITIES, convergence, grid, operating_point, power_peaks, sweep
from visualization.charts import curves, heatmap


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEMO, help="SI model JSON")
    parser.add_argument("--out", type=Path, help="Parent directory for a new timestamped result folder")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("point", help="AC link operating point (default)")
    line = sub.add_parser("sweep", help="One-variable study")
    line.add_argument("axis", choices=AXES)
    line.add_argument("start", type=float)
    line.add_argument("stop", type=float)
    line.add_argument("--samples", type=int, default=31)
    line.add_argument("--quantity", choices=QUANTITIES, default="efficiency_pct")
    pairs = {"/".join(axes): axes for axes in MAPS.values()}
    mapping = sub.add_parser("map", help="Two-variable study")
    mapping.add_argument("axes", choices=pairs)
    mapping.add_argument("--x", nargs=2, type=float, required=True, metavar=("START", "STOP"))
    mapping.add_argument("--y", nargs=2, type=float, required=True, metavar=("START", "STOP"))
    mapping.add_argument("--samples", type=int, default=13, help="Samples along each dimension")
    mapping.add_argument("--quantity", choices=QUANTITIES, default="efficiency_pct")
    refinement = sub.add_parser("convergence", help="Field and mutual-inductance refinement")
    refinement.add_argument("--segments", nargs="+", type=int, default=[32, 64, 128])
    refinement.add_argument("--radial", type=int, default=8)
    refinement.add_argument("--azimuth", type=int, default=48)
    obs = sub.add_parser("compare", help="Score measurements against the same power boundary")
    obs.add_argument("csv", type=Path)
    obs.add_argument("--calibrated", type=Path, help="Separate calibrated model JSON")
    return parser


def samples(start: float, stop: float, number: int) -> np.ndarray:
    if number < 2 or not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError("A sweep needs finite increasing limits and at least two samples.")
    return np.linspace(start, stop, number)


def run(args: argparse.Namespace) -> None:
    document = read_config(args.config)
    model = load_model(document)
    scenario = document["provenance"].get("scenario", "User-supplied configuration")
    print(scenario)
    mode = args.command or "point"
    tables = {}
    chart = None
    calibration = None
    if mode == "point":
        tables["operating_point"] = pd.DataFrame([operating_point(model)])
    elif mode == "convergence":
        if len(set(args.segments)) < 2 or args.segments != sorted(set(args.segments)):
            raise ValueError("Provide at least two increasing distinct segment counts.")
        tables["convergence"] = convergence(model, args.segments, args.radial, args.azimuth)
    elif mode == "sweep":
        frame = sweep(model, args.axis, samples(args.start, args.stop, args.samples))
        tables["sweep"] = frame
        series = {args.quantity: "Coupled-link model"}
        if args.axis == "angle_deg" and args.quantity == "mutual_h":
            series["cosine_mutual_h"] = "Uniform-field cosine approximation"
        if args.axis == "frequency_hz":
            tables["sampled_power_peaks"] = power_peaks(frame)
        if args.out:
            chart = curves(frame, args.axis, series, AXES[args.axis], QUANTITIES[args.quantity])
    elif mode == "map":
        x, y = args.axes.split("/")
        frame = grid(model, (x, y), samples(*args.x, args.samples), samples(*args.y, args.samples))
        tables["map"] = frame
        if args.out:
            chart = heatmap(frame, x, y, args.quantity, AXES[x], AXES[y], QUANTITIES[args.quantity])
    else:
        calibration = read_config(args.calibrated) if args.calibrated else None
        rows = compare(read_measurements(args.csv), model, load_model(calibration) if calibration else None)
        groups = summarize(rows)
        tables = {"individual_runs": rows, "setpoints": groups,
                  "statistics": pd.concat([scores(groups, key) for key in METRICS], ignore_index=True)}
    if args.out:
        directory = args.out / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "_" + mode)
        directory.mkdir(parents=True, exist_ok=False)
        (directory/"model.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
        (directory/"arguments.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
        if calibration:
            (directory/"calibrated_model.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        for name, frame in tables.items():
            frame.assign(model_scenario=scenario).to_csv(directory/(name+".csv"), index=False)
        if chart:
            chart.label_source(scenario)
            for ext in ("png", "svg"):
                (directory/(mode+"."+ext)).write_bytes(chart.export(ext))
        print(f"Results saved in {directory}")
    else:
        for name, frame in tables.items():
            print(name)
            print(frame.to_string(index=False, float_format=lambda x: f"{x:.8g}"))


if __name__ == "__main__":
    parser = arguments()
    try:
        run(parser.parse_args())
    except (ValueError, KeyError, OSError, ArithmeticError) as error:
        parser.exit(2, f"Input or calculation error: {error}\n")
