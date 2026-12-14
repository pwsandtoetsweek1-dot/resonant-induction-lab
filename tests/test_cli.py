from pathlib import Path

import pandas as pd

from main import arguments, run


def test_reproducible_cli_sweep(tmp_path: Path):
    run(arguments().parse_args(["--out", str(tmp_path), "sweep", "source_v_rms", "1", "2",
                                "--samples", "2", "--quantity", "output_w"]))
    folder, = tmp_path.iterdir()
    assert {p.name for p in folder.iterdir()} == {"model.json", "arguments.json", "sweep.csv", "sweep.png", "sweep.svg"}
    frame = pd.read_csv(folder/"sweep.csv")
    assert frame.output_w.iloc[1] == 4*frame.output_w.iloc[0]
    assert frame.model_scenario.str.contains("Hypothetical").all()
