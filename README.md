/opt/homebrew/Library/Homebrew/cmd/shellenv.sh: line 27: /bin/ps: Operation not permitted
# Resonant induction lab

An offline Python simulation for a 6 VWO profielwerkstuk on how distance, tuning, voltage and angle affect wireless energy transfer. Start with **Operating point** to see the coils, then open **Numerical checks** before interpreting a sweep.

**The supplied configuration is hypothetical.** The students specified two nominal 40 cm air-core coils, six turns each, 1.0 mm wire and a provisional reference frequency of 33 kHz. Pitch, component values, source voltage, load and placement in the example are modelling choices. The measurements template contains only column headings. The simulation makes no connection to hardware and cannot establish safe physical operating conditions.

## Run locally

Unzip the project, open a terminal in the folder containing `app.py`, and use Python 3.10 or newer. On macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then run the same three `python -m` commands. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`.

Open the local address printed by Streamlit, normally `http://127.0.0.1:8501`. Press Ctrl+C in the terminal to stop it. Dependency installation needs internet access or a local wheel collection. The installed app runs offline. Its project configuration binds the server to the local computer and disables usage statistics.

## First investigation

1. Open **Operating point** with the supplied example. The orange receiver is 0.15 m above the transmitter. At 1 V RMS and 33 kHz, the 64-segment calculation gives about **4.917 µH** mutual inductance, **0.520 W** load power and **43.33%** AC link efficiency. These numbers let you check your installation.
2. Open **Numerical checks**. At the same separation, the axial field error falls from 0.265% at 32 segments to 0.0664% at 64 and 0.0166% at 128. At 128 segments the two mutual-inductance methods give approximately 4.9214 and 4.9221 µH. Repeat the check at your closest or most tilted position. Refine both the wire mesh and the surface grid until changes are small compared with the precision you need.
3. In **Parameter sweeps**, choose a variable, range and quantity. For distance, compare the field per ampere with the operating RMS field. Moving the receiver changes the transmitter current as well as the field it samples.
4. In the voltage sweep, compare 1 V with 2 V RMS using the same circuit. Both currents double and the 0.520 W example becomes about 2.080 W. Efficiency stays at 43.33%. The zero-voltage point has zero input and output power, so its efficiency is undefined.
5. For a hypothetical splitting example, use a 0.06 m separation and 0.25 Ω equivalent AC load. Sweep 24–44 kHz with 201 samples and select load power. Two sampled peaks straddle the shared 33 kHz isolated resonance. Compare with the original load and distance. A peak in efficiency can occur at a different frequency from a peak in load power.
6. In **Two-variable maps**, choose distance × frequency, distance × angle, frequency × angle or resonance mismatch × operating frequency. Each map can display any quantity in the selector. Blank cells have an explanation in the exported status column for invalid operating points. A zero-excitation phase or efficiency and a centre field inside source copper are also undefined.

**Magnetic field** shows the transmitter field per ampere, a meridional strength map, field lines and normalized direction arrows. Rotate or zoom the Plotly geometry with the mouse. Each figure has PNG, SVG and CSV downloads. The static exports use a fixed Matplotlib view. The field-strength CSV includes the numerical field components. Download the active model JSON alongside a figure to preserve the settings.

## Configure the setup

### Enter a ZVS driver supply voltage

Choose **Voltage input → ZVS driver (DC)** in the sidebar. Enter the DC supply voltage and the driver's voltage gain, then click **Apply inputs**. The app displays the converted voltage and uses it for currents, fields, load power and voltage sweeps. The gain is the fundamental RMS voltage at the AC link input divided by the DC supply voltage. Keep a note of the operating conditions and whether the gain is measured or hypothetical.

For example, a **hypothetical** gain of 0.4 V RMS per V DC converts a 2.5 V DC input into 1.0 V RMS at the link. This reproduces the original demo operating point. ZVS describes how the switches operate. The driver topology and operating conditions determine its gain. The simulation treats the specified gain and frequency as fixed across the load map. A real self-oscillating driver can change both as the load or geometry changes.

In a model JSON file, use `zvs_input_v_dc` in place of `source_v_rms` and specify `conversion.source_rms_per_dc_v`. Existing AC-input files still work. Driver **power efficiency** is a separate input for DC-to-DC measurement comparisons.

### Find the optimal receiver load

Open **Optimal load**, set distance and angle ranges and choose an objective. **Maximum received power** finds the resistance that delivers the most watts. **Maximum AC link efficiency** finds the resistance that delivers the largest fraction of input power. Hover over the map for ohms at one position or download the CSV for both optima at every sampled position. The sidebar load still sets the ordinary operating point. To inspect power and efficiency at either optimum, enter that resistance as the equivalent AC load.

| Hypothetical example at 0.15 m, 0°, 33 kHz and 1 V RMS | Optimal AC load | Received power | AC link efficiency |
|---|---:|---:|---:|
| Maximum received power | 2.999 Ω | 0.542 W | 38.23% |
| Maximum AC link efficiency | 1.095 Ω | 0.425 W | 46.50% |

The bundled example covers 169 sampled positions from 0.03 to 0.39 m and 0° to 90° at 33 kHz. [Download the hypothetical load map as CSV](results/hypothetical_reference/optimal_loads.csv)

The calculation optimizes a positive resistor at the AC load terminals. Converting that result to a DC-side load requires the receiver rectifier's impedance relationship. Different rectifiers present different equivalent AC resistances. [Study of secondary-side rectification and optimal loading](https://pmc.ncbi.nlm.nih.gov/articles/PMC10786924/)

For the calculation, let Z₂₀ be the secondary impedance before adding the load, and let A = (ωM)². With the AC terminal voltage held fixed, the source impedance seen from the load is Z₂₀ + A/Z₁. Maximizing the load power over real resistances gives Rpower = |Z₂₀ + A/Z₁|. For efficiency, substituting the current ratio from the two loop equations into Pout/Pin and differentiating gives Reff = √(|Z₂₀|² + A R₂/R₁). Both expressions include detuning and use the effective resistances at the selected frequency. At zero drive or zero coupling there is no unique optimum. The table gives the reason for each blank cell, including excluded coil intersections.

### Component and geometry inputs

Edit a copy of `config/hypothetical.json` or change the app sidebar and click **Apply inputs**. Uploading a JSON file restores its settings. Keep the original theory configuration and create a second file for measured or independently calibrated values. Update the `provenance` entries with the quantity, units, origin and applicable frequency. Add the date and uncertainty if known.

| Input | Meaning |
|---|---|
| `tx`, `rx` | Independent coils. Use `diameter_m`, `turns`, `spacing_m`, or supply `radii_m` as an explicit list in winding order. Always supply `wire_diameter_m`. |
| `diameter_m`, `spacing_m` | Outer **centreline** diameter and centre-to-centre radial pitch. For six turns of pitch 0.002 m the demo radii run from 0.200 to 0.190 m. If your 40 cm measurement spans the outside edges, subtract one wire diameter to obtain the centreline diameter. |
| `pose` | `distance_m` is axial centre separation. `x_m`, `y_m` are lateral offsets. `tilt_rad` is the angle between normals. `azimuth_rad` sets the direction of tilt. The app displays angles in degrees. |
| `primary`, `secondary` | Supply `l_h` in H, `c_f` in F and `r_ac_ohm` in Ω. Each demo side uses a hypothetical 50 µH, approximately 465 nF and 0.4 Ω. Editing geometry changes the computed mutual inductance. Supply suitable self-inductances and resistances for each revised coil. |
| `frequency_hz`, `source_v_rms`, `load_ohm` | Positive operating frequency, sinusoidal AC terminal voltage magnitude and equivalent resistive AC load. Reference source phase is 0°. |
| `resistivity_ohm_m`, `segments` | Copper resistivity for the DC estimate and numerical wire segments per turn. The example uses an estimated 1.68 × 10⁻⁸ Ω m near room temperature. |
| `conversion` | Optional `driver_efficiency` and `rectifier_efficiency` are fractions. Optional `source_rms_per_dc_v` is a separately characterized ratio between AC fundamental RMS voltage and DC input voltage. All three are unknown in the example. |

A resonator can include a `resistance_table` of `[frequency_hz, resistance_ohm]` pairs in strictly increasing frequency order. The model interpolates linearly over that table. Sweeps outside the characterized band return an explicit error for those points. This provides a way to include the combined effects of skin and proximity losses from measurements. Constant resistance remains the basic linear model. Nonlinear rectifier behaviour, driver current limiting, heating and saturation require separate extensions.

## How the physics works

### Geometry, magnetic field and flux

Let **u** and **v** be perpendicular unit vectors in a coil's plane, **n** = **u** × **v** its normal and **c** its centre. A turn of radius *r* follows **p**(*t*) = **c** + *r*(**u** cos *t* + **v** sin *t*) for 0 ≤ *t* ≤ 2π. Both coils start in the x–y plane. The receiver undergoes a rotation about y by the tilt, a rotation about z by the azimuth, and a translation to (x, y, d). Rotation about a circular coil's own normal leaves its ideal geometry unchanged.

On the transmitter axis, one turn gives Bz = μ₀ I r² / [2(r² + z²)³ᐟ²]. Equal-radius turns multiply this by N. With different radii the code sums one analytical term per turn. Away from the axis, split each turn into straight chords d**l**. For each chord, **R** points from its midpoint to the observation point. Sum (μ₀I/4π)(d**l** × **R**)/|**R**|³. The code batches observation points to limit memory use. Both methods assume propagation delays are negligible and the current is uniform along a filament. [OpenStax, magnetic field of a current loop](https://openstax.org/books/university-physics-volume-2/pages/12-4-magnetic-field-of-a-current-loop)

Receiver flux depends on the field over its whole area. The code integrates **B** · **n** ρ dρ dφ over each circular disk using Gauss–Legendre radial nodes and equally spaced angular samples. It integrates each nested annulus once. Adding turn fluxes gives the flux linkage λ₂. Setting I₁ = 1 A makes λ₂/I₁ numerically equal to M in henries. Each turn's operating flux is also available on the numerical checks page. [OpenStax, mutual inductance](https://openstax.org/books/university-physics-volume-2/pages/14-1-mutual-inductance)

The independent Neumann method sums (μ₀/4π)(d**l**₁ · d**l**₂)/|**r**₁ − **r**₂| over all segment pairs. Swapping the coils leaves the result unchanged. Circuit calculations use this method. Its signed result records winding orientation. The quantity k = M/√(L₁L₂) must satisfy |k| ≤ 1 because stored magnetic energy must be nonnegative for every choice of currents. A larger value raises an error and calls for checking the inductances, geometry and mesh.

Wire clearance uses smooth circular centrelines and finite wire diameters, independently of field mesh size. Two turn planes can cross while the wires remain clear. A physically touching TX/RX pair is excluded. If a valid receiver disk is pierced by the source wire, the flat surface quadrature reports the limitation and the Neumann calculation remains available. The field map masks a grid-step region near a winding where the grid cannot resolve the variation. Field lines trace the interpolated TX field in y = 0. In this symmetry plane the transmitter field has no y component.

The angle graph compares M(θ) with M(0) cos θ. The cosine model assumes a nearly uniform field normal to the original receiver. A tilted 40 cm receiver samples different field strengths and directions across its surface. At large angles the signed M can reverse, which changes receiver phase. In the linear circuit, reversing only the sign of M preserves power.

### AC circuit and efficiency

Use RMS phasors. A phasor I stores both size and timing. Its instantaneous current is i(t) = √2 Re[I exp(jωt)], with ω = 2πf. For a sinusoid the peak magnitude is √2 |I|. Impedance combines dissipation and phase shift. A series branch has Z = R + j(ωL − 1/(ωC)). The secondary Z₂ includes its equivalent load. An isolated branch resonates at f₀ = 1/(2π√LC), where its inductive and capacitive reactances cancel. [OpenStax, resonance in an AC circuit](https://openstax.org/books/university-physics-volume-2/pages/15-5-resonance-in-an-ac-circuit)

The two loop equations are V = Z₁ I₁ + jωM I₂ and 0 = jωM I₁ + Z₂ I₂. NumPy solves their 2 × 2 complex matrix simultaneously. The input impedance is Z₁ + (ωM)²/Z₂. This extra term explains how changing the receiver affects the transmitter. The mismatch control sets 100(f₀₂/f₀₁ − 1) by changing C₂ alone. A regular frequency sweep keeps both capacitors fixed. Detected splitting refers to interior maxima of sampled **load power** with at least 1% prominence relative to the largest valid power in the sweep.

Real input power equals Re(V I₁*), where * denotes complex conjugation. Useful AC output power is |I₂|² Rload. The two branch losses are |I₁|² R₁ and |I₂|² R₂. Every operating point checks that the input equals the sum of those three terms within floating-point tolerance. Link efficiency is 100 Pout/Pin. Because its matrix is fixed in a voltage sweep, current is proportional to voltage, and each real-power term is proportional to voltage squared. [OpenStax, power in an AC circuit](https://openstax.org/books/university-physics-volume-2/pages/15-4-power-in-an-ac-circuit)

### Limits that matter for your PWS

The series–series equivalent circuit assumes a sinusoidal source at the link terminals, linear inductors, series capacitors and a resistive equivalent receiver load. Your driver's actual topology, waveform and rectifier input impedance still need characterization. The DC supply reading alone does not determine the AC source RMS voltage.

Each coil is a collection of series-connected, concentric, coplanar circles. Leads, radial connections, enamel thickness, nearby metal, stray capacitance and inter-turn voltage distributions are omitted. The copper estimate uses the sum of the circumferences and Rdc = ρℓ/[π(dwire/2)²]. If 1.0 mm includes enamel, obtain a copper diameter for resistance and account for the difference when assessing clearance. Effective AC resistance and measured inductance are independent model inputs.

The field and flux displays refer to the transmitter contribution. A field per ampere isolates geometry. Its RMS magnitude at an operating point is the per-ampere field times |I₁|. Signed flux and linkage values use the transmitter current as their phase reference. Very small numerical values near a true null depend on mesh accuracy. Compare absolute differences in henries near a null, where a percentage error can be misleading.

## Import your measurements

Use `data/measurements_template.csv` with a comma delimiter, decimal points and one row per repeat. Save the raw data separately. Angles in CSV use degrees. The app computes the predictions at each row's operating conditions before aggregating repeats.

| Columns | Interpretation |
|---|---|
| `boundary` | `ac_link` for sinusoidal measurements from AC link terminals to an effective resistive AC load. `dc_to_dc` for steady DC supply input to rectified DC output. |
| `distance_m, angle_deg, frequency_hz, load_ohm` | Actual axial separation, tilt, operating frequency and load resistance at the chosen output boundary. |
| `vin_v, iin_a, vout_v, iout_a` | Input and output voltage/current magnitudes. Use RMS for AC and steady DC readings for DC. |
| `input_pf` | Required AC input power factor. For sinusoidal signals PF = cos(phase difference). The AC output assumes a resistive load. For substantial ripple or distorted waveforms, determine real power from simultaneous voltage/current waveforms before using this simplified comparison. |
| `source_ac_v_rms, equivalent_ac_load_ohm` | Extra DC-run information. A DC prediction needs the equivalent AC load and either an independently determined AC terminal RMS voltage or a characterized voltage ratio. It also needs both converter efficiency factors in the applicable model JSON. |
| `setpoint, repeat_id` | Optional identifiers. Give repetitions at one nominal setting the same setpoint name. The original run labels remain in the row export. |
| `x_m, y_m, mismatch_pct` | Optional lateral offsets and RX isolated-frequency offset for the run. Empty cells use the geometry and tuning from the active model. |
| `u_…` | Optional one-standard-uncertainty inputs in the same units as each column. Supported for the four electrical readings, input power factor, distance, angle, frequency and load. Leave unknown uncertainties empty. |

For a DC observation, measured efficiency is 100 Vout Iout/(Vin Iin). For AC, the denominator includes measured input power factor. The optional constant-factor DC extension uses Pin,DC = Pin,link/ηdriver and Pout,DC = Pout,link ηrectifier. It applies only where those factors have been characterized. Missing converter data leave the DC measurements visible and the DC predictions blank with a reason.

For an independent calibration, copy the original JSON, replace the relevant values with parameters obtained from separate component measurements or a separate calibration dataset, and record their sources. Upload that file in **Measurements** alongside the observations. The app keeps original theory, calibrated predictions and measured means in separate columns. Test agreement on held-out runs if you used fitted values.

Rows are grouped by boundary, geometry, frequency, tuning and load. A named setpoint permits small input-voltage variations across repeats. Without a setpoint name, the excitation readings must also match. Each setpoint has equal weight in the statistics. MAE is the mean absolute prediction error, RMSE gives larger errors more weight, and signed bias is prediction minus observation. Efficiency errors are **percentage points**. R² is undefined when all observed values are equal. Scores include only matched finite observations and predictions at the same boundary. The export reports how many setpoints contributed.

Vertical error bars use first-order uncertainty propagation. For independent measurements of P = VI, u(P)² = I²u(V)² + V²u(I)². The AC expression also includes the power-factor term. For repeats, the program combines the standard error of the mean with independent instrument contributions to the mean in quadrature. Supply instrument components independent of the observed repeat scatter to avoid double counting. Shared meter-calibration errors and correlated inputs require a separate covariance calculation and do not average down. If instrument uncertainties are incomplete, the bar shows repeat SEM alone when available. Otherwise it is blank. The exported `error_basis` columns state the basis. Horizontal bars use the largest supplied standard setting uncertainty in each group. Geometry and component uncertainties are not propagated into prediction bands. [NIST, combining standard uncertainty components](https://physics.nist.gov/cuu/Uncertainty/combination.html)

## Reproduce results from the terminal

Run these commands from the project directory. Put global options such as `--config` and `--out` before the subcommand. Without `--out`, results print to the terminal. With it, each command creates a new timestamped folder containing CSV output, the input JSON and command arguments. Sweeps and maps also save PNG and SVG figures.

```sh
python main.py point
python main.py convergence --segments 32 64 128 --radial 8 --azimuth 48
python main.py --out results sweep distance_m 0.03 0.40 --quantity efficiency_pct
python main.py --out results sweep angle_deg 0 90 --quantity mutual_h
python main.py --out results map mismatch_pct/frequency_hz --x -20 20 --y 25000 42000 --quantity output_w
python main.py --out results map distance_m/angle_deg --x 0.03 0.40 --y 0 90 --quantity load_for_max_efficiency_ohm
python main.py --config my_zvs_model.json --out results sweep zvs_input_v_dc 0 5 --quantity output_w
python main.py --config my_model.json --out results compare my_measurements.csv --calibrated my_calibration.json
```

The last command uses your own filenames. A calibration file is optional. Run `python main.py --help` for the available commands.

## Project guide

| Location | Role |
|---|---|
| `config/` | Input classes, validation and the explicitly hypothetical JSON example |
| `physics/` | Geometry, analytical and numerical fields, mutual inductance, impedances, currents and powers |
| `simulations/` | Single-variable sweeps, combined maps, peak detection and convergence tables |
| `visualization/` | Plotly interactions, equivalent Matplotlib exports and interface controls |
| `analysis/` | CSV validation, uncertainties, repeats and comparison statistics |
| `data/` | Blank measurements template |
| `tests/` | Pytest checks for physics, validation, data handling, exports and app navigation |
| `results/` | Hypothetical reference output and destination for your own saved runs |
| `main.py`, `app.py` | Command-line and Streamlit entry points |

The tests verify axial agreement and segment refinement, a coaxial one-turn integral benchmark, flux/Neumann agreement for a displaced tilted coil, reciprocity, valid geometry and passive coupling. Circuit tests cover uncoupled power, energy balance, resonance, split peaks, phase behaviour and voltage scaling. Synthetic numerical fixtures in the tests exercise arithmetic and import paths. No experimental dataset is bundled.
