# Electrolyzer + Hydrogen Storage Sizing Tool

A linear programming model that sizes a PEM electrolyzer and hydrogen
storage vessel to meet a fixed hydrogen demand from a dedicated wind and
solar supply, backed by grid electricity import, minimizing total
annualized system cost. Solved with `scipy.optimize.linprog` (HiGHS
solver) — no external solver installation required.

This complements a production-side simulation (SMR-based blue hydrogen,
see companion project) by addressing the other half of the hydrogen value
chain: matching flexible, renewable-driven production to a fixed demand,
which is the central sizing question for any electrolytic hydrogen project
in Germany's renewable buildout.

## What it does

Given:
- A fixed, flat hourly hydrogen demand (e.g. an industrial offtake or refuelling hub)
- An hourly wind + solar generation profile for a full year
- Electrolyzer and storage CAPEX assumptions
- A grid electricity backup price

The model finds the **electrolyzer capacity** and **hydrogen storage
capacity** that minimize total annualized cost (CAPEX + grid backup OPEX)
while always meeting demand, using an hourly-resolution linear program
over a full year (8,760 hours).

## Files

| File | Purpose |
|------|---------|
| `generate_renewable_profile.py` | Generates a synthetic, representative German wind+solar hourly profile |
| `renewable_profile.csv` | Output of the above — replace with real renewables.ninja data for a rigorous analysis |
| `size_system.py` | Main LP model — single-point sizing result |
| `sensitivity_analysis.py` | Sweeps storage CAPEX and grid price to show sensitivity of the optimal design |
| `hourly_results.csv` | Full hourly solution (generation, electrolyzer draw, grid import, storage SOC) |
| `system_operation.png` | Chart of one winter and one summer week of system operation |
| `sensitivity_analysis.png` | Sensitivity sweep charts |

## Running it

```bash
pip install numpy pandas scipy matplotlib
python generate_renewable_profile.py   # creates renewable_profile.csv
python size_system.py                  # main sizing result
python sensitivity_analysis.py         # sensitivity sweeps
```

## Model formulation

Decision variables (hourly, over one year):
- `p_elz[t]` — electrolyzer power draw (kW)
- `soc[t]` — hydrogen storage state of charge (kg)
- `grid_import[t]` — grid electricity backup (kWh)

Sizing variables (chosen by the optimizer):
- `P_elz_cap` — electrolyzer power capacity (kW)
- `S_max` — hydrogen storage capacity (kg)

Objective: minimize `P_elz_cap × annualized electrolyzer CAPEX + S_max ×
annualized storage CAPEX + sum(grid_import) × grid price`.

Key constraints: hourly hydrogen mass balance with a cyclic year-end
boundary (storage ends the year where it started), electrolyzer power
capped at its capacity, storage capped at its capacity, and electrolyzer
power limited to available renewable generation plus grid backup.

## Key assumptions (all editable in the scripts — see comments)

- Electrolyzer: 800 EUR/kW CAPEX, 55 kWh/kg specific consumption, 20-year life
- Storage (compressed gas): 500 EUR/kg CAPEX, 25-year life
- Grid backup: 0.10 EUR/kWh, roughly the German industrial average reported
  by the Bundesnetzagentur as of late 2025; **update this if your target
  scenario qualifies for the subsidized industrial electricity price
  (target 0.05 EUR/kWh under the 2026-2028 scheme)** — the sensitivity
  analysis includes this lower price point explicitly
- Discount rate: 6%, used to annualize CAPEX via a standard capital
  recovery factor
- Wind and solar plant capacities are treated as a **fixed scenario input**,
  not optimized — this model answers "given a renewable plant of this
  size, how should I size the electrolyzer and storage," not "what's the
  optimal renewable plant size." Extending to co-optimize renewable
  capacity is a natural next step (see below).

## Validated results (synthetic profile, base case)

For a 500 kg/day flat demand, 2 MW wind + 1.5 MW solar, base-case costs:

| Metric | Result |
|--------|--------|
| Optimal electrolyzer capacity | 1,693 kW |
| Optimal storage capacity | 481 kg H2 (~23 hours of demand) |
| Renewable share of electrolyzer power | 88.9% |
| LCOH (electrolyzer + storage + grid backup only) | EUR 1.36/kg |

**Sensitivity findings:**
- Storage CAPEX from EUR 200-1500/kg → optimal storage duration falls
  from ~41h to ~10h, and LCOH rises modestly (EUR 1.27 → EUR 1.49/kg) —
  the system is not highly sensitive to storage cost in this demand/supply
  configuration, since the electrolyzer can be oversized as a substitute
  for storage.
- Grid price from EUR 0.05-0.30/kWh → both electrolyzer capacity (1,425 →
  2,130 kW) and storage duration (10h → 52h) increase substantially, and
  LCOH more than doubles (EUR 1.01 → EUR 2.30/kg). The system is far more
  sensitive to the grid backup price than to storage cost, since a higher
  grid price pushes the optimizer to build more of both the electrolyzer
  and storage to avoid relying on expensive backup power.

## Important note on the renewable profile

The included `renewable_profile.csv` is generated by
`generate_renewable_profile.py` as a **synthetic, representative** profile
shaped to match published seasonal and diurnal patterns for German wind
(higher in winter) and solar (strong summer peak, midday bell curve) — it
is not measured or reanalysis weather data. For a rigorous analysis:

1. Register for a free account at [renewables.ninja](https://www.renewables.ninja)
2. Download hourly wind and solar capacity factor data for your chosen
   German location and turbine/panel specification
3. Save as `renewable_profile.csv` with columns `hour, wind_cf, solar_cf`
   (matching the generated file's format) to replace the synthetic data

## Known simplifications and possible extensions

- **No co-optimization of renewable capacity.** Wind and solar plant sizes
  are fixed scenario inputs; a natural extension is adding them as
  decision variables (with their own CAPEX) to find the fully optimal
  system, not just the optimal electrolyzer+storage given a renewable plant.
- **No storage round-trip losses.** Hydrogen storage (unlike battery
  storage) has minimal round-trip energy loss once compressed, so this was
  not modeled — but compression energy itself was also not explicitly
  accounted for and is a reasonable next addition.
- **Flat demand profile.** Real industrial or refuelling demand often has
  its own daily/weekly pattern; the model accepts any hourly demand vector,
  so this is a data-input change, not a structural one.
- **Single electrolyzer efficiency, no degradation or partial-load curve.**
  Real PEM electrolyzers have efficiency that varies with load; a fixed
  specific energy consumption was assumed for tractability.
- **A natural stronger version of this project**: contribute a feature or
  fix to an existing open-source energy systems tool such as PyPSA-Eur,
  which models exactly these dynamics at a much larger, multi-node scale.

## Author

Shubhom Moulick — M.Sc. Clean Energy Processes, FAU Erlangen-Nürnberg.
