"""
size_system.py

Sizes a PEM electrolyzer and hydrogen storage vessel to meet a fixed, flat
hydrogen demand from a dedicated wind + solar supply, backed by grid
electricity import when renewable generation is insufficient. Solved as a
single linear program (LP) using scipy.optimize.linprog (HiGHS solver,
bundled with scipy - no external solver installation required).

Decision variables (per hour t, over one full year, 8760 hours):
  p_elz[t]        electrolyzer power draw (kW)
  soc[t]          hydrogen storage state of charge at end of hour t (kg)
  grid_import[t]  grid electricity imported as backup (kWh)

Sizing variables (single values, chosen by the optimizer):
  P_elz_cap       electrolyzer power capacity (kW)
  S_max           hydrogen storage capacity (kg)

Objective: minimize annualized system cost =
  P_elz_cap * annualized electrolyzer CAPEX (EUR/kW/yr)
  + S_max   * annualized storage CAPEX (EUR/kg/yr)
  + sum(grid_import[t]) * grid electricity price (EUR/kWh)

Constraints:
  - Hydrogen storage mass balance (with cyclic year-end boundary)
  - p_elz[t] <= P_elz_cap for all t
  - soc[t]   <= S_max for all t
  - p_elz[t] <= renewable generation[t] + grid_import[t] for all t
    (electrolyzer can only be powered by what's actually available)

Run:
    python size_system.py
Requires: renewable_profile.csv (run generate_renewable_profile.py first,
or supply your own real data in the same format)
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Assumptions (all editable - see README for sourcing notes)
# ---------------------------------------------------------------------------

T = 8760  # hours in a year

# Fixed hydrogen demand: flat industrial offtake, kg/h
H2_DEMAND_KG_H = 20.8  # ~500 kg/day, e.g. a small industrial user or refuelling hub

# Electrolyzer
ELECTROLYZER_KWH_PER_KG = 55.0     # system-level specific energy consumption (PEM, incl. auxiliaries)
ELECTROLYZER_CAPEX_EUR_PER_KW = 800.0
ELECTROLYZER_LIFETIME_YEARS = 20

# Hydrogen storage (compressed gas, mid-pressure)
STORAGE_CAPEX_EUR_PER_KG = 500.0
STORAGE_LIFETIME_YEARS = 25

# Renewable plant sizes (fixed scenario inputs - not optimized in this model;
# vary these and re-run to explore different co-located renewable build-outs)
WIND_CAPACITY_KW = 2000.0
SOLAR_CAPACITY_KW = 1500.0

# Grid backup electricity price (German industrial average, 2025/26 basis;
# see README for sourcing note - update this if your situation differs,
# e.g. if eligible for the subsidized industrial electricity price)
GRID_PRICE_EUR_PER_KWH = 0.10

# Discount rate for CAPEX annualization
DISCOUNT_RATE = 0.06

# ---------------------------------------------------------------------------
# Load renewable profile
# ---------------------------------------------------------------------------

profile = pd.read_csv("renewable_profile.csv")
assert len(profile) == T, f"Expected {T} hourly rows, got {len(profile)}"

renewable_gen_kW = (
    WIND_CAPACITY_KW * profile["wind_cf"].values
    + SOLAR_CAPACITY_KW * profile["solar_cf"].values
)

# ---------------------------------------------------------------------------
# Capital recovery factor (annualizes a lump CAPEX into an equivalent
# uniform annual cost over the asset's lifetime, given the discount rate)
# ---------------------------------------------------------------------------

def capital_recovery_factor(rate, years):
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)

crf_elz = capital_recovery_factor(DISCOUNT_RATE, ELECTROLYZER_LIFETIME_YEARS)
crf_stor = capital_recovery_factor(DISCOUNT_RATE, STORAGE_LIFETIME_YEARS)

annualized_elz_cost_per_kW = ELECTROLYZER_CAPEX_EUR_PER_KW * crf_elz
annualized_stor_cost_per_kg = STORAGE_CAPEX_EUR_PER_KG * crf_stor

# ---------------------------------------------------------------------------
# Build the LP
# Variable vector x = [p_elz(T), soc(T), grid_import(T), P_elz_cap, S_max]
# ---------------------------------------------------------------------------

N = 3 * T + 2
idx_p = lambda t: t
idx_soc = lambda t: T + t
idx_grid = lambda t: 2 * T + t
IDX_PCAP = 3 * T
IDX_SMAX = 3 * T + 1

# --- Objective ---
c = np.zeros(N)
c[idx_grid(np.arange(T))] = GRID_PRICE_EUR_PER_KWH
c[IDX_PCAP] = annualized_elz_cost_per_kW
c[IDX_SMAX] = annualized_stor_cost_per_kg

# --- Equality constraints: hydrogen storage mass balance (cyclic) ---
# soc[t] - soc[t-1] - p_elz[t]/eta = -demand[t]   (eta in kg per kWh)
kg_per_kWh = 1.0 / ELECTROLYZER_KWH_PER_KG

rows_eq, cols_eq, vals_eq = [], [], []
b_eq = np.full(T, -H2_DEMAND_KG_H)

for t in range(T):
    t_prev = (t - 1) % T
    rows_eq += [t, t, t]
    cols_eq += [idx_soc(t), idx_soc(t_prev), idx_p(t)]
    vals_eq += [1.0, -1.0, -kg_per_kWh]

A_eq = sp.csr_matrix((vals_eq, (rows_eq, cols_eq)), shape=(T, N))

# --- Inequality constraints (A_ub @ x <= b_ub) ---
# (1) p_elz[t] - P_elz_cap <= 0
rows1 = np.arange(T)
cols1a = idx_p(np.arange(T))
cols1b = np.full(T, IDX_PCAP)
A1 = sp.csr_matrix(
    (np.concatenate([np.ones(T), -np.ones(T)]),
     (np.concatenate([rows1, rows1]), np.concatenate([cols1a, cols1b]))),
    shape=(T, N),
)
b1 = np.zeros(T)

# (2) soc[t] - S_max <= 0
rows2 = np.arange(T)
cols2a = idx_soc(np.arange(T))
cols2b = np.full(T, IDX_SMAX)
A2 = sp.csr_matrix(
    (np.concatenate([np.ones(T), -np.ones(T)]),
     (np.concatenate([rows2, rows2]), np.concatenate([cols2a, cols2b]))),
    shape=(T, N),
)
b2 = np.zeros(T)

# (3) p_elz[t] - grid_import[t] <= renewable_gen[t]
rows3 = np.arange(T)
cols3a = idx_p(np.arange(T))
cols3b = idx_grid(np.arange(T))
A3 = sp.csr_matrix(
    (np.concatenate([np.ones(T), -np.ones(T)]),
     (np.concatenate([rows3, rows3]), np.concatenate([cols3a, cols3b]))),
    shape=(T, N),
)
b3 = renewable_gen_kW

A_ub = sp.vstack([A1, A2, A3]).tocsr()
b_ub = np.concatenate([b1, b2, b3])

# --- Bounds: all variables >= 0, no upper bound ---
bounds = [(0, None)] * N

# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------

print("Solving LP (this may take up to ~30-60 seconds for a full year at hourly resolution)...")
result = linprog(
    c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
)

if not result.success:
    raise RuntimeError(f"Optimization failed: {result.message}")

x = result.x
p_elz = x[idx_p(np.arange(T))]
soc = x[idx_soc(np.arange(T))]
grid_import = x[idx_grid(np.arange(T))]
P_elz_cap = x[IDX_PCAP]
S_max = x[IDX_SMAX]

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

annual_h2_demand_kg = H2_DEMAND_KG_H * T
total_annualized_cost = result.fun
lcoh = total_annualized_cost / annual_h2_demand_kg

grid_energy_total_kWh = grid_import.sum()
elz_energy_total_kWh = p_elz.sum()
renewable_share_pct = 100 * (1 - grid_energy_total_kWh / max(elz_energy_total_kWh, 1e-9))

storage_duration_hours = S_max / H2_DEMAND_KG_H if H2_DEMAND_KG_H > 0 else 0

print("\n" + "=" * 70)
print("Electrolyzer + H2 Storage Sizing Result")
print("=" * 70)
print(f"Fixed H2 demand:               {H2_DEMAND_KG_H:.1f} kg/h ({annual_h2_demand_kg:,.0f} kg/yr)")
print(f"Wind capacity (input):          {WIND_CAPACITY_KW:,.0f} kW")
print(f"Solar capacity (input):         {SOLAR_CAPACITY_KW:,.0f} kW")
print(f"\nOptimal electrolyzer capacity:  {P_elz_cap:,.1f} kW")
print(f"Optimal storage capacity:       {S_max:,.1f} kg H2  ({storage_duration_hours:.1f} h of demand)")
print(f"\nGrid electricity used:          {grid_energy_total_kWh:,.0f} kWh/yr")
print(f"Renewable share of electrolyzer power: {renewable_share_pct:.1f} %")
print(f"\nTotal annualized cost:          EUR {total_annualized_cost:,.0f} / yr")
print(f"Levelized cost of hydrogen (LCOH): EUR {lcoh:.2f} / kg H2")
print("\n(LCOH here covers electrolyzer + storage CAPEX and grid backup OPEX")
print(" only; it excludes the wind/solar plant CAPEX, since those capacities")
print(" are treated as a fixed scenario input in this model - see README.)")

# ---------------------------------------------------------------------------
# Save results and chart
# ---------------------------------------------------------------------------

results_df = pd.DataFrame({
    "hour": np.arange(T),
    "renewable_gen_kW": renewable_gen_kW,
    "p_elz_kW": p_elz,
    "grid_import_kWh": grid_import,
    "soc_kg": soc,
})
results_df.to_csv("hourly_results.csv", index=False)

# Plot one representative winter week and one summer week
fig, axes = plt.subplots(2, 1, figsize=(11, 7))
winter_start, summer_start = 24 * 15, 24 * 196  # mid-January, mid-July
week = 24 * 7

for ax, start, title in zip(axes, [winter_start, summer_start], ["Mid-January (winter) week", "Mid-July (summer) week"]):
    sl = slice(start, start + week)
    ax.plot(results_df["hour"][sl], renewable_gen_kW[sl], label="Renewable generation", color="#2f8f57")
    ax.plot(results_df["hour"][sl], p_elz[sl], label="Electrolyzer power draw", color="#1f8fae")
    ax.plot(results_df["hour"][sl], grid_import[sl], label="Grid import", color="#a8651f", linestyle="--")
    ax2 = ax.twinx()
    ax2.plot(results_df["hour"][sl], soc[sl], label="Storage SOC (kg)", color="#8a4fb0", alpha=0.6)
    ax2.set_ylabel("Storage SOC (kg H2)")
    ax.set_ylabel("Power (kW)")
    ax.set_title(title)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("system_operation.png", dpi=150)
print("\nHourly results saved to hourly_results.csv")
print("Operation chart saved to system_operation.png")
