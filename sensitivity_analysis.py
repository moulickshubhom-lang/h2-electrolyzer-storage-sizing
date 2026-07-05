"""
sensitivity_analysis.py

Runs the electrolyzer + storage sizing LP across a range of storage CAPEX
assumptions and grid electricity prices, to show how the optimal storage
duration and LCOH respond. This is the key analytical result of the project:
a single-point sizing answer is far less useful than understanding how
sensitive that answer is to two of its most uncertain input assumptions.

Run:
    python sensitivity_analysis.py
Requires: renewable_profile.csv (run generate_renewable_profile.py first)
Produces: sensitivity_analysis.png
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog
import matplotlib.pyplot as plt

T = 8760
H2_DEMAND_KG_H = 20.8
ELECTROLYZER_KWH_PER_KG = 55.0
ELECTROLYZER_CAPEX_EUR_PER_KW = 800.0
ELECTROLYZER_LIFETIME_YEARS = 20
STORAGE_LIFETIME_YEARS = 25
WIND_CAPACITY_KW = 2000.0
SOLAR_CAPACITY_KW = 1500.0
DISCOUNT_RATE = 0.06

profile = pd.read_csv("renewable_profile.csv")
renewable_gen_kW = (
    WIND_CAPACITY_KW * profile["wind_cf"].values
    + SOLAR_CAPACITY_KW * profile["solar_cf"].values
)


def capital_recovery_factor(rate, years):
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)


crf_elz = capital_recovery_factor(DISCOUNT_RATE, ELECTROLYZER_LIFETIME_YEARS)


def solve_system(storage_capex_eur_per_kg, grid_price_eur_per_kwh):
    """Solves the sizing LP for one combination of storage CAPEX and grid price."""
    crf_stor = capital_recovery_factor(DISCOUNT_RATE, STORAGE_LIFETIME_YEARS)
    annualized_elz_cost_per_kW = ELECTROLYZER_CAPEX_EUR_PER_KW * crf_elz
    annualized_stor_cost_per_kg = storage_capex_eur_per_kg * crf_stor

    N = 3 * T + 2
    idx_p = lambda t: t
    idx_soc = lambda t: T + t
    idx_grid = lambda t: 2 * T + t
    IDX_PCAP = 3 * T
    IDX_SMAX = 3 * T + 1

    c = np.zeros(N)
    c[idx_grid(np.arange(T))] = grid_price_eur_per_kwh
    c[IDX_PCAP] = annualized_elz_cost_per_kW
    c[IDX_SMAX] = annualized_stor_cost_per_kg

    kg_per_kWh = 1.0 / ELECTROLYZER_KWH_PER_KG
    rows_eq, cols_eq, vals_eq = [], [], []
    b_eq = np.full(T, -H2_DEMAND_KG_H)
    for t in range(T):
        t_prev = (t - 1) % T
        rows_eq += [t, t, t]
        cols_eq += [idx_soc(t), idx_soc(t_prev), idx_p(t)]
        vals_eq += [1.0, -1.0, -kg_per_kWh]
    A_eq = sp.csr_matrix((vals_eq, (rows_eq, cols_eq)), shape=(T, N))

    rows1 = np.arange(T)
    A1 = sp.csr_matrix(
        (np.concatenate([np.ones(T), -np.ones(T)]),
         (np.concatenate([rows1, rows1]),
          np.concatenate([idx_p(np.arange(T)), np.full(T, IDX_PCAP)]))),
        shape=(T, N),
    )
    A2 = sp.csr_matrix(
        (np.concatenate([np.ones(T), -np.ones(T)]),
         (np.concatenate([rows1, rows1]),
          np.concatenate([idx_soc(np.arange(T)), np.full(T, IDX_SMAX)]))),
        shape=(T, N),
    )
    A3 = sp.csr_matrix(
        (np.concatenate([np.ones(T), -np.ones(T)]),
         (np.concatenate([rows1, rows1]),
          np.concatenate([idx_p(np.arange(T)), idx_grid(np.arange(T))]))),
        shape=(T, N),
    )
    A_ub = sp.vstack([A1, A2, A3]).tocsr()
    b_ub = np.concatenate([np.zeros(T), np.zeros(T), renewable_gen_kW])

    bounds = [(0, None)] * N
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        return None

    x = result.x
    P_elz_cap = x[IDX_PCAP]
    S_max = x[IDX_SMAX]
    annual_h2_demand_kg = H2_DEMAND_KG_H * T
    lcoh = result.fun / annual_h2_demand_kg
    storage_duration_h = S_max / H2_DEMAND_KG_H

    return {
        "P_elz_cap_kW": P_elz_cap,
        "S_max_kg": S_max,
        "storage_duration_h": storage_duration_h,
        "lcoh_eur_per_kg": lcoh,
    }


# ---------------------------------------------------------------------------
# Sweep 1: storage CAPEX (at fixed grid price)
# ---------------------------------------------------------------------------

storage_capex_range = [200, 350, 500, 750, 1000, 1500]
fixed_grid_price = 0.10

sweep1_results = []
print("Sweep 1: storage CAPEX sensitivity (grid price fixed at EUR 0.10/kWh)")
for capex in storage_capex_range:
    r = solve_system(capex, fixed_grid_price)
    r["storage_capex"] = capex
    sweep1_results.append(r)
    print(f"  storage CAPEX = EUR {capex:>5.0f}/kg  ->  "
          f"storage size = {r['S_max_kg']:>7.1f} kg ({r['storage_duration_h']:>5.1f} h)  "
          f"LCOH = EUR {r['lcoh_eur_per_kg']:.2f}/kg")

df1 = pd.DataFrame(sweep1_results)

# ---------------------------------------------------------------------------
# Sweep 2: grid electricity price (at fixed storage CAPEX)
# ---------------------------------------------------------------------------

grid_price_range = [0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
fixed_storage_capex = 500

sweep2_results = []
print("\nSweep 2: grid electricity price sensitivity (storage CAPEX fixed at EUR 500/kg)")
for price in grid_price_range:
    r = solve_system(fixed_storage_capex, price)
    r["grid_price"] = price
    sweep2_results.append(r)
    print(f"  grid price = EUR {price:.2f}/kWh  ->  "
          f"electrolyzer = {r['P_elz_cap_kW']:>7.1f} kW  "
          f"storage = {r['storage_duration_h']:>5.1f} h  "
          f"LCOH = EUR {r['lcoh_eur_per_kg']:.2f}/kg")

df2 = pd.DataFrame(sweep2_results)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ax = axes[0]
ax.plot(df1["storage_capex"], df1["storage_duration_h"], "o-", color="#8a4fb0", label="Storage duration (h)")
ax.set_xlabel("Storage CAPEX (EUR/kg)")
ax.set_ylabel("Optimal storage duration (hours of demand)", color="#8a4fb0")
ax2 = ax.twinx()
ax2.plot(df1["storage_capex"], df1["lcoh_eur_per_kg"], "s--", color="#a8651f", label="LCOH")
ax2.set_ylabel("LCOH (EUR/kg H2)", color="#a8651f")
ax.set_title("Sensitivity to storage CAPEX")

ax = axes[1]
ax.plot(df2["grid_price"], df2["P_elz_cap_kW"], "o-", color="#1f8fae", label="Electrolyzer capacity (kW)")
ax.set_xlabel("Grid electricity price (EUR/kWh)")
ax.set_ylabel("Optimal electrolyzer capacity (kW)", color="#1f8fae")
ax2 = ax.twinx()
ax2.plot(df2["grid_price"], df2["lcoh_eur_per_kg"], "s--", color="#a8651f", label="LCOH")
ax2.set_ylabel("LCOH (EUR/kg H2)", color="#a8651f")
ax.set_title("Sensitivity to grid electricity price")

plt.tight_layout()
plt.savefig("sensitivity_analysis.png", dpi=150)
print("\nChart saved to sensitivity_analysis.png")

df1.to_csv("sensitivity_storage_capex.csv", index=False)
df2.to_csv("sensitivity_grid_price.csv", index=False)
print("Sweep data saved to sensitivity_storage_capex.csv and sensitivity_grid_price.csv")
