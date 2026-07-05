"""
generate_renewable_profile.py

Generates an hourly wind + solar capacity factor profile for a full year,
shaped to match the general seasonal and diurnal patterns typical of a
Northern/Central German site (e.g. Lower Saxony or Schleswig-Holstein for
wind-favourable siting; comparable insolation for solar).

IMPORTANT: This is a SYNTHETIC, REPRESENTATIVE profile for demonstration and
initial sizing purposes only, not measured or reanalysis weather data. It is
shaped using published seasonal/diurnal generation patterns for German wind
and solar (higher wind in winter, strong solar seasonality, midday solar
peak), but the hour-to-hour detail is procedurally generated, not observed.

For a rigorous analysis, replace this with real data:
  1. Register for a free account at https://www.renewables.ninja
  2. Download hourly wind and solar capacity factor time series for your
     chosen German location and turbine/panel specification
  3. Save as 'renewable_profile.csv' with columns: hour, wind_cf, solar_cf
     (matching the format this script produces), replacing the generated file

Run:
    python generate_renewable_profile.py
Produces:
    renewable_profile.csv  (8760 rows: hour 0-8759, wind_cf, solar_cf)
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
HOURS_PER_YEAR = 8760

rng = np.random.default_rng(RNG_SEED)
hours = np.arange(HOURS_PER_YEAR)
day_of_year = hours // 24
hour_of_day = hours % 24

# ---------------------------------------------------------------------------
# Solar capacity factor: strong seasonal swing (peak ~June, trough ~December),
# bell-shaped diurnal profile centered on solar noon, zero at night.
# ---------------------------------------------------------------------------

seasonal_solar_factor = 0.5 + 0.5 * np.cos(2 * np.pi * (day_of_year - 172) / 365)
# day 172 (~June 21) is the seasonal peak; 0.5+-0.5 keeps this in [0, 1]

daylight_hours = 8 + 8 * seasonal_solar_factor  # roughly 8h in winter, 16h in summer
solar_noon = 12
hour_angle = (hour_of_day - solar_noon) / (daylight_hours / 2)
diurnal_solar = np.clip(np.cos(hour_angle * np.pi / 2), 0, None) ** 1.5
diurnal_solar[np.abs(hour_angle) > 1] = 0  # zero outside daylight window

solar_cf = 0.75 * seasonal_solar_factor ** 0.5 * diurnal_solar
solar_cf += rng.normal(0, 0.04, HOURS_PER_YEAR)  # cloud-cover-like noise
solar_cf = np.clip(solar_cf, 0, 1)

# ---------------------------------------------------------------------------
# Wind capacity factor: German pattern is inverse-seasonal to solar (windier
# in winter), less pronounced diurnal pattern, more short-term variability.
# Modeled as a mean-reverting random walk with a seasonal mean shift.
# ---------------------------------------------------------------------------

seasonal_wind_mean = 0.42 - 0.14 * np.cos(2 * np.pi * (day_of_year - 172) / 365)
# higher mean in winter (~0.56), lower in summer (~0.28), typical German onshore pattern

wind_cf = np.zeros(HOURS_PER_YEAR)
wind_cf[0] = seasonal_wind_mean[0]
mean_reversion = 0.08
noise_scale = 0.10
for t in range(1, HOURS_PER_YEAR):
    shock = rng.normal(0, noise_scale)
    wind_cf[t] = (
        wind_cf[t - 1]
        + mean_reversion * (seasonal_wind_mean[t] - wind_cf[t - 1])
        + shock
    )
wind_cf = np.clip(wind_cf, 0, 1)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

df = pd.DataFrame({"hour": hours, "wind_cf": wind_cf, "solar_cf": solar_cf})
df.to_csv("renewable_profile.csv", index=False)

print(f"Generated {HOURS_PER_YEAR} hourly capacity factors -> renewable_profile.csv")
print(f"Mean wind CF:  {wind_cf.mean():.3f}  (annual average)")
print(f"Mean solar CF: {solar_cf.mean():.3f}  (annual average)")
print("\nNOTE: this is a synthetic representative profile for demonstration.")
print("Replace with real renewables.ninja data for a rigorous analysis (see")
print("docstring at the top of this file for instructions).")
