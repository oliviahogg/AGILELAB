# kinetic_parameter_fitting.py: Plain-English Report

## What this file does
This file helps you **estimate kinetic parameters** (acid, basic, and neutral terms) from your experiment data.

In simple terms:
- You give it measured data: temperature, pH, and observed dissolution rate.
- It repeatedly tests different parameter combinations.
- It keeps the combination that best matches your measured rates.
- It returns:
  1. the fit result,
  2. the fitted parameter dictionary,
  3. a cleaned dataframe with model-vs-data comparison columns.

It does **not** define the chemistry equation itself. It uses your existing:
- `sio2_dissolution_rate()`

## Main functions (and why they exist)

### 1) `convert_trial_parameters_to_kinetic_dict(...)`
Converts optimizer numbers into the parameter dictionary format required by `sio2_dissolution_rate()`.

Why: the optimizer works with a flat list, but your model function expects named keys like `Aa`, `Eaa`, `na`, etc.

### 2) `predict_dissolution_rates_from_trial_parameters(...)`
Takes one trial parameter set and predicts dissolution rates.

Why: this is the bridge from “trial parameter guess” to “predicted rates from the chemistry model”.

### 3) `calculate_log_rate_residuals(...)`
Computes:
- `log10(predicted rate) - log10(observed rate)`

Why: fitting in log space is more stable when rates span many orders of magnitude.

### 4) `fit_simultaneous_log_kinetic_parameters(...)`
Top-level function you call.

It:
- cleans the input dataframe,
- sets default guesses and bounds,
- runs `scipy.optimize.least_squares(...)`,
- converts final parameters to dictionary form,
- adds model-vs-observed columns to output dataframe.

## Simple flow
1. Input data (`temperature_c`, `ph_gwb_T`, `k_molm2s`)
2. Call `fit_simultaneous_log_kinetic_parameters(...)`
3. Optimizer repeatedly calls `calculate_log_rate_residuals(...)`
4. Residual function calls `predict_dissolution_rates_from_trial_parameters(...)`
5. Predictor calls `convert_trial_parameters_to_kinetic_dict(...)`
6. Then calls `sio2_dissolution_rate(...)`
7. Optimizer converges and returns best-fit parameters

## What you get back
From `fit_simultaneous_log_kinetic_parameters(...)`:
- `result`: full SciPy optimization result
- `kinetic_params_fit`: fitted parameter dict ready for `sio2_dissolution_rate(...)`
- `fit_df`: cleaned dataframe with:
  - `k_model`
  - `log10_k_obs`
  - `log10_k_model`
  - `log10_residual`

## Typical usage
```python
from kinetic_parameter_fitting import fit_simultaneous_log_kinetic_parameters
from reactive_transport.predict_pH_k_sol_functions import sio2_dissolution_rate

result, kinetic_params_fit, fit_df_out = fit_simultaneous_log_kinetic_parameters(
    df=fit_df,
    sio2_dissolution_rate=sio2_dissolution_rate,
    temperature_col="temperature_c",
    pH_col="ph_gwb_T",
    rate_col="k_molm2s",
)
```

## One-line summary
`kinetic_parameter_fitting.py` is a reusable fitting wrapper that finds the best kinetic parameters for your SiO2 dissolution model using your measured data, then gives you clean outputs for plotting and reuse.
