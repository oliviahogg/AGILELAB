"""
kinetic_parameter_fitting.py

Reusable tools for fitting SiO2 dissolution kinetic parameters using
simultaneous nonlinear least-squares optimisation.

This module does not define the rate equation itself. It uses the existing
`sio2_dissolution_rate()` function used elsewhere in the project.

Workflow
--------
Experimental data: temperature, pH, observed k
        ↓
fit_simultaneous_log_kinetic_parameters()
        ↓
least_squares()
        ↓
calculate_log_rate_residuals()
        ↓
predict_dissolution_rates_from_trial_parameters()
        ↓
convert_trial_parameters_to_kinetic_dict()
        ↓
sio2_dissolution_rate()
        ↓
predicted rates
        ↓
log10(predicted) - log10(observed)
        ↓
optimiser updates parameters until convergence
"""

import numpy as np
from scipy.optimize import least_squares


R_GAS_CONSTANT = 8.314


def calc_far_ebqm_k(
    SiO2_kgkg,
    As_m2kg,
    time_sec,
    FRR,
    Msi=0.06008
):
    """
    Calculate apparent far-from-equilibrium dissolution rate constant k.

    Parameters
    ----------
    SiO2_kgkg : float or array-like
        Dissolved SiO2 concentration as kg SiO2 / kg water.
    As_m2kg : float or array-like
        Specific surface area as m2 / kg rock.
    time_sec : float or array-like
        Reaction time in seconds.
    FRR : float or array-like
        Fluid-to-rock ratio as kg water / kg rock.
    Msi : float, default 0.06008
        Molar mass of SiO2 in kg/mol.

    Returns
    -------
    float or numpy.ndarray
        Apparent dissolution rate constant k in mol/m2/s.

    Notes
    -----
    k = (SiO2_kgkg * FRR) / (As_m2kg * Msi * time_sec)
    """

    sio2_kgkg = np.asarray(SiO2_kgkg, dtype=float)
    as_m2kg = np.asarray(As_m2kg, dtype=float)
    time_sec = np.asarray(time_sec, dtype=float)
    frr = np.asarray(FRR, dtype=float)

    denominator = as_m2kg * float(Msi) * time_sec

    with np.errstate(divide="ignore", invalid="ignore"):
        k = (sio2_kgkg * frr) / denominator
        k = np.where(denominator > 0, k, np.nan)

    if np.ndim(k) == 0:
        return float(k)

    return k


def convert_trial_parameters_to_kinetic_dict(trial_parameters):
    """
    Convert the optimiser parameter vector into the standard kinetic_params
    dictionary used by sio2_dissolution_rate().

    The optimiser uses a simple vector:

        [log10_Aa, Eaa, na,
         log10_Ac, Eac, nc,
         log10_An, Ean]

    The dissolution model expects a dictionary:

        {"Aa": ..., "Eaa": ..., "na": ..., etc.}

    A values are fitted in log10-space for numerical stability because
    pre-exponential factors can span many orders of magnitude.
    """

    log10_Aa, Eaa, na, log10_Ac, Eac, nc, log10_An, Ean = trial_parameters

    kinetic_params = {
        "Aa": 10**log10_Aa,
        "Eaa": Eaa,
        "na": na,

        "Ac": 10**log10_Ac,
        "Eac": Eac,
        "nc": nc,

        "An": 10**log10_An,
        "Ean": Ean,
        "nn": 0.0,

        "R": R_GAS_CONSTANT,
        "sigma": 1
    }

    return kinetic_params


def predict_dissolution_rates_from_trial_parameters(
    trial_parameters,
    temperature_c,
    pH,
    sio2_dissolution_rate
):
    """
    Predict dissolution rates for one trial set of kinetic parameters.

    This function:
    1. Converts the optimiser vector into a kinetic parameter dictionary.
    2. Sends that dictionary to the existing sio2_dissolution_rate() function.
    3. Returns the predicted dissolution rates.

    It does not do any fitting itself.
    """

    kinetic_params = convert_trial_parameters_to_kinetic_dict(trial_parameters)

    predicted_rate = sio2_dissolution_rate(
        T=temperature_c,
        pH=pH,
        Q_over_K=0,
        kinetic_params=kinetic_params,
        return_log10=False,
        temp_unit="C"
    )

    return predicted_rate


def calculate_log_rate_residuals(
    trial_parameters,
    temperature_c,
    pH,
    observed_rate,
    sio2_dissolution_rate
):
    """
    Calculate residuals in log10(rate) space.

    Residual = log10(predicted rate) - log10(observed rate)

    Using log-space means slow and fast dissolution rates are weighted more
    evenly. This is useful when rates span several orders of magnitude.
    """

    predicted_rate = predict_dissolution_rates_from_trial_parameters(
        trial_parameters=trial_parameters,
        temperature_c=temperature_c,
        pH=pH,
        sio2_dissolution_rate=sio2_dissolution_rate
    )

    # Avoid log10(0) or log10 of negative values.
    predicted_rate = np.maximum(predicted_rate, 1e-30)
    observed_rate = np.maximum(observed_rate, 1e-30)

    residuals = np.log10(predicted_rate) - np.log10(observed_rate)

    return residuals


def fit_simultaneous_log_kinetic_parameters(
    df,
    sio2_dissolution_rate,
    temperature_col="temperature_c",
    pH_col="ph_gwb_T",
    rate_col="k_molm2s",
    initial_guess=None,
    lower_bounds=None,
    upper_bounds=None,
    max_nfev=100000
):
    """
    Fit acid, basic and neutral kinetic parameters simultaneously using
    log10(rate) residuals.

    Important identifiability note
    ------------------------------
    If the input dataset only spans caustic pH conditions (for example,
    approximately pH 10 to 12), the optimiser is usually informed mainly by
    the basic branch. In that case, acid and neutral parameters can become
    weakly constrained and may drift to extreme values while still producing a
    good fit over the observed pH window.

    Practical guidance for caustic-only datasets:
    - Treat Ac/Eac/nc as the primary estimable parameters.
    - Fix or tightly bound acid/neutral terms to literature or prior values.
    - Or fit a reduced basic-only model if branch-specific fitting is desired.

    Parameters
    ----------
    df : pandas.DataFrame
        Experimental dataframe containing temperature, pH and dissolution rate.

    sio2_dissolution_rate : function
        Existing project rate function. This function is not modified.

    temperature_col : str
        Name of the temperature column in degrees Celsius.

    pH_col : str
        Name of the pH column.

    rate_col : str
        Name of the observed dissolution rate column.

    initial_guess : list, optional
        Starting guess for the optimiser:

            [log10_Aa, Eaa, na,
             log10_Ac, Eac, nc,
             log10_An, Ean]

        If not supplied, broad sensible defaults are used.

    lower_bounds, upper_bounds : list, optional
        Lower and upper bounds for the fitted parameters.

    max_nfev : int
        Maximum number of optimiser evaluations.

    Returns
    -------
    result :
        Full scipy least_squares result object.

    kinetic_params_fit : dict
        Fitted parameter dictionary ready to use with sio2_dissolution_rate().

    fit_df : pandas.DataFrame
        Cleaned dataframe with added modelled rates and residuals.
    """

    # Copy the input dataframe so the original is not modified.
    fit_df = df.copy()

    # Keep only rows with valid temperature, pH and positive rate values.
    fit_df = fit_df.dropna(subset=[temperature_col, pH_col, rate_col])
    fit_df = fit_df[fit_df[rate_col] > 0].copy()

    # Extract arrays used by the optimiser.
    temperature_c = fit_df[temperature_col].values
    pH = fit_df[pH_col].values
    observed_rate = fit_df[rate_col].values

    # Default starting parameters.
    # These are not final answers; they simply give the optimiser somewhere
    # sensible to begin.
    if initial_guess is None:
        initial_guess = [
            -6, 50000, 0.5,    # acid:   log10_Aa, Eaa, na
            -6, 50000, -0.5,   # basic:  log10_Ac, Eac, nc
            -8, 50000          # neutral: log10_An, Ean
        ]

    # Default lower bounds.
    # These prevent the optimiser from exploring clearly unrealistic regions.
    # For caustic-only datasets, consider tightening acid/neutral bounds.
    if lower_bounds is None:
        lower_bounds = [
            -30, 0, 0.0,       # acid
            -30, 0, -3.0,      # basic
            -30, 0             # neutral
        ]

    # Default upper bounds.
    # For caustic-only datasets, consider tightening acid/neutral bounds.
    if upper_bounds is None:
        upper_bounds = [
            5, 200000, 3.0,    # acid
            5, 200000, 0.0,    # basic
            5, 200000          # neutral
        ]

    # Run the simultaneous nonlinear least-squares optimisation.
    # least_squares repeatedly calls calculate_log_rate_residuals(),
    # which calls the dissolution rate function and returns model-data errors.
    result = least_squares(
        calculate_log_rate_residuals,
        x0=initial_guess,
        bounds=(lower_bounds, upper_bounds),
        args=(temperature_c, pH, observed_rate, sio2_dissolution_rate),
        max_nfev=max_nfev
    )

    # Convert the fitted optimiser vector back into the standard dictionary
    # format used elsewhere in the project.
    kinetic_params_fit = convert_trial_parameters_to_kinetic_dict(result.x)

    # Recalculate modelled rates using the final fitted parameters.
    fit_df["k_model"] = sio2_dissolution_rate(
        T=fit_df[temperature_col].values,
        pH=fit_df[pH_col].values,
        Q_over_K=0,
        kinetic_params=kinetic_params_fit,
        return_log10=False,
        temp_unit="C"
    )

    # Add useful comparison columns for plotting and diagnostics.
    fit_df["log10_k_obs"] = np.log10(fit_df[rate_col])
    fit_df["log10_k_model"] = np.log10(fit_df["k_model"])
    fit_df["log10_residual"] = fit_df["log10_k_model"] - fit_df["log10_k_obs"]

    return result, kinetic_params_fit, fit_df

# example call in script or notebook:
# from kinetic_parameter_fitting import fit_simultaneous_log_kinetic_parameters

#result, kinetic_params_fit, fit_df_out = fit_simultaneous_log_kinetic_parameters(
    fit_df,
    sio2_dissolution_rate,
    temperature_col="temperature_c",
    pH_col="ph_gwb_T",
    rate_col="k_molm2s"
#)