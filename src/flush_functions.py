import re
import pandas as pd

OXIDE_TO_ELEMENT = {
    "SIO2": {"element": "SI", "factor": 1_000_000 * (28.0855 / 60.0843)},
    "TIO2": {"element": "TI", "factor": 1_000_000 * (47.867 / 79.8658)},
    "AL2O3": {"element": "AL", "factor": 1_000_000 * ((2 * 26.9815) / 101.9613)},
    "FE2O3": {"element": "FE", "factor": 1_000_000 * ((2 * 55.845) / 159.688)},
    "FEO": {"element": "FE", "factor": 1_000_000 * (55.845 / 71.844)},
    "MNO": {"element": "MN", "factor": 1_000_000 * (54.938 / 70.937)},
    "MGO": {"element": "MG", "factor": 1_000_000 * (24.305 / 40.304)},
    "CAO": {"element": "CA", "factor": 1_000_000 * (40.078 / 56.077)},
    "NA2O": {"element": "NA", "factor": 1_000_000 * ((2 * 22.9898) / 61.9789)},
    "K2O": {"element": "K", "factor": 1_000_000 * ((2 * 39.0983) / 94.196)},
    "P2O5": {"element": "P", "factor": 1_000_000 * ((2 * 30.9738) / 141.9445)},
}

def prepare_bulk_rock_long(
    bulk_rock,
    samples=None,
    sample_col="sample_name",
):
    """
    Convert a wide bulk rock table into long format for merging with
    element-level recovery data.

    Handles both:
    - elemental columns in ppm, e.g. Li(PPM), Nd(PPM)
    - oxide columns in wt%, e.g. SiO2(WT%), Al2O3(WT%)

    Oxide wt% values are converted to element ppm using stoichiometric
    mass fractions.

    Returns
    -------
    pd.DataFrame
        Columns:
        - sample_name
        - element_symbol
        - wholerock_ppm
        - source_type   ('ppm' or 'oxide_wt_pct')
        - source_column
    """
    df = bulk_rock.copy()

    if samples is not None:
        samples = pd.Index(samples).astype(str).str.strip()
        df = df[df[sample_col].astype(str).str.strip().isin(samples)].copy()

    ppm_cols = [c for c in df.columns if re.match(r"^[A-Za-z0-9]+\(PPM\)$", str(c).strip(), flags=re.IGNORECASE)]
    oxide_cols = [c for c in df.columns if re.match(r"^[A-Za-z0-9]+\(WT%\)$", str(c).strip(), flags=re.IGNORECASE)]

    # --- trace elements already in ppm ---
    ppm_long = df.melt(
        id_vars=[sample_col],
        value_vars=ppm_cols,
        var_name="source_column",
        value_name="wholerock_ppm",
    )

    ppm_long["element_symbol"] = (
        ppm_long["source_column"]
        .str.extract(r"^([A-Za-z0-9]+)\(PPM\)$", expand=False)
        .str.upper()
        .str.strip()
    )
    ppm_long["wholerock_ppm"] = pd.to_numeric(ppm_long["wholerock_ppm"], errors="coerce")
    ppm_long["source_type"] = "ppm"

    # --- major elements from oxide wt% ---
    oxide_long = df.melt(
        id_vars=[sample_col],
        value_vars=oxide_cols,
        var_name="source_column",
        value_name="oxide_wt_pct",
    )

    oxide_long["oxide_name"] = (
        oxide_long["source_column"]
        .str.extract(r"^([A-Za-z0-9]+)\(WT%\)$", expand=False)
        .str.upper()
        .str.strip()
    )

    oxide_long["oxide_wt_pct"] = pd.to_numeric(oxide_long["oxide_wt_pct"], errors="coerce")

    oxide_long["element_symbol"] = oxide_long["oxide_name"].map(
        lambda x: OXIDE_TO_ELEMENT[x]["element"] if x in OXIDE_TO_ELEMENT else pd.NA
    )
    oxide_long["wholerock_ppm"] = oxide_long.apply(
        lambda row: row["oxide_wt_pct"] * OXIDE_TO_ELEMENT[row["oxide_name"]]["factor"]
        if pd.notna(row["oxide_wt_pct"]) and row["oxide_name"] in OXIDE_TO_ELEMENT
        else pd.NA,
        axis=1,
    )
    oxide_long["source_type"] = "oxide_wt_pct"

    oxide_long = oxide_long.drop(columns=["oxide_name", "oxide_wt_pct"])

    bulk_long = pd.concat([ppm_long, oxide_long], ignore_index=True)

    bulk_long = bulk_long.rename(columns={sample_col: "sample_name"})
    bulk_long = bulk_long.dropna(subset=["element_symbol", "wholerock_ppm"]).copy()

    return bulk_long


def calculate_recovery_rates(
    working_df,
    bulk_rock_long,
    working_sample_col="sample_name",
    element_col="element_symbol",
    concentration_col="concentration",
    fluid_rock_ratio_col="fluid_rock_ratio",
):
    """
    Merge whole-rock composition into an experiment dataframe and calculate
    element recovery.

    Recovery definition
    -------------------
    recovery_pct = 100 * (concentration * fluid_rock_ratio) / wholerock_ppm
    """
    df = working_df.copy()
    bulk = bulk_rock_long.copy()

    df[working_sample_col] = df[working_sample_col].astype(str).str.strip()
    df[element_col] = df[element_col].astype(str).str.upper().str.strip()

    bulk["sample_name"] = bulk["sample_name"].astype(str).str.strip()
    bulk["element_symbol"] = bulk["element_symbol"].astype(str).str.upper().str.strip()

    merged = df.merge(
        bulk,
        left_on=[working_sample_col, element_col],
        right_on=["sample_name", "element_symbol"],
        how="left",
    )

    # force numeric
    merged[concentration_col] = pd.to_numeric(merged[concentration_col], errors="coerce")
    merged[fluid_rock_ratio_col] = pd.to_numeric(merged[fluid_rock_ratio_col], errors="coerce")
    merged["wholerock_ppm"] = pd.to_numeric(merged["wholerock_ppm"], errors="coerce")

    merged["recovery_pct"] = (
        100
        * merged[concentration_col]
        * merged[fluid_rock_ratio_col]
        / merged["wholerock_ppm"]
    )

    return merged



def lookup_element_recovery(
    df,
    elements,
    element_col="element_symbol",
    recovery_col="recovery_pct",
):
    """
    Return a compact table for one or more elements.

    Parameters
    ----------
    df : pd.DataFrame
    elements : str or list[str]
        Element(s) to filter (e.g. "Li" or ["La", "Ce", "Nd"])
    """

    if isinstance(elements, str):
        elements = [elements]

    elements = [e.upper() for e in elements]


    cols = [
        "experiment_id",
        "temperature_c",
        "time_hours",
        "solid_size_fraction_um",
        "solution_type",
        "solution",
        "sample_description_id",
        "fluid_rock_ratio",
        element_col,
        recovery_col,
    ]

    out = df.loc[
        df[element_col].astype(str).str.upper().isin(elements),
        cols,
    ].copy()

    return out.sort_values(
        ["sample_description_id", element_col, "temperature_c", "time_hours"]
    ).reset_index(drop=True)