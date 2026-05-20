import re
import pandas as pd
import math

MATERIAL_ROLE_MAP = {
    "input_fluid_material_id": "input_fluid",
    "output_spent_material_id": "output_spent",
    "input_powder_material_id": "input_powder",
    "output_residue_material_id": "output_residue",
}

DEFAULT_BASIS = ["NaOH", "HCl", "H2SO4"]

def parse_solution_string(solution_text, allowed_bases=None):
    """
    Parse a solution string into concentration and basis species.

    This function standardises semi-structured text (e.g. "0.1M HCl")
    into structured numeric + categorical columns for downstream analysis.

    Parameters
    ----------
    solution_text : str
        Raw solution description from the conditions table.
    allowed_bases : list[str], optional
        Species to prioritise when multiple concentrations are present.

    Returns
    -------
    dict
        {
            'solution_conc_m': float or NA,
            'solution_basis': str or NA,
            'solution_components': list of all parsed (conc, species)
        }

    Notes
    -----
    - Handles multiple concentrations in a single string
      (e.g. "1.0M NaCl. 0.1M HCl")
    - Selects the chemically relevant acid/base species based on priority
    """
    if allowed_bases is None:
        allowed_bases = DEFAULT_BASIS

    if pd.isna(solution_text):
        return {
            "solution_conc_m": pd.NA,
            "solution_basis": pd.NA,
            "solution_components": [],
        }

    pattern = re.compile(r"(\d*\.?\d+)\s*M\s*([A-Za-z0-9]+)", re.IGNORECASE)
    matches = pattern.findall(str(solution_text))

    components = [
        {"conc_m": float(conc), "species": species.strip()}
        for conc, species in matches
    ]

    for base in allowed_bases:
        for comp in components:
            if comp["species"].upper() == base.upper():
                return {
                    "solution_conc_m": comp["conc_m"],
                    "solution_basis": comp["species"],
                    "solution_components": components,
                }

    return {
        "solution_conc_m": pd.NA,
        "solution_basis": pd.NA,
        "solution_components": components,
    }


def build_material_chem_dataframe(
    filepath,
    material_column,
    conditions_sheet="STATIC_EXP_CONDITIONS",
    chem_sheet="STATIC_EXP_CHEM",
    chem_elem_sheet="STATIC_EXP_CHEM_ELEM",
    allowed_bases=None,
    keep_elem_metadata=False,
):
    """
    Convert relational (SQL-style) experiment tables into an analysis-ready dataframe.

    This function mimics a relational JOIN across normalised tables and reshapes
    them into a single pandas DataFrame suitable for analysis in Python.

    Source schema (conceptual)
    -------------------------
    - STATIC_EXP_CONDITIONS      → experiment-level data (1 row per experiment)
    - STATIC_EXP_CHEM       → material-level metadata (1 row per material)
    - STATIC_EXP_CHEM_ELEM  → element-level measurements (long format)

    Transformation
    --------------
    1. Select a single material column from STATIC_EXP_CONDITIONS
       (e.g. 'output_spent_material_id')
    2. Standardise it to a common key: 'material_id'
    3. JOIN conditions → material metadata → element measurements
    4. Parse solution strings into structured columns

    Parameters
    ----------
    filepath : str
        Path to Excel workbook representing extracted SQL tables.
    material_column : str
        Column in STATIC_EXP_CONDITIONS identifying the material of interest.
    conditions_sheet : str, default 'STATIC_EXP_CONDITIONS'
    chem_sheet : str, default 'STATIC_EXP_CHEM'
    chem_elem_sheet : str, default 'STATIC_EXP_CHEM_ELEM'
    allowed_bases : list[str], optional
        Priority species for parsing solution strings.
    keep_elem_metadata : bool, default False
        If True, retain unit, analysis_type, detection_limit columns.

    Returns
    -------
    pd.DataFrame
        Long-format dataframe with one row per element measurement,
        including:
        - experiment conditions
        - material role and identifiers
        - element concentrations

    Notes
    -----
    - This is equivalent to a SQL JOIN on:
        (experiment_id, material_id)
    - Output is "tidy data":
        each row = one measurement
    - Designed as a standard preprocessing step for all datasets
    """
    if material_column not in MATERIAL_ROLE_MAP:
        raise ValueError(
            f"material_column must be one of {list(MATERIAL_ROLE_MAP.keys())}"
        )

    conds = pd.read_excel(filepath, sheet_name=conditions_sheet)
    chem = pd.read_excel(filepath, sheet_name=chem_sheet)
    chem_elem = pd.read_excel(filepath, sheet_name=chem_elem_sheet)

    # --- Parse solution strings into structured columns ---
    parsed = conds["solution"].apply(
        lambda x: parse_solution_string(x, allowed_bases=allowed_bases)
    )
    conds["solution_conc_m"] = parsed.apply(lambda d: d["solution_conc_m"])
    conds["solution_basis"] = parsed.apply(lambda d: d["solution_basis"])

    # add debug statement for when solution has multiple components

    # --- Select and standardise material column ---
    conds = conds.copy()
    conds["material_id"] = conds[material_column]
    conds["material_role"] = MATERIAL_ROLE_MAP[material_column]
    conds = conds.dropna(subset=["material_id"])

    # do not drop original wide material columns - keep so can be used to link experiments later
    #conds = conds.drop(columns=list(MATERIAL_ROLE_MAP.keys()))
    #conds = conds.dropna(subset=["material_id"])

    # --- Align join keys (important for reliable merges) ---
    for df in (conds, chem, chem_elem):
        df["experiment_id"] = df["experiment_id"].astype(str).str.strip()
        df["material_id"] = df["material_id"].astype(str).str.strip()

    # --- JOIN: conditions → material metadata ---
    merged = conds.merge(
        chem,
        on=["experiment_id", "material_id"],
        how="left",
        suffixes=("", "_chem"),
    )

    # --- Optionally drop non-essential analytical metadata ---
    if not keep_elem_metadata:
        chem_elem = chem_elem.drop(
            columns=["unit", "analysis_type", "detection_limit"],
            errors="ignore",
        )

    # --- JOIN: add element-level measurements ---
    merged = merged.merge(
        chem_elem,
        on=["experiment_id", "material_id"],
        how="left",
        suffixes=("", "_elem"),
    )

    return merged


def prepare_static_exp_tables(filepath, allowed_bases=None, keep_elem_metadata=False):
    """
    Apply standard preprocessing to all material roles in the dataset.

    This is a convenience wrapper that builds analysis-ready dataframes
    for each material role (fluid, powder, residue, etc.).

    Parameters
    ----------
    filepath : str
        Path to Excel workbook representing SQL-derived tables.
    allowed_bases : list[str], optional
        Priority species for parsing solution strings.
    keep_elem_metadata : bool, default False
        If True, retain analytical metadata columns.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping:
            material_column → processed dataframe

    Notes
    -----
    - Intended as the first step in any analysis pipeline
    - Ensures consistent structure across datasets
    """
    return {
        col: build_material_chem_dataframe(
            filepath=filepath,
            material_column=col,
            allowed_bases=allowed_bases,
            keep_elem_metadata=keep_elem_metadata,
        )
        for col in MATERIAL_ROLE_MAP
    }


import math
import numpy as np
import pandas as pd


def add_static_experiment_derived_columns(
    df,
    fluid_rock_ratio_col="fluid_rock_ratio",
    size_fraction_col="solid_size_fraction_um",
    rock_density_g_cm3=2.3,
    ask_for_missing_bounds=True,
):
    out = df.copy()

    out[fluid_rock_ratio_col] = pd.to_numeric(
        out[fluid_rock_ratio_col], errors="coerce"
    )

    out["vol_rock_per_kgw_cm3"] = (
        1e6 * (1 / out[fluid_rock_ratio_col]) / (rock_density_g_cm3 * 1000)
    )

    out["vol_pct_rock"] = (
        100 * out["vol_rock_per_kgw_cm3"] / (out["vol_rock_per_kgw_cm3"] + 1000)
    )

    size_str = out[size_fraction_col].astype(str).str.strip()
    size_str = size_str.replace({"Loosly Crushed": "1000-1001"})
    size_str = (
        size_str
        .str.replace("–", "-", regex=False)
        .str.replace("—", "-", regex=False)
    )

    size_cache = {}

    def ask_user_for_bound(message):
        while True:
            val = input(message).strip()
            try:
                return float(val)
            except ValueError:
                print("Please enter a numeric value.")

    def parse_min_max_um(fraction_str):
        s = str(fraction_str).strip().replace(" ", "")

        if s in size_cache:
            return size_cache[s]

        if s.startswith("<"):
            try:
                upper = float(s[1:])
                if ask_for_missing_bounds:
                    lower = ask_user_for_bound(
                        f"Size fraction '{fraction_str}' has no minimum. Enter minimum size in um: "
                    )
                    size_cache[s] = (lower, upper)
                    return size_cache[s]
                return np.nan, upper
            except ValueError:
                return np.nan, np.nan

        if s.startswith(">"):
            try:
                lower = float(s[1:])
                if ask_for_missing_bounds:
                    upper = ask_user_for_bound(
                        f"Size fraction '{fraction_str}' has no maximum. Enter maximum size in um: "
                    )
                    size_cache[s] = (lower, upper)
                    return size_cache[s]
                return lower, np.nan
            except ValueError:
                return np.nan, np.nan

        if "-" in s:
            parts = s.split("-")
            if len(parts) == 2:
                try:
                    size_cache[s] = (float(parts[0]), float(parts[1]))
                    return size_cache[s]
                except ValueError:
                    return np.nan, np.nan

        return np.nan, np.nan

    out[["min_um", "max_um"]] = size_str.apply(
        lambda x: pd.Series(parse_min_max_um(x))
    )

    def compute_effective_particle_size_cm(row):
        min_um = row["min_um"]
        max_um = row["max_um"]
        if pd.notna(min_um) and pd.notna(max_um) and max_um > min_um:
            return 1e-4 * ((max_um - min_um) / math.log(max_um / min_um))
        return pd.NA

    out["effective_particle_size_cm"] = out.apply(
        compute_effective_particle_size_cm,
        axis=1,
    )

    out["spec_SA_cm2g"] = out["effective_particle_size_cm"].apply(
        lambda d: 1.52 * (6 / (2.3 * d)) if pd.notna(d) else pd.NA
    )

    return out

import pandas as pd


def prepare_gwb_input_from_sql(
    df_long,
    concentration_col="concentration",
    sample_col="experiment_id",
    temperature_col="temperature_c",
    initial_pH_col="ph_initial",
    final_pH_col="ph_final",
    solution_basis_col="solution_basis",
    solution_conc_col="solution_conc_m",
    element_map=None,
):
    """
    Convert long SQL-style experiment data into a wide one-row-per-experiment
    dataframe for GWB workflows.

    This version is permissive:
    - no internal basis filtering
    - preserves experiment rows even if some chemistry is missing
    - always creates requested chemistry columns
    """
    if element_map is None:
        element_map = {
            "SI": "Si",
            "AL": "Al",
            "NA": "Na",
            "CA": "Ca",
            "P": "P",
            "K": "K",
        }

    df = df_long.copy()

    df[sample_col] = df[sample_col].astype(str).str.strip()
    df["element_symbol"] = df["element_symbol"].astype(str).str.upper().str.strip()

    meta_cols = [
        sample_col,
        temperature_col,
        initial_pH_col,
        final_pH_col,
        solution_basis_col,
        solution_conc_col,
    ]

    meta = df[meta_cols].drop_duplicates(subset=[sample_col]).copy()

    chem = df[df["element_symbol"].isin(element_map.keys())].copy()

    chem_wide = (
        chem.pivot_table(
            index=sample_col,
            columns="element_symbol",
            values=concentration_col,
            aggfunc="first",
        )
        .reset_index()
    )
    chem_wide.columns.name = None
    chem_wide = chem_wide.rename(columns=element_map)

    for out_col in element_map.values():
        if out_col not in chem_wide.columns:
            chem_wide[out_col] = pd.NA

    out = meta.merge(chem_wide, on=sample_col, how="left")

    out = out.rename(columns={
        sample_col: "experiment_id",
        temperature_col: "temperature_c",
        initial_pH_col: "ph_initial",
        final_pH_col: "ph_final",
        solution_basis_col: "solution_basis",
        solution_conc_col: "solution_conc_m",
    })

    return out



def make_leach_flush_linking_dataframe(
    leach_df,
    flush_df,
    leach_link_col,
    flush_link_col,
    leach_experiment_col="experiment_id",
    flush_experiment_col="experiment_id",
):
    """
    Build a dataframe linking leach and flush experiments using a shared material ID.

    Example
    -------
    leach.output_material_residue == flush.input_material_powder
    """
    leach = leach_df.copy()
    flush = flush_df.copy()

    leach[leach_link_col] = leach[leach_link_col].astype(str).str.strip()
    flush[flush_link_col] = flush[flush_link_col].astype(str).str.strip()

    leach[leach_experiment_col] = leach[leach_experiment_col].astype(str).str.strip()
    flush[flush_experiment_col] = flush[flush_experiment_col].astype(str).str.strip()

    leach_links = (
        leach[[leach_experiment_col, leach_link_col]]
        .dropna()
        .drop_duplicates()
        .rename(columns={
            leach_experiment_col: "leach_experiment_id",
            leach_link_col: "link_material_id",
        })
    )

    flush_links = (
        flush[[flush_experiment_col, flush_link_col]]
        .dropna()
        .drop_duplicates()
        .rename(columns={
            flush_experiment_col: "flush_experiment_id",
            flush_link_col: "link_material_id",
        })
    )

    linked = leach_links.merge(
        flush_links,
        on="link_material_id",
        how="inner",
    )

    return linked


def build_leach_flush_plot_df(
    leach_df,
    flush_df,
    link_df,
    leach_element,
    flush_element,
    leach_value_col,
    flush_value_col,
    element_col="element_symbol",
    leach_experiment_col="experiment_id",
    flush_experiment_col="experiment_id",
    link_leach_col="leach_experiment_id",
    link_flush_col="flush_experiment_id",
    leach_keep_cols=None,
    flush_keep_cols=None,
):
    leach = leach_df.copy()
    flush = flush_df.copy()
    links = link_df.copy()

    leach_keep_cols = leach_keep_cols or []
    flush_keep_cols = flush_keep_cols or []

    # --- standardise ---
    for df, col in [(leach, leach_experiment_col), (flush, flush_experiment_col)]:
        df[col] = df[col].astype(str).str.strip()

    links[link_leach_col] = links[link_leach_col].astype(str).str.strip()
    links[link_flush_col] = links[link_flush_col].astype(str).str.strip()

    leach[element_col] = leach[element_col].astype(str).str.upper().str.strip()
    flush[element_col] = flush[element_col].astype(str).str.upper().str.strip()

    leach_element = leach_element.upper().strip()
    flush_element = flush_element.upper().strip()

    leach[leach_value_col] = pd.to_numeric(leach[leach_value_col], errors="coerce")
    flush[flush_value_col] = pd.to_numeric(flush[flush_value_col], errors="coerce")

    # --- filter + select ---
    leach_cols = [leach_experiment_col, element_col, leach_value_col] + leach_keep_cols
    flush_cols = [flush_experiment_col, element_col, flush_value_col] + flush_keep_cols

    leach_sub = (
        leach.loc[leach[element_col] == leach_element, leach_cols]
        .drop_duplicates()
        .rename(columns={
            leach_experiment_col: link_leach_col,
            element_col: "leach_element",
            leach_value_col: "leach_value",
            **{c: f"leach_{c}" for c in leach_keep_cols},
        })
    )

    flush_sub = (
        flush.loc[flush[element_col] == flush_element, flush_cols]
        .drop_duplicates()
        .rename(columns={
            flush_experiment_col: link_flush_col,
            element_col: "flush_element",
            flush_value_col: "flush_value",
            **{c: f"flush_{c}" for c in flush_keep_cols},
        })
    )

    # --- merge ---
    out = (
        links.merge(leach_sub, on=link_leach_col, how="left")
             .merge(flush_sub, on=link_flush_col, how="left")
    )

    return out