import re
import pandas as pd
import math

MATERIAL_ROLE_MAP = {
    "input_fluid_material_id": "input_fluid",
    "output_spent_material_id": "output_spent",
    "input_powder_material_id": "input_powder",
    "output_residue_material_id": "output_residue",
}


def build_flow_through_chem_dataframe(
    filepath,
    conditions_filepath,
    conditions_sheet=0,
    chem_sheet="flow_through_exp_chem",
    chem_elem_sheet="flow_through_exp_chem_elem",
    keep_elem_metadata=False,
):
    """
    Build a long-format flow-through dataframe by merging:
    - conditions workbook (1 row per experiment_id)
    - chem table (multiple analyses per experiment)
    - chem element table (multiple element rows per analysis)

    Join logic
    ----------
    conditions.experiment_id -> chem.experiment_id
    chem.analysis_id -> chem_elem.analysis_id
    """

    conds = pd.read_excel(conditions_filepath, sheet_name=conditions_sheet)
    chem = pd.read_excel(filepath, sheet_name=chem_sheet)
    chem_elem = pd.read_excel(filepath, sheet_name=chem_elem_sheet)

    # standardise join keys
    conds = conds.copy()
    chem = chem.copy()
    chem_elem = chem_elem.copy()

    conds["experiment_id"] = conds["experiment_id"].astype(str).str.strip()
    chem["experiment_id"] = chem["experiment_id"].astype(str).str.strip()
    chem["analysis_id"] = chem["analysis_id"].astype(str).str.strip()
    chem_elem["analysis_id"] = chem_elem["analysis_id"].astype(str).str.strip()

    # merge experiment-level conditions onto each chemistry analysis row
    merged = chem.merge(
        conds,
        on="experiment_id",
        how="left",
        suffixes=("", "_cond"),
    )

    # optionally drop non-essential analytical metadata from elem table
    if not keep_elem_metadata:
        chem_elem = chem_elem.drop(
            columns=["unit", "analysis_type", "detection_limit"],
            errors="ignore",
        )

    # merge element-level measurements onto each analysis row
    merged = merged.merge(
        chem_elem,
        on="analysis_id",
        how="left",
        suffixes=("", "_elem"),
    )

    return merged


def prepare_flow_through_tables(
    filepath,
    conditions_filepath,
    conditions_sheet=0,
    keep_elem_metadata=False,
):
    return build_flow_through_chem_dataframe(
        filepath=filepath,
        conditions_filepath=conditions_filepath,
        conditions_sheet=conditions_sheet,
        keep_elem_metadata=keep_elem_metadata,
    )


import math
import numpy as np
import pandas as pd

import math
import pandas as pd


def add_flow_through_derived_columns(
    df,
    min_particle_size_col="min_particle_size_um",
    max_particle_size_col="max_particle_size_um",
    rock_density_g_cm3=2.3,
):
    out = df.copy()

    out["min_um"] = pd.to_numeric(out[min_particle_size_col], errors="coerce")
    out["max_um"] = pd.to_numeric(out[max_particle_size_col], errors="coerce")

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
        lambda d: 1.52 * (6 / (rock_density_g_cm3 * d)) if pd.notna(d) else pd.NA
    )

    return out

# Example usage of the above:
# flow_df = build_flow_through_chem_dataframe(filepath)
# flow_df = add_flow_through_derived_columns(flow_df)

import pandas as pd

def prepare_gwb_input_from_flow_through_sql(
    df_long,
    concentration_col="concentration",
    sample_col="analysis_id",
    temperature_col="temperature_c",
    pH_col="ph",
    element_map=None,
    extra_meta_cols=None,
):
    """
    Convert long flow-through experiment data into a wide one-row-per-experiment
    dataframe for GWB workflows.

    Parameters
    ----------
    df_long : pd.DataFrame
        Long-format dataframe containing experiment metadata and element concentrations.
    concentration_col : str, default "concentration"
        Column containing measured concentrations.
    sample_col : str, default "analysis_id"
        Column identifying each experiment/sample.
    temperature_col : str, default "temperature_c"
        Column containing experiment temperature.
    pH_col : str, default "ph"
        Column containing pH.
    element_map : dict, optional
        Mapping from element symbols in the long dataframe to output column names.
    extra_meta_cols : list[str], optional
        Additional metadata columns to retain in the output.

    Returns
    -------
    pd.DataFrame
        Wide one-row-per-experiment dataframe for GWB input.
    """
    if element_map is None:
        element_map = {
            "SIO2": "SiO2",
            "AL": "Al",
            "NA": "Na",
            "CA": "Ca",
            "NA": "Na",
        }

    if extra_meta_cols is None:
        extra_meta_cols = []

    df = df_long.copy()

    df[sample_col] = df[sample_col].astype(str).str.strip()
    df["element_symbol"] = df["element_symbol"].astype(str).str.upper().str.strip()

    meta_cols = [sample_col, temperature_col, pH_col] + extra_meta_cols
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
        sample_col: "analysis_id",
        temperature_col: "temperature_c",
        pH_col: "ph",
    })

    return out
