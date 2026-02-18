-- ============================================================
-- IMPROVED STORED PROCEDURE - FIXED CLUSTER_ID ISSUES
-- ============================================================
-- Key fixes:
-- 1. Consistent normalization and cluster_id handling
-- 2. Explicit index resets after groupby operations
-- 3. Better error messaging
-- 4. Simplified merge logic
-- ============================================================

CREATE OR REPLACE PROCEDURE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SP2_PREPROCESS_ALL_IMPROVED(
    SESSION_ID VARCHAR
)
RETURNS VARIANT
LANGUAGE PYTHON
RUNTIME_VERSION = '3.10'
PACKAGES = ('snowflake-snowpark-python','pandas==1.5.3','numpy')
IMPORTS = (
    '@CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SA_RISK_MODEL_STAGE/mapping_from_icd9.pkl',
    '@CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SA_RISK_MODEL_STAGE/final_meds_map.pkl'
)
HANDLER = 'main'
AS
$$
import sys, json, pickle, traceback
import numpy as np
import pandas as pd
from snowflake.snowpark import Session


from snowflake.snowpark import Session, functions as F


# ===========================
# CORE HELPERS - IMPROVED
# ===========================
def _tbl(name: str) -> str:
    return f'CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.{name}'

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names: strip quotes/whitespace, lowercase."""
    df.columns = [str(c).strip().strip('"').lower() for c in df.columns]
    return df

def ensure_cluster_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    IMPROVED: Ensure 'cluster_id' is a column, not an index.
    Handles various edge cases more robustly.
    """
    if df.empty:
        return df
    
    # If cluster_id already in columns, we're done
    if 'cluster_id' in df.columns:
        return df
    
    # Check if it's the index name
    if df.index.name == 'cluster_id':
        return df.reset_index()
    
    # Check if it's in a MultiIndex
    if hasattr(df.index, 'names') and df.index.names and 'cluster_id' in df.index.names:
        return df.reset_index()
    
    return df

def normalize_and_ensure_cluster(df: pd.DataFrame) -> pd.DataFrame:
    """Combined normalization and cluster_id handling."""
    df = normalize_cols(df)
    df = ensure_cluster_col(df)
    return df

def assert_has(df: pd.DataFrame, *cols, label: str = 'df'):
    """Raise a clear error if expected columns are missing."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        available = list(df.columns)
        idx_info = f" (index: {df.index.name or df.index.names})" if hasattr(df, 'index') else ""
        raise KeyError(
            f"[{label}] Missing columns: {missing}. "
            f"Available: {available}{idx_info}"
        )

# def _resolve_visit_col(cols):
#     """Return the visit-id column present (lowercase)."""
#     cols_l = [str(c).lower() for c in cols]
#     if 'visit_study_id' in cols_l:
#         return 'visit_study_id'
#     if 'visit_id' in cols_l:
#         return 'visit_id'
#     raise KeyError(f"No visit id column found. Available: {', '.join(cols)}")



def _resolve_visit_col(cols):
    """Return the visit-id column present (lowercase)."""
    cols_l = [str(c).lower() for c in cols]

    # Exact matches (from NEW_ input tables)
    if 'visit_study_id' in cols_l:
        return 'visit_study_id'
    if 'visit_id' in cols_l:
        return 'visit_id'

    # Suffixed versions (from temp_hx_visits_per_cluster)
    if 'visit_study_id_hx' in cols_l:
        return 'visit_study_id_hx'
    if 'visit_study_id_idx' in cols_l:
        return 'visit_study_id_idx'

    raise KeyError(f"No visit id column found. Available: {', '.join(cols)}")
 



def safe_merge(left: pd.DataFrame,
               right: pd.DataFrame,
               *,
               label: str,
               left_on: str | None = None,
               right_on: str | None = None,
               left_index: bool = False,
               right_index: bool = False,
               how: str = 'inner') -> pd.DataFrame:
    """
    IMPROVED: Labeled merge with comprehensive pre-checks and better error messages.
    """
    # Normalize both sides
    left = normalize_and_ensure_cluster(left)
    right = normalize_and_ensure_cluster(right)
    
    # Validate merge keys
    if not any([left_on, right_on, left_index, right_index]):
        raise ValueError(
            f"[{label}] No merge keys provided. "
            f"Left columns: {list(left.columns)} | Right columns: {list(right.columns)}"
        )
    
    if left_on and left_on not in left.columns:
        raise KeyError(
            f"[{label}] left_on='{left_on}' not in left columns. "
            f"Available: {list(left.columns)}"
        )
    
    if right_on and right_on not in right.columns:
        raise KeyError(
            f"[{label}] right_on='{right_on}' not in right columns. "
            f"Available: {list(right.columns)}"
        )
    
    try:
        result = left.merge(
            right,
            left_on=left_on, right_on=right_on,
            left_index=left_index, right_index=right_index,
            how=how
        )
        return normalize_and_ensure_cluster(result)
    except Exception as e:
        raise RuntimeError(
            f"[{label}] Merge failed. "
            f"Args: left_on={left_on}, right_on={right_on}, "
            f"left_index={left_index}, right_index={right_index}, how={how}. "
            f"Left: {list(left.columns)} | Right: {list(right.columns)} | "
            f"Error: {str(e)}"
        ) from e

def _w(session: Session, df, table_fqn: str, session_id: str):
    """
    IMPROVED: Robust writer with explicit cluster_id handling and type conversion.
    """
    import pandas as _pd
    
    if isinstance(df, _pd.Series):
        df = df.to_frame()
    
    # Ensure cluster_id is a column before writing
    df = ensure_cluster_col(df)
    
    if 'SESSION_ID' not in df.columns and 'session_id' not in df.columns:
        df['SESSION_ID'] = session_id
    
    # Always reset index to ensure we write all data as columns
    df = df.reset_index(drop=False)
    
    # Clean up data types to prevent Arrow conversion errors
    for col in df.columns:
        # Convert object columns with mixed types to string
        if df[col].dtype == 'object':
            # Check if column should be numeric (contains 'total_score', 'age', 'adi', counts, etc.)
            if any(keyword in col.lower() for keyword in ['total_score', 'age_years', 'adi_', 'n_prev_', 'delta_days']):
                # Try to convert to numeric, keep NaN as is
                df[col] = _pd.to_numeric(df[col], errors='coerce')
            else:
                # Convert to string, handle NaN
                df[col] = df[col].fillna('').astype(str)
    
    # Case 1: has rows
    if not df.empty:
        session.create_dataframe(df) \
               .write.mode('overwrite').save_as_table(table_fqn, table_type='transient')
        return
    
    # Case 2: empty but has columns
    if len(df.columns) > 0:
        placeholder = _pd.DataFrame({c: [None] for c in df.columns})
        session.create_dataframe(placeholder) \
               .write.mode('overwrite').save_as_table(table_fqn, table_type='transient')
        session.sql(f"DELETE FROM {table_fqn}").collect()
        return
    
    # Case 3: empty and zero columns
    minimal = _pd.DataFrame({
        'CLUSTER_ID': _pd.Series([], dtype=str),
        'SESSION_ID': _pd.Series([], dtype=str)
    })
    session.create_dataframe(minimal) \
           .write.mode('overwrite').save_as_table(table_fqn, table_type='transient')

def _load_stage_pickle(name: str):
    import_dir = sys._xoptions.get("snowflake_import_directory")
    with open(f"{import_dir}/{name}", "rb") as f:
        return pickle.load(f)

def load_hx_visits(session: Session) -> pd.DataFrame:
    """
    IMPROVED: Load hx_visits table with guaranteed cluster_id as column.
    """
    hx = session.table(_tbl('temp_hx_visits_per_cluster')).to_pandas()
    hx = normalize_and_ensure_cluster(hx)
    return hx

# ===========================
# STEP 1 — clusters_and_hx_visits
# ===========================
def step1(session: Session, session_id: str):
    visit_col = 'visit_study_id'
    pat_col = 'empi_study_id'
    visit_loc = 'admit_location'
    start_col = 'contact_date_start'
    end_col = 'contact_date_end'
    cluster_delta = 7
    
    sql = f"""
        SELECT
            VISIT_ID AS VISIT_STUDY_ID,
            EMPI AS EMPI_STUDY_ID,
            ADMIT_LOCATION,
            TO_CHAR(CONTACT_DATE_START,'YYYY-MM-DD HH24:MI:SS') AS CONTACT_DATE_START,
            TO_CHAR(CONTACT_DATE_END,'YYYY-MM-DD HH24:MI:SS') AS CONTACT_DATE_END
        FROM {_tbl('NEW_ENCOUNTERS')}
        WHERE SESSION_ID = '{session_id}'
    """
    visits = session.sql(sql).to_pandas()
    visits = normalize_cols(visits)
    
    # Drop duplicate-visit patients
    if not visits[visit_col].is_unique:
        dup_pats = visits.loc[visits[visit_col].duplicated(), pat_col].unique()
        visits = visits[~visits[pat_col].isin(dup_pats)].copy()
    if not visits[visit_col].is_unique:
        raise Exception(f'column {visit_col} must be a unique ID')
    
    # Map visit locations
    visits[visit_loc] = visits[visit_loc].replace({
        'CORE_EPIC_OFFICE_VISIT': 'outpatient',
        'HOSPITAL_BASED_CLINIC': 'outpatient',
        'HOSPITAL': 'inpatient',
        'EMERGENCY_DEPARTMENT_ONLY': 'emergency'
    })
    assert visits[visit_loc].isin(['inpatient', 'outpatient', 'emergency']).all()
    
    # Convert dates
    visits[start_col] = pd.to_datetime(visits[start_col], errors='coerce')
    visits[end_col] = pd.to_datetime(visits[end_col], errors='coerce').combine_first(visits[start_col])
    for c in [start_col, end_col]:
        visits[c] = visits[c].dt.date
    
    # Sort
    visits = visits.sort_values([pat_col, start_col, end_col], ascending=True).reset_index(drop=True)
    
    # Calculate previous discharge max (cummax works on dates, expanding().max() does not)
    visits['previous_discharge_max'] = visits.groupby(pat_col)[end_col].apply(
        lambda x: x.cummax().shift(1)
    ).reset_index(level=0, drop=True)
    
    def _within(r):
        if pd.isnull(r['previous_discharge_max']):
            return np.nan
        return (r[start_col] - r['previous_discharge_max']).days <= cluster_delta
    
    visits['within_cluster_max'] = visits.apply(_within, axis=1)
    
    # Create cluster IDs (transform works for cumsum)
    visits['cluster_seq'] = visits.groupby(pat_col)['within_cluster_max'].transform(
        lambda x: (x != True).cumsum()
    )
    visits['cluster_id'] = visits[pat_col] + '__cluster__' + visits['cluster_seq'].astype(str)
    visits = visits.drop(columns=['cluster_seq'])
    
    # Get cluster representatives
    cluster_reps = visits.sort_values([pat_col, 'cluster_id', end_col]).drop_duplicates('cluster_id', keep='last')
    
    # Calculate cluster start and end dates
    cluster_starts = visits.groupby('cluster_id')[start_col].min().reset_index()
    cluster_starts.columns = ['cluster_id', 'cluster_start']
    
    cluster_ends = visits.groupby('cluster_id')[end_col].max().reset_index()
    cluster_ends.columns = ['cluster_id', 'cluster_end']
    
    # Merge to create clusters table
    clusters = cluster_reps[[pat_col, visit_col, 'cluster_id', start_col, end_col]].copy()
    clusters = clusters.merge(cluster_starts, on='cluster_id', how='left')
    clusters = clusters.merge(cluster_ends, on='cluster_id', how='left')
    
    assert (clusters['cluster_end'] == clusters[end_col]).all()
    
    # Create historical visits
    hx = clusters.merge(
        visits[[pat_col, visit_col, start_col, end_col]],
        on=pat_col, how='left', suffixes=('_idx', '_hx')
    )
    
    hx['delta_days'] = (
        pd.to_datetime(hx['cluster_end']) - pd.to_datetime(hx[start_col + '_hx'])
    ).dt.days
    
    hx = hx[
        ((hx['delta_days'] >= 0) & (hx['delta_days'] <= 730)) |
        (hx[visit_col + '_idx'] == hx[visit_col + '_hx'])
    ].copy()
    
    # Ensure cluster_id is a column before writing
    visits = ensure_cluster_col(visits)
    clusters = ensure_cluster_col(clusters)
    hx = ensure_cluster_col(hx)
    
    _w(session, visits, _tbl('temp_all_visits_with_cluster_ids'), session_id)
    _w(session, clusters, _tbl('temp_clusters'), session_id)
    _w(session, hx, _tbl('temp_hx_visits_per_cluster'), session_id)

# ===========================
# STEP 2 — extract_labels
# ===========================
def step2(session: Session, session_id: str):
    dx = session.sql(f"""
        SELECT
            VISIT_ID AS visit_study_id,
            EMPI AS empi_study_id,
            DIAGNOSIS_CODE AS diagnosis_code,
            ICD_TYPE AS icd_type,
            DX_SUICIDE_ATTEMPT_FLAG AS dx_suicide_attempt_flag
        FROM {_tbl('NEW_DIAGNOSES')}
        WHERE SESSION_ID = '{session_id}'
          AND DIAGNOSIS_CODE IS NOT NULL
    """).to_pandas()
    dx = normalize_cols(dx)
    
    gs = session.table(_tbl('SA_DIAGNOSIS_CODES')).to_pandas()
    gs = normalize_cols(gs)
    
    pats = (
        gs['pattern'].astype(str)
        .str.replace('.', r'\.', regex=False)
        .str.replace('_', '.', regex=False)
        .apply(lambda x: (x + '$') if not x.endswith('%') else x[:-1])
    )
    pattern = r'|'.join('^' + p for p in pats)
    
    dx['revised_dx_suicide_attempt_flag'] = (
        dx['diagnosis_code'].astype(str).str.strip().str.contains(pattern, regex=True, na=False)
    )
    dx['non_index_icd10_sa'] = (
        dx['revised_dx_suicide_attempt_flag'] &
        dx['diagnosis_code'].astype(str).str.strip().str.contains(r'S$|D$', regex=True)
    )
    dx['final_sa_flag'] = dx['revised_dx_suicide_attempt_flag'] & (~dx['non_index_icd10_sa'])
    
    # Aggregate by visit
    g = dx.groupby('visit_study_id').agg({
        'dx_suicide_attempt_flag': 'any',
        'revised_dx_suicide_attempt_flag': 'any',
        'final_sa_flag': 'any'
    }).reset_index()
    
    _w(session, g, _tbl('temp_sa_flags'), session_id)

# ===========================
# STEP 3 — label_clusters
# ===========================
def step3(session: Session, session_id: str):
    sa = normalize_cols(session.table(_tbl('temp_sa_flags')).to_pandas())
    vis = normalize_cols(session.table(_tbl('temp_all_visits_with_cluster_ids')).to_pandas())
    hx = load_hx_visits(session)
    
    # Merge SA flags with visits
    vis = vis.merge(sa[['visit_study_id', 'final_sa_flag']], on='visit_study_id', how='left')
    
    # Aggregate to cluster level
    cluster_flags = vis.groupby('cluster_id')['final_sa_flag'].any().reset_index()
    cluster_flags.columns = ['cluster_id', 'suicide_attempt']
    
    # Create future SA labels
    future = hx[['empi_study_id', 'cluster_id', 'cluster_start', 'cluster_end']].drop_duplicates()
    future = future.merge(
        future,
        on='empi_study_id',
        how='inner',
        suffixes=('_idx', '_future')
    )
    
    # Keep only future clusters
    future = future[future['cluster_start_future'] > future['cluster_end_idx']].copy()
    
    # Calculate delta days
    future['delta_days'] = (
        pd.to_datetime(future['cluster_start_future']) -
        pd.to_datetime(future['cluster_end_idx'])
    ).dt.days
    
    # Merge with SA flags
    future = future.merge(
        cluster_flags.rename(columns={'cluster_id': 'cluster_id_future'}),
        on='cluster_id_future',
        how='left'
    )
    
    _w(session, cluster_flags, _tbl('temp_present_sa_flags_per_cluster'), session_id)
    _w(session, future, _tbl('temp_future_sa_flags_per_cluster'), session_id)

# ===========================
# STEP 4 — aggregate_dx
# ===========================
def round_icd10_code(x, n_decimals=1, remove_extension=True):
    if pd.isnull(x):
        return np.nan
    if not isinstance(x, str):
        raise TypeError("Input must be a string")
    if '.' not in x:
        root, decimals = x, ''
    else:
        parts = x.split('.')
        if len(parts) != 2:
            raise ValueError(f"Input code {x} has more than one decimal indicator")
        root, decimals = parts
    if len(decimals) > 4:
        raise ValueError(f"More than 4 decimals in icd code: {x}")
    if (len(decimals) == 4) and remove_extension:
        decimals = decimals[0:3]
    if n_decimals == 0:
        return root
    if n_decimals > len(decimals):
        return np.nan
    return f"{root}.{decimals[0:n_decimals]}"

def Xstep4(session: Session, session_id: str, icd9_map, model_features):
    # Normalize mapping
    icd9_map = normalize_cols(icd9_map)
    if not {'diagnosis_code', 'target_with_point'}.issubset(icd9_map.columns):
        raise Exception("ICD9 mapping must have columns: diagnosis_code, target_with_point")
    
    # Load diagnoses
    dx = session.sql(f"""
        SELECT 
            VISIT_ID AS visit_study_id,
            EMPI AS empi_study_id,
            DIAGNOSIS_CODE AS diagnosis_code,
            ICD_TYPE AS icd_type
        FROM {_tbl('NEW_DIAGNOSES')}
        WHERE SESSION_ID = '{session_id}' AND DIAGNOSIS_CODE IS NOT NULL
    """).to_pandas()
    dx = normalize_cols(dx)
    
    # Map ICD-9 to ICD-10
    dx9 = dx[dx['icd_type'] == 9].copy()
    dx9 = dx9.merge(
        icd9_map[['diagnosis_code', 'target_with_point']],
        on='diagnosis_code',
        how='inner'
    )
    
    dx10 = dx[dx['icd_type'] == 10][['empi_study_id', 'visit_study_id', 'diagnosis_code']].copy()
    
    # Combine
    dx = pd.concat([
        dx10,
        dx9[['empi_study_id', 'visit_study_id', 'target_with_point']].rename(
            columns={'target_with_point': 'diagnosis_code'}
        )
    ], axis=0, ignore_index=True).drop_duplicates()
    
    dx = dx[dx['diagnosis_code'] != 'NoDx'].copy()
    
    # Load hx visits and merge
    hx = load_hx_visits(session)
    assert_has(hx, 'cluster_id', 'visit_study_id_hx', label='step4-hx')
    
    out = hx[['cluster_id', 'visit_study_id_hx']].merge(
        dx[['visit_study_id', 'diagnosis_code']],
        left_on='visit_study_id_hx',
        right_on='visit_study_id',
        how='inner'
    )
    
    out = out[['cluster_id', 'diagnosis_code']].drop_duplicates()
    
    # Round ICD-10 codes
    out['icd10_root'] = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 0))
    out['icd10_1decimal'] = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 1))
    out['icd10_2decimals'] = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 2))
    out['icd10_3decimals'] = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 3))
    
    # Stack and create feature names
    out_stacked = []
    for col in ['icd10_root', 'icd10_1decimal', 'icd10_2decimals', 'icd10_3decimals']:
        temp = out[['cluster_id', col]].copy()
        temp = temp[temp[col].notnull()]
        temp['feature'] = col + '__' + temp[col].astype(str)
        out_stacked.append(temp[['cluster_id', 'feature']])
    
    out = pd.concat(out_stacked, axis=0, ignore_index=True).drop_duplicates()
    
    # Filter by model features
    mf = normalize_cols(model_features)
    feat_col = 'feature' if 'feature' in mf.columns else 'feature_name'
    
    keep_features = mf[mf[feat_col].str.contains('icd', case=False, na=False)][feat_col] \
        .str.replace('^dx__', '', regex=True).unique()
    
    out = out[out['feature'].isin(keep_features)].copy()
    
    # Pivot
    out['value'] = 1
    pv = out.pivot_table(index='cluster_id', columns='feature', values='value', aggfunc='sum', fill_value=0)
    pv = (pv >= 1).astype(int)
    
    _w(session, pv, _tbl('temp_dx_hx_for_index_mapped_pivot'), session_id)

def step4(session: Session, session_id: str, icd9_map, model_features):
    """
    Aggregate diagnoses (hx) per cluster, identical to local aggregate_dx.py,
    with one minimal adjustment: infer ICD version (9/10) from diagnosis_code
    because SP1's ICD_TYPE is a description rather than numeric 9/10.
    """

    # --- Normalize mapping (same as local) ---
    icd9_map = normalize_cols(icd9_map)
    if not {'diagnosis_code', 'target_with_point'}.issubset(icd9_map.columns):
        raise Exception("ICD9 mapping must have columns: diagnosis_code, target_with_point")

    # --- Load diagnoses for this SESSION (from SP1.NEW_DIAGNOSES) ---
    dx = session.sql(f"""
        SELECT
          VISIT_ID        AS visit_study_id,
          EMPI            AS empi_study_id,
          DIAGNOSIS_CODE  AS diagnosis_code,
          ICD_TYPE        AS icd_type
        FROM { _tbl('NEW_DIAGNOSES') }
        WHERE SESSION_ID = '{session_id}'
          AND DIAGNOSIS_CODE IS NOT NULL
    """).to_pandas()
    dx = normalize_cols(dx)

    # Coerce types and normalize format (exactly like local CSVs do)
    dx['visit_study_id'] = dx['visit_study_id'].astype(str).str.strip()
    dx['diagnosis_code'] = dx['diagnosis_code'].astype(str).str.strip().str.upper()

    # --- Infer ICD version from the code string (because SP1 doesn't emit numeric 9/10) ---
    # Local code expects to branch by version before mapping ICD-9 -> ICD-10. [1](https://upmchs-my.sharepoint.com/personal/gharanip_upmc_edu/Documents/Microsoft%20Copilot%20Chat%20Files/clusters_and_hx_visits.py)
    import re
    def infer_icd_version(code: str):
        if not isinstance(code, str) or not code:
            return None
        c = code.strip().upper()
        # ICD-10: letter (incl. U*) then digits (training-time convention)
        if c.startswith('U') or re.match(r'^[A-TV-Z][0-9][A-Z0-9]', c):
            return 10
        # ICD-9: starts with digit, V, or E
        if re.match(r'^[0-9VE]', c):
            return 9
        return None

    dx['icd_version'] = dx['diagnosis_code'].apply(infer_icd_version)

    # --- Split and map 9 -> 10 (exact local logic) ---
    dx9  = dx[dx['icd_version'].eq(9)].copy()
    dx10 = dx[dx['icd_version'].eq(10)][['empi_study_id', 'visit_study_id', 'diagnosis_code']].copy()

    # Map ICD-9 to ICD-10 via icd9_map.target_with_point (same as local) [1](https://upmchs-my.sharepoint.com/personal/gharanip_upmc_edu/Documents/Microsoft%20Copilot%20Chat%20Files/clusters_and_hx_visits.py)
    dx9 = dx9.merge(
        icd9_map[['diagnosis_code', 'target_with_point']],
        on='diagnosis_code', how='inner'
    )

    # Combine into a single ICD-10 code column
    dx = pd.concat(
        [
            dx10,
            dx9[['empi_study_id', 'visit_study_id', 'target_with_point']]
               .rename(columns={'target_with_point': 'diagnosis_code'})
        ],
        axis=0, ignore_index=True, sort=False
    ).drop_duplicates()

    # Drop sentinel
    dx = dx[dx['diagnosis_code'] != 'NoDx'].copy()

    # --- Join with history visits using the hx column from Step 1 ---
    # Step 1 creates suffixed columns '..._idx' and '..._hx'. We want the historical visits. [1](https://upmchs-my.sharepoint.com/personal/gharanip_upmc_edu/Documents/Microsoft%20Copilot%20Chat%20Files/clusters_and_hx_visits.py)
    hx = load_hx_visits(session)  # already normalized & has cluster_id
    # Prefer 'visit_study_id_hx', fall back if needed
    visit_col_hx = None
    for cand in ['visit_study_id_hx', 'visit_study_id', 'visit_id', 'visit_study_id_idx']:
        for col in hx.columns:
            if col.lower() == cand:
                visit_col_hx = col
                break
        if visit_col_hx:
            break

    left = hx[['cluster_id', visit_col_hx]].dropna().copy()
    left[visit_col_hx] = left[visit_col_hx].astype(str).str.strip()
    dx['visit_study_id'] = dx['visit_study_id'].astype(str).str.strip()

    out = (
        left.merge(
            dx[['visit_study_id', 'diagnosis_code']],
            left_on=visit_col_hx,
            right_on='visit_study_id',
            how='inner'
        )[ ['cluster_id', 'diagnosis_code'] ]
        .drop_duplicates()
    )

    # --- Rounding / stacking exactly like local (root, 1, 2, 3 decimals) ---
    out['icd10_root']       = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 0))
    out['icd10_1decimal']   = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 1))
    out['icd10_2decimals']  = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 2))
    out['icd10_3decimals']  = out['diagnosis_code'].apply(lambda x: round_icd10_code(x, 3))

    stacked = []
    for col in ['icd10_root', 'icd10_1decimal', 'icd10_2decimals', 'icd10_3decimals']:
        tmp = out[['cluster_id', col]].dropna()
        tmp['feature'] = col + '__' + tmp[col].astype(str)
        stacked.append(tmp[['cluster_id', 'feature']])
    out = pd.concat(stacked, ignore_index=True).drop_duplicates()

    # --- Filter to model features (strip 'dx__' just like local) ---
    mf = normalize_cols(model_features)
    feat_col = 'feature' if 'feature' in mf.columns else 'feature_name'
    keep_features = (
        mf[mf[feat_col].astype(str).str.contains('icd', case=False, na=False)][feat_col]
          .astype(str)
          .str.replace('^dx__', '', regex=True)
          .unique()
    )
    out = out[out['feature'].isin(keep_features)].copy()

    # --- Pivot to binary per cluster (same as local) ---
    out['value'] = 1
    pv = out.pivot_table(
        index='cluster_id', columns='feature',
        values='value', aggfunc='sum', fill_value=0
    )
    pv = (pv >= 1).astype(int)

    # --- Write output (same transient table as before) ---
    _w(session, pv, _tbl('temp_dx_hx_for_index_mapped_pivot'), session_id)
 
# ===========================
# STEP 5 — aggregate_dxvars
# ===========================
def step5(session: Session, session_id: str):
    dxv = session.sql(f"""
        SELECT * FROM {_tbl('NEW_DIAGNOSIS_CATEGORIES')}
        WHERE SESSION_ID = '{session_id}'
    """).to_pandas()
    dxv = normalize_cols(dxv)
    
    visit_col = _resolve_visit_col(dxv.columns)
    
    # Load hx visits and merge
    hx = load_hx_visits(session)
    
    out = hx[['cluster_id', 'visit_study_id_hx']].merge(
        dxv,
        left_on='visit_study_id_hx',
        right_on=visit_col,
        how='inner'
    )
    
    # Remove non-feature columns
    out = out[[c for c in out.columns if c not in ['visit_study_id_hx', 'empi_study_id', visit_col]]]
    
    # Aggregate by cluster
    out = out.groupby('cluster_id').sum()
    out = (out > 0).astype(int)
    
    _w(session, out, _tbl('temp_dxvars_hx_for_index_mapped_pivot'), session_id)

# ===========================
# STEP 6 — aggregate_meds
# ===========================
def step6(session: Session, session_id: str, med_map):
    meds = session.sql(f"""
        SELECT DISTINCT 
            VISIT_ID AS visit_study_id,
            MEDICATION_ID AS medication_id
        FROM {_tbl('NEW_MEDICATIONS')}
        WHERE SESSION_ID = '{session_id}' AND MEDICATION_ID IS NOT NULL
    """).to_pandas()
    meds = normalize_cols(meds)
    
    med_map = normalize_cols(med_map)
    if 'medication_id' not in med_map.columns:
        raise Exception("med_col MEDICATION_ID does not match med id in mapping")
    
    # Load hx visits and merge
    hx = load_hx_visits(session)
    
    out = hx[['cluster_id', 'visit_study_id_hx']].merge(
        meds,
        left_on='visit_study_id_hx',
        right_on='visit_study_id',
        how='inner'
    )
    
    out = out[['cluster_id', 'medication_id']].drop_duplicates()
    
    # Filter by mapping
    out = out[out['medication_id'].isin(med_map['medication_id'].unique())].copy()
    
    # Merge with mapping
    out = out.merge(
        med_map[['medication_id', 'model_feature']],
        on='medication_id',
        how='inner'
    ).drop_duplicates()
    
    # Pivot
    out['value'] = 1
    pivot = out.pivot_table(index='cluster_id', columns='model_feature', values='value', aggfunc='sum', fill_value=0)
    pivot = (pivot >= 1).astype(int)
    
    _w(session, pivot, _tbl('temp_meds_hx_for_index_mapped_pivot'), session_id)

# ===========================
# STEP 7 — process_demog
# ===========================
def step7(session: Session, session_id: str):
    demog = session.sql(f"""
        SELECT
            VISIT_ID AS visit_study_id,
            EMPI AS empi_study_id,
            TO_CHAR(DATE_OF_BIRTH,'YYYY-MM-DD') AS dob,
            GENDER AS sex,
            RACE AS race,
            INSURANCE AS insurance,
            ADI AS adi
        FROM {_tbl('NEW_DEMOGRAPHICS')}
        WHERE SESSION_ID = '{session_id}'
    """).to_pandas()
    demog = normalize_cols(demog)
    demog['dob'] = pd.to_datetime(demog['dob'], errors='raise')
    
    # Load hx visits and merge
    hx = load_hx_visits(session)
    
    dem = hx[['cluster_id', 'cluster_end', 'visit_study_id_hx']].merge(
        demog,
        left_on='visit_study_id_hx',
        right_on='visit_study_id',
        how='inner'
    )
    
    # Calculate age (last encounter per cluster)
    dob = dem.sort_values(['cluster_id', 'cluster_end']).drop_duplicates(['cluster_id'], keep='last')
    
    #dob['age_years'] = dob.apply(
    #    lambda x: (pd.Timestamp(x['cluster_end']).year - x['dob'].year) -
    #              ((pd.Timestamp(x['cluster_end']).month, pd.Timestamp(x['cluster_end']).day) <
    #               (x['dob'].month, x['dob'].day)),
    #    axis=1
    #)
    # Define age calculation function to ensure scalar return
    def calculate_age_years(row):
        cluster_date = pd.Timestamp(row['cluster_end'])
        birth_date = row['dob']
        age = cluster_date.year - birth_date.year
        # Adjust if birthday hasn't occurred yet this year
        if (cluster_date.month, cluster_date.day) < (birth_date.month, birth_date.day):
            age -= 1
        return age
    
    dob['age_years'] = dob.apply(calculate_age_years, axis=1)
    
    age = dob.set_index('cluster_id')['age_years']
    
    # Race mapping
    race = dem[['empi_study_id', 'race']].copy()
    race['race'] = race['race'].astype(str).str.strip().str.upper().str.replace('OTH/', 'OTHER ', regex=False)
    
    def _map_race(s):
        s = s.dropna()
        unknown_vals = ['UNREPORTED,CHOSE NOT TO DISCLOSE RACE', 'UNKNOWN', 'NOT SPECIFIED', 'DECLINED']
        black_vals = ['BLACK/AFRICAN AMERICAN', 'BLACK']
        white_vals = ['WHITE']
        other_vals = [
            'OTHER ASIAN', 'ASIAN INDIAN', 'CHINESE', 'OTHER', 'AMERICAN INDIAN/ALASKA NATIVE',
            'FILIPINO', 'KOREAN', 'INDIAN (ASIA)', 'AMERICAN INDIAN', 'OTHER PACIFIC ISLANDER',
            'VIETNAMESE', 'JAPANESE', 'OTH PACIFIC ISL', 'ALASKA NATIVE', 'INDIAN (ASIAN)',
            'NATIVE HAWAIIAN', 'SAMOAN', 'ALASKAN NATIVE', 'GUAMANIAN', 'GUAM/CHAMORRO', 'HAWAIIAN', 'OTH ASIAN'
        ]
        s = s[~s.isin(unknown_vals)]
        if s.empty:
            return 'UNKNOWN'
        if s.isin(white_vals).any() and s.isin(black_vals).any():
            return 'UNKNOWN'
        if s.isin(white_vals).all():
            return 'WHITE'
        if s.isin(black_vals).all():
            return 'BLACK'
        if s.isin(other_vals).any():
            return 'OTHER'
        return 'UNKNOWN'
    
    race_unique = race.groupby('empi_study_id')['race'].apply(_map_race).reset_index()
    
    # Sex normalization
    sex = dem[['empi_study_id', 'sex']].drop_duplicates().copy()
    sex['sex'] = (
        sex['sex'].astype(str).str.strip().str.upper()
        .map({
            'F': 'F', 'FEMALE': 'F', 'WOMAN': 'F',
            'M': 'M', 'MALE': 'M', 'MAN': 'M',
            'U': 'U', 'UNKNOWN': 'U', 'UNSPECIFIED': 'U', 'NONE': 'U'
        }).fillna('U')
    )
    
    def _consolidate_sex(s):
        s = s.dropna().drop_duplicates()
        if s.empty:
            return 'U'
        if ('F' in s.values) and ('M' in s.values):
            return 'U'
        if 'F' in s.values:
            return 'F'
        if 'M' in s.values:
            return 'M'
        return 'U'
    
    sex_unique = sex.groupby('empi_study_id')['sex'].apply(_consolidate_sex).reset_index()
    
    # Insurance normalization
    allowed_ins = ['Self Pay/ Other', 'Commercial', 'Medicaid', 'Medicare']
    ins_raw = dem.sort_values(['cluster_id', 'cluster_end']).drop_duplicates(['cluster_id'], keep='last')
    ins_raw = ins_raw.set_index('cluster_id')['insurance'].astype(str).str.strip()
    
    ins_norm = (
        ins_raw.str.upper().replace({
            'SELF PAY': 'SELF PAY/ OTHER', 
            'SELF-PAY': 'SELF PAY/ OTHER', 
            'SELFPAY': 'SELF PAY/ OTHER',
            'SELF PAY OTHER': 'SELF PAY/ OTHER', 
            'SELF PAY/OTHER': 'SELF PAY/ OTHER',
            
            'MANAGED MEDICAID': 'MEDICAID', 
            'MEDICAID HMO': 'MEDICAID', 
            'MEDICAID MANAGED CARE': 'MEDICAID',
            
            'COMMERCIAL HMO': 'COMMERCIAL', 
            'COMMERCIAL PPO': 'COMMERCIAL',
            
            'MEDICARE ADVANTAGE': 'MEDICARE',
            'OTHER': 'SELF PAY/ OTHER',
        })
    ).str.title().replace({'Self Pay/ Other': 'Self Pay/ Other'})
    
    if not ins_norm.isin(allowed_ins).all():
        bad = ins_norm[~ins_norm.isin(allowed_ins)].unique()
        raise Exception(f'Observed insurance categories {bad} not in known values {allowed_ins}')
    
    insurance = ins_norm.reset_index()
    
    # ADI
    adi = dem.sort_values(['empi_study_id', 'cluster_end'], ascending=False) \
        .groupby('cluster_id')['adi'].agg(['max', 'last']).reset_index()
    adi.columns = ['cluster_id', 'adi_max', 'adi_last']
    
    # Merge all demographics
    new_demog = hx[['empi_study_id', 'cluster_id']].drop_duplicates()
    new_demog = new_demog.merge(sex_unique, on='empi_study_id', how='left')
    new_demog = new_demog.merge(race_unique, on='empi_study_id', how='left')
    new_demog = new_demog.set_index('cluster_id')
    new_demog = new_demog.join(age, how='left')
    new_demog = new_demog.reset_index().merge(insurance, on='cluster_id', how='left')
    new_demog = new_demog.merge(adi, on='cluster_id', how='left')
    new_demog = new_demog.set_index('cluster_id')
    
    # Drop empi_study_id as it's not a feature
    new_demog = new_demog.drop(columns=['empi_study_id'])
    
    _w(session, new_demog, _tbl('temp_demographics'), session_id)

# ===========================
# STEP 8/9/10/11 — Forms
# ===========================
def _agg_form(session: Session, session_id: str, src_table: str, out_temp: str, rename_map=None):
    """Aggregate form assessments."""
    df = session.sql(f"SELECT * FROM {src_table} WHERE SESSION_ID = '{session_id}'").to_pandas()
    df = normalize_cols(df)
    
    if rename_map:
        df.rename(columns=rename_map, inplace=True)
    
    visit_col = _resolve_visit_col(df.columns)
    
    # Drop rows where all questions are missing
    non_visit = [c for c in df.columns if c != visit_col and c != 'session_id']
    if out_temp in [
        'temp_crafft_hx_for_index_mapped_pivot',
        'temp_gad7_hx_for_index_mapped_pivot',
        'temp_s2bi_hx_for_index_mapped_pivot'
    ]:
        df = df[df[non_visit].notnull().any(axis=1)].copy()
    
    # Aggregate by visit
    df = df.groupby(visit_col).max().reset_index()
    
    # Calculate total score
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if visit_col in num_cols:
        num_cols.remove(visit_col)
    
    total_name = None
    if 'phq9' in out_temp:
        total_name = 'phq9_total_score'
    elif 'gad7' in out_temp:
        total_name = 'gad7_total_score'
    elif 's2bi' in out_temp:
        total_name = 's2bi_total_score'
    elif 'crafft' in out_temp:
        total_name = 'crafft_total_score'
    
    if total_name and len(num_cols) > 0:
        df[total_name] = df[num_cols].sum(axis=1)
    
    # Load hx visits and merge
    hx = load_hx_visits(session)
    
    out = hx[['cluster_id', 'visit_study_id_hx']].merge(
        df,
        left_on='visit_study_id_hx',
        right_on=visit_col,
        how='inner'
    )
    
    # Aggregate to cluster level (last and max)
    out = out.drop(columns=['visit_study_id_hx', visit_col])
    
    # Group by cluster_id and aggregate
    out_grouped = out.groupby('cluster_id').agg(['last', 'max'])
    
    # Flatten column names
    out_grouped.columns = ['__'.join(col).strip() for col in out_grouped.columns.values]
    
    _w(session, out_grouped, _tbl(out_temp), session_id)

def step8(session: Session, session_id: str):
    """PHQ-9"""
    rename = {f'phq_q{i}': f'q_{i}' for i in range(1, 10)}
    _agg_form(session, session_id, _tbl('NEW_PHQ9_ASSESSMENTS'),
              out_temp='temp_phq9_hx_for_index_mapped_pivot', rename_map=rename)

def step9(session: Session, session_id: str):
    """CRAFFT"""
    _agg_form(session, session_id, _tbl('NEW_CRAFFT_ASSESSMENTS'),
              out_temp='temp_crafft_hx_for_index_mapped_pivot')

def step10(session: Session, session_id: str):
    """GAD-7"""
    _agg_form(session, session_id, _tbl('NEW_GAD7_ASSESSMENTS'),
              out_temp='temp_gad7_hx_for_index_mapped_pivot')

def step11(session: Session, session_id: str):
    """S2BI"""
    _agg_form(session, session_id, _tbl('NEW_S2BI_ASSESSMENTS'),
              out_temp='temp_s2bi_hx_for_index_mapped_pivot')

# ===========================
# STEP 12 — aggregate_prev_SAs
# ===========================
def step12(session: Session, session_id: str):
    sa = normalize_cols(session.table(_tbl('temp_sa_flags')).to_pandas())
    
    # Load hx visits and merge
    hx = load_hx_visits(session)
    
    flags = hx[['cluster_id', 'visit_study_id_hx']].merge(
        sa[['visit_study_id', 'final_sa_flag']],
        left_on='visit_study_id_hx',
        right_on='visit_study_id',
        how='left'
    ).fillna(False)
    
    # Aggregate to cluster level
    sahx = flags.groupby('cluster_id')['final_sa_flag'].any().reset_index()
    sahx.columns = ['cluster_id', 'sahixtory__sa_hx_2years']
    sahx = sahx.set_index('cluster_id')
    sahx = (sahx > 0).astype(int)
    
    _w(session, sahx, _tbl('temp_sa_hx_for_index_pivot'), session_id)

# ===========================
# STEP 13 — aggregate_all
# ===========================
def step13(session: Session, session_id: str):
    def _load(name, index=None):
        df = session.table(_tbl(name)).to_pandas()
        df = normalize_and_ensure_cluster(df)
        if index:
            df = df.set_index(index)
        return df
    
    # Load all tables
    hx = _load('temp_hx_visits_per_cluster')
    uv = _load('temp_all_visits_with_cluster_ids')
    fut = _load('temp_future_sa_flags_per_cluster')
    dem = _load('temp_demographics', index='cluster_id')
    meds = _load('temp_meds_hx_for_index_mapped_pivot', index='cluster_id')
    dx = _load('temp_dx_hx_for_index_mapped_pivot', index='cluster_id')
    dxv = _load('temp_dxvars_hx_for_index_mapped_pivot', index='cluster_id')
    phq = _load('temp_phq9_hx_for_index_mapped_pivot', index='cluster_id')
    gad = _load('temp_gad7_hx_for_index_mapped_pivot', index='cluster_id')
    s2b = _load('temp_s2bi_hx_for_index_mapped_pivot', index='cluster_id')
    cra = _load('temp_crafft_hx_for_index_mapped_pivot', index='cluster_id')
    sah = _load('temp_sa_hx_for_index_pivot', index='cluster_id')
    
    # Create cohort
    cohort = hx[['empi_study_id', 'visit_study_id_idx', 'cluster_id', 'cluster_start', 'cluster_end']].drop_duplicates()
    
    # Identify SA cases within 365 days
    future_key = 'cluster_id_future' if 'cluster_id_future' in fut.columns else 'cluster_id_idx'
    sas365 = fut[(fut.get('suicide_attempt', False) == True) & (fut['delta_days'] <= 365)][future_key].unique()
    cohort['suicide_attempt'] = cohort['cluster_id'].isin(sas365)
    
    # Calculate health utilization
    hutil = hx[['cluster_id', 'visit_study_id_hx']].merge(
        uv[['visit_study_id', 'admit_location']],
        left_on='visit_study_id_hx',
        right_on='visit_study_id',
        how='left'
    ).rename(columns={'admit_location': 'patient_class'})
    
    hutil = hutil.groupby(['cluster_id', 'patient_class']).size().reset_index(name='count')
    hutil = hutil.pivot_table(index='cluster_id', columns='patient_class', values='count', fill_value=0)
    hutil.columns = 'hutil__n_prev_' + hutil.columns
    
    # Process demographics
    dem = dem.copy()
    dem['sex_female'] = (dem['sex'] == 'F')
    dem = dem.drop(columns=['sex'])
    dem.columns = 'demog__' + dem.columns
    dem = dem[dem['demog__race'].notnull()].copy()
    
    # Filter to clusters with valid demographics
    keep_ids = dem.index[dem.index.isin(cohort['cluster_id'])].copy()
    dem = dem.reindex(keep_ids)
    
    # Get SA flags for valid clusters
    sa_flags = cohort.set_index('cluster_id')['suicide_attempt'].copy().reindex(keep_ids)
    
    # Reindex all pivot tables
    hutil = hutil.reindex(keep_ids, fill_value=0)
    meds = meds.reindex(keep_ids, fill_value=0)
    meds.columns = 'meds__' + meds.columns.astype(str)
    dx = dx.reindex(keep_ids, fill_value=0)
    dx.columns = 'dx__' + dx.columns.astype(str)
    dxv = dxv.reindex(keep_ids, fill_value=0)
    dxv.columns = 'dxvars__' + dxv.columns.astype(str)
    
    # Process assessment forms
    def _apply_cat(df, prefix, q_prefix):
        if df.empty:
            return df
        # Only apply categorical conversion to question columns, NOT total_score columns
        for col in [c for c in df.columns if q_prefix in c and 'total_score' not in c]:
            if df[col].dtype in [np.int64, np.float64]:
                df[col] = df[col].replace([0, 1, 2, 3], ['NotAtAll', 'SeveralDays', 'MoreThanHalfDays', 'NearlyEveryDay'])
        df = df.reindex(keep_ids)
        # Only fill missing values for question columns, NOT total_score columns
        for col in [c for c in df.columns if q_prefix in c and 'total_score' not in c]:
            df[col] = df[col].fillna('missing')
        # Ensure total_score columns remain numeric (fill NaN with NaN, not 'missing')
        for col in [c for c in df.columns if 'total_score' in c]:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df.columns = prefix + df.columns.astype(str)
        return df
    
    phq = _apply_cat(phq, 'phq9__', 'q_')
    gad = _apply_cat(gad, 'gad7__', 'gad7_')
    s2b = _apply_cat(s2b, 's2bi__', 's2bi_')
    cra = _apply_cat(cra, 'crafft__', 'crafft_')
    sah = sah.reindex(keep_ids, fill_value=0)
    sah.columns = sah.columns.astype(str)
    
    # Merge all data
    merged = pd.concat([dem, meds, dx, dxv, hutil, sah, phq, s2b, gad, cra], axis=1, sort=True)
    merged.index.name = 'cluster_id'
    
    # Add SA label
    merged = merged.join(sa_flags.rename('suicide_attempt'), how='left')
    
    # Add patient ID
    empi = cohort.set_index('cluster_id')['empi_study_id']
    merged = merged.join(empi, how='left')
    
    # Create data dictionary
    binary_vars = []
    continuous_vars = []
    discrete_vars = []
    categorical_vars = []
    cat_ref_groups = []
    
    discrete_vars += ['demog__age_years']
    categorical_vars += ['demog__race', 'demog__insurance']
    cat_ref_groups += ['WHITE', 'Commercial']
    binary_vars += ['demog__sex_female']
    continuous_vars += ['demog__adi_max', 'demog__adi_last']
    
    if 'sahixtory__sa_hx_2years' in merged.columns:
        binary_vars += ['sahixtory__sa_hx_2years']
    
    binary_vars += [c for c in merged.columns if c.startswith('meds__')]
    binary_vars += [c for c in merged.columns if c.startswith('dx__')]
    binary_vars += [c for c in merged.columns if c.startswith('dxvars__')]
    discrete_vars += [c for c in merged.columns if c.startswith('hutil__')]
    
    def _add_form(prefix, q_prefix, total_name):
        nonlocal categorical_vars, cat_ref_groups, discrete_vars
        q_cols = [c for c in merged.columns if c.startswith(prefix) and q_prefix in c and '__last' not in c and '__max' not in c]
        categorical_vars += q_cols
        cat_ref_groups += ['NotAtAll'] * len(q_cols)
        for suff in ['__last', '__max']:
            col = prefix + total_name + suff
            if col in merged.columns:
                discrete_vars += [col]
    
    _add_form('phq9__', 'q_', 'phq9_total_score')
    _add_form('gad7__', 'gad7_', 'gad7_total_score')
    _add_form('s2bi__', 's2bi_', 's2bi_total_score')
    _add_form('crafft__', 'crafft_', 'crafft_total_score')
    
    # Create data dictionary
    data_dict = pd.concat([
        pd.DataFrame({'feature': categorical_vars, 'dtype': 'categorical', 'ref_group': cat_ref_groups}),
        pd.DataFrame({'feature': binary_vars, 'dtype': 'binary', 'ref_group': np.nan}),
        pd.DataFrame({'feature': continuous_vars, 'dtype': 'continuous', 'ref_group': np.nan}),
        pd.DataFrame({'feature': discrete_vars, 'dtype': 'discrete', 'ref_group': np.nan}),
    ], axis=0, ignore_index=True)
    
    merged_out = merged.reset_index()
    _w(session, merged_out, _tbl('temp_merged_data'), session_id)
    _w(session, data_dict, _tbl('temp_data_dictionary'), session_id)
    
    return len(merged_out), len(data_dict)






# ===========================
# STEP 4 DEBUG — aggregate_dx
# ===========================
def step4_debug(session, session_id, icd9_map, model_features):
    """Step 4 with debug info returned instead of printed"""

    debug = {}

    # Load diagnoses
    dx = session.table(_tbl('NEW_DIAGNOSES')).filter(F.col('SESSION_ID') == session_id).to_pandas()

    dx = normalize_cols(dx)

    debug['1_input_rows'] = len(dx)

    debug['1_input_cols'] = dx.columns.tolist()[:5]  # First 5 cols

    debug['1_sample_codes'] = dx['diagnosis_code'].dropna().head(5).tolist() if 'diagnosis_code' in dx.columns else 'diagnosis_code column not found!'

    # Load hx visits

    hx = session.table(_tbl('temp_hx_visits_per_cluster')).filter(F.col('SESSION_ID') == session_id).to_pandas()

    hx = normalize_cols(hx)

    debug['2_hx_rows'] = len(hx)

    debug['2_hx_cols'] = hx.columns.tolist()[:5]

    # Join

    visit_col = _resolve_visit_col(hx.columns)

    out = hx[['cluster_id', visit_col]].merge(

        dx.set_index(visit_col),

        left_on=visit_col,

        right_index=True,

        how='inner'

    )

    debug['3_after_join_rows'] = len(out)

    debug['3_sample_codes_after_join'] = out['diagnosis_code'].head(5).tolist() if 'diagnosis_code' in out.columns else 'column not found!'

    # Rounding - this is where bug likely is

    dx_col_l = 'diagnosis_code'

    rounded_frames = []

    for n_dec in [0, 1, 2, 3]:

        tmp = out[['cluster_id', dx_col_l]].copy()

        if n_dec == 0:

            tmp[dx_col_l] = 'icd10_0decimal__' + tmp[dx_col_l].str.split('.').str[0]

        elif n_dec == 1:

            tmp[dx_col_l] = 'icd10_1decimal__' + tmp[dx_col_l].apply(

                lambda x: x[:x.index('.')+2] if '.' in str(x) else x

            )

        elif n_dec == 2:

            tmp[dx_col_l] = 'icd10_2decimals__' + tmp[dx_col_l].apply(

                lambda x: x[:x.index('.')+3] if '.' in str(x) else x

            )

        else:

            tmp[dx_col_l] = 'icd10_full__' + tmp[dx_col_l]

        rounded_frames.append(tmp)

    out_rounded = pd.concat(rounded_frames, ignore_index=True).drop_duplicates()

    debug['4_after_rounding_rows'] = len(out_rounded)

    debug['4_sample_codes_after_rounding'] = out_rounded[dx_col_l].head(10).tolist()

    # Model features filter

    mf = normalize_cols(model_features.copy())

    feat_col = 'feature' if 'feature' in mf.columns else 'feature_name'

    keep_mask = mf[feat_col].astype(str).str.startswith('dx__')

    keep_features = (

        mf.loc[keep_mask, feat_col]

          .astype(str)

          .str.replace('^dx__', '', regex=True)

          .unique()

    )

    debug['5_keep_features_count'] = len(keep_features)

    debug['5_sample_keep_features'] = list(keep_features[:10])

    debug['5_matches_count'] = int(out_rounded[dx_col_l].isin(keep_features).sum())

    # After filter

    out_filtered = out_rounded[out_rounded[dx_col_l].isin(keep_features)].copy()

    debug['6_after_filter_rows'] = len(out_filtered)

    return debug




# ===========================
# MAIN — orchestrate steps
# ===========================
def main(session: Session, SESSION_ID: str):
    try:
        # Load stage pickles
        icd9_map = _load_stage_pickle('mapping_from_icd9.pkl')
        med_map = _load_stage_pickle('final_meds_map.pkl')
        
        # Load model features
        try:
            model_features = session.table(_tbl('MODEL_FEATURE_ORDER')).to_pandas()
        except:
            import os
            import_dir = sys._xoptions.get("snowflake_import_directory")
            model_features = pd.read_csv(f"{import_dir}/merged_data_dict.csv")
        
        # Run steps
        step1(session, SESSION_ID)
        step2(session, SESSION_ID)
        step3(session, SESSION_ID)
        # debug_info = step4_debug(session, SESSION_ID, icd9_map, model_features)         
        # return {"status": "DEBUG", "debug": debug_info}
        
        step4(session, SESSION_ID, icd9_map, model_features)
        step5(session, SESSION_ID)
        step6(session, SESSION_ID, med_map)
        step7(session, SESSION_ID)
        step8(session, SESSION_ID)
        step9(session, SESSION_ID)
        step10(session, SESSION_ID)
        step11(session, SESSION_ID)
        step12(session, SESSION_ID)
        n_rows, n_feats = step13(session, SESSION_ID)
        
        # Count rows in all tables
        tables = [
            'temp_all_visits_with_cluster_ids', 'temp_clusters', 'temp_hx_visits_per_cluster',
            'temp_sa_flags', 'temp_present_sa_flags_per_cluster', 'temp_future_sa_flags_per_cluster',
            'temp_dx_hx_for_index_mapped_pivot', 'temp_dxvars_hx_for_index_mapped_pivot', 'temp_meds_hx_for_index_mapped_pivot',
            'temp_demographics', 'temp_phq9_hx_for_index_mapped_pivot', 'temp_crafft_hx_for_index_mapped_pivot',
            'temp_gad7_hx_for_index_mapped_pivot', 'temp_s2bi_hx_for_index_mapped_pivot', 'temp_sa_hx_for_index_pivot',
            'temp_merged_data', 'temp_data_dictionary'
        ]

        counts = {}
        for t in tables:
            try:
                cnt = session.sql(
                    f'SELECT COUNT(*) FROM {_tbl(t)} WHERE "session_id" = \'{SESSION_ID}\''
                ).collect()[0][0]
                counts[t] = cnt
            except Exception as count_err:
                # Fallback: try without session filter
                try:
                    cnt = session.sql(
                        f'SELECT COUNT(*) FROM {_tbl(t)}'
                    ).collect()[0][0]
                    counts[t] = cnt
                except Exception as count_err2:
                    counts[t] = f"ERROR: {str(count_err2)}"
            
     
        return {
            "session_id": SESSION_ID,
            "status": "SUCCESS",
            "message": "Preprocessing pipeline completed successfully. All outputs written to temp_* tables.",
            "row_counts": counts,
            "merged_rows": n_rows,
            "data_dictionary_features": n_feats
        }
    
    except Exception as e:
        traceback.print_exc()
        return {
            "session_id": SESSION_ID,
            "status": "ERROR",
            "message": str(e),
            "traceback": traceback.format_exc()
        }
$$;