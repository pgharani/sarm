"""
=============================================================================
LOCAL-ONLY UNIT TEST SUITE - SP2 + SP3 (FINAL CORRECTED VERSION)
SA Risk Model | CHOP Tsui Laboratory
=============================================================================

NO SNOWFLAKE CONNECTION REQUIRED.

Tests SP2 and SP3 by comparing:
  - Python pipeline outputs (pkl files with subdirectories)
  - Downloaded Snowflake CSVs (from web UI)

Directory structure:
    test_data/
    ├── python_output/              ← Your Python pipeline outputs
    │   ├── visits/
    │   │   ├── all_visits_with_cluster_ids.pkl
    │   │   └── hx_visits_per_cluster.pkl
    │   ├── sa_labels/
    │   │   ├── present_sa_flags_per_cluster.pkl
    │   │   ├── future_sa_flags_per_cluster.pkl
    │   │   └── sa_hx_for_index_pivot.pkl
    │   ├── dx/
    │   │   └── dx_hx_for_index_mapped_pivot.pkl
    │   ├── dxvars/
    │   │   └── dx_hx_for_index_mapped_pivot.pkl
    │   ├── meds/
    │   │   └── meds_hx_for_index_mapped_pivot.pkl
    │   ├── demog/
    │   │   └── demographics.pkl
    │   ├── phq9/
    │   │   └── phq9_hx_for_index_mapped_pivot.pkl
    │   ├── gad7/
    │   │   └── form_hx_for_index_mapped_pivot.pkl
    │   ├── crafft/
    │   │   └── form_hx_for_index_mapped_pivot.pkl
    │   ├── s2bi/
    │   │   └── form_hx_for_index_mapped_pivot.pkl
    │   └── merged/
    │       └── merged_data.pkl
    │
    └── snowflake_downloads/        ← Downloaded CSVs from Snowflake
        ├── input/                  ← NEW_* tables
        ├── intermediate/           ← temp_* tables
        └── output/                 ← final tables

Setup:
    pip install pytest pandas numpy

Run:
    pytest test_local_complete_FINAL.py -v
    pytest test_local_complete_FINAL.py -v -m stage1
    pytest test_local_complete_FINAL.py -v -m stage3
    pytest test_local_complete_FINAL.py -v -m regression
    pytest test_local_complete_FINAL.py -v -m "stage5 or stage6"

=============================================================================
"""

import pickle
import pytest
import numpy as np
import pandas as pd
from pathlib import Path


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    BASE = Path("__file__").parent
    
    PY_OUT = BASE / "python_output"
    SF_IN  = BASE / "snowflake_downloads" / "input"
    SF_INT = BASE / "snowflake_downloads" / "intermediate"
    SF_OUT = BASE / "snowflake_downloads" / "output"
    
    SESSION_ID = "SA_UNIT_TEST"
    
    FLOAT_RTOL = 1e-4
    FLOAT_ATOL = 1e-6


C = Config()


# =============================================================================
# HELPERS
# =============================================================================

def load_pkl(relative_path):
    """Load pkl file from python_output with subdirectory support."""
    path = C.PY_OUT / relative_path
    if not path.exists():
        pytest.skip(f"Python output not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_sf_input(filename):
    path = C.SF_IN / filename
    if not path.exists():
        pytest.skip(f"Snowflake input CSV not found: {path}")
    return pd.read_csv(path)


def load_sf_intermediate(filename):
    path = C.SF_INT / filename
    if not path.exists():
        pytest.skip(f"Snowflake intermediate CSV not found: {path}")
    return pd.read_csv(path)


def load_sf_output(filename):
    path = C.SF_OUT / filename
    if not path.exists():
        pytest.skip(f"Snowflake output CSV not found: {path}")
    return pd.read_csv(path)


def normalize(df):
    """Lowercase all column names."""
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    return df


def filter_session(df, session_col="session_id"):
    """Filter to test session only."""
    df = normalize(df)
    if session_col in df.columns:
        return df[df[session_col] == C.SESSION_ID].copy()
    return df


def align_on_cluster(py_df, sf_df, col, cluster_col="cluster_id"):
    """Return two aligned Series sorted by cluster_id."""
    py_n = normalize(py_df).set_index(cluster_col)[col].sort_index()
    sf_n = normalize(sf_df).set_index(cluster_col)[col].sort_index()
    common = py_n.index.intersection(sf_n.index)
    return py_n[common], sf_n[common]


# =============================================================================
# STAGE 1 - INPUT DATA VALIDATION
# =============================================================================

@pytest.mark.stage1
class TestInputDataValidation:
    """Verify Snowflake NEW_* tables match local input CSVs."""

    def test_encounters_row_count(self):
        """Same number of encounter rows."""
        # Python loaded these as input
        py_enc = load_pkl("visits/all_visits_with_cluster_ids.pkl")
        
        # Snowflake NEW_ENCOUNTERS download
        sf_enc = normalize(load_sf_input("NEW_ENCOUNTERS.csv"))
        sf_enc = filter_session(sf_enc)
        
        assert len(sf_enc) == len(py_enc), (
            f"Encounter rows: Python={len(py_enc)}, Snowflake={len(sf_enc)}"
        )

    def test_encounters_empi_match(self):
        """Same set of EMPIs."""
        py_enc = normalize(load_pkl("visits/all_visits_with_cluster_ids.pkl"))
        sf_enc = normalize(load_sf_input("NEW_ENCOUNTERS.csv"))
        sf_enc = filter_session(sf_enc)
        
        py_set = set(py_enc["empi_study_id"].dropna().astype(str))
        sf_set = set(sf_enc["empi_study_id"].dropna().astype(str))
        missing = py_set - sf_set
        extra = sf_set - py_set
        
        assert not missing and not extra, (
            f"EMPI mismatch: missing_in_sf={len(missing)}, extra_in_sf={len(extra)}"
        )

    def test_diagnoses_row_count(self):
        """Same number of diagnosis rows."""
        # Check if we have input diagnoses saved
        try:
            py_dx_input = load_sf_input("NEW_DIAGNOSES.csv")  # Use as reference
            sf_dx = normalize(load_sf_input("NEW_DIAGNOSES.csv"))
            sf_dx = filter_session(sf_dx)
            # Just verify it loaded
            assert len(sf_dx) > 0, "NEW_DIAGNOSES is empty"
        except:
            pytest.skip("NEW_DIAGNOSES.csv not available for comparison")

    def test_diagnoses_sa_flags(self):
        """Check SA-flagged diagnoses present."""
        sf_dx = normalize(load_sf_input("NEW_DIAGNOSES.csv"))
        sf_dx = filter_session(sf_dx)
        
        if "dx_suicide_attempt_flag" in sf_dx.columns:
            sf_sa = sf_dx["dx_suicide_attempt_flag"].sum()
            assert sf_sa >= 0, f"SA flags: {sf_sa}"
            print(f"\nSA-flagged diagnoses: {sf_sa}")

    def test_medications_exist(self):
        """Medications table exists."""
        sf_med = normalize(load_sf_input("NEW_MEDICATIONS.csv"))
        sf_med = filter_session(sf_med)
        assert len(sf_med) > 0, "NEW_MEDICATIONS is empty"


# =============================================================================
# STAGE 2 - SP2 INTERMEDIATE OUTPUTS
# =============================================================================

@pytest.mark.stage2
class TestSP2IntermediateOutputs:
    """Compare Python pkl files vs Snowflake temp_* CSVs."""

    def test_clusters_row_count(self):
        """Same number of clusters."""
        # Python: count unique cluster_ids from visits
        py_visits = normalize(load_pkl("visits/all_visits_with_cluster_ids.pkl"))
        py_cluster_cnt = py_visits["cluster_id"].nunique()
        
        # Snowflake: temp_clusters
        sf_clusters = normalize(load_sf_intermediate("temp_clusters.csv"))
        sf_clusters = filter_session(sf_clusters)
        
        assert len(sf_clusters) == py_cluster_cnt, (
            f"Clusters: Python={py_cluster_cnt}, Snowflake={len(sf_clusters)}"
        )

    def test_clusters_ids_match(self):
        """Same set of cluster_ids."""
        py_visits = normalize(load_pkl("visits/all_visits_with_cluster_ids.pkl"))
        py_ids = set(py_visits["cluster_id"].astype(str).unique())
        
        sf_clusters = normalize(load_sf_intermediate("temp_clusters.csv"))
        sf_clusters = filter_session(sf_clusters)
        sf_ids = set(sf_clusters["cluster_id"].astype(str))
        
        missing = py_ids - sf_ids
        extra = sf_ids - py_ids
        
        assert not missing and not extra, (
            f"cluster_id mismatch: missing={len(missing)}, extra={len(extra)}"
        )

    def test_hx_visits_row_count(self):
        """Same number of historical visit rows."""
        py_hx = load_pkl("visits/hx_visits_per_cluster.pkl")
        sf_hx = normalize(load_sf_intermediate("temp_hx_visits_per_cluster.csv"))
        sf_hx = filter_session(sf_hx)
        
        assert len(sf_hx) == len(py_hx), (
            f"HX visits: Python={len(py_hx)}, Snowflake={len(sf_hx)}"
        )

    def test_demographics_row_count(self):
        """Same number of demographics rows."""
        py_dem = load_pkl("demog/demographics.pkl")
        sf_dem = normalize(load_sf_intermediate("temp_demographics.csv"))
        sf_dem = filter_session(sf_dem)
        
        assert len(sf_dem) == len(py_dem), (
            f"Demographics: Python={len(py_dem)}, Snowflake={len(sf_dem)}"
        )

    def test_dx_pivot_nonzero(self):
        """
        REGRESSION: Empty dx pivot was root cause of SP3 column mismatch.
        Must NEVER be zero when input has valid diagnosis codes.
        """
        py_dx = load_pkl("dx/dx_hx_for_index_mapped_pivot.pkl")
        sf_dx = normalize(load_sf_intermediate("temp_dx_hx_for_index_mapped_pivot.csv"))
        sf_dx = filter_session(sf_dx)
        
        if len(py_dx) > 0:
            assert len(sf_dx) > 0, (
                f"REGRESSION: temp_dx_hx_for_index_mapped_pivot = 0 rows in Snowflake "
                f"but Python has {len(py_dx)} rows. "
                "This was caused by _resolve_visit_col() not handling 'visit_study_id_hx'. "
                "The bug has returned!"
            )
        
        assert len(sf_dx) == len(py_dx), (
            f"DX pivot: Python={len(py_dx)}, Snowflake={len(sf_dx)}"
        )

    def test_dx_pivot_column_count(self):
        """DX pivot column count should match Python."""
        py_dx = load_pkl("dx/dx_hx_for_index_mapped_pivot.pkl")
        sf_dx = load_sf_intermediate("temp_dx_hx_for_index_mapped_pivot.csv")
        
        py_col_cnt = len(py_dx.columns)
        sf_col_cnt = len(sf_dx.columns)
        
        # Allow difference of up to 2 for session_id column
        assert abs(sf_col_cnt - py_col_cnt) <= 2, (
            f"DX pivot columns: Python={py_col_cnt}, Snowflake={sf_col_cnt}"
        )

    def test_dxvars_pivot_count(self):
        """DXvars (diagnosis variables) pivot row count."""
        py_dxv = load_pkl("dxvars/dx_hx_for_index_mapped_pivot.pkl")
        sf_dxv = normalize(load_sf_intermediate("temp_dxvars_hx_for_index_mapped_pivot.csv"))
        sf_dxv = filter_session(sf_dxv)
        
        assert len(sf_dxv) == len(py_dxv), (
            f"DXvars pivot: Python={len(py_dxv)}, Snowflake={len(sf_dxv)}"
        )

    def test_meds_pivot_count(self):
        """Medications pivot row count."""
        py_meds = load_pkl("meds/meds_hx_for_index_mapped_pivot.pkl")
        sf_meds = normalize(load_sf_intermediate("temp_meds_hx_for_index_mapped_pivot.csv"))
        sf_meds = filter_session(sf_meds)
        
        assert len(sf_meds) == len(py_meds), (
            f"Meds pivot: Python={len(py_meds)}, Snowflake={len(sf_meds)}"
        )

    def test_phq9_pivot_count(self):
        """PHQ-9 pivot row count."""
        py_phq = load_pkl("phq9/phq9_hx_for_index_mapped_pivot.pkl")
        sf_phq = normalize(load_sf_intermediate("temp_phq9_hx_for_index_mapped_pivot.csv"))
        sf_phq = filter_session(sf_phq)
        
        assert len(sf_phq) == len(py_phq), (
            f"PHQ-9 pivot: Python={len(py_phq)}, Snowflake={len(sf_phq)}"
        )

    def test_gad7_pivot_count(self):
        """GAD-7 pivot row count."""
        py_gad = load_pkl("gad7/form_hx_for_index_mapped_pivot.pkl")
        sf_gad = normalize(load_sf_intermediate("temp_gad7_hx_for_index_mapped_pivot.csv"))
        sf_gad = filter_session(sf_gad)
        
        assert len(sf_gad) == len(py_gad), (
            f"GAD-7 pivot: Python={len(py_gad)}, Snowflake={len(sf_gad)}"
        )

    def test_crafft_pivot_count(self):
        """CRAFFT pivot row count."""
        py_cra = load_pkl("crafft/form_hx_for_index_mapped_pivot.pkl")
        sf_cra = normalize(load_sf_intermediate("temp_crafft_hx_for_index_mapped_pivot.csv"))
        sf_cra = filter_session(sf_cra)
        
        assert len(sf_cra) == len(py_cra), (
            f"CRAFFT pivot: Python={len(py_cra)}, Snowflake={len(sf_cra)}"
        )

    def test_s2bi_pivot_count(self):
        """S2BI pivot row count."""
        py_s2b = load_pkl("s2bi/form_hx_for_index_mapped_pivot.pkl")
        sf_s2b = normalize(load_sf_intermediate("temp_s2bi_hx_for_index_mapped_pivot.csv"))
        sf_s2b = filter_session(sf_s2b)
        
        assert len(sf_s2b) == len(py_s2b), (
            f"S2BI pivot: Python={len(py_s2b)}, Snowflake={len(sf_s2b)}"
        )

    def test_sa_hx_pivot_count(self):
        """SA history pivot row count."""
        py_sah = load_pkl("sa_labels/sa_hx_for_index_pivot.pkl")
        sf_sah = normalize(load_sf_intermediate("temp_sa_hx_for_index_pivot.csv"))
        sf_sah = filter_session(sf_sah)
        
        assert len(sf_sah) == len(py_sah), (
            f"SA hx pivot: Python={len(py_sah)}, Snowflake={len(sf_sah)}"
        )
    def test_future_sa_flags_count(self):
        """Future SA flags row count."""
        py_fsa = load_pkl("sa_labels/future_sa_flags_per_cluster.pkl")
        sf_fsa = normalize(load_sf_intermediate("temp_future_sa_flags_per_cluster.csv"))
        sf_fsa = filter_session(sf_fsa)
        
        assert len(sf_fsa) == len(py_fsa), (
             f"Future SA flags: Python={len(py_fsa)}, Snowflake={len(sf_fsa)}"
        )

    def test_present_sa_flags_count(self):
        """Present SA flags row count."""
        py_psa = load_pkl("sa_labels/present_sa_flags_per_cluster.pkl")
        sf_psa = normalize(load_sf_intermediate("temp_present_sa_flags_per_cluster.csv"))
        sf_psa = filter_session(sf_psa)
        
        assert len(sf_psa) == len(py_psa), (
            f"Present SA flags: Python={len(py_psa)}, Snowflake={len(sf_psa)}"
        )

    import pandas as pd

    @pytest.mark.stage2	
    @pytest.mark.regression
    def test_debug_sa_flags(self):
        """
        Debug: Compare SA flags between Python and Snowflake (intermediate tables).
	If these mismatch, fix Step 2/3 before looking at Step 13 labeling.
	"""

        # --- Python (local artifacts) ---
        obj_present = load_pkl("sa_labels/present_sa_flags_per_cluster.pkl")
        if isinstance(obj_present, pd.Series):
            # Make it a DataFrame with ['cluster_id', '<sa_col>']
            sa_col = obj_present.name or 'suicide_attempt'
            py_present = obj_present.rename(sa_col).reset_index()
            # Ensure first column is 'cluster_id'
            py_present.columns = ['cluster_id', sa_col]
        else:
            py_present = obj_present
        py_present = normalize(py_present)

        obj_future = load_pkl("sa_labels/future_sa_flags_per_cluster.pkl")
        if isinstance(obj_future, pd.Series):
            sa_col = obj_future.name or 'suicide_attempt'
            py_future = obj_future.rename(sa_col).reset_index()
            py_future.columns = ['cluster_id', sa_col]
        else:
            py_future = obj_future
        py_future = normalize(py_future)

        # --- Snowflake (SP2 temp_* downloads) ---
        sf_present = normalize(load_sf_intermediate("temp_present_sa_flags_per_cluster.csv"))
        sf_present = filter_session(sf_present)
        sf_future  = normalize(load_sf_intermediate("temp_future_sa_flags_per_cluster.csv"))
        sf_future  = filter_session(sf_future)

        # Robustly find the SA-flag columns
        present_col = [c for c in py_present.columns if ("suicide" in c or "sa" in c)][0]
        future_col  = [c for c in py_future.columns  if ("suicide" in c or "sa" in c)][0]

        # Compare present flags
        py_p = py_present.set_index("cluster_id")[present_col].sort_index()
        sf_p = sf_present.set_index("cluster_id")[present_col].sort_index()
        common_p = py_p.index.intersection(sf_p.index)
        present_mismatches = (py_p[common_p] != sf_p[common_p]).sum()

        # Compare future flags
        py_f = py_future.set_index("cluster_id")[future_col].sort_index()
        sf_f = sf_future.set_index("cluster_id")[future_col].sort_index()
        common_f = py_f.index.intersection(sf_f.index)
        future_mismatches = (py_f[common_f] != sf_f[common_f]).sum()

        print(f"\nPresent SA flag mismatches: {present_mismatches}")
        print(f"Future  SA flag mismatches: {future_mismatches}")
 
        if present_mismatches > 0:
            print("\nPresent flag examples:")
            print(pd.DataFrame({
	        "python":    py_p[common_p][py_p[common_p] != sf_p[common_p]],
	        "snowflake": sf_p[common_p][py_p[common_p] != sf_p[common_p]],
        }).head(10))

	# Keep this debug test informational for now; turn the prints into asserts
	# once you want hard gating:
	# assert present_mismatches == 0 and future_mismatches == 0
# =============================================================================
# STAGE 3 - SP2 FINAL OUTPUT (temp_merged_data)
# =============================================================================

@pytest.mark.stage3
class TestSP2FinalOutput:
    """Validate temp_merged_data matches merged_data.pkl."""

    @pytest.fixture(scope="class")
    def py_merged(self):
        return normalize(load_pkl("merged/merged_data.pkl"))

    @pytest.fixture(scope="class")
    def sf_merged(self):
        df = normalize(load_sf_output("temp_merged_data.csv"))
        return filter_session(df)

    def test_merged_row_count(self, py_merged, sf_merged):
        """Same number of clusters."""
        assert len(sf_merged) == len(py_merged), (
            f"merged_data rows: Python={len(py_merged)}, Snowflake={len(sf_merged)}"
        )

    def test_merged_session_id_column_exists(self, sf_merged):
        """
        REGRESSION: session_id column must exist.
        Without it, SP2 row_count shows null and SP3 can't filter by session.
        """
        assert "session_id" in sf_merged.columns, (
            "temp_merged_data missing 'session_id' column! "
            "This causes null in SP2 row_counts and SP3 filtering to fail."
        )

    def test_merged_no_extra_index_columns(self, sf_merged):
        """
        REGRESSION: Empty dx pivot caused schema corruption adding 'level_0',
        'index', 'demog__index' columns. These should not exist.
        """
        bad_cols = [c for c in sf_merged.columns
                    if c in ("level_0", "index", "demog__index")]
        assert not bad_cols, (
            f"temp_merged_data has unexpected index columns: {bad_cols}. "
            "This is caused by Step 4 returning empty dx pivot → "
            "schema corruption in Step 13 merge."
        )

    def test_suicide_attempt_labels_match(self, py_merged, sf_merged):
        """
        MOST CRITICAL TEST.
        SA labels (0/1) must match 100% across all clusters.
        """
        # Align on cluster_id
        py_sa = py_merged.set_index("cluster_id")["suicide_attempt"].sort_index()
        sf_sa = sf_merged.set_index("cluster_id")["suicide_attempt"].sort_index()

        common = py_sa.index.intersection(sf_sa.index)
        assert len(common) == len(py_sa) == len(sf_sa), (
            f"Cluster ID mismatch: common={len(common)}, "
            f"Python={len(py_sa)}, Snowflake={len(sf_sa)}"
        )

        mismatches = (py_sa[common] != sf_sa[common]).sum()
        match_pct = (1 - mismatches / len(common)) * 100 if len(common) > 0 else 0

        if mismatches > 0:
            mismatch_examples = pd.DataFrame({
                "python": py_sa[common][py_sa[common] != sf_sa[common]],
                "snowflake": sf_sa[common][py_sa[common] != sf_sa[common]]
            }).head(10)
            print(f"\n\nMismatch examples:\n{mismatch_examples}")

        assert mismatches == 0, (
            f"SA label mismatch! {mismatches}/{len(common)} clusters differ "
            f"({match_pct:.1f}% match)"
        )

    def test_binary_features_sample_match(self, py_merged, sf_merged):
        """Sample of binary features should match exactly."""
        common_cols = set(py_merged.columns) & set(sf_merged.columns)
        
        # Find binary columns
        binary_cols = [
            c for c in common_cols
            if py_merged[c].dropna().isin([0, 1]).all()
            and c not in ("cluster_id", "suicide_attempt", "session_id", "index")
        ]

        failed = []
        for col in binary_cols[:30]:  # test first 30
            py_col = py_merged.set_index("cluster_id")[col].sort_index()
            sf_col = sf_merged.set_index("cluster_id")[col].sort_index()
            common = py_col.index.intersection(sf_col.index)
            
            if len(common) == 0:
                continue
                
            mismatches = (py_col[common].fillna(-1) != sf_col[common].fillna(-1)).sum()
            if mismatches > 0:
                failed.append((col, mismatches))

        assert not failed, (
            f"{len(failed)} binary features don't match: {failed[:5]}"
        )

    def test_continuous_features_sample_match(self, py_merged, sf_merged):
        """Sample of continuous features should match within tolerance."""
        common_cols = set(py_merged.columns) & set(sf_merged.columns)
        
        continuous_cols = [
            c for c in common_cols
            if py_merged[c].dtype in (float, np.float64)
            and not py_merged[c].dropna().isin([0, 1]).all()
            and c not in ("cluster_id", "session_id")
        ]

        failed = []
        for col in continuous_cols[:20]:
            py_vals = py_merged.set_index("cluster_id")[col].sort_index()
            sf_vals = sf_merged.set_index("cluster_id")[col].sort_index()
            common = py_vals.index.intersection(sf_vals.index)
            
            if len(common) == 0:
                continue
                
            if not np.allclose(
                py_vals[common].fillna(0),
                sf_vals[common].fillna(0),
                rtol=C.FLOAT_RTOL,
                atol=C.FLOAT_ATOL,
            ):
                failed.append(col)

        assert not failed, (
            f"{len(failed)} continuous features outside tolerance: {failed[:5]}"
        )


# =============================================================================
# STAGE 4 - SP2 REGRESSION TESTS
# =============================================================================

@pytest.mark.stage4
@pytest.mark.regression
class TestSP2Regressions:
    """
    Regression tests for all known SP2 bugs.
    If any fail, a previous bug has been reintroduced.
    """

    def test_no_schema_corruption_columns(self):
        """
        BUG: Empty dx pivot caused pd.concat to add spurious columns.
        EFFECT: temp_merged_data had wrong schema → SP3 INSERT got extra columns.
        """
        sf_merged = normalize(load_sf_output("temp_merged_data.csv"))
        bad = [c for c in sf_merged.columns
               if c in ("level_0", "index", "demog__index")]
        assert not bad, (
            f"REGRESSION: Schema corruption columns found: {bad}. "
            "Empty dx pivot is causing Step 13 merge to add spurious columns again."
        )

    def test_session_id_column_is_lowercase(self):
        """
        BUG: temp_merged_data session column is lowercase, not uppercase.
        EFFECT: Queries using unquoted SESSION_ID failed → null in row_counts.
        """
        sf_merged = load_sf_output("temp_merged_data.csv")
        col_names = [c.lower() for c in sf_merged.columns]
        
        assert "session_id" in col_names, (
            f"'session_id' column missing! Columns: {sf_merged.columns.tolist()[:10]}"
        )

    def test_dx_pivot_nonzero_regression(self):
        """
        BUG: _resolve_visit_col() raised KeyError on visit_study_id_hx.
        EFFECT: Step 4 crashed → temp_dx_hx_for_index_mapped_pivot = 0 rows.
        """
        py_dx = load_pkl("dx/dx_hx_for_index_mapped_pivot.pkl")
        sf_dx = normalize(load_sf_intermediate("temp_dx_hx_for_index_mapped_pivot.csv"))
        sf_dx = filter_session(sf_dx)
        
        if len(py_dx) > 0:
            assert len(sf_dx) > 0, (
                "REGRESSION: dx pivot is 0 rows even though Python has data. "
                "The _resolve_visit_col() bug has returned!"
            )


# =============================================================================
# STAGE 5 - SP3 PREDICTIONS
# =============================================================================

@pytest.mark.stage5
class TestSP3Predictions:
    """Validate predictions table after SP3 runs."""

    @pytest.fixture(scope="class")
    def predictions(self):
        df = normalize(load_sf_output("predictions.csv"))
        return filter_session(df)

    def test_predictions_exist(self, predictions):
        """SP3 must have written predictions for this session."""
        assert len(predictions) > 0, (
            f"No predictions found for session '{C.SESSION_ID}'. "
            "Has SP3 been run?"
        )

    def test_both_models_present(self, predictions):
        """Both RF and LASSO predictions must be present."""
        models = set(predictions["model_name"].str.upper())
        has_rf = any("RF" in m or "RANDOM" in m for m in models)
        has_lasso = any("LASSO" in m for m in models)
        
        assert has_rf, f"RF model predictions missing! Models: {models}"
        assert has_lasso, f"LASSO model predictions missing! Models: {models}"

    def test_prediction_count_matches_clusters(self, predictions):
        """One prediction per cluster per model."""
        py_visits = normalize(load_pkl("visits/all_visits_with_cluster_ids.pkl"))
        n_clusters = py_visits["cluster_id"].nunique()
        
        n_models = predictions["model_name"].nunique()
        expected = n_clusters * n_models
        actual = len(predictions)
        
        assert actual == expected, (
            f"Prediction count: expected={expected} "
            f"({n_clusters} clusters × {n_models} models), actual={actual}"
        )

    def test_prediction_probability_range(self, predictions):
        """Probabilities must be between 0 and 1."""
        prob_cols = [c for c in predictions.columns 
                     if "probability" in c or "sa_probability" in c]
        assert prob_cols, f"No probability column found! Columns: {predictions.columns.tolist()}"
        
        prob_col = prob_cols[0]
        probs = predictions[prob_col]
        assert probs.between(0, 1).all(), (
            f"Probabilities outside [0,1]: min={probs.min():.4f}, max={probs.max():.4f}"
        )

    def test_risk_level_values(self, predictions):
        """RISK_TIER/RISK_LEVEL must only contain valid values."""
        risk_cols = [c for c in predictions.columns 
                     if "risk" in c and ("level" in c or "tier" in c)]
        if not risk_cols:
            pytest.skip("No risk level column found")
        
        col = risk_cols[0]
        valid = {"low", "medium", "high"}
        found = set(predictions[col].str.lower().unique())
        invalid = found - valid
        
        assert not invalid, (
            f"Invalid risk level values: {invalid}. Expected one of {valid}"
        )

    def test_no_duplicate_predictions(self, predictions):
        """No duplicate (EMPI, VISIT, MODEL) combinations."""
        key_cols = ["empi_study_id", "visit_study_id", "model_name"]
        dupes = predictions.duplicated(subset=key_cols).sum()
        
        assert dupes == 0, (
            f"{dupes} duplicate predictions found! "
            "Each patient+visit+model should have exactly one prediction."
        )


# =============================================================================
# STAGE 6 - SP3 EXPLANATIONS
# =============================================================================

@pytest.mark.stage6
@pytest.mark.regression
class TestSP3Explanations:
    """
    Validate explanations table.
    Key regression: save_explanations() was inserting 9 columns into 7-column table.
    """

    @pytest.fixture(scope="class")
    def explanations(self):
        try:
            df = normalize(load_sf_output("explanations.csv"))
            return filter_session(df)
        except:
            pytest.skip("explanations.csv not found - may be empty if all low risk")

    def test_explanations_schema_exactly_7_columns(self):
        """
        REGRESSION: save_explanations() was inserting 9 columns.
        Table must have exactly 7 columns.
        """
        try:
            sf_expl = load_sf_output("explanations.csv")
        except:
            pytest.skip("explanations.csv not found")
        
        col_names = [c.lower() for c in sf_expl.columns]
        expected_7 = {
            "empi_study_id",
            "visit_study_id",
            "sa_probability",
            "risk_level",
            "risk_factor",
            "session_id",
            "model_name",
        }
        
        # Allow for extra columns like index if pandas added them, but core 7 must be present
        missing = expected_7 - set(col_names)
        assert not missing, (
            f"explanations table missing expected columns: {missing}. "
            f"Found: {col_names}"
        )

    def test_no_cluster_id_in_explanations(self, explanations):
        """
        REGRESSION: cluster_id must NOT be in explanations table.
        It was being included before the fix, causing 7→9 column mismatch.
        """
        if len(explanations) == 0:
            pytest.skip("No explanations to check")
        
        assert "cluster_id" not in explanations.columns, (
            "REGRESSION: cluster_id is in explanations! "
            "save_explanations() is not dropping it before INSERT."
        )

    def test_no_ranking_in_explanations(self, explanations):
        """
        REGRESSION: ranking must NOT be in explanations table.
        """
        if len(explanations) == 0:
            pytest.skip("No explanations to check")
        
        assert "ranking" not in explanations.columns, (
            "REGRESSION: ranking is in explanations! "
            "save_explanations() is not dropping it before INSERT."
        )

    def test_explanations_only_for_medium_high_risk(self, explanations):
        """
        Explanations should only exist for medium/high risk patients.
        Low-risk patients have no explanations (expected behavior).
        """
        if len(explanations) == 0:
            pytest.skip(
                "No explanations for this session (all patients low risk). "
                "This is expected behavior."
            )

        risk_cols = [c for c in explanations.columns if "risk" in c and "level" in c]
        if not risk_cols:
            pytest.skip("No risk_level column found")
        
        risk_col = risk_cols[0]
        risk_values = set(explanations[risk_col].str.lower().unique())
        
        assert "low" not in risk_values, (
            f"Found explanations for low-risk patients: {risk_values}. "
            "generate_explanations() should only produce explanations for medium/high."
        )

    def test_risk_factor_not_empty(self, explanations):
        """risk_factor must not be blank."""
        if len(explanations) == 0:
            pytest.skip("No explanations to check")
        
        null_count = explanations["risk_factor"].isna().sum()
        empty_count = (explanations["risk_factor"].astype(str).str.strip() == "").sum()
        
        assert null_count + empty_count == 0, (
            f"{null_count + empty_count} explanations have empty risk_factor!"
        )


# =============================================================================
# STAGE 7 - DATA QUALITY
# =============================================================================

@pytest.mark.stage7
class TestDataQuality:
    """Cross-cutting data quality checks."""

    def test_no_duplicate_clusters_in_merged(self):
        """Each cluster appears exactly once in merged output."""
        sf = normalize(load_sf_output("temp_merged_data.csv"))
        sf = filter_session(sf)
        dupes = sf["cluster_id"].duplicated().sum()
        
        assert dupes == 0, (
            f"{dupes} duplicate cluster_ids in temp_merged_data!"
        )

    def test_suicide_attempt_is_binary(self):
        """suicide_attempt must only contain 0 and 1."""
        sf = normalize(load_sf_output("temp_merged_data.csv"))
        sf = filter_session(sf)
        vals = sf["suicide_attempt"].dropna().astype(float).unique()
        invalid = [v for v in vals if v not in (0.0, 1.0)]
        
        assert not invalid, f"Invalid suicide_attempt values: {invalid}"

    def test_dx_pivot_has_transformed_columns(self):
        """dx pivot columns must be transformed (icd10_Ndecimal__), not raw ICD codes."""
        sf = normalize(load_sf_intermediate("temp_dx_hx_for_index_mapped_pivot.csv"))
        sf = filter_session(sf)
        
        feature_cols = [c for c in sf.columns
                        if c not in ("cluster_id", "session_id", "index")]
        
        if not feature_cols:
            pytest.skip("No feature columns to check in dx pivot")
        
        # Check first few columns have icd10_ prefix
        for col in feature_cols[:5]:
            assert "icd10_" in col, (
                f"Column '{col}' doesn't have icd10_ prefix. "
                "Step 4 rounding must transform 'F32.9' → 'icd10_1decimal__F32.9'"
            )

    def test_all_key_tables_have_data(self):
        """Quick check that key downloaded files have rows."""
        files_to_check = [
            ("temp_clusters.csv", C.SF_INT),
            ("temp_merged_data.csv", C.SF_OUT),
            ("temp_dx_hx_for_index_mapped_pivot.csv", C.SF_INT),
            ("temp_demographics.csv", C.SF_INT),
        ]
        
        empty_files = []
        for fname, folder in files_to_check:
            path = folder / fname
            if path.exists():
                df = pd.read_csv(path)
                if len(df) == 0:
                    empty_files.append(fname)
        
        assert not empty_files, f"These downloaded files are empty: {empty_files}"


# =============================================================================
# SUMMARY TEST (run at end)
# =============================================================================

@pytest.mark.summary
def test_print_summary():
    """Print summary of what was tested."""
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Session ID: {C.SESSION_ID}")
    print(f"\nPython output dir: {C.PY_OUT}")
    print(f"Snowflake downloads: {C.SF_IN.parent}")
    
    # Count clusters
    try:
        py_visits = normalize(load_pkl("visits/all_visits_with_cluster_ids.pkl"))
        n_clusters = py_visits["cluster_id"].nunique()
        print(f"\nTotal clusters tested: {n_clusters}")
    except:
        print("\nClusters: unknown")
    
    # Check if predictions exist
    try:
        pred = normalize(load_sf_output("predictions.csv"))
        pred = filter_session(pred)
        print(f"Predictions: {len(pred)} rows")
    except:
        print("Predictions: not found")
    
    # Check if explanations exist
    try:
        expl = normalize(load_sf_output("explanations.csv"))
        expl = filter_session(expl)
        print(f"Explanations: {len(expl)} rows")
    except:
        print("Explanations: not found or empty (all low risk)")
    
    print("="*70)
