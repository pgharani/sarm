CREATE OR REPLACE PROCEDURE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SP3_RUN_INFERENCE_EXACT(
    SESSION_ID VARCHAR
)
RETURNS VARIANT
LANGUAGE PYTHON
RUNTIME_VERSION = '3.10'
PACKAGES = ('snowflake-snowpark-python','snowflake-ml-python','numpy','scikit-learn')
-- EXECUTE AS OWNER
IMPORTS = (
    '@CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SA_RISK_MODEL_STAGE/RF.pkl',
    '@CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SA_RISK_MODEL_STAGE/lasso.pkl',
    '@CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SA_RISK_MODEL_STAGE/roc_metrics_holdout_2022_2024.csv',
    '@CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SA_RISK_MODEL_STAGE/model_train_col_order.csv',
    '@"CLINICAL_ANALYTICS_DATA_SCIENCE"."SA_RISK_MODEL"."SA_RISK_MODEL_STAGE"/ml_pipeline.zip'
)
HANDLER = 'run_all_inference'
AS
$$
import sys, pickle
import pandas as pd
import numpy as np
from snowflake.snowpark import Session, functions as F
from snowflake.snowpark import Row
from snowflake.snowpark.types import StructType, StructField, DateType, StringType, IntegerType, FloatType, TimestampType

IMPORT_DIRECTORY_NAME = "snowflake_import_directory"
import_dir = sys._xoptions[IMPORT_DIRECTORY_NAME]

# -------------------------------------------------------------------
# Helper: load pickle from stage
# -------------------------------------------------------------------
def load_pkl(name):
    with open(f"{import_dir}/{name}", "rb") as f:
        return pickle.load(f)

# -------------------------------------------------------------------
# Helper: load CSV from stage
# -------------------------------------------------------------------
def load_csv(name):
    return pd.read_csv(f"{import_dir}/{name}")

# -------------------------------------------------------------------
# Load merged data (Step 13 output)
# -------------------------------------------------------------------
def load_preprocessed_data(session, session_id):
    df = session.table("CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_merged_data") \
                .filter(F.col('"demog__session_id"') == session_id) \
                .to_pandas()
    if df.empty:
        raise Exception(f"No preprocessed data found for SESSION_ID={session_id}")
    return df
    
# -------------------------------------------------------------------
# Load data dictionary (categorical/binary/continuous/discrete)
# -------------------------------------------------------------------
def load_data_dictionary(session, session_id):
    return session.table("CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_data_dictionary") \
                  .filter(F.col('"SESSION_ID"') == session_id) \
                  .to_pandas()

# -------------------------------------------------------------------
# Load old training column order
# -------------------------------------------------------------------
def load_training_order():
    df = load_csv("model_train_col_order.csv")
    return df.values.reshape(-1)

# -------------------------------------------------------------------
# Prepare features EXACTLY like Python version
# -------------------------------------------------------------------
def prepare_features(data, data_dict, old_order):
    categorical_features = data_dict[data_dict["dtype"] == "categorical"]["feature"].tolist()
    df = pd.get_dummies(
        data,
        columns=categorical_features,
        prefix_sep="__SKLEARN_ENCODE__"
    )
    df = df.set_index("cluster_id")
    df = df.reindex(old_order.tolist() + ["suicide_attempt"], axis=1).fillna(0)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    return df.index, X, y

# -------------------------------------------------------------------
# Load risk thresholds for each model
# -------------------------------------------------------------------
def load_thresholds(model_name):
    t = load_csv("roc_metrics_holdout_2022_2024.csv")
    if "Unnamed: 0" in t.columns:
        t = t.drop(columns=["Unnamed: 0"])
    t = t.set_index(["model","risk_percentile"])
    p95 = float(t.loc[(model_name,0.95),"probability_threshold"])
    p99 = float(t.loc[(model_name,0.99),"probability_threshold"])
    return p95, p99

# -------------------------------------------------------------------
# Core inference
# -------------------------------------------------------------------
def run_inference(model, X, p95, p99):
    probs = model.predict_proba(X)[:,1]
    def assign_risk(p):
        if p < p95: return "low"
        if p < p99: return "medium"
        return "high"
    out = pd.DataFrame({
        "cluster_id": X.index,
        "SA_probability": probs
    })
    out["risk_level"] = out["SA_probability"].apply(assign_risk)
    return out

# -------------------------------------------------------------------
# Add visit and EMPI info from cluster table
# -------------------------------------------------------------------
def add_enc_info(session, session_id, df):
    # Try SESSION_ID first (most likely based on pattern)
    try:
        clusters = session.table("CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_clusters") \
                           .filter(F.col('"SESSION_ID"') == session_id) \
                           .to_pandas()
    except:
        # If that fails, try lowercase session_id
        clusters = session.table("CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_clusters") \
                           .filter(F.col('"session_id"') == session_id) \
                           .to_pandas()
    # Find the actual column names (handle case-sensitivity)
    cols_lower = {c.lower(): c for c in clusters.columns}
    cluster_col = cols_lower.get("cluster_id", "cluster_id")
    visit_col = cols_lower.get("visit_study_id") or cols_lower.get("visit_id", "VISIT_STUDY_ID")
    empi_col = cols_lower.get("empi_study_id") or cols_lower.get("empi", "EMPI_STUDY_ID")
    cinfo = clusters[[cluster_col, visit_col, empi_col]].drop_duplicates()
    # Rename to standardized names for merging
    cinfo = cinfo.rename(columns={
        cluster_col: "cluster_id",
        visit_col: "VISIT_STUDY_ID", 
        empi_col: "EMPI_STUDY_ID"
    })
    df = df.merge(
        cinfo.set_index("cluster_id"),
        left_on="cluster_id", right_index=True, how="left"
    )
    return df

    
# -------------------------------------------------------------------
# Explanations ALWAYS use LASSO (EXACT behavior)
# -------------------------------------------------------------------
def generate_explanations(lasso_model, X, old_order, preds):
    get_ids = preds[preds["risk_level"] != "low"]["cluster_id"].values
    if len(get_ids)==0:
        return pd.DataFrame()
    coefs = lasso_model.named_steps["lasso"].coef_.reshape(-1)
    sel = lasso_model.named_steps["select"].get_support()
    selected = np.array(old_order)[sel]
    rf_df = pd.DataFrame({"score":coefs,"feature":selected})
    rf_df = rf_df[rf_df["score"]>0].copy()
    act = X.loc[X.index.isin(get_ids), rf_df["feature"].values]
    out = []
    for cid, row in act.iterrows():
        active_feats = row[row>0].index
        taken = rf_df[rf_df["feature"].isin(active_feats)].copy()
        taken["cluster_id"] = cid
        taken = taken.sort_values("score",ascending=False).iloc[:20].copy()
        taken["ranking"] = np.arange(len(taken))+1
        out.append(taken)
    if not out:
        return pd.DataFrame()
    expl = pd.concat(out,ignore_index=True)
    preds_idx = preds.set_index("cluster_id")[["EMPI_STUDY_ID","VISIT_STUDY_ID","SA_probability","risk_level"]]
    expl = expl.set_index("cluster_id")[["feature","ranking"]].merge(
        preds_idx, left_index=True, right_index=True, how="outer"
    ).reset_index().rename(columns={"feature":"risk_factor"})
    return expl

# -------------------------------------------------------------------
# Save predictions to table
# -------------------------------------------------------------------
# def save_predictions(session, df, session_id, model_name):
#     out_tbl = "CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.predictions"
#     now_ts = pd.Timestamp.now()
#     # Build SQL INSERT statements
#     for idx, row in df.iterrows():
#         prediction_binary = 0 if row["risk_level"] == "low" else 1
#         sql = f"""
#         INSERT INTO {out_tbl} (
#             CLUSTER_END, CLUSTER_ID, EMPI_STUDY_ID, MODEL_NAME, 
#             PREDICTION_BINARY, PREDICTION_DATETIME, PREDICTION_PROBABILITY, 
#             RISK_TIER, SESSION_ID, SUICIDE_ATTEMPT, VISIT_STUDY_ID
#         ) VALUES (
#             NULL,
#             '{row["cluster_id"]}',
#             '{row["EMPI_STUDY_ID"]}',
#             '{model_name}',
#             {prediction_binary},
#             '{now_ts}',
#             {row["SA_probability"]},
#             '{row["risk_level"]}',
#             '{session_id}',
#             NULL,
#             '{row["VISIT_STUDY_ID"]}'
#         )
#         """
#         session.sql(sql).collect()
         
def save_predictions(session, df, session_id, model_name):
    out_tbl = "CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.predictions"
    now_ts = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Build VALUES clauses in batches
    rows_data = []
    for idx, row in df.iterrows():
        prediction_binary = 0 if row["risk_level"] == "low" else 1
        rows_data.append(
            f"(NULL, '{row['cluster_id']}', '{row['EMPI_STUDY_ID']}', '{model_name}', "
            f"{prediction_binary}, '{now_ts}', {row['SA_probability']}, "
            f"'{row['risk_level']}', '{session_id}', NULL, '{row['VISIT_STUDY_ID']}')"
        )

    # Insert in batches of 1000 rows
    batch_size = 1000
    for i in range(0, len(rows_data), batch_size):
        batch = rows_data[i:i+batch_size]
        values_clause = ", ".join(batch)
        session.sql(f"""
            INSERT INTO {out_tbl} (
                CLUSTER_END, CLUSTER_ID, EMPI_STUDY_ID, MODEL_NAME,
                PREDICTION_BINARY, PREDICTION_DATETIME, PREDICTION_PROBABILITY,
                RISK_TIER, SESSION_ID, SUICIDE_ATTEMPT, VISIT_STUDY_ID
            ) VALUES {values_clause}
        """).collect()
  
# -------------------------------------------------------------------
# Save explanations to table
# -------------------------------------------------------------------
def save_explanations(session, df, session_id, model_name):
    if df.empty:
        return
    df = df.copy()
    df["SESSION_ID"] = session_id
    df["MODEL_NAME"] = model_name
    cols_to_drop = [c for c in ["cluster_id", "ranking"] if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    
    out_tbl = "CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.explanations"
    session.create_dataframe(df).write.mode("append").save_as_table(out_tbl)

# -------------------------------------------------------------------
# MAIN HANDLER — run BOTH MODELS (RF + LASSO)
# -------------------------------------------------------------------
def run_all_inference(session: Session, SESSION_ID: str):

    try:
        # Load preprocessed features
        data = load_preprocessed_data(session, SESSION_ID)
        data_dict = load_data_dictionary(session, SESSION_ID)
        old_order = load_training_order()

        # Prepare features
        cluster_ids, X, y, = None, None, None
        cluster_ids, X, y = prepare_features(data, data_dict, old_order)

        # Load both models
        rf_model = load_pkl("RF.pkl")
        lasso_model = load_pkl("lasso.pkl")

        # Load thresholds for each model
        rf_p95, rf_p99 = load_thresholds("RF")
        ls_p95, ls_p99 = load_thresholds("lasso")

        # --------------------------------------------------------
        #  RF inference
        # --------------------------------------------------------
        rf_preds = run_inference(rf_model, X, rf_p95, rf_p99)
        rf_preds = add_enc_info(session, SESSION_ID, rf_preds)
        rf_expl  = generate_explanations(lasso_model, X, old_order, rf_preds)

        
        debug_info = {
            "rf_expl_columns": list(rf_expl.columns),
            "rf_expl_dtypes": {c: str(rf_expl[c].dtype) for c in rf_expl.columns},
        }

        save_predictions(session, rf_preds, SESSION_ID, "RF")
        save_explanations(session, rf_expl, SESSION_ID, "RF")

        # --------------------------------------------------------
        #  LASSO inference
        # --------------------------------------------------------
        ls_preds = run_inference(lasso_model, X, ls_p95, ls_p99)
        ls_preds = add_enc_info(session, SESSION_ID, ls_preds)
        ls_expl  = generate_explanations(lasso_model, X, old_order, ls_preds)

        
        ls_debug_info = {
            "ls_expl_columns": list(ls_expl.columns),
            "ls_expl_dtypes": {c: str(ls_expl[c].dtype) for c in ls_expl.columns},
        }


        save_predictions(session, ls_preds, SESSION_ID, "lasso")
        save_explanations(session, ls_expl, SESSION_ID, "lasso")

        return {
            "session_id": SESSION_ID,
            "status": "SUCCESS",
            "message": "Inference complete for both RF and LASSO",
            "counts": {
                "rf_predictions": len(rf_preds),
                "rf_explanations": len(rf_expl),
                "lasso_predictions": len(ls_preds),
                "lasso_explanations": len(ls_expl)
            },
            "debug": {
                **debug_info,
                **ls_debug_info,
                # optional: what SP3 will add before write
                "explanations_write_additions": ["SESSION_ID", "MODEL_NAME"]
            }

        }

    except Exception as e:
        return {
            "session_id": SESSION_ID,
            "status": "ERROR",
            "message": str(e)
        }
$$;