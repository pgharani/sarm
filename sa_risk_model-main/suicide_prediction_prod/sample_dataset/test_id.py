import pandas as pd

visits = pd.read_csv("/cads/suicide_prediction_prod/sample_dataset/All_Visits_2022_to_2024.csv")
meds   = pd.read_csv("/cads/suicide_prediction_prod/sample_dataset/All_Meds_2022_to_2024.csv")

# Normalize ID types to string (lossless) to compare
for df in (visits, meds):
    for col in ["VISIT_STUDY_ID", "EMPI_STUDY_ID"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

# How many overlaps?
print("VISIT_STUDY_ID overlap:",
      len(set(meds["VISIT_STUDY_ID"]).intersection(set(visits["VISIT_STUDY_ID"]))))

print("EMPI_STUDY_ID  overlap:",
      len(set(meds["EMPI_STUDY_ID"]).intersection(set(visits["EMPI_STUDY_ID"]))))
