#!/usr/bin/env bash
set -e

# ============================================================
# File: get_model_probs.sh
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      End-to-end client code for data preparation and inference
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

#python interpreter. Use command below to identify path in your venv. Package dependency information
#is listed in client_code_src/pip_env.txt
# python_path="$(command -v python3 || command -v python)"
python_path=/cads/miniconda3/automlv2/bin/python3  # this is the conda env that has the correct dependencies

#use the directory of this script as root for relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

#overall_dir where everything will be saved
#out_dir_root="/cads/victor/prospective_dec_2025_prod/processed_data_relative"
out_dir_root="/cads/pg/prospective_dec_2025_prod_test/processed_data_relative"
#data directory where all the data files are saved (meds, demog, etc)
#raw_data_dir="/cads/data_linden_deid2"
raw_data_dir="/cads/pg/sample_data"

#step 1: pre-process visit information and cluster visits
step1="$SCRIPT_DIR/../visits/clusters_and_hx_visits.py"
visit_file_path="$raw_data_dir"/All_Visits_2022_to_2024.csv
out_dir="$out_dir_root"/visits
$python_path $step1 $visit_file_path $out_dir

#step 2: Identify SA diagnoses
step2="$SCRIPT_DIR/../labels/extract_labels.py"
diagnosis_path="$raw_data_dir"/All_Diagnosis_2022_to_2024.csv
gold_standard_path=$SCRIPT_DIR/../labels/SA_gold_standard_definition.csv
out_dir="$out_dir_root"/sa_labels
$python_path $step2 $diagnosis_path $gold_standard_path $out_dir

#step 3: Derive SA labels at the cluster label rather than each individual encounter
step3="$SCRIPT_DIR/../labels/label_clusters.py"
$python_path $step3 $out_dir_root

#step 4: aggregate diagnosis hx
step4=$SCRIPT_DIR/../aggregate_data/aggregate_dx.py
data_path="$raw_data_dir"/All_Diagnosis_2022_to_2024.csv
out_dir="$out_dir_root"/dx  # save results here
processed_data_dir=$out_dir_root
dx_mapping_path=$SCRIPT_DIR/../dx/mapping_from_icd9.pkl
model_features_path=$SCRIPT_DIR/../trained_model/merged_data_dict.csv
$python_path $step4 $data_path $out_dir $processed_data_dir $dx_mapping_path $model_features_path

# step 5: aggregate dxvar hx (dsm categories)
step5="$SCRIPT_DIR/../aggregate_data/aggregate_dx_vars.py"
data_path="$raw_data_dir"/Dx_Variables_2022_to_2024.csv
processed_data_dir=$out_dir_root
$python_path $step5 $data_path $processed_data_dir

#step 6: aggregate med hx
step6=$SCRIPT_DIR/../aggregate_data/aggregate_meds.py
data_path="$raw_data_dir"/All_Meds_2022_to_2024.csv
mapping_path=$SCRIPT_DIR/../meds/final_meds_map.pkl
processed_data_dir=$out_dir_root
$python_path $step6 $data_path $mapping_path $processed_data_dir

#step 7: aggregate demographics
step7=$SCRIPT_DIR/../aggregate_data/process_demog.py
data_path="$raw_data_dir"/All_Demo_2022_to_2024.csv
processed_data_dir=$out_dir_root
$python_path $step7 $data_path $processed_data_dir

#step 8: aggregate phq9
step8=$SCRIPT_DIR/../aggregate_data/aggregate_phq9.py
data_path="$raw_data_dir"/PHQ9_2022_to_2024.csv
processed_data_dir=$out_dir_root
$python_path $step8 $data_path $processed_data_dir

#step 9: aggregate crafft
step9=$SCRIPT_DIR/../aggregate_data/aggregate_crafft.py
data_path="$raw_data_dir"/CRAFT_2022_to_2024.csv
processed_data_dir=$out_dir_root
$python_path $step9 $data_path $processed_data_dir

#step 10: aggregate GAD7
step10=$SCRIPT_DIR/../aggregate_data/aggregate_gad7.py
data_path="$raw_data_dir"/GAD7_2022_to_2024.csv
processed_data_dir=$out_dir_root
$python_path $step10 $data_path $processed_data_dir

#step 11: aggregate s2bi
step11=$SCRIPT_DIR/../aggregate_data/aggregate_s2bi.py
data_path="$raw_data_dir"/S2BI_2022_to_2024.csv
processed_data_dir=$out_dir_root
$python_path $step11 $data_path $processed_data_dir

#step 12: aggregate hx of SA behavior
step12=$SCRIPT_DIR/../aggregate_data/aggregate_prev_SAs.py
processed_data_dir=$out_dir_root
$python_path $step12 $processed_data_dir

#step 13: Aggregate all data sources into a single dataset
step13=$SCRIPT_DIR/../aggregate_data/aggregate_all.py
processed_data_dir=$out_dir_root
#the timestamps below delimit the set of encounter for which model predictions will be
#computed. THIS IS OPTIONAL, so if this is not the intended use case, please remove from call
include_date_start=2022-01-01  # if time delimitation is not needed, this is optional
include_date_end=2023-12-31  # if time delimitation is not needed, this is optional
$python_path $step13 $processed_data_dir --include_date_start=$include_date_start --include_date_end=$include_date_end

### If you want to run inference on LASSO model, uncomment lines 101-107
# #step 14A: run inference for new data on pre-trained model -- LASSO model
# step14=$SCRIPT_DIR/../inference/inference_and_explanation.py
# processed_data_dir=$out_dir_root
# clf_name=lasso # which model to run
# out_dir="$out_dir_root"/"$clf_name"_probs_and_explanations
# models_dir=$SCRIPT_DIR/../trained_model
# $python_path $step14 $processed_data_dir $out_dir $models_dir $clf_name

#step 14B: run inference for new data on pre-trained model -- RF model
step14=$SCRIPT_DIR/../inference/inference_and_explanation.py
processed_data_dir=$out_dir_root
clf_name=RF # which model to run
out_dir="$out_dir_root"/"$clf_name"_probs_and_explanations
models_dir=$SCRIPT_DIR/../trained_model
$python_path $step14 $processed_data_dir $out_dir $models_dir $clf_name
