# ============================================================
# File: extract_labels.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      identify SA labels
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

def extract_sa_codes(dx_df, dx_column, new_col, gold_standard):
    df = dx_df.copy()
    #create regex from list of gold standard codes
    pattern = r'|'.join('^' + gold_standard.pattern.apply(
        lambda x: x.replace('.', '\.').replace('_', '.')
    ).apply(
        lambda x: x + '$' if not x.endswith('%') else x[:-1])
    )
    #extract codes that match regex
    df.loc[:, new_col] = df[dx_column].str.strip().str.contains(pattern, regex=True)
    df = df[df[new_col].notnull()].copy()
    return df

if __name__ == '__main__':
    import pandas as pd
    from os import makedirs
    from os.path import join
    import argparse

    #parse CLIs
    parser = argparse.ArgumentParser()
    parser.add_argument('diagnosis_path', type=str)
    parser.add_argument('gold_standard_path', type=str)
    parser.add_argument('out_dir', type=str)
    options = parser.parse_args()
    
    #example args:
    diagnosis_path = options.diagnosis_path
    gold_standard_path = options.gold_standard_path
    out_dir = options.out_dir

    visit_col = 'VISIT_STUDY_ID'
    pat_col = 'EMPI_STUDY_ID'
    dx_col = 'DIAGNOSIS_CODE'

    # read visit data
    dx = pd.read_csv(diagnosis_path, dtype={visit_col: str})
    dx = dx.drop(dx.columns[dx.columns.str.startswith('Unnamed:')], axis=1)
    dx = dx[dx.DIAGNOSIS_CODE.notnull()].copy()
    assert dx.ICD_TYPE.notnull().all()

    #load gold std dx (fixed path to folder from original model training)
    gs = pd.read_csv(gold_standard_path)

    # extract suicide codes
    dx_with_sa = extract_sa_codes(dx, dx_col, 'revised_DX_SUICIDE_ATTEMPT_FLAG', gs)
    #check difference with flags provided
    delta = dx_with_sa[dx_with_sa.DX_SUICIDE_ATTEMPT_FLAG != dx_with_sa.revised_DX_SUICIDE_ATTEMPT_FLAG].copy()

    # filter-out non-index ICD10 codes
    dx_with_sa.loc[:, 'non_index_icd10_SA'] = dx_with_sa.revised_DX_SUICIDE_ATTEMPT_FLAG & \
                                              dx_with_sa[dx_col].str.strip().str.contains('S$|D$')
    #get final flag
    dx_with_sa.loc[:, 'final_sa_flag'] = dx_with_sa.revised_DX_SUICIDE_ATTEMPT_FLAG & (~dx_with_sa.non_index_icd10_SA)

    #aggregate per encounter
    sa_flags = dx_with_sa.groupby(visit_col).revised_DX_SUICIDE_ATTEMPT_FLAG.any()
    sa_flags_no_sequelae = dx_with_sa.groupby(visit_col).final_sa_flag.any()
    sa_flags_provided = dx_with_sa.groupby(visit_col).DX_SUICIDE_ATTEMPT_FLAG.any()

    #merge flags and save
    sa_flags = pd.concat([sa_flags_provided, sa_flags, sa_flags_no_sequelae], axis=1, ignore_index=False, sort=True)
    # save to disk
    makedirs(out_dir, exist_ok=False)
    sa_flags.to_pickle(join(out_dir, 'sa_flags.pkl'))
    sa_flags.to_csv(join(out_dir, 'sa_flags.csv'), index=True)