# ============================================================
# File: aggregate_all.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient clinical history for inference
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

if __name__ == '__main__':
    import sys
    sys.path.append('..')
    import pandas as pd
    pd.set_option('mode.chained_assignment', 'raise')
    import numpy as np
    from os import makedirs
    from os.path import join
    import argparse

    #CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('processed_data_dir', type=str)
    parser.add_argument('--include_date_start', type=pd.Timestamp, default=None)
    parser.add_argument('--include_date_end', type=pd.Timestamp, default=None)
    options = parser.parse_args()
    processed_data_dir = options.processed_data_dir

    ### ID names
    pat_col = 'EMPI_STUDY_ID'
    enc_col = 'VISIT_STUDY_ID'

    ### keep track of variable types
    binary_vars, continuos_vars, discrete_vars,  categorical_vars, cat_ref_groups = [], [], [], [], []

    ### load encounter information
    hx_visits = pd.read_pickle(join(processed_data_dir, 'visits/hx_visits_per_cluster.pkl'))
    #the cohort for which we'll get probs is will be delimited by args include_date_start and include_date_end
    cohort = hx_visits[[pat_col, enc_col + '_idx', 'cluster_id', 'cluster_start', 'cluster_end']].drop_duplicates()
    if options.include_date_start is not None:
        assert isinstance(options.include_date_start, pd.Timestamp)
        cohort = cohort[cohort.cluster_end >= options.include_date_start.date()].copy()
    if options.include_date_end is not None:
        cohort = cohort[cohort.cluster_end <= options.include_date_end.date()].copy()

    #add SA labels to cohort
    sa_flags = pd.read_pickle(join(processed_data_dir, 'sa_labels/future_sa_flags_per_cluster.pkl'))
    sas = sa_flags[sa_flags.suicide_attempt & (sa_flags.delta_days <= 365)].cluster_id_idx.unique()
    cohort['suicide_attempt'] = cohort.cluster_id.isin(sas)
    unique_visits = pd.read_pickle(join(processed_data_dir, 'visits/all_visits_with_cluster_ids.pkl'))
    assert cohort.cluster_id.isin(hx_visits.cluster_id.values).all()
    hx_visits = hx_visits[hx_visits.cluster_id.isin(cohort.cluster_id.values)].copy()

    # compute hutil stats
    #first get patient class info
    hutil = hx_visits[['cluster_id', enc_col + '_hx']].merge(
        unique_visits.set_index(enc_col).ADMIT_LOCATION,
        left_on=enc_col + '_hx', right_index=True, how='left'
    ).rename(columns={'ADMIT_LOCATION': 'PATIENT_CLASS'})
    assert hutil.PATIENT_CLASS.notnull().all()
    assert hutil.shape[0] == hutil.drop_duplicates(subset=['cluster_id', enc_col + '_hx']).shape[0]
    #compute counts
    hutil = hutil.groupby('cluster_id').PATIENT_CLASS.value_counts().reset_index()
    hutil = pd.pivot_table(hutil, index='cluster_id', columns='PATIENT_CLASS', values='count', aggfunc='sum')
    hutil = hutil.fillna(0)
    hutil.columns = 'hutil__n_prev_' + hutil.columns

    discrete_vars += hutil.columns.tolist()
    # assert hutil.sum(axis=1).min() > 0
    ###################################################
    ############### PEDRAM GHARANI ####################
    clusters_with_no_hx = hutil[hutil.sum(axis=1) == 0] 
    if len(clusters_with_no_hx) > 0:     
        print(f"WARNING: {len(clusters_with_no_hx)} clusters have no historical visits")         
        print(f"  These clusters will have all hutil features = 0") 
    else:     
        print(f"All {len(hutil)} clusters have at least one historical visit")
    ####################################################
    ####################################################
    print('hutil ready')

    #load demographics
    demog = pd.read_pickle(join(processed_data_dir, 'demog/demographics.pkl'))
    assert demog.index.is_unique
    #make sex binary
    demog.loc[:, 'SEX_FEMALE'] = demog.SEX == 'F'
    del demog['SEX']
    #rename columns
    demog.columns = 'demog__' + demog.columns

    #identify list of index encounters to keep
    assert cohort.cluster_id.isin(demog.index).all()
    #delete those with missing race/age
    demog = demog[demog.demog__RACE.notnull()].copy()
    keep_index_ids = demog[demog.index.isin(cohort.cluster_id)].index.copy()
    assert keep_index_ids.is_unique
    demog = demog.loc[keep_index_ids].copy()

    #make sure that all index encs have a label
    sa_flags = sa_flags[['cluster_id_idx', 'suicide_attempt']]. \
        drop_duplicates(). \
        rename(columns={'cluster_id_idx': 'cluster_id'}). \
        set_index('cluster_id').suicide_attempt.copy()
    sa_flags = cohort.set_index('cluster_id').suicide_attempt.copy()
    assert keep_index_ids.isin(sa_flags.index).all()
    assert sa_flags.index.is_unique
    sa_flags = sa_flags.loc[keep_index_ids].copy()

    # now that we have the target ids, reindex hutil AND demog
    assert keep_index_ids.isin(hutil.index).all()
    hutil = hutil.reindex(keep_index_ids, axis=0)
    assert hutil.notnull().all().all()
    demog = demog.reindex(keep_index_ids, axis=0)

    #now we can record demog var types
    discrete_vars += ['demog__age_years']
    categorical_vars += ['demog__RACE', 'demog__INSURANCE']
    cat_ref_groups += ['WHITE', 'Commercial']
    binary_vars += ['demog__SEX_FEMALE']
    continuos_vars += ['demog__ADI_max', 'demog__ADI_last']

    assert len(categorical_vars) == len(cat_ref_groups)

    # load SA hx flags
    sahx = pd.read_pickle(join(processed_data_dir, 'sa_labels/sa_hx_for_index_pivot.pkl'))
    sahx = sahx.reindex(keep_index_ids, axis=0)
    assert sahx.sa_hx_2years.notnull().all()
    sahx.columns = 'sahixtory__' + sahx.columns
    binary_vars += sahx.columns.tolist()

    ### load meds
    meds = pd.read_pickle(join(processed_data_dir, 'meds/meds_hx_for_index_mapped_pivot.pkl'))
    meds = meds.reindex(keep_index_ids, axis=0, fill_value=0)
    assert not meds.empty
    print(meds.shape)
    print('meds ready')
    meds.columns = 'meds__' + meds.columns
    binary_vars += meds.columns.tolist()

    #load dx
    dx = pd.read_pickle(join(processed_data_dir, 'dx/dx_hx_for_index_mapped_pivot.pkl'))
    dx = dx.reindex(keep_index_ids, axis=0, fill_value=0)
    assert not dx.empty
    print('dx ready')
    dx.columns = 'dx__' + dx.columns
    binary_vars += dx.columns.tolist()

    ### load phq9 data
    phq9 = pd.read_pickle(join(processed_data_dir, 'phq9/phq9_hx_for_index_mapped_pivot.pkl'))
    #reformat to categories
    for col in phq9.columns[phq9.columns.str.startswith('Q_')]:
        phq9[col] = phq9[col].replace([0, 1, 2, 3], ['NotAtAll', 'SeveralDays', 'MoreThanHalfDays', 'NearlyEveryDay'])
    phq9 = phq9.reindex(keep_index_ids, axis=0)
    phq9 = phq9.fillna({var: 'missing' for var in phq9.columns[phq9.columns.str.startswith('Q_')]})
    assert not phq9.empty
    phq9.columns = 'phq9__' + phq9.columns
    categorical_vars += phq9.columns[phq9.columns.str.contains('phq9__Q_')].tolist()
    cat_ref_groups += ['NotAtAll'] * (len(phq9.columns) - 2)
    discrete_vars += ['phq9__phq9_total_score__last', 'phq9__phq9_total_score__max']

    assert len(categorical_vars) == len(cat_ref_groups)

    gad7 = pd.read_pickle(join(processed_data_dir, 'gad7/form_hx_for_index_mapped_pivot.pkl'))
    #reformat to categories
    for col in gad7.columns[gad7.columns.str.contains('_Q')]:
        gad7[col] = gad7[col].replace([0, 1, 2, 3], ['NotAtAll', 'SeveralDays', 'MoreThanHalfDays', 'NearlyEveryDay'])
    gad7 = gad7.reindex(keep_index_ids, axis=0)
    gad7 = gad7.fillna({var: 'missing' for var in gad7.columns[gad7.columns.str.startswith('GAD7_')]})
    assert not gad7.empty
    gad7.columns = 'gad7__' + gad7.columns
    categorical_vars += gad7.columns[gad7.columns.str.contains('GAD7_Q')].tolist()
    cat_ref_groups += ['NotAtAll'] * (len(gad7.columns) - 2)
    discrete_vars += ['gad7__gad7_total_score__last', 'gad7__gad7_total_score__max']

    assert len(categorical_vars) == len(cat_ref_groups)

    s2bi = pd.read_pickle(join(processed_data_dir, 's2bi/form_hx_for_index_mapped_pivot.pkl'))
    #reformat to categories
    for col in s2bi.columns[s2bi.columns.str.contains('_Q')]:
        s2bi[col] = s2bi[col].replace([0, 1, 2, 3], ['NotAtAll', 'SeveralDays', 'MoreThanHalfDays', 'NearlyEveryDay'])
    s2bi = s2bi.reindex(keep_index_ids, axis=0)
    s2bi = s2bi.fillna({var: 'missing' for var in s2bi.columns[s2bi.columns.str.startswith('S2BI_Q')]})
    assert not s2bi.empty
    s2bi.columns = 's2bi__' + s2bi.columns
    categorical_vars += s2bi.columns[s2bi.columns.str.contains('S2BI_Q')].tolist()
    cat_ref_groups += ['NotAtAll'] * (len(s2bi.columns) - 2)
    discrete_vars += ['s2bi__s2bi_total_score__last', 's2bi__s2bi_total_score__max']

    assert len(categorical_vars) == len(cat_ref_groups)

    crafft = pd.read_pickle(join(processed_data_dir, 'crafft/form_hx_for_index_mapped_pivot.pkl'))
    #reformat to categories
    for col in crafft.columns[crafft.columns.str.contains('_Q')]:
        crafft[col] = crafft[col].replace([0, 1, 2, 3], ['NotAtAll', 'SeveralDays', 'MoreThanHalfDays', 'NearlyEveryDay'])
    crafft = crafft.reindex(keep_index_ids, axis=0)
    crafft = crafft.fillna({var: 'missing' for var in crafft.columns[crafft.columns.str.startswith('CRAFFT_Q')]})
    assert not crafft.empty
    crafft.columns = 'crafft__' + crafft.columns
    categorical_vars += crafft.columns[crafft.columns.str.contains('CRAFFT_Q')].tolist()
    cat_ref_groups += ['NotAtAll'] * (len(crafft.columns) - 2)
    discrete_vars += ['crafft__crafft_total_score__last', 'crafft__crafft_total_score__max']

    assert len(categorical_vars) == len(cat_ref_groups)

    ### load dx variables
    dxvars = pd.read_pickle(join(processed_data_dir, 'dxvars/dx_hx_for_index_mapped_pivot.pkl'))
    dxvars = dxvars.reindex(keep_index_ids, axis=0, fill_value=0)
    assert not dxvars.empty
    assert not dxvars.empty
    dxvars.columns = 'dxvars__' + dxvars.columns
    binary_vars += dxvars.columns.tolist()

    ### merge all data
    merged_data = pd.concat([demog, meds, dx, dxvars, hutil, sahx, phq9, s2bi, gad7, crafft], axis=1, ignore_index=False, sort=True)
    merged_data.index.name = 'cluster_id'

    #add class label
    merged_data = merged_data.merge(sa_flags, left_index=True, right_index=True, how='left')
    assert merged_data.suicide_attempt.notnull().all()

    #add patient ID for grouping
    merged_data = merged_data.merge(
        cohort.set_index('cluster_id').EMPI_STUDY_ID, left_index=True,
        right_index=True, how='left'
    )
    assert merged_data.index.is_unique
    assert merged_data.EMPI_STUDY_ID.notnull().all()

    #create data dictionary
    binary_val_counts = merged_data[binary_vars].nunique()
    print(merged_data[binary_vars].nunique().sort_values(ascending=False))
    # assert (binary_val_counts == 2).all()
    try:
        assert len(categorical_vars) == len(cat_ref_groups)
    except:
        print(len(categorical_vars), len(cat_ref_groups))
    assert len(categorical_vars) == len(cat_ref_groups)
    data_dict = pd.concat([
        pd.DataFrame({'feature': categorical_vars, 'dtype': 'categorical', 'ref_group': cat_ref_groups})[[
            'feature', 'dtype', 'ref_group'
        ]],
        pd.DataFrame({'feature': binary_vars, 'dtype': 'binary', 'ref_group': np.nan})[[
            'feature', 'dtype', 'ref_group'
        ]],
        pd.DataFrame({'feature': continuos_vars, 'dtype': 'continuous', 'ref_group': np.nan})[[
            'feature', 'dtype', 'ref_group'
        ]],
        pd.DataFrame({'feature': discrete_vars, 'dtype': 'discrete', 'ref_group': np.nan})[[
            'feature', 'dtype', 'ref_group'
        ]]
    ], axis=0, ignore_index=True, sort=False)

    #save to disk
    out_dir = join(processed_data_dir, 'merged')
    makedirs(out_dir, exist_ok=False)
    data_dict.to_csv(join(out_dir, 'merged_data_dict.csv'), index=False)
    data_dict.to_pickle(join(out_dir, 'merged_data_dict.pkl'))
    merged_data.reset_index(drop=False).to_pickle(join(out_dir, 'merged_data.pkl'))
