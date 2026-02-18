# ============================================================
# File: aggregate_meds.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient medication history for inference
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================
if __name__ == '__main__':
    import pandas as pd
    pd.set_option('mode.chained_assignment', 'raise')
    from os.path import join
    from os import makedirs
    import argparse

    #CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_path', type=str)
    parser.add_argument('mapping_path', type=str)
    parser.add_argument('processed_data_dir', type=str)

    options = parser.parse_args()
    data_path = options.data_path
    mapping_path = options.mapping_path
    processed_data_dir = options.processed_data_dir

    # load mapping of medication ids to med concept from the previous round of experiments (model trained with data up to 2019)
    mapping = pd.read_pickle(mapping_path)
    
    ### hard-coded parameters
    data_path = '/cads/data_linden_deid2/All_Meds_2022_to_2024.csv'
    hx_visits_path = join(processed_data_dir, 'visits/hx_visits_per_cluster.pkl')
    visit_col = 'VISIT_STUDY_ID'  # MUST match the same used in visits/clusters_and_hx_visits.py
    med_col = 'MEDICATION_ID'
    out_dir = join(processed_data_dir, 'meds')  # save results here
    #make sure med col is the same as the one used when the mapping was created
    if not med_col in mapping.columns:
        raise Exception(f'med_col {med_col} does not match med id in mapping {mapping_path}')

    ### load data. We will only use binary indicators so I just need enc id and which meds
    ### were present
    meds = pd.read_csv(data_path, dtype=str)[[visit_col, med_col]].drop_duplicates()

    ### historical visits
    hx_visits = pd.read_pickle(hx_visits_path)

    ### join clusters with meds to get hx meds
    meds_index_hx = hx_visits[['cluster_id', visit_col+'_hx']].merge(
        meds.set_index(visit_col), left_on=visit_col+'_hx', right_index=True, how='inner'
    )
    
    # drop hx enc id and keep unique per index
    meds_index_hx = meds_index_hx[['cluster_id', med_col]].drop_duplicates()

    #only keep meds in mapping
    meds_index_hx = meds_index_hx[meds_index_hx[med_col].isin(mapping[med_col].unique())].copy()

    #merge meds with mappings
    meds_index_hx = meds_index_hx[[
        'cluster_id', med_col
    ]].drop_duplicates().merge(
        mapping.set_index(med_col), left_on=med_col, right_index=True, how='inner'
    )

    #drop duplicates, which may come from mapping multiple ndcs per MEDICATION_ID
    meds_index_hx = meds_index_hx.drop_duplicates()

    #pivot into columns
    meds_index_hx.loc[:, 'dummy'] = 1
    meds_pivot = pd.pivot_table(
        meds_index_hx, index='cluster_id', columns='model_feature', values='dummy', aggfunc='sum'
    )
    meds_pivot = (meds_pivot >= 1).astype(int)
    meds_pivot = meds_pivot.astype(pd.SparseDtype("int", 0))

    #save pivot meds
    print('saving')
    makedirs(out_dir, exist_ok=False)
    meds_pivot.to_pickle(join(out_dir, 'meds_hx_for_index_mapped_pivot.pkl'))