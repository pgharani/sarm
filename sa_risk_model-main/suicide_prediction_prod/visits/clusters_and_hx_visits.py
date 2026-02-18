# ============================================================
# File: clusters_and_hdx_visits.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      Pre-process visit information and cluster nearby visits
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

import pandas as pd
import numpy as np
from tqdm import tqdm
tqdm.pandas()
from os import makedirs
from os.path import join
import argparse

def main():
    ### parse args
    parser = argparse.ArgumentParser()
    parser.add_argument('visit_file_path', type=str)
    parser.add_argument('out_dir', type=str)
    options = parser.parse_args()
    visit_file_path = options.visit_file_path
    out_dir = options.out_dir

    ### Load visits table and ensure visit ids are unique
    #avoid hardcoding
    visit_col = 'VISIT_STUDY_ID'
    pat_col = 'EMPI_STUDY_ID'
    visit_loc_col = 'ADMIT_LOCATION'
    start_col = 'CONTACT_DATE_START'
    end_col = 'CONTACT_DATE_END'
    cluster_delta = 7  # N days max btw encs in cluster

    #read visit data
    visits = pd.read_csv(visit_file_path, dtype={visit_col: str, pat_col: str})
    visit_col = 'VISIT_STUDY_ID'
    pat_col = 'EMPI_STUDY_ID'
    
    #delete columns starting with 'Unnamed
    visits = visits.drop(visits.columns[visits.columns.str.startswith('Unnamed')], axis=1)
    visits = visits.drop_duplicates()

    #make sure that visit ids are unique, if not, delete patients with conflicting visits as those cannot be trivially explained
    if not visits[visit_col].is_unique:
        dup_pats = visits[visits[visit_col].duplicated()][pat_col].unique()
        print('Deleting visits with conflicting IDs. Original shape:', visits[[visit_col, pat_col]].nunique())
        visits = visits[~visits[pat_col].isin(dup_pats)].copy()
        print('Final shape:', visits[[visit_col, pat_col]].nunique(), '\n')
        if not visits[visit_col].is_unique:
            raise Exception(f'column {visit_col} in file {visit_file_path} must be a unique ID')
    
    #reclassify encounter types according to mapping provided by Amanda
    replace_types = {
        'CORE_EPIC_OFFICE_VISIT': 'outpatient',
        'HOSPITAL_BASED_CLINIC': 'outpatient',
        'HOSPITAL': 'inpatient',
        'EMERGENCY_DEPARTMENT_ONLY': 'emergency'
    }
    visits = visits.replace({visit_loc_col: replace_types})
    #make sure that all visit types are in e/i/o
    assert visits[visit_loc_col].isin(['inpatient', 'outpatient', 'emergency']).all()

    # convert types
    visits[start_col] = pd.to_datetime(visits[start_col])
    visits[end_col] = pd.to_datetime(visits[end_col])
    # assign same admit time as discharge time for those without discharge itme
    visits[end_col] = visits[end_col].combine_first(visits[start_col])

    ### create clusters with 7 day deltas. The timing of encounters in same day is murky,
    ### I will strip times and only consider dates
    for col in [start_col, end_col]:
        visits[col] = visits[col].dt.date

    ### alternative stragegy for visits containing others.. in this case,
    ### consider delta from latest previous dischare rather than just previous row
    #compute delta from previous
    visits = visits.sort_values([pat_col, start_col, end_col], ascending=True).reset_index(drop=True)
    visits['previous_discharge_max'] = visits.groupby(pat_col)[end_col].progress_apply(lambda x: x.cummax().shift(1)).droplevel(0)
    visits['within_cluster_max'] = visits.progress_apply(
        lambda x: np.nan if pd.isnull(x.previous_discharge_max) else 
        ((x.CONTACT_DATE_START - x.previous_discharge_max) / pd.to_timedelta(1, 'D')) <= cluster_delta,
        axis=1
    )
    #create a cluster identifier to group visits
    visits['cluster_id'] = visits.groupby(pat_col).within_cluster_max.progress_apply(lambda x: (x != True).cumsum()).droplevel(0)
    visits['cluster_id'] = visits[pat_col] + '__cluster__' + visits.cluster_id.astype(str)

    #select cluster representatives (last in cluster)
    cluster_reps = visits.sort_values(
        [pat_col, 'cluster_id', end_col], ascending=True
    ).drop_duplicates(subset='cluster_id', keep='last')
    
    #add useful info to clusters
    cluster_starts = visits.groupby('cluster_id').CONTACT_DATE_START.min()
    cluster_starts.name = 'cluster_start'
    cluster_ends = visits.groupby('cluster_id').CONTACT_DATE_END.max()
    cluster_ends.name = 'cluster_end'
    clusters = cluster_reps[[pat_col, visit_col, 'cluster_id', start_col, end_col]] \
               .merge(cluster_starts, left_on='cluster_id', right_index=True, how='left') \
               .merge(cluster_ends, left_on='cluster_id', right_index=True, how='left')
    assert (clusters.cluster_end == clusters[end_col]).all()

    #join clusters with historical encounters for the same patient
    hx_visits = clusters.merge(
        visits.set_index(pat_col)[[visit_col, start_col, end_col]],
        left_on=pat_col, right_index=True, how='left'
    )
    #keep only those within 730 days. rename first to prevent confusion
    hx_visits.columns = hx_visits.columns.str.replace('_x$', '_idx', regex=True).str.replace('_y$', '_hx', regex=True)
    hx_visits['delta_days'] = (hx_visits.cluster_end - hx_visits[start_col+'_hx']) / pd.to_timedelta(1, 'D')
    #We want every index visit to be part of its own history (be included for prediction)
    #Below I have a condition other than days, and it's that visit id index = historical. You would think that this is 
    #tautologically true, but there is a small subset of encounters that have discharge < admit. For those,
    #looking at delta between dicharge to admit means that they're in their own past rather than future/present
    hx_visits = hx_visits[((hx_visits.delta_days >= 0) & (hx_visits.delta_days <= 730)) |
                          (hx_visits[visit_col+'_idx'] == hx_visits[visit_col+'_hx'])].copy()

    ### save outputs
    makedirs(out_dir, exist_ok=True)
    visits.to_pickle(join(out_dir, 'all_visits_with_cluster_ids.pkl'))
    hx_visits.to_pickle(join(out_dir, 'hx_visits_per_cluster.pkl'))

if __name__ == '__main__':
    main()