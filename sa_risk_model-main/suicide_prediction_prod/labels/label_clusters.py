# ============================================================
# File: label_clusters.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      flags visit clusters with SA status
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

import pandas as pd
from os.path import join
from os import makedirs
import argparse

def main():
    #CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('processed_data_dir', type=str)
    options = parser.parse_args()
    
    #path where processed data is being saved as part of this series of scripts
    processed_data_dir=options.processed_data_dir

    #load SA dx that were extracted in previous version
    sa_flags = pd.read_pickle(processed_data_dir+'/sa_labels/sa_flags.pkl')

    #The relevant SA status per study id is 'final_sa_flag' in the df above.
    #there are two others that I kept for debug purposes and include those
    #flagged by upmc team and those that match the gold standard but may
    #or may not be new (not S/D SAs)

    #load every visit with their parent cluster info
    visits = pd.read_pickle(processed_data_dir+'/visits/all_visits_with_cluster_ids.pkl')
    visits = visits.merge(sa_flags.final_sa_flag, left_on='VISIT_STUDY_ID', right_index=True, how='left')

    #get a single flag  per cluster (whether cluster itself contains a SA)
    cluster_flags = visits.groupby('cluster_id').final_sa_flag.any()

    #check labels of clusters from patients that have encounters with wrong timestamps (admit > dishcarge)
    check_pats = visits[visits.CONTACT_DATE_START > visits.CONTACT_DATE_END].EMPI_STUDY_ID.unique()
    check_clusters = visits[visits.EMPI_STUDY_ID.isin(check_pats)].cluster_id.unique()
    #if all are controls it's better to drop them then
    if cluster_flags.loc[check_clusters].any():
        print('found patients with encounters where end date < start date')
        print(visits[visits.CONTACT_DATE_START > visits.CONTACT_DATE_END].nunique())

    #Load cluster information
    hx_visits = pd.read_pickle(processed_data_dir+'/visits/hx_visits_per_cluster.pkl')

    #get clusters within 365 days in the future for classification labels
    future_sa_labels = hx_visits[['EMPI_STUDY_ID', 'cluster_id', 'cluster_start', 'cluster_end']].drop_duplicates()
    assert future_sa_labels.cluster_id.is_unique
    future_sa_labels = future_sa_labels.merge(
        future_sa_labels.set_index('EMPI_STUDY_ID'), left_on='EMPI_STUDY_ID', right_index=True, how='left'
    )
    #keep only those with different cluster ids and in the future
    future_sa_labels = future_sa_labels[future_sa_labels.cluster_start_y > future_sa_labels.cluster_end_x].copy()
    #get delta in days
    future_sa_labels['delta_days'] = (future_sa_labels.cluster_start_y - future_sa_labels.cluster_end_x) / pd.to_timedelta(1, 'D')

    #add future SA status to every future cluster. Then classification label will depend on time to SA (delta_days)
    cluster_flags.name = 'suicide_attempt'
    future_sa_labels.columns = future_sa_labels.columns.str.replace('_x$', '_idx', regex=True).str.replace('_y$', '_future', regex=True)
    future_sa_labels = future_sa_labels.merge(cluster_flags, left_on='cluster_id_future', right_index=True, how='left')

    #save data
    out_dir = processed_data_dir+'/sa_labels'
    makedirs(out_dir, exist_ok=True)
    cluster_flags.to_pickle(join(out_dir, 'present_sa_flags_per_cluster.pkl'))
    future_sa_labels.to_pickle(join(out_dir, 'future_sa_flags_per_cluster.pkl'))


if __name__ == '__main__':
    main()