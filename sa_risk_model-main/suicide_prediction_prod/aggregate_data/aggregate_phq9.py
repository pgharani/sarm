# ============================================================
# File: aggregate_phq9.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient PHQ9 history for inference
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================
if __name__ == '__main__':
    import pandas as pd
    pd.set_option('mode.chained_assignment', 'raise')
    from tqdm import tqdm
    from os import makedirs
    tqdm.pandas()
    from os.path import join
    import argparse

    #CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_path', type=str)
    parser.add_argument('processed_data_dir', type=str)

    options = parser.parse_args()
    data_path = options.data_path
    processed_data_dir = options.processed_data_dir

    ### load data
    visit_col = 'VISIT_STUDY_ID'
    pat_col = 'EMPI_STUDY_ID'
    hx_visits_path = join(processed_data_dir, 'visits/hx_visits_per_cluster.pkl')
    out_dir = join(processed_data_dir, 'phq9')  # save results here

    phq9 = pd.read_csv(data_path, dtype={visit_col: str})
    phq9 = phq9.drop(phq9.columns[phq9.columns.str.startswith('Unnamed')], axis=1)
    phq9.columns = phq9.columns.str.replace('^PHQ_Q', 'Q_', regex=True)

    ### aggregate phq results to have unique visits
    phq9 = phq9.groupby(visit_col).max()
    #get score
    phq9['phq9_total_score'] = phq9.sum(axis=1)
    #delete rows that are all null
    phq9 = phq9.dropna(how='all', axis=0)

    ### load historical visits and merge on hxvisit id
    hx_visits = pd.read_pickle(hx_visits_path)
    phq9 = hx_visits[['cluster_id', visit_col+'_hx']].merge(
        phq9, how='inner', left_on=visit_col+'_hx', right_index=True
    )

    #group and pick max/last
    del phq9[visit_col+'_hx']
    phq9 = phq9.groupby('cluster_id', as_index=True).agg(['last', 'max'])
    colnames = phq9.columns.to_frame()
    colnames = colnames[0] + '__' + colnames[1]
    phq9.columns = colnames.values

    #save to disk
    
    makedirs(out_dir, exist_ok=False)
    phq9.to_pickle(join(out_dir, 'phq9_hx_for_index_mapped_pivot.pkl'))
    phq9.to_csv(join(out_dir, 'phq9_hx_for_index_mapped_pivot.csv'), index=True)