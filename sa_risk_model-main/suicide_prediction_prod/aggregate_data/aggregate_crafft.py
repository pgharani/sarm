# ============================================================
# File: aggregate_crafft.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient CRAFFT history for inference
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
    out_dir = join(processed_data_dir, 'crafft')  # save results here

    form_df = pd.read_csv(data_path, dtype={visit_col: str})
    form_df = form_df.drop(form_df.columns[form_df.columns.str.startswith('Unnamed')], axis=1)
    
    #remove rows were all qs are missing
    form_df = form_df[form_df.drop(visit_col, axis=1).notnull().any(axis=1)].copy()

    ### aggregate form results to have unique visits
    form_df = form_df.groupby(visit_col).max()
    #get score
    form_df['crafft_total_score'] = form_df.sum(axis=1)
    #delete rows that are all null
    form_df = form_df.dropna(how='all', axis=0)

    ### load historical visits and merge on hxvisit id
    hx_visits = pd.read_pickle(hx_visits_path)
    form_df = hx_visits[['cluster_id', visit_col+'_hx']].merge(
        form_df, how='inner', left_on=visit_col+'_hx', right_index=True
    )

    #group and pick max/last
    del form_df[visit_col+'_hx']
    form_df = form_df.groupby('cluster_id', as_index=True).agg(['last', 'max'])
    colnames = form_df.columns.to_frame()
    colnames = colnames[0] + '__' + colnames[1]
    form_df.columns = colnames.values

    #save to disk
    makedirs(out_dir, exist_ok=True)
    form_df.to_pickle(join(out_dir, 'form_hx_for_index_mapped_pivot.pkl'))
    form_df.to_csv(join(out_dir, 'form_hx_for_index_mapped_pivot.csv'), index=True)