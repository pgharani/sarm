# ============================================================
# File: aggregate_prev_SAs.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient history of SA behavior for inference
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
    parser.add_argument('processed_data_dir', type=str)

    options = parser.parse_args()
    processed_data_dir = options.processed_data_dir

    ### load data
    data_path = join(processed_data_dir, 'sa_labels/sa_flags.pkl')
    hx_visits_path = join(processed_data_dir, 'visits/hx_visits_per_cluster.pkl')
    visit_col = 'VISIT_STUDY_ID'
    out_dir = join(processed_data_dir, 'sa_labels')
    flags = pd.read_pickle(data_path)

    ### merge with hx visits
    assert flags.index.is_unique
    hx_visits = pd.read_pickle(hx_visits_path)

    flags = hx_visits[['cluster_id', visit_col+'_hx']].merge(
        flags, how='left', left_on=visit_col+'_hx', right_index=True
    ).fillna(False)

    #check any per index enc
    sa_hx = pd.DataFrame(flags.groupby('cluster_id').final_sa_flag.any())
    sa_hx.columns = ['sa_hx_2years']

    #convert to binary int vals
    sa_hx = (sa_hx > 0).astype(pd.SparseDtype("int", 0))

    #save to disk
    makedirs(out_dir, exist_ok=True)
    sa_hx.to_pickle(join(out_dir, 'sa_hx_for_index_pivot.pkl'))