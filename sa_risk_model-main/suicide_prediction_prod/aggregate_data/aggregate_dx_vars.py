# ============================================================
# File: aggregate_dx_vars.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient DXVAR (DSM-groups) history for inference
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

    ### CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_path')
    parser.add_argument('processed_data_dir', type=str)
    options = parser.parse_args()

    data_path = options.data_path
    hx_visits_path = join(options.processed_data_dir, 'visits', 'hx_visits_per_cluster.pkl')
    out_dir = join(options.processed_data_dir, 'dxvars')

    ### load data and hard-coded values
    visit_col = 'VISIT_STUDY_ID'
    pat_col = 'EMPI_STUDY_ID'

    dxvars = pd.read_csv(data_path, dtype={visit_col: str})
    dxvars = dxvars.drop(dxvars.columns[dxvars.columns.str.startswith('Unnamed')], axis=1)

    ### merge with hx visits
    assert dxvars[visit_col].is_unique
    assert dxvars[visit_col].notnull().all()
    hx_visits = pd.read_pickle(hx_visits_path)

    dxvars = hx_visits[['cluster_id', visit_col+'_hx']].merge(
        dxvars.set_index(visit_col), how='inner', left_on=visit_col+'_hx', right_index=True
    )

    #remove vars not dxvars
    remove_cols = [visit_col+'_hx', pat_col]
    dxvars = dxvars.reindex(dxvars.columns[~dxvars.columns.isin(remove_cols)], axis=1)

    #aggregate total by cluster to then convet to binary
    dxvars = dxvars.groupby('cluster_id', as_index=True).sum()

    #convert to binary int vals
    dxvars = (dxvars > 0).astype(pd.SparseDtype("int", 0))

    #save to disk
    
    makedirs(out_dir, exist_ok=False)
    dxvars.to_pickle(join(out_dir, 'dx_hx_for_index_mapped_pivot.pkl'))
    dxvars.to_csv(join(out_dir, 'dx_hx_for_index_mapped_pivot.csv'), index=True)