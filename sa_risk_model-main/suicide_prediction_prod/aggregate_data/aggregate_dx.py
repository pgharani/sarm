
# ============================================================
# File: aggregate_dx.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient diagnosis history for inference
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================
def add_decimal_to_code(code, version):
    '''
    Adds implied decimal points to an ICD code. The formatting rules used were issued by CMS.
    ICD-9: https://www.cms.gov/Medicare/Quality-Initiatives-Patient-Assessment-Instruments/
                                                                HospitalQualityInits/Downloads/HospitalAppendix_F.pdf
    ICD-10: https://www.cms.gov/medicare/coding/icd10/downloads/032310_icd10_slides.pdf
    :param code: icd code string
    :param version: 9/10
    :return:
    '''
    import pandas as pd
    if pd.isnull(code):
        return code
    if code == 'NoDx':
        return code
    code = code.strip()
    if len(code) < 3:
        raise ValueError('Code {} of length < 3'.format(code))
    if version == 10:
        if len(code) == 3:
            return code
        else:
            return "{}.{}".format(code[0:3], code[3:])
    elif version == 9:
        if code.lower().startswith('v'):
            if len(code) == 3:
                return code
            else:
                return "{}.{}".format(code[0:3], code[3:])
        elif code.lower().startswith('e'):
            if len(code) == 4:
                return code
            else:
                return "{}.{}".format(code[0:4], code[4:])
        elif code[0].isdigit():
            if len(code) == 3:
                return code
            else:
                return "{}.{}".format(code[0:3], code[3:])
        raise Exception(f"code {code} doesn't start with E/V/digit")
    raise Exception("version not in [9, 10]")

def round_icd10_code(x, n_decimals=1, remove_extension=True):
    import pandas as pd
    import numpy as np
    if pd.isnull(x):
        return np.nan
    if not isinstance(x, str):
        raise TypeError("Input must be a string")
    if '.' not in x:
        root, decimals = x, ''
    else:
        x_components = x.split('.')
        if len(x_components) != 2:
            raise ValueError("Input code {} has more than one decimal indicator".format(x))
        root, decimals = x_components
    if len(decimals) > 4:
        raise ValueError('More than 4 decimals in icd code: {}'.format(x))
    # remove encounter type extension
    if (len(decimals) == 4) and remove_extension:
        decimals = decimals[0:3]
    if n_decimals == 0:
        return root
    if n_decimals > len(decimals):
        return np.nan
    return "{}.{}".format(root, decimals[0:n_decimals])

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
    parser.add_argument('data_path', type=str)
    parser.add_argument('out_dir', type=str)
    parser.add_argument('processed_data_dir', type=str)
    parser.add_argument('dx_mapping_path', type=str)
    parser.add_argument('model_features_path', type=str)
    options = parser.parse_args()

    data_path = options.data_path
    out_dir = options.out_dir
    hx_visits_path = join(options.processed_data_dir, 'visits', 'hx_visits_per_cluster.pkl')
    dx_mapping_path = options.dx_mapping_path
    model_features_path = options.model_features_path
    
    ### load data
    visit_col = 'VISIT_STUDY_ID'
    pat_col = 'EMPI_STUDY_ID'
    dx_col = 'DIAGNOSIS_CODE'
    dx_type_col = 'ICD_TYPE'  # if 9 or 10
    
    #the dx map below was used to map from version 9 to 10. It was done on the previous data for the model that
    #covers until end of 2019. At some point it may be beneficial to re-do this mapping. However, at the moment
    #the goal is to apply the pre-trained model to these new data so we can keep this.
    

    #the icd space is high-dimensional (in the 10K order). Making a pivot binary table is quite inefficient, so
    #I will inspect the dataset used to train the model to select only features that were used and thus reduce
    #the burden of making a full pivot table
    

    dx = pd.read_csv(data_path,dtype={visit_col: str, pat_col: str}).dropna(subset=[dx_col])
    #delete columns starting with 'Unnamed
    dx = dx.drop(dx.columns[dx.columns.str.startswith('Unnamed')], axis=1)
    assert dx[dx_type_col].notnull().all()

    #QA step, identify codes that don't match known regex patterns for ICD codes. This is maninly
    #to warn about codes that may not be ICD
    # determine which codes have icd9 regex patterns
    dx.loc[:, 'is_icd9_regex'] = dx[dx_col].str.contains(
        r'^(V\d{2}(\.\d{1,2})?|\d{3}(\.\d{1,2})?|E\d{3}(\.\d)?)$'
    )
    dx.loc[:, 'is_icd10_regex'] = dx[dx_col].str.contains(
        r'^[A-TV-Z][0-9][A-Z0-9](\.[A-Z0-9]{1,4})?$'
    )  # the icd10 regex is outdated so it doesn't match newer codes, but it's still a good reference to detect invalid
    invalid_codes = dx[(~dx.is_icd9_regex) & (~dx.is_icd10_regex)].copy()
    #The regex are pre-covid so U codes are not covered
    invalid_codes = invalid_codes[~invalid_codes[dx_col].str.contains('^U\d\d\.', regex=True)].copy()
    #produce warning
    if not invalid_codes.empty:
        print('Non-ICD formatted codes detected with following frequency:\n', invalid_codes[dx_col].value_counts())
    assert invalid_codes[dx_col].str.contains('^IMO0', regex=True).all()

    #separate icd9 codes and map to 10
    dx_map = pd.read_pickle(dx_mapping_path)
    dx9 = dx[dx[dx_type_col] == 9].copy()
    dx9 = dx9.merge(
        dx_map.set_index(dx_col).target_with_point, left_on=dx_col, right_index=True, how='inner'
    )

    #remege dxs after mapping 9 to 10
    dx = pd.concat([
        dx[dx[dx_type_col] == 10][[pat_col, visit_col, dx_col]],
        dx9[[pat_col, visit_col, 'target_with_point']].rename(
            columns={'target_with_point': dx_col}
        )
    ], axis=0, ignore_index=True, sort=False).drop_duplicates()

    #drop null mappings
    assert dx[visit_col].notnull().all()
    dx = dx[dx[dx_col] != 'NoDx']

    #load hx encs and join
    hx_visits = pd.read_pickle(hx_visits_path)
    dx_index_hx = hx_visits[['cluster_id', visit_col+'_hx']].merge(
        dx.set_index(visit_col), left_on=visit_col+'_hx', right_index=True, how='inner'
    )
    del dx
    #drop hx enc id and keep unique per index
    dx_index_hx = dx_index_hx[['cluster_id', dx_col]].drop_duplicates()
    print('e')

    #derive features by rounding dx codes
    for n_decimals in [0, 1, 2, 3]:
        if n_decimals == 0:
            col_name = 'icd10_root'
        elif n_decimals == 1:
            col_name = f'icd10_{n_decimals}decimal'
        else:
            col_name = f'icd10_{n_decimals}decimals'
        dx_index_hx.loc[:, col_name] = dx_index_hx[dx_col].progress_apply(
            lambda x: round_icd10_code(x, n_decimals, remove_extension=True)
        )

    #stack df and keep unique variables per index hx
    dx_index_hx = dx_index_hx.set_index('cluster_id')[[
        'icd10_root',
         'icd10_1decimal',
         'icd10_2decimals',
         'icd10_3decimals'
    ]].stack()
    dx_index_hx = dx_index_hx.reset_index(drop=False)
    dx_index_hx.loc[:, dx_col] = dx_index_hx.level_1 + '__' + dx_index_hx[0]
    dx_index_hx = dx_index_hx[['cluster_id', dx_col]].drop_duplicates()

    #save full list before excluding by frequency
    makedirs(out_dir, exist_ok=True)
    dx_index_hx.to_pickle(join(out_dir, 'dx_full_index_hx.pkl'))

    # identify codes that happenned in the pre-trianed model
    model_features = pd.read_csv(model_features_path)
    keep_features = model_features[model_features.feature.str.contains('icd')]['feature']. \
                    str.replace('^dx__', '', regex=True).unique()
    dx_index_hx = dx_index_hx[dx_index_hx[dx_col].isin(keep_features)].copy()

    # pivot dx table
    dx_index_hx.loc[:, 'dummy'] = 1
    dx_pivot = pd.pivot_table(
        dx_index_hx, index='cluster_id', columns=dx_col, values='dummy', aggfunc='sum'
    )
    print('pivot shape:', dx_pivot.shape)

    # convert to sparse and save
    dx_pivot = (dx_pivot >= 1).astype(int)
    dx_pivot = dx_pivot.astype(pd.SparseDtype("int", 0))

    print('saving')
    print(dx_pivot.dtypes)
    dx_pivot.to_pickle(join(out_dir, 'dx_hx_for_index_mapped_pivot.pkl'))
