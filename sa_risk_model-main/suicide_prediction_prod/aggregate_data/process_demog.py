# ============================================================
# File: aggregate_demog.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      aggregates patient demographics for inference
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

import pandas as pd
pd.set_option('mode.chained_assignment', 'raise')
from os import makedirs
from tqdm import tqdm
from os.path import join
import argparse

def calculate_age(born, date):
    return date.year - born.year - ((date.month, date.day) < (born.month, born.day))

def map_race(s):
    s = s.dropna()
    unknown_vals = [
        'UNREPORTED,CHOSE NOT TO DISCLOSE RACE',
        'UNKNOWN',
        'NOT SPECIFIED',
        'DECLINED'
    ]
    black_vals = ['BLACK/AFRICAN AMERICAN', 'BLACK']
    white_vals = ['WHITE']
    other_vals = [
        'OTHER ASIAN', 'ASIAN INDIAN', 'CHINESE', 'OTHER',
        'AMERICAN INDIAN/ALASKA NATIVE', 'FILIPINO', 'KOREAN', 'INDIAN (ASIA)',
        'AMERICAN INDIAN', 'OTHER PACIFIC ISLANDER', 'VIETNAMESE', 'JAPANESE',
        'OTH PACIFIC ISL', 'ALASKA NATIVE', 'INDIAN (ASIAN)', 'NATIVE HAWAIIAN',
        'SAMOAN', 'ALASKAN NATIVE', 'GUAMANIAN', 'GUAM/CHAMORRO', 'HAWAIIAN',
        'OTH ASIAN'
    ]
    s = s[~s.isin(unknown_vals)]
    if s.empty:
        return 'UNKNOWN'
    if s.isin(white_vals).any() and s.isin(black_vals).any():
        return 'UNKNOWN'
    if s.isin(white_vals).all():
        return 'WHITE'
    if s.isin(black_vals).all():
        return 'BLACK'
    if s.isin(other_vals).any():
        return 'OTHER'
    raise Exception(f'race value not in known black/white/other/unknown categories. Known groups are:\nWhite: {white_vals}\nBlack: {black_vals}\nOther: {other_vals}\nUnknown: {unknown_vals}')

def consolidate_sex(s):
    s = s.dropna().drop_duplicates()
    if s.empty:
        return 'U'
    if ('F' in s.values) and ('M' in s.values):
        return 'U'
    if 'F' in s.values:
        return 'F'
    if 'M' in s.values:
        return 'M'
    if (s == 'U').all():
        return 'U'
    raise Exception(f'race value {s} not in allowed categories [F, M, U]')

if __name__ == '__main__':
    tqdm.pandas()

    #CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_path', type=str)
    parser.add_argument('processed_data_dir', type=str)

    options = parser.parse_args()
    data_path = options.data_path
    processed_data_dir = options.processed_data_dir

    ### hard-coded parameters
    hx_visits_path = join(processed_data_dir, 'visits/hx_visits_per_cluster.pkl')
    visit_col = 'VISIT_STUDY_ID'  # MUST match the same used in visits/clusters_and_hx_visits.py
    pat_col = 'EMPI_STUDY_ID'
    dob_col = 'DOB'
    race_col = 'RACE'
    sex_col = 'SEX'
    insurance_col = 'INSURANCE'
    adi_col = 'ADI'
    out_dir = join(processed_data_dir, 'demog')  # save results here
    
    #load demographics
    demog = pd.read_csv(data_path).astype(
        {visit_col: str, pat_col: str}
    )
    #remove unnamed columns
    demog = demog.drop(demog.columns[demog.columns.str.startswith('Unnamed:')], axis=1)

    #one issue is that dobs may have 00:00:00 timestamps or be just dates. Since we don't care about times, I will remove
    #that pattern so we can have just date and then convert to date object
    if demog[dob_col].str.contains(':').any() and not demog[dob_col].str.contains(':').all():
        demog[dob_col] = demog[dob_col].str.replace(' \d{2}:\d{2}:\d{2}$', '', regex=True)
    demog[dob_col] = pd.to_datetime(demog[dob_col], errors='raise')

    #load hx visits per cluster. hx visits will be used just for ADI.
    #sex/age/race will be extracted just from index day since we have
    #enc id in demog
    hx_visits = pd.read_pickle(hx_visits_path)

    #add demog to hx visits
    demog = hx_visits[['cluster_id', 'cluster_end', visit_col+'_hx']].merge(
        demog.set_index(visit_col), left_on=visit_col+'_hx',
        right_index=True, how='inner'
    )

    #get last dob
    dob = demog.sort_values(['cluster_id', 'cluster_end'], ascending=True).drop_duplicates(
        subset=['cluster_id'], keep='last'
    )

    #ages
    dob['age_years'] = dob.progress_apply(
        lambda x: calculate_age(x[dob_col], x.cluster_end), axis=1
    )
    age = dob.set_index('cluster_id').age_years.copy()
    assert age.index.is_unique

    #race
    race = demog[[pat_col, race_col]].copy()
    race[race_col] = race[race_col].str.strip().str.upper().str.replace('OTH/', 'OTHER ')

    #map combinations to single values
    race_unique = race.groupby(pat_col).RACE.progress_apply(map_race)

    #gender
    sex = demog[[pat_col, sex_col]].drop_duplicates()
    #get a unique sex per patient

    #map sex and check that mapping is ok
    sex_unique = sex.groupby(pat_col)[sex_col].progress_apply(consolidate_sex)

    #check insurance type
    insurance = demog.sort_values(['cluster_id', 'cluster_end'], ascending=True).drop_duplicates(
        subset=['cluster_id'], keep='last'
    ).set_index('cluster_id')[insurance_col].copy()
    #check that we have previously known categories
    allowed_ins = ['Self Pay/ Other', 'Commercial', 'Medicaid', 'Medicare']
    if not insurance.isin(allowed_ins).all():
        raise Exception(f'Observed insurance catetories {insurance[~insurance.isin(allowed_ins)].unique()} not in known valuees {allowed_ins}')

    #get last and max ADI
    adi = demog.sort_values([pat_col, 'cluster_end'], ascending=False). \
          groupby('cluster_id')[adi_col].agg(['max', 'last'])
    adi.columns = ['ADI_max', 'ADI_last']

    #merge all
    new_demog = hx_visits[[pat_col, 'cluster_id']].drop_duplicates().set_index(pat_col)[['cluster_id']].merge(
        pd.concat([sex_unique, race_unique], axis=1, ignore_index=False),
        left_index=True, right_index=True, how='left'
    )
    new_demog = pd.concat(
        [new_demog.reset_index(drop=True).set_index('cluster_id'), age, insurance, adi],
        axis=1, ignore_index=False
    )

    #save
    makedirs(out_dir, exist_ok=False)
    new_demog.to_csv(join(out_dir, 'demographics.csv'), index=False)
    new_demog.to_pickle(join(out_dir, 'demographics.pkl'))