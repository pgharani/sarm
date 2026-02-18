# ============================================================
# File: inference_and_explanations.py
# Developed by: Tsui Laboratory
# Institution: Children's Hospital of Philadelphia
# Created on: 2025-01-01
# Last Modified: 2025-12-23
# Description:
#      Runs inference on processed dat and generate explanations
# Copyright (C) 2025 Tsui Laboratory. All rights reserved.
# ============================================================

import pandas as pd
import numpy as np
from os.path import join
from os import makedirs
from tqdm import tqdm
import argparse


if __name__ == '__main__':
    tqdm.pandas()

    #parse CL args
    parser = argparse.ArgumentParser()
    parser.add_argument('processed_data_dir', type=str)
    parser.add_argument('out_dir', type=str)
    parser.add_argument('models_dir', type=str)
    parser.add_argument('clf_name',type=str, choices=['lasso', 'RF'])
    options = parser.parse_args()
    
    processed_data_dir = options.processed_data_dir
    out_dir = options.out_dir
    makedirs(out_dir, exist_ok=True)
    models_dir = options.models_dir
    clf_name = options.clf_name

    model_path = join(models_dir, f'{clf_name}.pkl')
    old_data_col_order_path = join(models_dir, 'model_train_col_order.csv')
    new_data_path = join(processed_data_dir, 'merged/merged_data.pkl')
    new_data_dict_path = join(processed_data_dir, 'merged/merged_data_dict.pkl')

    #hard-coded values. This should stay consistent. If they change I need to add to script arguments
    pat_col = 'EMPI_STUDY_ID'
    enc_col = 'VISIT_STUDY_ID'

    #get info of thresholds for different risk quantiles
    thresholds = pd.read_csv(join(models_dir, 'roc_metrics_holdout_2022_2024.csv')). \
        drop('Unnamed: 0', axis=1). \
        set_index(['model', 'risk_percentile'])

    #load on which to run inference
    old_data_order = pd.read_csv(old_data_col_order_path).values.reshape(-1)
    new_data = pd.read_pickle(new_data_path)
    new_data_dict = pd.read_pickle(new_data_dict_path)

    ### identify patients with high risk probabilities in the new, prospective data
    #load predictive model
    model = pd.read_pickle(model_path)
    #encode categorical variables in data
    new_data = pd.get_dummies(
            new_data,
            columns=new_data_dict[new_data_dict.dtype=='categorical'].feature.tolist(),
            prefix_sep='__SKLEARN_ENCODE__'
        )
    #reindex to previous order used duering model training
    new_data = new_data.set_index('cluster_id').reindex(old_data_order.tolist() + ['suicide_attempt'], axis=1)

    #Identify probability thresholds
    p95 = thresholds.loc[(clf_name, 0.95)].probability_threshold
    p99 = thresholds.loc[(clf_name, 0.99)].probability_threshold

    #get new probabilities (inference)
    new_probs = model.predict_proba(new_data.iloc[:, :-1])[:, 1]

    #assign risk severity bin
    plow = new_probs[new_probs < p95]
    pmed = new_probs[(new_probs >= p95) & (new_probs < p99)]
    phigh = new_probs[new_probs >= p99]
    def assign_risk(yhat):
        if yhat < p95:
            return 'low'
        if yhat < p99:
            return 'medium'
        if yhat >= p99:
            return 'high'
        raise ValueError('invalid input', yhat)

    new_probs = pd.DataFrame({'cluster_id': new_data.index, 'SA_probability': new_probs})
    new_probs['risk_level'] = new_probs.SA_probability.apply(assign_risk)

    #probabilities are agregated at the cluster level. For each cluster I had selected a 
    # "representative" encounter (last in cluster). I will add that information back
    hx_visit_info = pd.read_pickle(join(processed_data_dir, 'visits', 'hx_visits_per_cluster.pkl'))
    hx_visit_info = hx_visit_info[['cluster_id', enc_col+'_idx']].drop_duplicates()
    assert hx_visit_info[enc_col + '_idx'].is_unique
    new_probs = new_probs.merge(
        hx_visit_info.set_index('cluster_id')[enc_col + '_idx'],
        left_on='cluster_id', right_index=True, how='left'
    )
    assert new_probs[enc_col + '_idx'].notnull().all()
    #rename visit col to remove the _idx part which was added during cluster creation
    new_probs = new_probs.rename(columns={(enc_col + '_idx'): enc_col})
    new_probs[pat_col] = new_probs.cluster_id.apply(lambda x: x.split('__')[0])

    #identify those with risk > low
    get_explanations_for = new_probs[new_probs.risk_level != 'low'].cluster_id.values

    ### load the lasso model, and see, among the high importance features, which were activated for them
    # note here that we use the lasso model regardles of model type being used, this is because
    # the lasso gives us importance polarity information (pos coef means risk factor)
    lasso = pd.read_pickle(join(models_dir, 'lasso.pkl'))  
    coefs = lasso.named_steps['lasso'].coef_.reshape(-1)
    risk_factors_lasso = pd.DataFrame(data={'score': coefs, 'feature': old_data_order[lasso.named_steps['select'].get_support()]})
    risk_factors_lasso = risk_factors_lasso[risk_factors_lasso.score > 0].copy()

    #get activations of risk factors for high and medium risk patients
    #activations are those risk factors that were observed in each sample
    activations = new_data.loc[new_data.index[new_data.index.isin(get_explanations_for)], risk_factors_lasso.feature.values].copy()
    #get top 20 activations for each patient
    explanations = []
    for visit_id, visit_s in tqdm(activations.iterrows(), total=activations.shape[0]):
        visit_factors = visit_s[visit_s > 0].index
        visit_factors = risk_factors_lasso[risk_factors_lasso.feature.isin(visit_factors)].copy()
        visit_factors['cluster_id'] = visit_id
        visit_factors = visit_factors.sort_values('score', ascending=False).iloc[0:20].copy()
        visit_factors['ranking'] = np.arange(visit_factors.shape[0]) + 1
        explanations.append(visit_factors)
    explanations = pd.concat(explanations, axis=0, ignore_index=True, sort=False)

    #add visits' predicted probability and risk level
    explanations = explanations.set_index('cluster_id')[['feature', 'ranking']].merge(
        new_probs[new_probs.cluster_id.isin(get_explanations_for)].set_index('cluster_id')[[pat_col, enc_col, 'SA_probability', 'risk_level']],
        left_on='cluster_id', right_index=True, how='outer'
    )[[pat_col, enc_col, 'SA_probability', 'risk_level', 'feature']].rename(columns={'feature': 'risk_factor'})

    #save output
    new_probs.to_csv(join(out_dir, 'prospective_probabilities.csv'), index=False)
    explanations.to_csv(join(out_dir,  'explanations_for_med_and_high_risk.csv'))
