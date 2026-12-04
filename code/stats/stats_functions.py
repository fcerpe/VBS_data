#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 11:08:10 2025

Visual Braille Silico - support functions for statistical analyses

@author: Filippo Cerpelloni
"""

### ---------------------------------------------------------------------------
### Imports for all the functions 

import sys
sys.path.append('../')

import os
import re

import pandas as pd
import numpy as np
import pingouin as pg

from scipy.stats import pearsonr
from collections import defaultdict
from natsort import natsorted
from statsmodels.stats.multitest import *
from typing import Optional, List

import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr

# Most generic support functions, like vbs_option(), can be found here
from src.vbs_functions import *



### ---------------------------------------------------------------------------
### Main statistical analyses 

## Compute ANOVA on clustering, for features layers 
def stats_compare_trainings(opt, model_name, test): 
    """
    Compute descriptive statistics and rmANOVA for the clustering across 
    subjets and layers
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    model_name (str): the model refernce (whether 'alexnet' or 'cornet') to 
                         load the correct activations and to save the reuslts properly
                         
    test (str): the expertiment that is being analysed (VBE or VBT)

    Outputs
    -------
    None, but stats csv files are created in outputs/results/clustering

    """
    
    # Will extract results from both novel script trainings, to compare them
    if model_name == 'alexnet': trainings = ['LTBR', 'LTLN']
    elif model_name == 'cornet': trainings = ['LT', 'LTBR', 'LTLN']
    else: print('model not recognized') 
    
    # Initialize table with results across subjects, epochs
    # It contains columns for: model, training, subject, epoch, script, word, score
    results = pd.DataFrame(columns = ['model_name', 
                                      'training', 
                                      'subject', 
                                      'epoch', 
                                      'script', 
                                      'word', 
                                      'score'])
    
    # Extract results for both trainings
    for tr in trainings: 

        # Browse each subject
        for s, subject in enumerate(opt['subjects']):
            
            # Find in outputs/results/classifications all the pickle files corresponding
            # to a subject, training, test. They will represent different epochs
            epochs = find_epoch_files(os.path.join(opt['dir']['results'], 'classifications'),
                                      model_name, str(s), tr, test, 'corrected-responses')
            epochs = natsorted(epochs)
            
            # Load all the epochs relative to that subject
            for e, ep in enumerate(epochs):
                
                # Extract epoch number
                epoch = epochs[e].split('epoch-')[1]
                epoch = epoch.split('_')[0]
                
                # Specify the file to extract and load it 
                filepath = os.path.join(opt['dir']['results'], 'classifications', epochs[e])
                responses = load_extraction(filepath)
                
                # Add data to the table
                # Build rows and append to the DataFrame
                rows = []
                for script, words in responses.items():
                    for word, score in words.items():
                        row = {'model_name': model_name,
                               'training': tr,
                               'subject': subject,
                               'epoch': epoch,
                               'script': script,
                               'word': word,
                               'score': score}
                        rows.append(row)
                
                # Append all rows to main results
                results = pd.concat([results, pd.DataFrame(rows)], ignore_index = True)

    # Average the results for each subject
    averages = results.groupby(['model_name', 'training', 'subject', 'epoch', 'script'], 
                               as_index = False)['score'].mean()
    
    # Sort epochs naturally
    averages = averages.sort_values(by=['model_name', 'training', 'subject', 'epoch', 'script'],
                                key=lambda col: col if col.name != 'epoch' else col.astype(int))
    
    # Initialize basci filename for all the stats
    filename = f'model-{model_name}_sub-all_training-all_test-{test}_epoch-all'
    
    # Save results and averages tables
    results.to_csv(os.path.join(opt['dir']['results'], 
                                'classifications', 
                                f'{filename}_data-corrected-responses.csv'), index = False)
    
    averages.to_csv(os.path.join(opt['dir']['results'], 
                                 'classifications', 
                                 f'{filename}_data-averaged-responses.csv'), index = False)
    
    # Compute stats on the performances for BR and LN at different epochs
    # Not on the main distribution at all the epochs, but only on selected moments
    
    # Bind subject and training in one variable, to distinguish "participants"
    averages['cluster'] = averages['training'].astype(str) + '-' + averages['subject'].astype(str)

    # If AlexNet, we already know that performance is perferct. We mostly care 
    # about the novel scripts. 
    # Still TBD in CORnet
    averages = averages[(averages['model_name'] == model_name) & (averages['script'] != 'LT')]
    
    # Main differences in the curves
    # rmANOVA
    anova = pg.mixed_anova(dv = 'score', 
                           within = 'epoch', 
                           between = 'script', 
                           subject = 'cluster',
                           data = averages)
    
    # Post-hoc t-tests on the curves
    
    # Get the number of sessions (unique days)
    nbEpochs = len(averages['epoch'].unique().tolist())
    
    # Perform t-tests on the script diffrences across sessions
    # (one t-test per session)
    sessions = []
    ttests = []
    dofs = []
    pvals = []
    
    for i in range(1, nbEpochs+1):
        
        # Small hack: if we are working on only three sessions, add 1 to the session number
        if model_name == 'alexnet': i = i+10
        
        session_col = f'epoch-{i}'
        
        # Select data for BR, LN scripts for the current session column
        results_BR = averages[(averages['script'] == 'BR') & (averages['epoch'] == str(i))]['score']
        results_LN = averages[(averages['script'] == 'LN') & (averages['epoch'] == str(i))]['score']
        
        # Perform t-test between br and cb scripts for the given session
        result = pg.ttest(results_BR, 
                          results_LN, 
                          paired = False, 
                          alternative = 'two-sided', 
                          correction = False, 
                          r = 0.707, 
                          confidence = 0.95)
            
        # Store the results
        sessions.append(session_col)
        ttests.append(result['T'][0])
        pvals.append(result['p-val'][0])
        dofs.append(result['dof'][0])
    
    # Apply Bonferroni correction to the p-values
    _, bonf_pvals, _, _ = multipletests(pvals, alpha = 0.05, method = 'bonferroni')
    
    # Create a DataFrame with the results
    ttest_results = pd.DataFrame({
        'session': sessions,
        't_statistic': ttests,
        'deg_freedom': dofs,
        'p_value': pvals,
        'bonferroni_p_value': bonf_pvals
    })
    
    # Save stats for plotting 
    anova.to_csv(os.path.join(opt['dir']['results'], 
                                    'classifications', 
                                    f'{filename}_analysis-rmanova.csv'), index = False)
    
    ttest_results.to_csv(os.path.join(opt['dir']['results'], 
                                      'classifications', 
                                      f'{filename}_analysis-posthoc-ttests.csv'), index = False)



## Measure clustering across RDMs of a network and script 
def stats_clustering(opt, model_name, training, test, method):
    """
    Compute clustering of the activation dissimilarity matrices across layers of
    a given network for a given script. 
    - load the activations
    - iterate through the layers 
    - obtain a general measure of clustering across layers 
    - save results to csv file
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    model_name (str): the model refernce (whether 'alexnet' or 'cornet') to 
                         load the correct activations and to save the reuslts properly
    
    training (str): whether the network was trained on Latin+Brialle dataset, 
                    on Latin+Line, or Latin alone. Determines expertise 
                         
    test (str): the expertiment that is being analysed (VBE or VBT)
    
    Outputs
    -------
    None, but saves results using save_clustering
    
    """
    
    # Specify type of experiment and relative stimuli
    if test == 'VBE':   stimuli_spec = 'test_vbe'
    elif test == 'VBT': stimuli_spec = 'text_vbt'
    else: print('ERROR: experiment not found')
    
    # From expertise, introduce a notation more user-friendly
    if training == 'LT': expertise = 'naive'
    elif training == 'LTBR': expertise = 'braille_expert'
    elif training == 'LTLN': expertise = 'line_expert'
    else: print('ERROR: training not found')
    
    # Load labels (missing from the distance matrix) 
    labels = pd.read_csv(os.path.join(opt['dir']['inputs'], 'words', f'{stimuli_spec}_labels.csv'))
    
    # Extract classes (unique initial parts of the labels, e.g. RW - PW - NW - FS)
    classes = list(dict.fromkeys(labels["Labels"].str.split("_").str[0]))
    
    # Initialize storage of clustering values for each script and layer
    cluster_values = pd.DataFrame(columns = ['sub', 'expertise', 'script', 'layer', 'cat_i', 'cat_j', 'clustering'])
    cluster_matrix_averages = pd.DataFrame(columns = ['sub', 'expertise', 'script', 'layer', 'clustering'])
    cluster_subject_averages = pd.DataFrame(columns = ['expertise', 'script', 'layer', 'clustering'])
    
    # Browse each subject
    for s, subject in enumerate(opt['subjects']):
        
        # Specify the file to extract and load it 
        filename = f'model-{model_name}_sub-{s}_training-{training}_test-{test}_epoch-last_data-distances_method-{method}.pkl'
        filepath = os.path.join(opt['dir']['results'], 'distances', filename)
    
        activations = load_extraction(filepath)
        
        # Browse each script 
        # (should be LT and BR, but who knows where this project will end)
        for c, scr in enumerate(activations.keys()):
        
            # Browse each layer of the network
            for l, layer in enumerate(activations[f'{scr}'].keys()):
                
                # Get the matrix for easier coding 
                matrix = activations[f'{scr}'][f'{layer}']
                
                # Store the values in a separate table for easier averages
                matrix_values = pd.DataFrame(columns = ['sub', 'expertise', 'script', 'layer', 'cat_i', 'cat_j', 'clustering'])
        
                # Iterate through the categories of stimuli for which we compute clustering
                for i, i_cat in enumerate(classes): 
                    
                    # Find the indexes of the labels corresponding to this class
                    i_idxs = labels.index[labels["Labels"].str.startswith(f'{i_cat}')].tolist()
                    i_min = i_idxs[0]
                    i_max = i_idxs[-1] +1
                    
                    for j, j_cat in enumerate(classes): 
                                        
                        # Only compute clustering if the two labels, classes, categories 
                        # are different
                        if i != j: 
                            
                            # Find the indexes of the labels corresponding to this class
                            j_idxs = labels.index[labels["Labels"].str.startswith(f'{j_cat}')].tolist()
                            j_min = j_idxs[0]
                            j_max = j_idxs[-1] +1
                            
                            # Extract groups of distances based on class indexes
                            # i = within-class i distances 
                            # j = within-class j distances 
                            # ij = distances between classes i,j
                            cluster_i = matrix[i_min:i_max, i_min:i_max]
                            cluster_j = matrix[j_min:j_max, j_min:j_max]
                            cluster_ij = matrix[j_min:j_max, i_min:i_max]
                            
                            # Clustering = (mean(i,j) - mean(i, j)) / (mean(i,j) + mean(i, j))
                            score_ij = compute_clustering(cluster_i, cluster_j, cluster_ij)
            
                            # Add to table, together with information about script, layer, classes
                            entry = pd.DataFrame([[s, expertise, scr, layer, i_cat, j_cat, score_ij]], 
                                                 columns = cluster_values.columns)
                            
                            # Add to: all the values, to the single matrix
                            cluster_values = pd.concat([cluster_values, entry], ignore_index = True)
                            matrix_values = pd.concat([matrix_values, entry], ignore_index = True)
                
                # Average pairwise clustering into a matrix-wide measure
                matrix_average = np.mean(matrix_values['clustering'])
                matrix_entry = pd.DataFrame([[s, expertise, scr, layer, matrix_average]], 
                                            columns = cluster_matrix_averages.columns)
                cluster_matrix_averages = pd.concat([cluster_matrix_averages, matrix_entry])
                
    # Average across subjects for a single layer
    cluster_subject_averages = cluster_matrix_averages.groupby(['layer','script'])[['clustering']].mean().reset_index()
    
    # Save individual and averaged data
    save_clustering(opt, cluster_values, cluster_matrix_averages, cluster_subject_averages, 
                    model_name, training, test, method)


## Compute ANOVA on clustering, for features layers 
def stats_descriptive_clustering(opt, clustering_naives, clustering_experts): 
    """
    Compute descriptive statistics and rmANOVA for the clustering across 
    subjets and layers
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    clustering_naives (str): filename of the clustering values for each subject, 
                             layer (..._data-clustering-matrices.csv) ofthe naive
                             group
                            
    clustering_experts (str): filename of the clustering values for each subject, 
                              layer (..._data-clustering-matrices.csv) of the expert
                              group

    Outputs
    -------
    None, but stats csv files are created in outputs/results/clustering

    """

    # Import clustering data
    naives = pd.read_csv(os.path.join(opt['dir']['results'], 'clustering', clustering_naives))
    experts = pd.read_csv(os.path.join(opt['dir']['results'], 'clustering', clustering_experts))

    # Concatenate data into one big table
    clusters = pd.concat([naives, experts])
    
    # Get descriptive stats
    clusters_desc = clusters.groupby(['expertise', 'script', 'layer']).agg(n = ('clustering', 'count'),
                                                                           mean = ('clustering', 'mean'),
                                                                           std = ('clustering', 'std')).reset_index()
    
    # Unfortunately, I am not (yet) able to compute a rmANOVA (two within factors
    # and one between) in python. I tried pingouin, statsmodel, rpy2. 
    
    # Refer to stats.Rproj and it will create the rmANOVAs for both models
    # (alexnet and cornet) and save them in the right folders and with the correct
    # naming, so that 'viz' can read them
    
    # Parcel matrices filename to extract model and experiment, to construct the name
    # with which to save the stats
    filename = clustering_naives.split('/')[-1]
    parts = filename.split('_')
    model = parts[0]
    test = parts[2]
    
    savename = f'{model}_training-all_{test}_data-clustering_analysis'
    cluster_savename = f'{model}_training-all_{test}_data-clustering-matrices'
    
    # Save results
    clusters.to_csv(os.path.join(opt['dir']['results'], 'clustering', f'{cluster_savename}.csv'), index = False)
    clusters_desc.to_csv(os.path.join(opt['dir']['results'], 'clustering', f'{savename}-descriptives-clusters.csv'), index = False)
    # clusters_anova.to_csv(os.path.join(opt['dir']['results'], 'clustering', f'{savename}-anova-clusters.csv'), index = False)


## Correlate output layer representations between expertise and script
def stats_correlate_distances(opt, distances_experts, distances_controls):
    """
    Correlate the distance matrices of subjects between each other, performing
    non-parametric stats (permutations). Should get 'average-categories' as input
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    distances_experts (str): name of the distances to load, refering to the 
                             expert group (categories-level)
                            
    distances_controls (str): name of the distances to load, refering to the 
                              control group (categories-level)
    
    Outputs
    -------
    None, but stats csv files are created in outputs/results/clustering

    """
    
    # Load distances for each subject and group
    experts = load_extraction(os.path.join(opt['dir']['results'], 'distances', distances_experts))
    controls = load_extraction(os.path.join(opt['dir']['results'], 'distances', distances_controls))
    
    # Get filename information (bad code, I know)
    fileinfo = distances_experts.split('_training')[0]
    savename = f'{fileinfo}_test-VBE_epoch-last_data-distances_analysis-last-layer-correlations.csv'
    
    # Extract groups and pairs to compare, to ease iterations 
    matrices = {}
    matrices['exp_lt'] = {}
    matrices['exp_br'] = {}
    matrices['ctr_lt'] = {}
    matrices['ctr_br'] = {}
    
    last_layer = list(experts['sub-0']['LT'].keys())[-1]
    
    for s in opt['subjects']:
        matrices['exp_lt'][f'sub-{s}'] = experts[f'sub-{s}']['LT'][last_layer]
        matrices['exp_br'][f'sub-{s}'] = experts[f'sub-{s}']['BR'][last_layer]
        matrices['ctr_lt'][f'sub-{s}'] = controls[f'sub-{s}']['LT'][last_layer]
        matrices['ctr_br'][f'sub-{s}'] = controls[f'sub-{s}']['BR'][last_layer]
        
    # define the comparisons to make
    comparisons = [['exp_lt', 'exp_br'], 
                   ['exp_lt', 'ctr_lt'], 
                   ['exp_lt', 'ctr_br'], 
                   ['exp_br', 'ctr_lt'], 
                   ['exp_br', 'ctr_br'], 
                   ['ctr_lt', 'ctr_br']]
    
    # Initialize results to store observed correlations and p values
    results = []
    
    # Correlate distances, using permutations 
    # Iterate through the comparisons
    for c, comp in enumerate(comparisons):
        
        # Pick the conditions
        g1name = comp[0]
        g2name = comp[1]
        
        g1 = matrices[g1name]
        g2 = matrices[g2name]
        
        # Init arrays for groups correlations and null distributions
        s1g2corr = np.zeros([len(opt['subjects']), 1])
        s2g1corr = np.zeros([len(opt['subjects']), 1])
        
        s1g2null = np.zeros([len(opt['subjects']), 10000])
        s2g1null = np.zeros([len(opt['subjects']), 10000])
        
        # Compare each subject of group 1 against the average of group 2
        for s1, sub1 in enumerate(g1.keys()):
            
            # Get subject matrix
            s1mat = g1[sub1]
            
            # Concatenate the matrices to average.
            # If we are comparing the smae network (group), exclude the subject's 
            # data from the average 
            if g1name[0:3] == g2name[0:3]: subs = [mat for key, mat in g2.items() if key != f'sub-{s1}']
            else: subs = list(g2.values())
                
            # Get average of group 2 (without subject 1, if same network)
            g2mat = np.mean(subs, axis = 0)
            
            # Extract offdiagonal for both subject and group
            s1tri = s1mat[np.tril_indices(s1mat.shape[0], k = -1)]
            g2tri = g2mat[np.tril_indices(g2mat.shape[0], k = -1)]
            
            # Compute correlation and store it 
            s1g2corr[s1] = np.array(pearsonr(s1tri, g2tri)[0])
            
            # Create null distribution
            s1g2null[s1,:] = compute_permutations(s1tri, g2tri, 10000)
            
        # Compare each subject of group 1 against the average of group 2
        for s2, sub2 in enumerate(g2.keys()):
            
            # Get subject matrix
            s2mat = g2[sub2]
            
            # Concatenate the matrices to average
            if g1name[0:3] == g2name[0:3]: subs = [mat for key, mat in g1.items() if key != f'sub-{s2}']
            else: subs = list(g2.values())
              
            # Get group average from selected subjects
            g1mat = np.mean(subs, axis = 0)
            
            # Extract offdiagonal for both subject and group
            s2tri = s2mat[np.tril_indices(s2mat.shape[0], k = -1)]
            g1tri = g1mat[np.tril_indices(g1mat.shape[0], k = -1)]
            
            # Compute correlation and store it 
            s2g1corr[s2] = np.array(pearsonr(s2tri, g1tri)[0])
            
            # Create null distribution
            s2g1null[s2,:] = compute_permutations(s2tri, g1tri, 10000)
            
        # Make grand averages of correlations and of null distributions
        g1g2corr = np.mean([np.mean(s1g2corr), 
                           np.mean(s2g1corr)])
        g1g2null = np.mean([np.mean(s1g2null, axis = 0), 
                           np.mean(s2g1null, axis = 0)], axis = 0)
        
        # Compute p-value
        g1g2pval = np.sum(g1g2corr <= g1g2null) / len(g1g2null)
    
        # Add results to table
        results.append({'group1': g1name,
                        'group2': g2name,
                        'correlation': g1g2corr,
                        'pval_uncorr': g1g2pval})
        
    # Convert the results to a DataFrame
    results = pd.DataFrame(results)
    
    # Correct p-values for False Detection Rate (FDR-corr)
    _, corrected = fdrcorrection(results['pval_uncorr'], alpha = 0.05, method = 'indep')
    results['pval_fdr'] = corrected

    # Save results 
    results.to_csv(os.path.join(opt['dir']['results'], 'distances', savename), index = False)


## Correlate clusters with language model
def stats_correlate_model(opt, distances_experts, distances_controls): 
    """
    Correlate the distance matrices of subjects with language model, performing
    non-parametric stats (permutations). Should get 'average-categories' as input
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    distances_filename (str): name of the distances pickle to load, the average 
                              on the categories-level with the individual network data
    
    Outputs
    -------
    None, but stats csv files are created in outputs/results/clustering

    """
    
    # Load distances for each subject
    experts = load_extraction(os.path.join(opt['dir']['results'], 'distances', distances_experts))
    controls = load_extraction(os.path.join(opt['dir']['results'], 'distances', distances_controls))
    
    # Initialize language model 
    language = np.array([[0, 1, 2, 3], 
                         [1, 0, 1, 2], 
                         [2, 1, 0, 1], 
                         [3, 2, 1, 0]])
    
    # Extract off-diagonal (unnecessary step)
    language = language[np.tril_indices(language.shape[0], k = -1)]
    
    # Initialize results to store observed correlations and p values
    results = []
    
    # TODO Parce filename to extract relevant information over the file
    # At the moment savename is fixed (bad practice I know)
    fileinfo = distances_experts.split('_training')[0]
    
    # Reorganize the distances from sub-script-layer to script-layer-sub
    reorganized = defaultdict(lambda: defaultdict(dict))
    
    for sub, scripts in experts.items():
        for script, layers in scripts.items():
            for layer, value in layers.items():
                reorganized[script][layer][sub] = value
                
    experts = reorganized
    
    reorganized = defaultdict(lambda: defaultdict(dict))
    
    for sub, scripts in controls.items():
        for script, layers in scripts.items():
            for layer, value in layers.items():
                reorganized[script][layer][sub] = value
                
    controls = reorganized
    
    # Experts
    # Correlate them with model, need to use permutations? 
    # Iterate through each subject, script, layer
    for c, scr in enumerate(experts.keys()):
        
        clu = f'exp-{scr}'
        
        last_layer = list(experts[scr].keys())[-1]
            
        # Initialize storage of correlations and permutations
        # Dimensions are nb of subejcts, nb of values per subject
        correlations = np.zeros([len(experts[f'{scr}'][last_layer].keys()), 1])
        permutations = np.zeros([len(experts[f'{scr}'][last_layer].keys()), 10000])
        
        for s, sub in enumerate(experts[f'{scr}'][last_layer].keys()): 
            
            # From overall distance matrix, extract the lower off-diagonal
            distance = experts[f'{scr}'][last_layer][f'{sub}']
            offdiagonal = distance[np.tril_indices(distance.shape[0], k = -1)]
            
            # Compute correlateion between specific distance matrix and language model 
            correlations[s] = np.array(pearsonr(offdiagonal, language)[0])
            
            # Compute permutations to create null distribution
            permutations[s,:] = compute_permutations(offdiagonal, language, 10000)
            
        # Average observed correlations and null distributions across subjects
        correlation = np.mean(correlations)
        permutation = np.mean(permutations, 0)
        
        # Compute significance of the averaged correlations
        pvalue = np.sum(correlation <= permutation) / len(permutation)
        
        # Add the script, layer, observed correlation, p-value uncorrected
        # to the results
        results.append({
            'cluster': clu,
            'layer': last_layer,
            'correlation': correlation,
            'pval_uncorr': pvalue})
            
            
    # Controls
    # Correlate them with model, need to use permutations? 
    # Iterate through each subject, script, layer
    for c, scr in enumerate(controls.keys()):
        
        clu = f'ctr-{scr}'
        
        last_layer = list(experts[scr].keys())[-1]
        
        # Initialize storage of correlations and permutations
        # Dimensions are nb of subejcts, nb of values per subject
        correlations = np.zeros([len(controls[f'{scr}'][last_layer].keys()), 1])
        permutations = np.zeros([len(controls[f'{scr}'][last_layer].keys()), 10000])
        
        for s, sub in enumerate(controls[f'{scr}'][last_layer].keys()): 
            
            # From overall distance matrix, extract the lower off-diagonal
            distance = controls[f'{scr}'][last_layer][f'{sub}']
            offdiagonal = distance[np.tril_indices(distance.shape[0], k = -1)]
            
            # Compute correlateion between specific distance matrix and language model 
            correlations[s] = np.array(pearsonr(offdiagonal, language)[0])
            
            # Compute permutations to create null distribution
            permutations[s,:] = compute_permutations(offdiagonal, language, 10000)
            
        # Average observed correlations and null distributions across subjects
        correlation = np.mean(correlations)
        permutation = np.mean(permutations, 0)
        
        # Compute significance of the averaged correlations
        pvalue = np.sum(correlation <= permutation) / len(permutation)
        
        # Add the script, layer, observed correlation, p-value uncorrected
        # to the results
        results.append({
            'cluster': clu,
            'layer': last_layer,
            'correlation': correlation,
            'pval_uncorr': pvalue})
                    
    # Convert the results to a DataFrame
    results = pd.DataFrame(results)
    
    # Correct p-values for False Detection Rate (FDR-corr)
    _, corrected = fdrcorrection(results['pval_uncorr'], alpha = 0.05, method = 'indep')
    results['pval_fdr'] = corrected

    # Create filename (incorporate filename parcing)
    savename = f'{fileinfo}_test-VBE_epoch-last_data-distances_analysis-language-model-correlations.csv'
    
    # Save results 
    results.to_csv(os.path.join(opt['dir']['results'], 'distances', savename), index = False)
 
    
## Correlate output layer representations between expertise and script
def stats_correlate_experiments(opt, distances_alexnet, distances_cornet):
    """
    Correlate the distance matrices of AlexNet instances, CORnet instances, and 
    human participants from VBE, performing non-parametric stats (permutations). 
    
    Should get 'average-categories' as input for the DNN data.
    
    For simplicity, VBE data is hard-coded (maybe one day I''ll fix this)
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    distances_alexnet (str): name of the distances to load, refering to the 
                             expert group (categories-level)
                            
    distances_cornet (str): name of the distances to load, refering to the 
                              control group (categories-level)
    
    Outputs
    -------
    None, but stats csv files are created in outputs/results/clustering

    """

    ## Load distances for alexnet
    alexnets = load_extraction(os.path.join(opt['dir']['results'], 'distances', distances_alexnet))
    
    # Get filename information (bad code, I know)
    fileinfo = distances_alexnet.split('_training')[0]
    savename = f'{fileinfo}_test-VBE_epoch-last_data-distances_analysis-correlations-with-vbe.csv'
    
    # Extract groups and pairs to compare, to ease iterations 
    matrices = {}
    matrices['alx_br'] = {}
    
    last_layer = list(alexnets['sub-0']['LT'].keys())[-1]
    for s in opt['subjects']:
        matrices['alx_br'][f'sub-{s}'] = alexnets[f'sub-{s}']['BR'][last_layer]

        
    ## Load distances for cornet
    cornets = load_extraction(os.path.join(opt['dir']['results'], 'distances', distances_cornet))
    
    # Extract groups and pairs to compare, to ease iterations 
    matrices['cor_br'] = {}
    
    last_layer = list(cornets['sub-0']['LT'].keys())[-1]
    
    for s in opt['subjects']:
        matrices['cor_br'][f'sub-{s}'] = cornets[f'sub-{s}']['BR'][last_layer]
        

    ## Load distances for human subjects
    # Needs some data wrangling to transpose as the DNNs
    # pathname /Users/cerpelloni/Documents/GitHub/PHD/VBS_data/inputs/datasets/decoding-pairwise_modality-within_group-all_space-IXI549Space_rois-expansion_nbvoxels-43.csv
    distances_humans = pd.read_csv('../../inputs/datasets/decoding-pairwise_modality-within_group-all_space-IXI549Space_rois-expansion_nbvoxels-43.csv')
    
    # Claude suggestion to re-order decoding accuracies
    distances_humans = distances_humans[distances_humans["decodingCondition"].str.startswith("b") &
                                        distances_humans["decodingCondition"].str.match(r"b\w+_v_b\w+")]

    # The 4 conditions involved, in the order you want the matrix indexed
    conditions = ["brw", "bpw", "bnw", "bfs"]
    
    def build_matrix(sub_df, conditions):
        n = len(conditions)
        mat = np.zeros((n, n))
        lookup = dict(zip(sub_df["decodingCondition"], sub_df["accuracy"]))
        for i in range(n):
            for j in range(i + 1, n):
                key1 = f"{conditions[i]}_v_{conditions[j]}"
                key2 = f"{conditions[j]}_v_{conditions[i]}"
                val = lookup.get(key1, lookup.get(key2, np.nan))
                mat[i, j] = val
                mat[j, i] = val
        return mat
    
    # Build one matrix per subject
    human_mat = {}
    for sub_id, sub_df in distances_humans.groupby("subID"):
        human_mat[sub_id] = build_matrix(sub_df, conditions)
        
    # Rename subjects to sub-0 ... sub-5, in ascending order of original ID
    sorted_ids = sorted(human_mat.keys())
    human_mat = {f"sub-{i}": human_mat[orig_id] for i, orig_id in enumerate(sorted_ids)}

    matrices['hum_br'] = human_mat
    
    
    ## Define the comparisons to make
    comparisons = [['alx_br', 'hum_br'], 
                   ['cor_br', 'hum_br']]
    
    # Initialize results to store observed correlations and p values
    results = []
    
    
    ## Correlate distances, using permutations 
    # Iterate through the comparisons
    for c, comp in enumerate(comparisons):
        
        # Pick the conditions
        g1name = comp[0]
        g2name = comp[1]
        
        g1 = matrices[g1name]
        g2 = matrices[g2name]
        
        # Init arrays for groups correlations and null distributions
        s1g2corr = np.zeros([len(opt['subjects']), 1])
        s2g1corr = np.zeros([6, 1])
        
        s1g2null = np.zeros([len(opt['subjects']), 10000])
        s2g1null = np.zeros([6, 10000])
        
        # Compare each subject of group 1 against the average of group 2
        for s1, sub1 in enumerate(g1.keys()):
            
            # Get subject matrix
            s1mat = g1[sub1]
            
            # Concatenate the matrices to average
            subs = list(g2.values())
                
            # Get average of group 2
            g2mat = np.mean(subs, axis = 0)
            
            # Extract offdiagonal for both subject and group
            s1tri = s1mat[np.tril_indices(s1mat.shape[0], k = -1)]
            g2tri = g2mat[np.tril_indices(g2mat.shape[0], k = -1)]
            
            # Compute correlation and store it 
            s1g2corr[s1] = np.array(pearsonr(s1tri, g2tri)[0])
            
            # Create null distribution
            s1g2null[s1,:] = compute_permutations(s1tri, g2tri, 10000)
            
        # Compare each subject of group 1 against the average of group 2
        for s2, sub2 in enumerate(g2.keys()):
            
            # Get subject matrix
            s2mat = g2[sub2]
            
            # Concatenate the matrices to average
            subs = list(g1.values())
              
            # Get group average from selected subjects
            g1mat = np.mean(subs, axis = 0)
            
            # Extract offdiagonal for both subject and group
            s2tri = s2mat[np.tril_indices(s2mat.shape[0], k = -1)]
            g1tri = g1mat[np.tril_indices(g1mat.shape[0], k = -1)]
            
            print(s2tri)

            # Compute correlation and store it 
            s2g1corr[s2] = np.array(pearsonr(s2tri, g1tri)[0])
            
            # Create null distribution
            s2g1null[s2,:] = compute_permutations(s2tri, g1tri, 10000)
            
        # Make grand averages of correlations and of null distributions
        g1g2corr = np.mean([np.mean(s1g2corr), 
                            np.mean(s2g1corr)])
        g1g2null = np.mean([np.mean(s1g2null, axis = 0), 
                            np.mean(s2g1null, axis = 0)], axis = 0)
        
        # Compute p-value
        g1g2pval = np.sum(g1g2corr <= g1g2null) / len(g1g2null)
    
        # Add results to table
        results.append({'group1': g1name,
                        'group2': g2name,
                        'correlation': g1g2corr,
                        'pval_uncorr': g1g2pval})
        
    # Convert the results to a DataFrame
    results = pd.DataFrame(results)
    
    # Correct p-values for False Detection Rate (FDR-corr)
    _, corrected = fdrcorrection(results['pval_uncorr'], alpha = 0.05, method = 'indep')
    results['pval_fdr'] = corrected

    # Save results 
    results.to_csv(os.path.join(opt['dir']['results'], 'distances', savename), index = False)
    
    
## Compute one value of dissimilarity for the whole layer
def stats_dissimilarity_scores(opt, model_name, training, test, method):
    """
    Compute one value of dissimilarity for each subject / script / layer of a 
    given network architecture
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    model_name (str): the model refernce (whether 'alexnet' or 'cornet') to 
                         load the correct activations and to save the reuslts properly
    
    training (str): whether the network was trained on Latin+Brialle dataset, 
                    on Latin+Line, or Latin alone. Determines expertise 
                         
    test (str): the expertiment that is being analysed (VBE or VBT)
    
    method (str): the method used to compute distances, usually either 'euclidian'
                  or 'correlation'
    
    Outputs
    -------
    None, but saves results in outputs/results/distances 
    
    """
    
    # Convert training into more-readable experitse
    if training == 'LT': expertise = 'naive'
    else: expertise = 'expert' 
    
    # Initialize storage of dissimilarity scores for each script and layer
    dissimilarities = pd.DataFrame(columns = ['sub', 'expertise', 'script', 'layer', 'dissimilarity'])
    
    # Browse each subject
    for s, subject in enumerate(opt['subjects']):
        
        # Specify the file to extract and load it 
        filename = f'model-{model_name}_sub-{s}_training-{training}_test-{test}_epoch-last_data-distances_method-{method}.pkl'
        filepath = os.path.join(opt['dir']['results'], 'distances', filename)
    
        distances = load_extraction(filepath)
        
        # Browse scripts and layers 
        for c, scr in enumerate(distances.keys()):
            
            for l, layer in enumerate(distances[f'{scr}'].keys()):
                
                # Average distances within a layer and script into a single value
                diss = np.mean(distances[f'{scr}'][f'{layer}'])
                
                # Combine information into one entry for the output csv file
                entry = pd.DataFrame([[s, expertise, scr, layer, diss]], 
                                     columns = dissimilarities.columns)
                
                # Concatenate the entry to the full table
                dissimilarities = pd.concat([dissimilarities, entry], ignore_index = True)
            
    # Set path and save the dissimilarity scores
    filepath = os.path.join(opt['dir']['results'], 'distances', 
                            f'model-{model_name}_training-{training}_test-{test}_data-dissimilarity-scores-{method}.csv')
    
    dissimilarities.to_csv(filepath, index = False)



### ---------------------------------------------------------------------------
### Support functions - computations

## From the clusters of a matrix, compute the clustering measure
def compute_clustering(i, j, ij): 
    """
    Compute the clustering measure (normalized) between two clusters i and j, and 
    their intersection ij 
    
    Parameters
    ----------
    i (array): the first cluster
    
    j (array): the second cluster
    
    ij (array): the intersection of the two clusters
    
    Outputs
    -------
    clustering (float): the resulting difference, between 0 and 1
    
    """
    
    # Clustering = (mean(i,j) - mean(i, j)) / (mean(i,j) + mean(i, j))
    mean_ij = np.mean(ij)
    mean_i = np.mean(i)
    mean_j = np.mean(j)
    mean_i_j = (mean_i + mean_j)/2
    
    cl = (mean_ij - mean_i_j) / np.mean([mean_i, mean_j, mean_ij])
    
    return cl


## From activations, make averages for visualization porpuses
def stats_average_categories(opt, model_name, training, test, method):
    """
    Extract the average activation for each category from each dissimilarity 
    matrix across layers and subjects. 
    - load the activations
    - iterate through the layers 
    - average activations for a given "block" in the RDM 
    - save results to csv file
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    model_name (string): the model refernce (whether 'alexnet' or 'cornet') to 
                         load the correct activations and to save the reuslts properly
    
    training (str): whether the network was trained on Latin+Brialle dataset, 
                    on Latin+Line, or Latin alone. Determines expertise 
                         
    test (str): the expertiment that is being analysed (VBE or VBT)
    
    Outputs
    -------
    None
    
    """
    
    # Specify type of experiment and relative stimuli
    if test == 'VBE':   stimuli_spec = 'test_vbe'
    elif test == 'VBT': stimuli_spec = 'text_vbt'
    else: print('ERROR: experiment not found')
    
    # Load labels (missing from the distance matrix) 
    labels = pd.read_csv(os.path.join(opt['dir']['inputs'], 'words', f'{stimuli_spec}_labels.csv'))
    
    # Extract classes (unique initial parts of the labels, e.g. RW - PW - NW - FS)
    classes = list(dict.fromkeys(labels["Labels"].str.split("_").str[0]))
    
    # Initialize storage of clustering values for each script and layer
    averages_dict = {}
    
    # Browse each subject
    for s, subject in enumerate(opt['subjects']):
        
        # Initialize subject-specific storage
        averages_dict[f'sub-{s}'] = {}
        
        # Specify the file to extract and load it 
        filename = f'model-{model_name}_sub-{s}_training-{training}_test-{test}_epoch-last_data-distances_method-{method}.pkl'
        filepath = os.path.join(opt['dir']['results'], 'distances', filename)
    
        activations = load_extraction(filepath)
        
        # Browse each script 
        # (should be LT and BR, but who knows where this project will end)
        for c, scr in enumerate(activations.keys()):
            
            # Initialize script-specific storage
            averages_dict[f'sub-{s}'][f'{scr}'] = {}
        
            # Browse each layer of the network
            for l, layer in enumerate(activations[f'{scr}'].keys()):
                                
                # Get the matrix for easier coding 
                matrix = activations[f'{scr}'][f'{layer}']
                
                # Initialize matrix with average results 
                averages = np.zeros((4, 4), dtype = float)
                        
                # Iterate through the categories of stimuli for which we compute clustering
                for i, i_cat in enumerate(classes): 
                    
                    # Find the indexes of the labels corresponding to this class
                    i_idxs = labels.index[labels["Labels"].str.startswith(f'{i_cat}')].tolist()
                    i_min = i_idxs[0]
                    i_max = i_idxs[-1] +1
                    
                    for j, j_cat in enumerate(classes): 
                                        
                        # Find the indexes of the labels corresponding to this class
                        j_idxs = labels.index[labels["Labels"].str.startswith(f'{j_cat}')].tolist()
                        j_min = j_idxs[0]
                        j_max = j_idxs[-1] +1
                        
                        # Extract groups of distances based on class indexes
                        cluster_ij = matrix[j_min:j_max, i_min:i_max]
                        
                        # Average the group
                        avg_ij = np.mean(cluster_ij)
        
                        # Add to matrix
                        averages[i,j] = avg_ij 
                    
                # Assign average matrix to the corresponding dictionary entry 
                averages_dict[f'sub-{s}'][f'{scr}'][f'{layer}'] = averages
                
    # Save individual and averaged data
    save_single_extraction(opt, 
                           averages_dict, 
                           model_name, 
                           'all', 
                           training, 
                           test,
                           'last',
                           'distances', 
                           f'distances_average-categories_method-{method}')

       
## Average the classes RDMs across subjects 
def stats_average_subjects(opt, model_name, training, test, method):
    """
    Average the category-level matrices of activation dissimilarity across subjects
    - load the activations
    - iterate through the layers 
    - average activations for a given "block" in the RDM 
    - save results to csv file
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    model_name (string): the model refernce (whether 'alexnet' or 'cornet') to 
                         load the correct activations and to save the reuslts properly
    
    training (str): whether the network was trained on Latin+Brialle dataset, 
                    on Latin+Line, or Latin alone. Determines expertise 
                         
    test (str): the expertiment that is being analysed (VBE or VBT)
    
    Outputs
    -------
    None
    
    """
    
    # Load the category averages 
    # Specify the file to extract and load it 
    filename = f'model-{model_name}_sub-all_training-{training}_test-{test}_epoch-last_data-distances_average-categories_method-{method}.pkl'
    filepath = os.path.join(opt['dir']['results'], 'distances', filename)

    averages = load_extraction(filepath)
    
    # Create script dictionary with averages across subjects
    sub_averages = {'LT': {}, 'BR': {}}
    
    # Browse each script 
    # (should be LT and BR, but who knows where this project will end)
    for c, scr in enumerate(averages['sub-0'].keys()):
    
        # For each layer 
        # Browse each layer of the network
        for l, layer in enumerate(averages['sub-0'][f'{scr}'].keys()):
        
            # Latin script: extract matrices for every subject at a given layer
            matrices = [averages[f'sub-{s}'][f'{scr}'][f'{layer}'] for s, sub in enumerate(opt['subjects'])]
        
            # Convert to numpy and average
            array = np.array(matrices)  
            average = np.mean(array, axis = 0)
            
            # Assign to dictionary
            sub_averages[f'{scr}'][f'{layer}'] = average
            
    # Save averaged data
    save_single_extraction(opt, 
                           sub_averages, 
                           model_name, 
                           'all', 
                           training, 
                           test,
                           'last',
                           'distances', 
                           f'distances_average-subjects_method-{method}')


## Compute permutations on correlationsbetween distances and model
def compute_permutations(subject, model, permutations):
    """
    Shuffles the subject data and computes permutations for the correlation 
    between a single (shuffled) subject and a model

    Parameters
    ----------
    subject (array): vector of the subject's distances
    
    model (array): vector of the model's theoretical activations 
                              
    permutations (int): number of cycles

    Outputs
    -------
    null_distribution (array): correlations for every permutation
    """
    
    # Set up random generator
    rng = np.random.default_rng(None)

    # Ensure data is in numpy format
    subject = np.asarray(subject)
    model = np.asarray(model)

    # Generate null distribution by permuting the subject
    null_distribution = np.empty(permutations)
    
    for i in range(permutations):
        
        # Randomly permute the subject vector (keeping model fixed)
        subject_permuted = rng.permutation(subject)

        # Compute correlation between subject and permuted model
        null_distribution[i], _ = pearsonr(subject_permuted, model)

    return null_distribution


## Find files for multiple epochs
def find_epoch_files(folder, model_name, subject, training, test, data): 
    """
    Search for files matching a specific pattern in the given folder.
    
    Parameters:
        folder (str): Path to the folder.
        m, s, tr, te, e, d (Optional[str]): Filter values for model, subject, training, test, epoch, and data.

    Returns:
        List[str]: List of matching filenames.
    """
    def val_or_wildcard(val):
        
        # Escape dashes to match literally, since dash can be special in regex
        return re.escape(val) if val is not None else r"[^_]+"

    epoch = None

    pattern = (rf"model-{val_or_wildcard(model_name)}_"
               rf"sub-{val_or_wildcard(subject)}_"
               rf"training-{val_or_wildcard(training)}_"
               rf"test-{val_or_wildcard(test)}_"
               rf"epoch-{val_or_wildcard(epoch)}_"
               rf"data-{val_or_wildcard(data)}\.pkl")

    regex = re.compile(pattern)

    return [f for f in os.listdir(folder) if regex.fullmatch(f)]



### ---------------------------------------------------------------------------
### Saving functions

## Save clustering values as csv
def save_clustering(opt, values, matrix, subject, model_name, training, test, method):
    """
    Save clustering compputed for individual pairs of conditions, for full matrices, 
    for layer averages across subjects 
    
    Parameters
    ----------
    opt (dict): output of vbs_option() containing the paths of the IODA folder 
    
    values (DataFrame): the scores for single pairs of classes
    
    matrix (DataFrame): the scores averaged across pairs, one value per RDM
    
    subject (DataFrame): the scores averaged across pairs and subjects, one
                         value per script and layer
                         
    model_name (str): the model reference (whether 'alexnet' or 'cornet')
    
    training (str): whether the network was trained on Latin+Brialle dataset, 
                    on Latin+Line, or Latin alone. Determines expertise 
                         
    test (str): the expertiment that is being analysed (VBE or VBT)
    
    Outputs
    -------
    None, but data-clustering csv files are created in outputs/results/clustering

    """
    
    # Set path and common filename
    filename = f'model-{model_name}_training-{training}_test-{test}_data-clustering'
    filepath = os.path.join(opt['dir']['results'], 'clustering', filename)
    
    # Save single comparisons
    values.to_csv(f'{filepath}-values_method-{method}.csv', index = False)
    
    # Save averages across comparisons
    matrix.to_csv(f'{filepath}-matrices_method-{method}.csv', index = False)
    
    # Save averages across subjects
    subject.to_csv(f'{filepath}-averages_method-{method}.csv', index = False)
    


    
    
    
    
    
    
    
    
    
    
    
    
    
    
    