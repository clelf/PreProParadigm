"""Correlations between models.
Quantity assessed on: log p(true deviant position | history)
Careful: only at positions of the deviants analysed in the response analyses, i.e. valid RT
All runs of all pilot participants pooled together.

Two figures:
- models x models matrix of the correlations on the pooled deviants, with hierarchical clustering of the models, using
  1 - correlation as the distance
- one models x models matrix per participant (that participant's deviants only), the models in the order of the
  clustering of the pooled matrix

The model predictions on the pilot runs are read from the files saved by pilot_power_analysis_new.py.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

# model_RTs.py and BehavExpDataGen/ are in the project root, one level above this script's folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# figure_metadoc.py is in the workspace root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from figure_metadoc import log_figure_metadata
from model_RTs import prepare_trials_data, load_logs
from BehavExpDataGen.utils import FIRST_TIMESTEP_KEPT, get_run_log_probabilities_and_rts


def plot_participant_model_correlations(correlation_matrix, sub, n_deviants, correlation_method):
    """Heatmap of the correlations between the models' log p in one participant, in the order of correlation_matrix.
    Returns the figure."""
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(correlation_matrix, cmap='vlag', vmin=-1, vmax=1, center=0, annot=True, fmt='.2f',
                annot_kws={'fontsize': 7}, square=True, ax=ax)
    ax.set_title(f'sub-{sub}: {correlation_method} correlation of log p(d_k = true d_k) between models\n'
                 f'(all runs mixed, {n_deviants} deviants analysed)')
    fig.tight_layout()
    return fig


def plot_pooled_model_correlations(correlation_matrix, correlation_method, n_participants, n_deviants):
    """Clustermap of the correlations between the models' log p on the deviants of all participants pooled, with the
    models clustered using 1 - correlation as the distance (average linkage). Returns the seaborn ClusterGrid."""
    model_linkage = linkage(squareform(1 - correlation_matrix.to_numpy(), checks=False), method='average')
    grid = sns.clustermap(correlation_matrix, row_linkage=model_linkage, col_linkage=model_linkage,
                          cmap='vlag', vmin=-1, vmax=1, center=0, annot=True, fmt='.2f',
                          annot_kws={'fontsize': 7}, figsize=(14, 14))
    grid.figure.suptitle(f'{correlation_method} correlation of log p(d_k = true d_k) between models\n'
                         f'(all runs of {n_participants} participants pooled, {n_deviants} deviants analysed)', y=1.02)
    return grid


if __name__ == '__main__':

    ### Settings

    # Pilot cohort
    subjects = ['11', '12', '13']
    session_num = 1
    n_runs = 4
    pilot_trials_dir = '/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavModeling/triallists_logfiles2clem'
    pilot_logfiles_dir = '/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavModeling/logfiles2clem'
    pilot_predictions_dir = Path('/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavExpDataGen/pilot_model_preds')
    results_dir = Path('/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavExpDataGen/pilot_power_analysis_results/all_runs_together')

    # Pilot trial selection, as in pilot_power_analysis_new.py (LOG_RT also leaves out RTs of 0)
    LOG_RT = True
    CORRECT_TRIALS_ONLY = False
    CORRELATION_METHOD = 'pearson'

    results_dir.mkdir(parents=True, exist_ok=True)

    ### Log p of each model at the deviants analysed, all runs of a participant mixed
    fitted_data = {}  # sub -> df of the log p of each model and the log RT at the deviants analysed
    for sub in subjects:
        trials_df = prepare_trials_data(f'{pilot_trials_dir}/sub-{sub}_ses-{session_num}_trials.csv')
        logs_df = load_logs(pilot_logfiles_dir, sub, session_num, filter=False, n_run=n_runs)
        sub_runs = []
        for run_n in range(n_runs):
            run_trials_df = trials_df[trials_df['run_n'] == run_n].reset_index(drop=True)
            predictions_path = pilot_predictions_dir / f'model_predictions_sub-{sub}_ses-{session_num}_run-{run_n}.csv'
            sub_runs.append(get_run_log_probabilities_and_rts(predictions_path, run_trials_df, logs_df,
                                                              FIRST_TIMESTEP_KEPT, LOG_RT, CORRECT_TRIALS_ONLY))
        fitted_data[sub] = pd.concat(sub_runs, ignore_index=True)
    pooled_data = pd.concat(fitted_data.values(), ignore_index=True)
    models = [column for column in pooled_data.columns if column not in ['trial_no', 'rt', 'correct']]

    ### Correlations between models on the deviants of all participants pooled, and in each participant
    pooled_correlation_matrix = pooled_data[models].corr(method=CORRELATION_METHOD)
    correlation_matrices = {sub: fitted_data[sub][models].corr(method=CORRELATION_METHOD) for sub in subjects}

    ### All participants pooled, with the models clustered
    grid = plot_pooled_model_correlations(pooled_correlation_matrix, CORRELATION_METHOD, len(subjects),
                                          len(pooled_data))
    figure_path = results_dir / f'pooled_model_correlations_{CORRELATION_METHOD}.png'
    grid.savefig(figure_path, dpi=150)
    log_figure_metadata(figure_path, __file__, False)
    plt.close(grid.figure)
    clustered_models = [models[i] for i in grid.dendrogram_row.reordered_ind]

    ### Each participant, models in the clustered order of the pooled matrix
    for sub in subjects:
        fig = plot_participant_model_correlations(correlation_matrices[sub].loc[clustered_models, clustered_models],
                                                  sub, len(fitted_data[sub]), CORRELATION_METHOD)
        figure_path = results_dir / f'model_correlations_{CORRELATION_METHOD}_sub-{sub}.png'
        fig.savefig(figure_path, dpi=150)
        log_figure_metadata(figure_path, __file__, False)
        plt.close(fig)

    # Correlation matrices of each participant and of all participants pooled, models in the clustered order
    all_correlation_matrices = {**{f'sub-{sub}': matrix for sub, matrix in correlation_matrices.items()},
                                'all participants pooled': pooled_correlation_matrix}
    pd.concat({name: matrix.loc[clustered_models, clustered_models]
               for name, matrix in all_correlation_matrices.items()},
              names=['participant', 'model']).to_csv(results_dir / f'model_correlations_{CORRELATION_METHOD}.csv')

    print(f"Figures and correlations: {results_dir}")
