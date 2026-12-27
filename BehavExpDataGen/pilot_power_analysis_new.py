""" ...
"""

import functools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

# model_RTs.py, audit_gm.py, models/ and BehavExpDataGen/ are in the project root, one level above this script's folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# figure_metadoc.py is in the workspace root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from figure_metadoc import log_figure_metadata
from audit_gm import HierarchicalAuditGMCorrectedStates
from model_RTs import prepare_trials_data, load_logs
from BehavExpDataGen.data_generation_core import get_generated_run_log_probabilities
from BehavExpDataGen.utils import (
    N_TONES,
    FIRST_TIMESTEP_KEPT,
    save_all_model_predictions,
    get_kept_deviant_mask,
    get_run_log_probabilities_and_rts,
    get_rt_fit,
    get_r2_of_summed_log_likelihood_gain,
    get_unshared_variance,
    get_probability_model_preferred,
    get_probability_true_model_preferred,
    get_required_trials_per_run,
    simulate_models_logRTs,
)


if __name__ == '__main__':

    ### Settings

    # Pilot cohort
    subjects = ['11', '12', '13']
    session_num = 1
    n_runs = 4
    pilot_trials_dir = '/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavModeling/triallists_logfiles2clem'
    pilot_logfiles_dir = '/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavModeling/logfiles2clem'
    pilot_predictions_dir = Path('/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavExpDataGen/pilot_model_preds')

    # Fit of log RT, all runs of a participant mixed (one intercept, b and sigma^2 per participant)
    results_dir = Path('/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavExpDataGen/pilot_power_analysis_results/all_runs_together')
    
    # Model settings
    pi_rules = np.array([[0.85, 0.15], [0.15, 0.85]])  # TODO: [[0.85, 0.15], [0.15, 0.85]] (HAudIn default) or [[0.8, 0.2], [0.2, 0.8]] (pilot RT figures)?
    pi_cues = np.array([[0.8, 0.2], [0.2, 0.8]])
    pilot_cue_to_index = {'cue_1': 1, 'cue_2': 0}  # TODO: pilot cue_1 goes with rule 1 -> {'cue_1': 1, 'cue_2': 0}? (to check)
    estimate_process_noise = True
    estimate_b_as_mean_filtered_state = True
    min_transitions_before_PE = [24, 3]
    max_tau_relative_change = 0.3  # TODO
    # Existing prediction files are reused; set True to compute them again (e.g. after changing the model settings)
    OVERWRITE_PILOT_PREDICTIONS = False

    # Pilot trial selection
    LOG_RT = True
    CORRECT_TRIALS_ONLY = False  # TODO: correct trials only, or all trials with a valid RT?

    # Criterion: the true model is preferred over another model if its R^2 is higher
    TARGET_PROBABILITY = 0.95
    # Total numbers of trials analysed in a participant, divided equally between n_runs runs (multiples of n_runs)
    n_trials_total_values = list(range(20, 420, 20))

    # Simulated log RTs (noise samples) for each total number of trials and each set of sequences
    N_SIMULATIONS = 2000
    RANDOM_SEED = 11  # TODO

    # Generated sequences: each set has one sequence per pilot run of the worst-case participant, with the parameters of
    # that run
    N_SEQUENCE_SETS = 100
    si_stat = 0.1  # stationary standard deviation of the processes in the pilot
    init = 'TN_3'
    gm_class = HierarchicalAuditGMCorrectedStates
    BALANCED = False  # True: balanced rules and deviant positions, very long to sample
    cue_prob = 0.8
    cues = ['cue_1', 'cue_2']  # cues[0] goes with the first rule
    generated_cue_to_index = {'cue_1': 0, 'cue_2': 1}
    generated_sequences_dir = Path('/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavExpDataGen/power_analysis_sequences')
    # Existing log p of the generated sequences are reused; set True to generate them again (e.g. after changing the
    # model or sequence settings)
    OVERWRITE_GENERATED_SEQUENCES = False
    N_JOBS = 8  # sequences generated in parallel

    CHECK_BEST_MODEL_AS_TRUE_MODEL = True
    CHECK_EXPRESSION_WITH_SIMULATED_RTS = True
    PLOT_REQUIRED_TRIALS = True
    PLOT_PROBABILITY_TRUE_MODEL_PREFERRED = True

    results_dir.mkdir(parents=True, exist_ok=True)
    generated_sequences_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    ### Step 1: model predictions and log p on each pilot run, next to the log RTs
    pilot_runs = {}  # (sub, run_n) -> df of the log p of each model and the log RT at the deviants analysed
    analysed_fractions = []  # fraction of the kept deviants of each run that are analysed (valid RT, correct)
    for sub in subjects:
        trials_df = prepare_trials_data(f'{pilot_trials_dir}/sub-{sub}_ses-{session_num}_trials.csv')
        logs_df = load_logs(pilot_logfiles_dir, sub, session_num, filter=False, n_run=n_runs)
        for run_n in range(n_runs):
            run_trials_df = trials_df[trials_df['run_n'] == run_n].reset_index(drop=True)
            predictions_path = pilot_predictions_dir / f'model_predictions_sub-{sub}_ses-{session_num}_run-{run_n}.csv'
            if OVERWRITE_PILOT_PREDICTIONS or not predictions_path.exists():
                save_all_model_predictions(run_trials_df, predictions_path, pilot_cue_to_index, estimate_process_noise,
                                           estimate_b_as_mean_filtered_state, min_transitions_before_PE,
                                           max_tau_relative_change, pi_rules, pi_cues)
            run_df = get_run_log_probabilities_and_rts(predictions_path, run_trials_df, logs_df, FIRST_TIMESTEP_KEPT,
                                                       LOG_RT, CORRECT_TRIALS_ONLY)
            pilot_runs[(sub, run_n)] = run_df
            analysed_fractions.append(
                len(run_df) / get_kept_deviant_mask(run_trials_df['contexts'], FIRST_TIMESTEP_KEPT).sum())
    models = [column for column in pilot_runs[(subjects[0], 0)].columns if column not in ['trial_no', 'rt', 'correct']]

    # Fitted data sets of each participant: sub: df of the log p and log RTs
    fitted_data = {sub: pd.concat([pilot_runs[(sub, run_n)] for run_n in range(n_runs)],
                                                    ignore_index=True)
                        for sub in subjects}

    ### Step 2: fits of log RT on each model's log p, and best-fitting model of each participant
    pilot_fit_records = []
    for sub in subjects:
        for model in models:
            fit = get_rt_fit(fitted_data[sub][model].to_numpy(), fitted_data[sub]['rt'].to_numpy())
            pilot_fit_records.append({'sub': sub, 'model': model, **fit})
    pilot_fits_df = pd.DataFrame.from_records(pilot_fit_records)
    pilot_fits_df.to_csv(results_dir / 'pilot_rt_fits.csv', index=False)

    # Best-fitting model of each participant, get: r2; b; sigma^2
    best_model_records = []
    for sub in subjects:
        sub_fits_df = pilot_fits_df[pilot_fits_df['sub'] == sub]
        best_model = sub_fits_df.groupby('model')['R2'].sum().idxmax()
        best_model_fits_df = sub_fits_df[sub_fits_df['model'] == best_model]
        best_model_records.append({'sub': sub, 'best_model': best_model,
                                           'b': best_model_fits_df['b'].item(), # mean is effectless when taking all runs together
                                           'intercept': best_model_fits_df['intercept'].item(),
                                           'residual_variance': best_model_fits_df['residual_variance'].item(),
                                           'R2': best_model_fits_df['R2'].item()})
                  

    best_models_df = pd.DataFrame.from_records(best_model_records)
    best_models_df.to_csv(results_dir / 'pilot_best_models.csv', index=False)
    print(best_models_df.to_string())

    # Worst case: lowest R^2 of the best-fitting models.
    worst_case_r2 = best_models_df['R2'].min()
    worst_case_model = best_models_df[best_models_df['R2']==worst_case_r2]['best_model'].item()
    worst_participant = best_models_df[best_models_df['R2']==worst_case_r2]['sub'].item()
    print(f"Worst R^2 of the best-fitting models: {worst_case_r2:.3f}")
    print(f"Worst participant: {worst_participant}")

    ### Step 3: assume that the worst-case model is the true model of the worst-case participant, 
    # simulate log RTs for different total numbers of trials, fit all models to them, 
    # and get the probability that the true model is preferred over each other model
    select_models = ['HAudIn',
                     'LI, rule prior',
                     'dist. avg all stds, rule prior',
                     'dist. first, rule prior',
                     'dist. last',
                     'dist. avg trial',
                     'prior | prev. rule, cue, prev. stds']
    if worst_case_model not in select_models:
        raise ValueError(f"The worst-case model ({worst_case_model}) has to be one of select_models")

    # Log p of each model on generated sequences, long enough for the largest total number of trials
    n_trials_per_sequence = FIRST_TIMESTEP_KEPT // N_TONES + max(n_trials_total_values) // n_runs
    generated_log_probabilities_path = generated_sequences_dir / (
        f'log_probabilities_sub-{worst_participant}_{N_SEQUENCE_SETS}sets_{n_trials_per_sequence}trials.csv')
    if OVERWRITE_GENERATED_SEQUENCES or not generated_log_probabilities_path.exists():
        worst_participant_trials_df = prepare_trials_data(
            f'{pilot_trials_dir}/sub-{worst_participant}_ses-{session_num}_trials.csv')
        sequence_tasks = []
        for sequence_set_n in range(N_SEQUENCE_SETS):
            for run_n in range(n_runs):
                pilot_run_row = worst_participant_trials_df[worst_participant_trials_df['run_n'] == run_n].iloc[0]
                sequence_tasks.append({'sequence_set_n': sequence_set_n,
                                       'run_n': run_n,
                                       'sequence_seed': RANDOM_SEED + 1000 * sequence_set_n + run_n,
                                       'run_parameters': {'tau_std': pilot_run_row['tau_std'],
                                                          'mu_cond': pilot_run_row['lim_std'],
                                                          'dev_cond': np.sign(pilot_run_row['d']),
                                                          'd': np.abs(pilot_run_row['d']),
                                                          'si_stat': si_stat,
                                                          'si_r': pilot_run_row['sigma_r']}})
        model_settings = {'cue_to_index': generated_cue_to_index,
                          'estimate_process_noise': estimate_process_noise,
                          'estimate_b_as_mean_filtered_state': estimate_b_as_mean_filtered_state,
                          'min_transitions_before_PE': min_transitions_before_PE,
                          'max_tau_relative_change': max_tau_relative_change,
                          'pi_rules': pi_rules,
                          'pi_cues': pi_cues}
        get_sequence_log_probabilities = functools.partial(
            get_generated_run_log_probabilities, n_trials=n_trials_per_sequence, gm_class=gm_class, init=init,
            balanced=BALANCED, cue_prob=cue_prob, cues=cues, sequences_dir=generated_sequences_dir,
            model_settings=model_settings)
        print(f"Generating {len(sequence_tasks)} sequences of {n_trials_per_sequence} trials")
        with Pool(N_JOBS) as pool:
            generated_runs = pool.map(get_sequence_log_probabilities, sequence_tasks, chunksize=1)
        pd.concat(generated_runs, ignore_index=True).to_csv(generated_log_probabilities_path, index=False)
    generated_log_probabilities_df = pd.read_csv(generated_log_probabilities_path)

    # Assuming that the worst-case model is true, for each other model:
    # H0: the other model is true
    # H1: the worst-case model is true
    # Power: p(worst-case model is preferred | worst-case model is true) = 1 - beta
    power_records = []
    for n_trials_total in n_trials_total_values:
        for sequence_set_n, sequence_set_df in generated_log_probabilities_df.groupby('sequence_set_n'):
            # First trials of each run, all runs mixed
            log_probabilities_df = sequence_set_df.groupby('run_n').head(n_trials_total // n_runs)[select_models]
            # All models are fitted to the same simulated log RTs: R^2 (simulations, models)
            _, simulated_r2s = simulate_models_logRTs(log_probabilities_df, worst_case_model, worst_case_r2,
                                                      N_SIMULATIONS, rng)
            simulated_r2s_df = pd.DataFrame(simulated_r2s, columns=select_models)
            for other_model in select_models:
                if other_model == worst_case_model:
                    continue
                power_records.append({'n_trials_total': n_trials_total, 'sequence_set_n': sequence_set_n,
                                      'true_model': worst_case_model, 'other_model': other_model,
                                      'power': get_probability_model_preferred(simulated_r2s_df[worst_case_model],
                                                                               simulated_r2s_df[other_model])})
    power_df = pd.DataFrame.from_records(power_records)
    power_df.to_csv(results_dir / 'power_worst_case_model.csv', index=False)

    # Mean power over the sets of sequences, and smallest total number of trials that reaches the target
    mean_power_df = power_df.groupby(['n_trials_total', 'other_model'])['power'].mean().reset_index()
    print(f"Power, true model: {worst_case_model} (R^2 = {worst_case_r2:.3f})")
    print(mean_power_df.pivot(index='n_trials_total', columns='other_model', values='power').round(3).to_string())
    print(f"Smallest total number of trials tested with a power of at least {TARGET_PROBABILITY}:")
    print(mean_power_df[mean_power_df['power'] >= TARGET_PROBABILITY]
          .groupby('other_model')['n_trials_total'].min().to_string())

    # Plot power as a function of the total number of trials
    if PLOT_PROBABILITY_TRUE_MODEL_PREFERRED:
        figure, ax = plt.subplots(figsize=(9, 6))
        sns.lineplot(data=power_df, x='n_trials_total', y='power', hue='other_model', ax=ax)
        ax.axhline(TARGET_PROBABILITY, color='gray', linestyle='--', label=f'target ({TARGET_PROBABILITY})')
        n_pilot_trials = len(fitted_data[worst_participant])
        ax.axvline(n_pilot_trials, color='gray', linestyle=':', label=f'pilot, sub-{worst_participant} ({n_pilot_trials})')
        ax.legend(title='other model')
        ax.set_xlabel('total number of trials analysed')
        ax.set_ylabel('power: p(true model preferred | true model)')
        ax.set_title(f'True model: {worst_case_model} (R^2 = {worst_case_r2:.3f}), all runs of sub {worst_participant} fitted together\n'
                     f'mean over {N_SEQUENCE_SETS} sets of sequences and 95% confidence interval')
        figure.tight_layout()
        figure_path = results_dir / 'power_worst_case_model.png'
        figure.savefig(figure_path, dpi=150)
        log_figure_metadata(figure_path, __file__, False)
        plt.close(figure)

    # Convert number of trials analyzed into number of trials tested
