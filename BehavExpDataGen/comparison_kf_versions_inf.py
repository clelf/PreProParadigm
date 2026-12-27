import os
import sys
import numpy as np
import pandas as pd

# model_RTs.py and BehavModeling/ are in the project root, one level above this script's folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_RTs import prepare_trials_data
from BehavModeling.visualize_inference import plot_inferred_and_true_states
from models.kalman_full import HAudIn, STD_ID, DEV_ID


if __name__ == "__main__":

    home_dir = '/home/clevyfidel/Documents/Workspace/PreProParadigm'
    kf_pred_dir = os.path.join(home_dir, 'BehavModeling/kalman_pred')
    fullinf_inf_dir = os.path.join(home_dir, 'BehavExpDataGen/fullinf_inf')
    figures_dir = os.path.join(home_dir, 'BehavExpDataGen/fullinf_inf_comparison_viz')
    os.makedirs(fullinf_inf_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # One file per subject: the 4 runs of the session combined (run_n 0-3, matching run_id of the old KF predictions)
    exp_input = os.path.join(home_dir, 'BehavModeling/triallists_logfiles2clem')

    # Optional panels of the figures, below the hidden state of the standard process (see plot_inferred_and_true_states)
    show_abstract_level_probabilities = True # filtered probabilities of the values of each abstract level (context, deviant position, rule), over their true values
    show_state_distributions = True # filtered distribution of the hidden state of both processes, over their true values
    show_estimate_use_start = True # vertical lines where the estimates of each process start being used
    show_parameter_estimates = True # estimates of tau, b and process noise variance at the end of each trial
    show_old_kf_tau_estimate = False # old KF tau estimates as a comparison line on the tau panel
    # Figure dimensions: width in inches, and factor applied to the height of every panel
    fig_width = 10
    panel_height_scale = 1

    subjects = ['11', '12', '13']
    sigma_r = 0.02
    # pi_rule = ... # Currently default: [0.85, 0.15]

    # Column index of HAudIn's pi_cues for each cue of the trial files
    cue_to_index = {'cue_1': 1, 'cue_2': 0}  # TODO: fill here

    # b estimated as the mean of the filtered state means (True) or by Eq. 31 of derivations-tb-edited.md (False)
    estimate_b_as_mean_filtered_state = True

    # Suffix
    suffix = "_start-truevals-statmean_tau-bound_b-mean-filtered"

    for sub in subjects:
        # Load experimental sequences (one session, 4 runs)
        trials = prepare_trials_data(os.path.join(exp_input, f'sub-{sub}_ses-1_trials.csv'))

        # Load "old" KF predictions (as a df), for the comparison of the tau estimates
        old_kf_df = pd.read_csv(os.path.join(kf_pred_dir, f'kalman_predictions_sub-{sub}_ses-1_sigma_r_{sigma_r}.csv'))

        for run_n in trials['run_n'].unique():
            run_trials = trials[trials['run_n'] == run_n].reset_index(drop=True)
            y = run_trials['observation'].to_numpy()
            q = run_trials['cue'].map(cue_to_index).to_numpy()

            # True generative parameters of this run (constant within a run), one value per process [std, dev]
            true_taus = run_trials.loc[0, ['tau_std', 'tau_dev']].to_numpy(dtype=float)
            true_process_noise_sds = run_trials.loc[0, ['sigma_q_std', 'sigma_q_dev']].to_numpy(dtype=float)
            # Stationary std of each process (sigma_stat, differs per run), from the stationarity condition sigma_q = sigma_stat * sqrt(2 tau - 1) / tau
            sigma_stat = 0.1 # To retrieve manually for subject 04-05-06
            # sigma_eff = sqrt(sigma_stat**2 + sigma_r**2), as in audit_gm.py
            # true_effective_sd = np.sqrt(sigma_stat ** 2 + sigma_r ** 2)
            # Initialize new-KF (cheat for now: true tau, true b, true process noise, and sigma_stat**2 as prior state variance)
            full_inf_config = {"y": y,
                               "q": q,
                               "estimate_process_noise": True,
                               "estimate_b_as_mean_filtered_state": estimate_b_as_mean_filtered_state,
                               "min_transitions_before_PE": (24, 3),
                               "prior_state_means": run_trials.loc[0, ['lim_std', 'lim_dev']].to_numpy(dtype=float), #  [y[0], y[0]],
                               "prior_state_vars": [sigma_stat ** 2, sigma_stat ** 2],
                               "tau_init": true_taus,
                               "b_init": run_trials.loc[0, ['lim_std', 'lim_dev']].to_numpy(dtype=float), # [y[0], y[0]],
                               "process_noise_init": true_process_noise_sds ** 2,
                               "max_tau_relative_change": 0.5}

            full_inf = HAudIn(**full_inf_config)

            # Run new full inference
            inf_states = full_inf.inference()

            # Store the inference outputs (they include the filtered hidden states, hat_x_{mean, var}_filtered_{std, dev})
            full_inf.save_inference(inf_states, os.path.join(fullinf_inf_dir, f'fullinf_inference_sub-{sub}_ses-1_run_{run_n}_tau_std_{true_taus[0]:g}{suffix}.csv'))

            # Old KF predictions of this run
            old_kf_run_df = old_kf_df[old_kf_df['run_id'] == run_n].reset_index(drop=True)
            if show_old_kf_tau_estimate:
                comparison_parameter_estimates = {'tau': [(old_kf_run_df['tau_hat_std'], 'purple', 'std_old')]}
            else:
                comparison_parameter_estimates = {}

            # True hidden state of each process, one column per process (index STD_ID / DEV_ID)
            true_states = np.zeros((len(run_trials), full_inf.N_ctx))
            true_states[:, STD_ID] = run_trials['state_std'].to_numpy(dtype=float)
            true_states[:, DEV_ID] = run_trials['state_dev'].to_numpy(dtype=float)

            # Inferred hidden state of the standard process: (mean, standard deviation, colour, label) per model
            inferred_std_states = [
                (inf_states['hat_x_mean_filtered_ctx'][:, STD_ID], np.sqrt(inf_states['hat_x_var_filtered_ctx'][:, STD_ID]), 'green', r'$\hat{x}_t^{\mathrm{std}}$ (new KF)'),
            ]
            plot_inferred_and_true_states(
                true_states=true_states,
                inferred_std_states=inferred_std_states,
                save_path=os.path.join(figures_dir, f'kf_versions_inf_sub-{sub}_ses-1_run_{run_n}_tau_std_{true_taus[0]:g}{suffix}.png'),
                title=f'sub-{sub}, run {run_n}',
                fig_width=fig_width,
                panel_height_scale=panel_height_scale,
                inference_model=full_inf,
                inference_states=inf_states,
                true_contexts=np.where(run_trials['contexts'], DEV_ID, STD_ID),
                true_dpos=run_trials['dpos'],
                true_rules=run_trials['rule'],
                true_parameters={'tau': true_taus,
                                 'b': run_trials.loc[0, ['lim_std', 'lim_dev']].to_numpy(dtype=float),
                                 'process_noise': true_process_noise_sds ** 2},
                comparison_parameter_estimates=comparison_parameter_estimates,
                show_abstract_level_probabilities=show_abstract_level_probabilities,
                show_state_distributions=show_state_distributions,
                show_estimate_use_start=show_estimate_use_start,
                show_parameter_estimates=show_parameter_estimates,
            )
