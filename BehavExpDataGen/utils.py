"""Functions of the pilot power analysis of the RT study (pilot-power_analysis.py).

- Model predictions on one sequence: HAudIn, leaky integrator (LI), heuristics and priors over the deviant position,
  saved as one CSV of per-tone predictions per sequence (save_all_model_predictions)
- Log p(true deviant position | history) of each model at each deviant (get_deviant_position_log_probabilities), the
  predictor of log RT
- Fit of log RT on one model's log p (get_rt_fit), and log-likelihood used to rank the models
  (get_log_likelihood_gain)
- Log RTs simulated from a model assumed true, with the R^2 of every model fitted to them (simulate_models_logRTs), and
  probability that the true model is preferred over another model, counted over these simulations
  (get_probability_model_preferred)
- Same probability from an expression, without simulations, and number of trials per run needed
  (get_probability_true_model_preferred, get_required_trials_per_run). In these functions, a run is a fitted data set,
  the data fitted with one intercept, b and sigma^2: one run, or all runs of a participant mixed.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import special
from scipy import stats as ss

# models/ and model_RTs.py are in the project root, one level above this script's folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.kalman_full import HAudIn
from models.leaky_integrator import leaky_online_fit_predict
from models.baseline_models import (
    distance_to_immediate_last,
    distance_to_first,
    distance_to_average_trial,
    distance_to_average_all,
    distance_to_average_all_stds,
    get_valid_positions_per_rule,
    prior_tone_is_dev_given_prev_stds,
    prior_tone_is_dev_given_rule_and_prev_stds,
    prior_tone_is_dev_given_prev_rule_and_prev_stds,
    prior_tone_is_dev_given_prev_rule_cue_and_prev_stds,
)
from model_RTs import _select_rt_trials


N_TONES = 8

# Index of the standard context along the last axis of the context probabilities given to distance_to_average_all_stds
STANDARD_CONTEXT_INDEX = 0

# Deviants kept: from tone FIRST_TIMESTEP_KEPT of the run on (24 = first tone of the fourth trial)
FIRST_TIMESTEP_KEPT = 24

# Possible positions of the deviant in a trial
DEVIANT_POSITIONS = [2, 3, 4, 5, 6]

# Heuristic models and prior models, named as in the predictions files
HEURISTIC_MODELS = ['distance_to_immediate_last',
                    'distance_to_first',
                    'distance_to_average_trial',
                    'distance_to_average_all',
                    'distance_to_average_all_stds']

PRIOR_MODELS = ['prior_tone_is_dev_given_prev_stds',
                'prior_tone_is_dev_given_prev_rule_cue_and_prev_stds']

# Short names of the models in the results, keyed by the model names used in the predictions files
MODEL_LABELS = {'haudin': 'HAudIn',
                'li_log_likelihood': 'LI',
                'distance_to_immediate_last': 'dist. last',
                'distance_to_first': 'dist. first',
                'distance_to_average_trial': 'dist. avg trial',
                'distance_to_average_all': 'dist. avg all',
                'distance_to_average_all_stds': 'dist. avg all stds',
                'prior_tone_is_dev_given_prev_stds': 'prior | prev. stds',
                'prior_tone_is_dev_given_prev_rule_cue_and_prev_stds': 'prior | prev. rule, cue, prev. stds'}

# Priors over the deviant position combined with the tone-based models (LI and heuristics): without knowledge of the
# rule, and given the previous rule and the cue. Name used in the model names -> prior model, as named in the
# predictions files, p(tone is the deviant | previous tones of the trial were standards).
TONE_BASED_MODEL_PRIORS = {'global prior': 'prior_tone_is_dev_given_prev_stds',
                           'rule prior': 'prior_tone_is_dev_given_prev_rule_cue_and_prev_stds'}

# Tone-based models (LI and heuristics), named as in the predictions files
TONE_BASED_MODELS = ['li_log_likelihood'] + HEURISTIC_MODELS

# Smallest distance used as heuristic evidence: the F0 rounding step of the pilot sequences. Exact F0 repeats and
# floating-point near-zeros are raised to it, so their log evidence stays finite.
MIN_HEURISTIC_DISTANCE = 1e-5


def stationary_state_sd(process_noise_sd, tau):
    """Stationary standard deviation of a process with time constant tau and process noise std process_noise_sd.

    From sigma_q = sigma_stat * sqrt(2 tau - 1) / tau (see audit_gm.py)
    """
    return process_noise_sd * tau / np.sqrt(2 * tau - 1)


def haudin_true_start_values(sequence_df):
    """Start values of HAudIn set to the true generative values of the sequence, one value per process [std, dev].

    - prior_state_means, b_init: stationary means of the processes (lim_std, lim_dev)
    - prior_state_vars: stationary variances of the processes
    - tau_init: true time constants (tau_std, tau_dev)
    - process_noise_init: true process noise variances (sigma_q_std**2, sigma_q_dev**2), not stds
    """
    first_row = sequence_df.loc[0]
    stationary_means = first_row[['lim_std', 'lim_dev']].to_numpy(dtype=float)
    true_taus = first_row[['tau_std', 'tau_dev']].to_numpy(dtype=float)
    true_process_noise_sds = first_row[['sigma_q_std', 'sigma_q_dev']].to_numpy(dtype=float)
    return {"prior_state_means": stationary_means,
            "prior_state_vars": stationary_state_sd(true_process_noise_sds, true_taus) ** 2,
            "tau_init": true_taus,
            "b_init": stationary_means,
            "process_noise_init": true_process_noise_sds ** 2}


def get_haudin_inference(sequence_df, haudin_start_values, cue_to_index, estimate_process_noise,
                         estimate_b_as_mean_filtered_state, min_transitions_before_PE, max_tau_relative_change,
                         pi_rules, pi_cues):
    """HAudIn applied to one sequence from the given start values (dict with the keys of haudin_true_start_values).
    Returns the HAudIn object and its inference outputs (HAudIn.inference)."""
    y = sequence_df['observation'].to_numpy(dtype=float)
    q = np.array([cue_to_index[cue] for cue in sequence_df['cue']])
    haudin = HAudIn(y=y,
                    q=q,
                    estimate_process_noise=estimate_process_noise,
                    estimate_b_as_mean_filtered_state=estimate_b_as_mean_filtered_state,
                    min_transitions_before_PE=min_transitions_before_PE,
                    max_tau_relative_change=max_tau_relative_change,
                    pi_rules=pi_rules,
                    pi_cues=pi_cues,
                    observation_noise_sir=float(sequence_df.loc[0, 'sigma_r']),
                    **haudin_start_values)
    return haudin, haudin.inference()


def haudin_end_of_sequence_start_values(sequence_df, cue_to_index, estimate_process_noise,
                                        estimate_b_as_mean_filtered_state, min_transitions_before_PE,
                                        max_tau_relative_change, pi_rules, pi_cues):
    """Start values of HAudIn estimated from the sequence itself, so that the analysed run of HAudIn does not start
    from the true generative values. HAudIn is run once over the whole sequence from the true generative values
    (haudin_true_start_values), and the estimates of the merged predictor after the last trial are kept, one value per
    process [std, dev], with the keys of haudin_true_start_values:

    - tau_init, b_init: estimates of tau and b
    - process_noise_init: estimate of the process noise variance
    - prior_state_means: estimate of b (stationary mean of the process)
    - prior_state_vars: stationary variance of a process with the estimated tau and process noise

    A process whose estimates are still not used at the end of the sequence (fewer than min_transitions_before_PE
    transitions) keeps its true generative values.
    """
    _, inf_states = get_haudin_inference(sequence_df, haudin_true_start_values(sequence_df), cue_to_index,
                                         estimate_process_noise, estimate_b_as_mean_filtered_state,
                                         min_transitions_before_PE, max_tau_relative_change, pi_rules, pi_cues)
    end_of_sequence_kf_state = inf_states['kf_state']  # merged predictor after the last trial
    tau_estimates = end_of_sequence_kf_state['tau']
    b_estimates = end_of_sequence_kf_state['b']
    process_noise_var_estimates = end_of_sequence_kf_state['process_noise']
    return {"prior_state_means": b_estimates,
            "prior_state_vars": stationary_state_sd(np.sqrt(process_noise_var_estimates), tau_estimates) ** 2,
            "tau_init": tau_estimates,
            "b_init": b_estimates,
            "process_noise_init": process_noise_var_estimates}


def cue_rule_likelihoods(pi_cues, cue_to_index):
    """p(q_k = cue | r_k = rule) in the format of baseline_models (cue_rule_lik): {cue: {rule: probability}},
    read from HAudIn's pi_cues (pi_cues[r, q] = p(cue q | rule r)) and from the column index of each cue."""
    return {cue: {r: float(pi_cues[r, i_cue]) for r in range(pi_cues.shape[0])}
            for cue, i_cue in cue_to_index.items()}


def get_baseline_model_predictions(sequence_df, pi_rules, cue_rule_lik):
    """Per-tone predictions of the leaky integrator, the heuristics and the priors for one sequence, as a df with one
    row per tone, in the order of sequence_df.

    sequence_df: output of model_RTs.prepare_trials_data (needs the observation, contexts, relative_pos, rule and cue
        columns).
    pi_rules: rule transition matrix, pi_rules[r_prev, r] = p(r_k = r | r_{k-1} = r_prev).
    cue_rule_lik: {cue: {rule: p(q_k = cue | r_k = rule)}}.

    Columns:
    - contexts: true context of the tone (True for deviants), copied from sequence_df, so that the deviants can be
      identified from the predictions file alone
    - li_mean, li_sd, li_log_likelihood, li_tau: outputs of leaky_online_fit_predict (predictive mean and std of the
      tone, log-likelihood of the tone under this prediction, selected tau); NaN during the warm-up
    - one column per heuristic, named after its function (NaN where the distance is not defined)
    - one column per prior, named after its function; the priors given the previous rule are NaN in the first trial
    """
    y = sequence_df['observation'].to_numpy(dtype=float)
    is_dev = sequence_df['contexts'].to_numpy(dtype=bool)
    relative_pos = sequence_df['relative_pos'].to_numpy()
    n_trials = y.size // N_TONES
    predictions = {'contexts': is_dev}

    # Leaky integrator, fitted online on the standards
    li_mean, li_sd, li_log_likelihood, li_tau = leaky_online_fit_predict(y, ~is_dev)
    predictions['li_mean'] = li_mean
    predictions['li_sd'] = li_sd
    predictions['li_log_likelihood'] = li_log_likelihood
    predictions['li_tau'] = li_tau

    # Heuristics, computed on the tones arranged as (N_tones, N_trials)
    y_trials = y.reshape(N_TONES, n_trials, order='F')
    is_dev_trials = is_dev.reshape(N_TONES, n_trials, order='F')
    true_context_probabilities = np.stack([~is_dev_trials, is_dev_trials], axis=-1).astype(float)  # [std, dev]
    heuristic_distances = {
        'distance_to_immediate_last': distance_to_immediate_last(y_trials),
        'distance_to_first': distance_to_first(y_trials),
        'distance_to_average_trial': distance_to_average_trial(y_trials),
        'distance_to_average_all': distance_to_average_all(y_trials),
        'distance_to_average_all_stds': distance_to_average_all_stds(y_trials, true_context_probabilities,
                                                                     STANDARD_CONTEXT_INDEX),
    }
    for name, distances in heuristic_distances.items():
        predictions[name] = distances.flatten(order='F')

    # Priors. The rule of the previous trial is unknown in the first trial.
    valid_positions = get_valid_positions_per_rule()
    rules = sequence_df['rule'].to_numpy()
    cues = sequence_df['cue'].to_numpy()
    is_first_trial = np.arange(y.size) < N_TONES
    previous_rules = np.concatenate([np.zeros(N_TONES, dtype=int), rules[:-N_TONES]])  # placeholder 0 in the first trial

    predictions['prior_tone_is_dev_given_prev_stds'] = np.array(
        [prior_tone_is_dev_given_prev_stds(j, p_no_dev=0.0, valid_positions=valid_positions) for j in relative_pos])
    predictions['prior_tone_is_dev_given_rule_and_prev_stds'] = np.array(
        [prior_tone_is_dev_given_rule_and_prev_stds(j, r, valid_positions) for j, r in zip(relative_pos, rules)])
    prior_given_prev_rule = np.array(
        [prior_tone_is_dev_given_prev_rule_and_prev_stds(j, pi_rules, r_prev, valid_positions)
         for j, r_prev in zip(relative_pos, previous_rules)])
    prior_given_prev_rule_and_cue = np.array(
        [prior_tone_is_dev_given_prev_rule_cue_and_prev_stds(j, pi_rules, r_prev, cue, cue_rule_lik, valid_positions)
         for j, r_prev, cue in zip(relative_pos, previous_rules, cues)])
    prior_given_prev_rule[is_first_trial] = np.nan
    prior_given_prev_rule_and_cue[is_first_trial] = np.nan
    predictions['prior_tone_is_dev_given_prev_rule_and_prev_stds'] = prior_given_prev_rule
    predictions['prior_tone_is_dev_given_prev_rule_cue_and_prev_stds'] = prior_given_prev_rule_and_cue

    return pd.DataFrame(predictions)


def get_all_model_predictions(sequence_df, cue_to_index, estimate_process_noise, estimate_b_as_mean_filtered_state,
                              min_transitions_before_PE, max_tau_relative_change, pi_rules, pi_cues):
    """Per-tone predictions of HAudIn (started from the estimates at the end of a first run over the same sequence,
    haudin_end_of_sequence_start_values), of the leaky integrator, the heuristics and the priors, as a df with one row
    per tone: the columns of HAudIn.get_inference_df, followed by those of get_baseline_model_predictions.
    """
    haudin_settings = {"cue_to_index": cue_to_index,
                       "estimate_process_noise": estimate_process_noise,
                       "estimate_b_as_mean_filtered_state": estimate_b_as_mean_filtered_state,
                       "min_transitions_before_PE": min_transitions_before_PE,
                       "max_tau_relative_change": max_tau_relative_change,
                       "pi_rules": pi_rules,
                       "pi_cues": pi_cues}
    haudin_start_values = haudin_end_of_sequence_start_values(sequence_df, **haudin_settings)
    haudin, inf_states = get_haudin_inference(sequence_df, haudin_start_values, **haudin_settings)
    haudin_predictions_df = haudin.get_inference_df(inf_states)

    baseline_predictions_df = get_baseline_model_predictions(sequence_df, pi_rules,
                                                             cue_rule_likelihoods(pi_cues, cue_to_index))
    return pd.concat([haudin_predictions_df, baseline_predictions_df], axis=1)


def save_all_model_predictions(sequence_df, predictions_path, cue_to_index, estimate_process_noise,
                               estimate_b_as_mean_filtered_state, min_transitions_before_PE, max_tau_relative_change,
                               pi_rules, pi_cues):
    """Save the per-tone predictions of all models for one sequence (get_all_model_predictions) in one CSV at
    predictions_path."""
    predictions_df = get_all_model_predictions(sequence_df, cue_to_index, estimate_process_noise,
                                               estimate_b_as_mean_filtered_state, min_transitions_before_PE,
                                               max_tau_relative_change, pi_rules, pi_cues)
    predictions_df.to_csv(predictions_path, index=False)


def tone_based_model_name(tone_based_model, prior_name):
    """Name of a tone-based model (LI or heuristic) combined with a prior over the deviant position, e.g.
    'LI, global prior', or of the tone-based model alone if prior_name is None, e.g. 'LI'."""
    if prior_name is None:
        return MODEL_LABELS[tone_based_model]
    return f"{MODEL_LABELS[tone_based_model]}, {prior_name}"


def get_kept_deviant_mask(contexts, first_timestep_kept):
    """Boolean mask of the tones of a run that are deviants at or after first_timestep_kept."""
    return contexts.to_numpy(dtype=bool) & (np.arange(len(contexts)) >= first_timestep_kept)


def get_deviant_position_priors(prior_tone_is_dev):
    """Prior probability of each possible deviant position of a trial, p(d_k = m), as an array (n_trials,
    len(DEVIANT_POSITIONS)), from the prior that the tone at m is the deviant given that the earlier tones of the trial
    were standards, p(d_k = m | S_m), given with the same shape (chain rule):

        p(d_k = m) = p(d_k = m | S_m) * prod_{i < m} (1 - p(d_k = i | S_i))
    """
    prob_no_dev_before = np.cumprod(1 - prior_tone_is_dev, axis=1)
    prob_no_dev_before = np.concatenate([np.ones((len(prior_tone_is_dev), 1)), prob_no_dev_before[:, :-1]], axis=1)
    return prior_tone_is_dev * prob_no_dev_before


def get_tone_deviant_evidence_log_scores(predictions_df):
    """Log of the evidence that each tone is the deviant, according to LI and each heuristic, as a df with the index of
    predictions_df and one column per model of TONE_BASED_MODELS:

    - LI: -li_log_likelihood, the log of 1 / p(tone | standard), i.e. the likelihood ratio of deviant vs standard when
      the deviant's F0 is equally likely anywhere
    - heuristics: log of the absolute distance of the tone to the reference of the heuristic, floored at
      MIN_HEURISTIC_DISTANCE
    """
    log_scores = {'li_log_likelihood': -predictions_df['li_log_likelihood'].to_numpy(dtype=float)}
    for heuristic in HEURISTIC_MODELS:
        distances = np.abs(predictions_df[heuristic].to_numpy(dtype=float))
        log_scores[heuristic] = np.log(np.maximum(distances, MIN_HEURISTIC_DISTANCE))
    return pd.DataFrame(log_scores, index=predictions_df.index)


def get_tone_based_deviant_position_log_probabilities(predictions_df, deviants_df):
    """Log p(true deviant position | tones of the trial) of LI and each heuristic, alone and combined with each prior
    of TONE_BASED_MODEL_PRIORS, at the deviants of deviants_df (rows of predictions_df), as a dict
    {tone_based_model_name: array with one value per deviant}.

    The evidence that the tone at each possible position m is the deviant (get_tone_deviant_evidence_log_scores) is
    multiplied by the prior p(d_k = m) (get_deviant_position_priors) and normalized over the possible positions of the
    trial:

        p(d_k = m | tones of the trial) = p(d_k = m) * evidence(m) / sum_{m'} p(d_k = m') * evidence(m')

    The model alone (no prior) has the same p(d_k = m) for all m, which cancels in the normalization:

        p(d_k = m | tones of the trial) = evidence(m) / sum_{m'} evidence(m')

    The tones of all possible positions are used, including those heard after the deviant.
    """
    positions_df = predictions_df[predictions_df['relative_pos'].isin(DEVIANT_POSITIONS)]
    log_scores_df = get_tone_deviant_evidence_log_scores(positions_df)
    log_scores_df[['trial_no', 'relative_pos']] = positions_df[['trial_no', 'relative_pos']]

    # Row and column of each deviant in the (trials x positions) arrays
    trial_nos = np.sort(positions_df['trial_no'].unique())
    deviant_trial_index = np.searchsorted(trial_nos, deviants_df['trial_no'].to_numpy())
    deviant_position_index = deviants_df['relative_pos'].to_numpy() - DEVIANT_POSITIONS[0]

    # Log p(d_k = m) of each prior, (trials x positions), keyed by prior name; None: the tone-based models alone
    log_priors_of_each_prior = {None: np.zeros((len(trial_nos), len(DEVIANT_POSITIONS)))}
    for prior_name, prior_model in TONE_BASED_MODEL_PRIORS.items():
        prior_tone_is_dev = positions_df.pivot(index='trial_no', columns='relative_pos', values=prior_model)
        log_priors_of_each_prior[prior_name] = np.log(get_deviant_position_priors(
            prior_tone_is_dev.loc[trial_nos, DEVIANT_POSITIONS].to_numpy(dtype=float)))

    log_probabilities = {}
    for prior_name, log_priors in log_priors_of_each_prior.items():
        for tone_based_model in TONE_BASED_MODELS:
            log_scores = (log_scores_df.pivot(index='trial_no', columns='relative_pos', values=tone_based_model)
                          .loc[trial_nos, DEVIANT_POSITIONS].to_numpy(dtype=float))
            unnormalized_log_posteriors = log_priors + log_scores
            log_posteriors = (unnormalized_log_posteriors
                              - special.logsumexp(unnormalized_log_posteriors, axis=1, keepdims=True))
            log_probabilities[tone_based_model_name(tone_based_model, prior_name)] = \
                log_posteriors[deviant_trial_index, deviant_position_index]
    return log_probabilities


def get_deviant_position_log_probabilities(predictions_df, first_timestep_kept):
    """Log p(true deviant position | history) of each model at the deviants of one run, as a df with one row per
    deviant at or after first_timestep_kept and one column per model (named with MODEL_LABELS).

    - HAudIn: p_dpos_{m}_filtered at the deviant tone, m being the true position (belief after the tone is heard)
    - priors: p(tone is the deviant), given the standards already heard in the trial (first prior of PRIOR_MODELS),
      and also given the previous rule and the cue (second prior)
    - LI and heuristics, alone and with each prior of TONE_BASED_MODEL_PRIORS: p(d_k = m | tones of the trial)
      (get_tone_based_deviant_position_log_probabilities)

    Raises a ValueError if a log probability is undefined or infinite at a kept deviant.
    """
    deviants_df = predictions_df[get_kept_deviant_mask(predictions_df['contexts'], first_timestep_kept)]
    true_positions = deviants_df['relative_pos'].to_numpy()

    log_probabilities = {}
    p_true_position = np.array([row[f'p_dpos_{m}_filtered'] for m, (_, row) in zip(true_positions, deviants_df.iterrows())])
    log_probabilities[MODEL_LABELS['haudin']] = np.log(p_true_position)
    for prior_model in PRIOR_MODELS:
        log_probabilities[MODEL_LABELS[prior_model]] = np.log(deviants_df[prior_model].to_numpy(dtype=float))
    log_probabilities.update(get_tone_based_deviant_position_log_probabilities(predictions_df, deviants_df))

    log_probabilities_df = pd.DataFrame(log_probabilities)
    undefined_counts = (~np.isfinite(log_probabilities_df)).sum()
    if undefined_counts.any():
        raise ValueError(f"Undefined or infinite log probabilities at the deviants kept (first_timestep_kept = "
                         f"{first_timestep_kept}):\n{undefined_counts[undefined_counts > 0].to_string()}")
    return log_probabilities_df


def get_run_log_probabilities_and_rts(predictions_path, run_trials_df, logs_df, first_timestep_kept, log_rt,
                                      correct_trials_only):
    """Log p(true deviant position | history) of each model at the deviants of one pilot run, next to the RT of the
    trial, as a df with one row per deviant analysed (one column per model, and trial_no, rt, correct). Trials are
    selected as in the RT figures (_select_rt_trials); rt is log RT if log_rt.

    run_trials_df: one run in the format of prepare_trials_data, index starting at 0.
    """
    run_df = get_deviant_position_log_probabilities(pd.read_csv(predictions_path), first_timestep_kept)
    run_df['trial_no'] = run_trials_df.loc[get_kept_deviant_mask(run_trials_df['contexts'], first_timestep_kept),
                                           'trial_no'].to_numpy()
    run_df = run_df.merge(logs_df[['trial_no', 'rt', 'correct']], on='trial_no', how='inner')
    return _select_rt_trials(run_df, logrt=log_rt, correcttrials=correct_trials_only)


def get_rt_fit(log_probability, rt):
    """OLS fit of RT on one model's log p: slope b, intercept, residual variance (sigma^2, not a std), R^2 and the
    number of trials."""
    fit = ss.linregress(log_probability, rt)
    residuals = rt - (fit.intercept + fit.slope * log_probability)
    n = len(rt)
    return {'b': fit.slope,
            'intercept': fit.intercept,
            'residual_variance': np.sum(residuals ** 2) / (n - 2),
            'R2': fit.rvalue ** 2,
            'n': n}


def get_log_likelihood_gain(r2, n_trials):
    """Log-likelihood of the OLS fit of log RT on a model's log p, minus the log-likelihood of a fit with an intercept
    only (Gaussian noise, maximum likelihood variance): -(n / 2) log(1 - R^2). Within a fitted data set (one run, or
    all runs of a participant mixed), it ranks the models as R^2 does. Summed over fitted data sets, the difference between
    two models is their log-likelihood difference (all model have the same number of parameters, so it is also minus half 
    their AIC or BIC difference).
    NOTE: what and why
    """
    return -n_trials / 2 * np.log(1 - r2)


def get_r2_of_summed_log_likelihood_gain(summed_log_likelihood_gain, total_n_trials):
    """Single R^2 that summarizes a model's fits over several fitted data sets of a participant: the R^2 that one fit
    of total_n_trials trials would need to reach the log-likelihood gain summed over the fitted data sets
    (get_log_likelihood_gain). With one fitted data set, it is that data set's R^2."""
    return 1 - np.exp(-2 * summed_log_likelihood_gain / total_n_trials)


def get_unshared_variance(true_model_log_probability, other_model_log_probability):
    """Share of the variance of the true model's log p over the deviants of a fitted data set (one run, or all runs of
    a participant mixed) that the other model's log p does not explain linearly: 1 - rho^2, rho being their Pearson correlation.
    It sets how much worse log RT is fitted when
    the other model is used instead of the true one."""
    return 1 - np.corrcoef(true_model_log_probability, other_model_log_probability)[0, 1] ** 2


def get_probability_model_preferred(model_r2s, other_model_r2s):
    """Probability that a model is preferred over another one: fraction of the simulations in which its R^2 is higher.
    When the log RTs are simulated from the first model, it is the power, p(model preferred | model true) = 1 - beta,
    the null hypothesis being that the other model is true.

    model_r2s, other_model_r2s: R^2 of each model in each simulation, both fitted to the same log RTs.
    """
    return np.mean(model_r2s > other_model_r2s)


def get_probability_true_model_preferred(n_trials_of_each_run, unshared_variance_of_each_run, true_model_r2,
                                         min_log_likelihood_difference):
    """Probability that, in a participant whose log RTs are generated by the true model's log p with an R^2 of
    true_model_r2 in each run, the true model's log-likelihood summed over runs (get_log_likelihood_gain) exceeds the
    other model's by more than min_log_likelihood_difference (c). A run is here a fitted data set, the data fitted with
    one intercept, b and sigma^2: one run, or all runs of a participant mixed.

    With snr = R^2 / (1 - R^2) the signal-to-noise ratio of the true model, and for each run r its number of trials
    n_r and the unshared variance 1 - rho_r^2 (get_unshared_variance):

        added_error = snr * sum_r n_r (1 - rho_r^2)
        P = Phi((added_error - 2 c) / (2 sqrt(added_error + sum_r (1 - rho_r^2))))

    added_error is the expected increase of the residual sum of squares when the other model is fitted instead of the
    true one, in units of the noise variance. It grows with the number of trials, while its standard deviation grows
    with its square root. Exact mean and variance for fixed sequences and Gaussian noise; the normal distribution and
    log-likelihood difference ~ residual sum of squares difference / (2 sigma^2) are approximations.
    """
    signal_to_noise = true_model_r2 / (1 - true_model_r2)
    added_error = signal_to_noise * np.sum(np.array(n_trials_of_each_run) * np.array(unshared_variance_of_each_run))
    added_error_sd = 2 * np.sqrt(added_error + np.sum(unshared_variance_of_each_run))
    return ss.norm.cdf((added_error - 2 * min_log_likelihood_difference) / added_error_sd)


def get_required_trials_per_run(target_probability, unshared_variance_of_each_run, true_model_r2,
                                min_log_likelihood_difference):
    """Smallest number of trials per run, the same in every run, for which get_probability_true_model_preferred
    reaches target_probability (above 0.5), assuming that the unshared variance of each run does not depend on the
    number of trials. When all runs of a participant are mixed into one fitted data set, it is the total number of
    trials over these runs. Solution of P = target_probability for added_error (quadratic equation), divided by
    snr * sum_r (1 - rho_r^2)."""
    z = ss.norm.ppf(target_probability)
    unshared_variance = np.sum(unshared_variance_of_each_run)
    signal_to_noise = true_model_r2 / (1 - true_model_r2)
    required_added_error = (2 * min_log_likelihood_difference + 2 * z ** 2
                            + 2 * z * np.sqrt(z ** 2 + 2 * min_log_likelihood_difference + unshared_variance))
    return np.ceil(required_added_error / (signal_to_noise * unshared_variance))


def simulate_models_logRTs(log_probabilities_df, true_model, true_model_r2, n_simulations, rng):
    """Log RTs simulated from the true model's log p on one fitted data set (one run, or all runs of a participant
    mixed), and R^2 of every model fitted to them. Returns two arrays: the log RTs (n_simulations, number of trials), and
    the R^2 (n_simulations, number of models) in the order of the columns of log_probabilities_df (model columns only).
    true_model_r2 is the R^2 of the true model without RT sampling noise (the expected R^2 is slightly higher,
    from fitting the noise).

    R^2 does not change when the RTs are shifted or rescaled, so only the signal-to-noise ratio
    snr = true_model_r2 / (1 - true_model_r2) matters: the simulated log RTs are -sqrt(snr) * (standardized log p of
    the true model) + standard normal noise.
    """
    log_probabilities = log_probabilities_df.to_numpy(dtype=float)
    n_trials = len(log_probabilities)
    standardized_log_probabilities = ((log_probabilities - log_probabilities.mean(axis=0))
                                      / log_probabilities.std(axis=0))
    true_model_index = log_probabilities_df.columns.get_loc(true_model)
    signal_to_noise = true_model_r2 / (1 - true_model_r2)
    log_rts = (-np.sqrt(signal_to_noise) * standardized_log_probabilities[:, true_model_index]
               + rng.standard_normal((n_simulations, n_trials)))

    # Pearson correlation of each simulated log RT sequence with each model's log p
    standardized_log_rts = ((log_rts - log_rts.mean(axis=1, keepdims=True)) / log_rts.std(axis=1, keepdims=True))
    correlations = standardized_log_rts @ standardized_log_probabilities / n_trials
    return log_rts, correlations ** 2



if __name__ == '__main__':
    pass
