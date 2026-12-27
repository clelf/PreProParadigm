import audit_gm
import numpy as np
import pandas as pd
import sys
import os

# Check which folder exists and append the correct path
WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, WORKSPACE)
if os.path.exists(os.path.join(WORKSPACE, 'Kalman')):
    import Kalman.kalman_fit_recursive as kf
    from Kalman.kalman_core import likelihood_observation
elif os.path.exists(os.path.join(WORKSPACE, 'KalmanFilterViz1D')):
    import KalmanFilterViz1D.kalman_fit_recursive as kf
else:
    raise ImportError("Neither 'Kalman' nor 'KalmanFilterViz1D' folder found.")


# Index of each process (context) along the N_ctx axes
STD_ID = 0
DEV_ID = 1
CTX_IDS = {'std': STD_ID, 'dev': DEV_ID}



class HAudIn():
    """Inference over the hierarchical auditory generative model.

    TODO:
    - Check deviant prior from previous work
    - Import and use KF
    - Deal with the fact that we use KF for predictions of y_{t+1}|y_{1:t}, not just x_t|y_{1:t}, so we should study p(y_{t+1}|y_{1:t})

    """

    def __init__(self,
                 y,
                 q,
                 estimate_process_noise,
                 estimate_b_as_mean_filtered_state,
                 min_transitions_before_PE,
                 max_tau_relative_change,
                 prior_state_means,
                 prior_state_vars,
                 tau_init,
                 b_init,
                 process_noise_init,
                 N_ctx=2,
                 N_tones=8,
                 N_rules=2,
                 rules_dpos_set = np.array([[2, 3, 4], [4, 5, 6]]),
                 pi_rules = np.array([[0.85, 0.15], [0.15, 0.85]]),
                 pi_cues = np.array([[0.8, 0.2], [0.2, 0.8]]),
                 observation_noise_sir = 0.02
    ):

        # Observed inputs
        self.y = y
        self.q = q
        self.N_ctx = N_ctx
        self.N_tones = N_tones
        self.N_rules = N_rules
        self.pi_rules = pi_rules
        self.pi_cues = pi_cues
        self.rules_dpos_set = rules_dpos_set
        self.dpos_set = np.unique(self.rules_dpos_set) # possible deviant positions m, in the order of the N_dpos axes below
        self.N_dpos = self.dpos_set.size
        self.dpos_min = np.min(self.dpos_set)
        self.N_cues = self.pi_cues.shape[1]
        self.N_trials = self.y.shape[0] // self.N_tones

        # Parameters
        self.observation_noise_sir = observation_noise_sir
        self.observation_noise_var = self.observation_noise_sir ** 2

        # Online Kalman filter (kf_fit_recursive.kalman_online_step_multicontext):
        # - process noise estimated or given (if given, its value is the one of the start state of trial 0)
        # - estimation start criterion (one for both processes or one per process, shape (N_ctx,))
        # - largest relative change of tau per transition, e.g. 0.5: tau multiplied by 0.5 to 1.5 at most (one for both
        #   processes or one per process; None: no limit)
        # - b estimated as the mean of the filtered state means (True) or by Eq. 31 of derivations-tb-edited.md (False)
        self.estimate_process_noise = estimate_process_noise
        self.estimate_b_as_mean_filtered_state = estimate_b_as_mean_filtered_state
        self.min_transitions_before_PE = min_transitions_before_PE
        self.max_tau_relative_change = max_tau_relative_change

        # Start of the online Kalman filter (6a), one value per process, shape (N_ctx,), index STD_ID / DEV_ID:
        # - prior_state_means, prior_state_vars: mean and variance of the belief about each state at its first tone
        #   (x^std at the first tone of trial 0; x^dev during trial 0)
        # - tau_init, b_init: start values of tau and b
        # - process_noise_init: process noise variance (sigma_q**2); start value if estimate_process_noise, fixed value otherwise
        self.prior_state_means = np.asarray(prior_state_means, dtype=float)
        self.prior_state_vars = np.asarray(prior_state_vars, dtype=float)
        self.tau_init = np.asarray(tau_init, dtype=float)
        self.b_init = np.asarray(b_init, dtype=float)
        self.process_noise_init = np.asarray(process_noise_init, dtype=float)

        # Prior p(d_k = m | r_k = r): uniform over the deviant positions of rule r; shape (N_rules, N_dpos)
        self.P_D = np.zeros((self.N_rules, self.N_dpos))
        for r in range(self.N_rules):
            is_dpos_of_rule = np.isin(self.dpos_set, self.rules_dpos_set[r])
            self.P_D[r, is_dpos_of_rule] = 1 / self.rules_dpos_set[r].size

        # Re-organize y and q data in trials long of N_tones timesteps (flat order: t = N_tones * k + j):
        self.y_trials = self.y.reshape(self.N_trials, self.N_tones).T # shape: (N_tones, N_trials)
        self.q_trials = self.q.reshape(self.N_trials, self.N_tones).T # shape: (N_tones, N_trials); one cue per tone, the same within a trial

        # # Inferred outputs
        # self.inf_states = self.initialize_inf()

    def initialize_inf(self):
        # Inferred outputs, one row per tone t = N_tones * k + j: p(hat{d_k_t}|H_t), p(hat{r_k_t}|H_t), p(hat{c_t}|H_t), mean and variance of p(hat{y_t}|H_t)
        # hat_x = np.zeros(self.y.shape[0], self.N_ctx) # one for std, one for dev; inferred by Kalman
        hat_dk = np.zeros((self.y.shape[0], self.N_dpos)) # probabilities: N_tones x N_trials, N_dpos
        hat_rk = np.zeros((self.y.shape[0], self.N_rules)) # probabilities: N_tones x N_trials, N_rules
        hat_ck = np.zeros((self.y.shape[0], self.N_ctx)) # probabilities: N_tones x N_trials, N_ctx
        hat_y_mean = np.zeros(self.y.shape) # (15)
        hat_y_var = np.zeros(self.y.shape) # (16)
        # Mean and variance of the prediction of y_t by each process, given that the tone comes from it, p(y_t | c_t = c, H_t),
        # marginalized over m; shape (N_tones x N_trials, N_ctx); NaN where the process cannot be heard at t
        hat_y_mean_ctx = np.zeros((self.y.shape[0], self.N_ctx))
        hat_y_var_ctx = np.zeros((self.y.shape[0], self.N_ctx))

        # Inferred outputs, organized by trials
        hat_dk_trials = hat_dk.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_dpos
        hat_rk_trials = hat_rk.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_rules
        hat_ck_trials = hat_ck.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_ctx
        hat_y_mean_ctx_trials = hat_y_mean_ctx.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_ctx
        hat_y_var_ctx_trials = hat_y_var_ctx.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_ctx
        hat_y_mean_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos)) # shape: N_tones, N_trials,  self.N_ctx, N_dpos; mean of the prediction of y_t by each process (= mean of the predicted state, (6b)), under each hypothesis m (self.dpos_set) // Probability distribution mean
        hat_y_var_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos))  # shape: N_tones, N_trials, N_ctx, N_dpos; variance of the same prediction of y_t (= variance of the predicted state (6b) + observation noise) // Probability distribution variance
        # Estimates of tau, b and the process noise variance of each process under each hypothesis m, after the update with y_t
        # (the values from which the prediction of the next tone is made); shape: N_tones, N_trials, N_ctx, N_dpos
        hat_tau_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos))
        hat_b_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos))
        hat_process_noise_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos))
        # Number of updates of each process in the running sums of the estimates, under each hypothesis m, after
        # the update with y_t (compared with min_transitions_before_PE); shape: N_tones, N_trials, N_ctx, N_dpos
        n_transitions_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos), dtype=int)
        lik_y_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_dpos)) # shape: N_tones, N_trials, N_dpos; l_t(m) (7), one per hypothesis m (self.dpos_set)

        # Filtered beliefs, after y_t is heard (note L): p(d_k | H_t, y_t), p(r_k | H_t, y_t), p(c_t | H_t, y_t), one row per tone t = N_tones * k + j
        hat_dk_filtered = np.zeros((self.y.shape[0], self.N_dpos))
        hat_rk_filtered = np.zeros((self.y.shape[0], self.N_rules))
        hat_ck_filtered = np.zeros((self.y.shape[0], self.N_ctx))
        hat_dk_filtered_trials = hat_dk_filtered.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_dpos
        hat_rk_filtered_trials = hat_rk_filtered.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_rules
        hat_ck_filtered_trials = hat_ck_filtered.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_ctx
        # Mean and variance of the filtered state x_t^c of each process (6c), under each hypothesis m; shape: N_tones, N_trials, N_ctx, N_dpos
        hat_x_mean_filtered_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos))
        hat_x_var_filtered_ctx_trials_m = np.zeros((self.N_tones, self.N_trials, self.N_ctx, self.N_dpos))
        # Mean and variance of p(x_t^c | H_t, y_t) of each process, mixture over m (note L); one row per tone, one column per process
        hat_x_mean_filtered_ctx = np.zeros((self.y.shape[0], self.N_ctx))
        hat_x_var_filtered_ctx = np.zeros((self.y.shape[0], self.N_ctx))
        hat_x_mean_filtered_ctx_trials = hat_x_mean_filtered_ctx.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_ctx
        hat_x_var_filtered_ctx_trials = hat_x_var_filtered_ctx.reshape(self.N_trials, self.N_tones, -1).transpose(1, 0, 2) # shape: N_tones, N_trials, N_ctx
        # self.hat_y_trials = np.zeros((self.N_tones, self.N_trials)) # shape: N_tones, N_trials; prediction marginalized over hypotheses m

        # # Theoretical
        # # 1: p(c_t = dev | d_k = m) for the tone at position j: 1 if j == m, else 0; 0: p(c_t = std | d_k = m) shape (N_tones, N_dpos)
        # self.P_C = (np.arange(self.N_tones)[:, np.newaxis] == self.dpos_set[np.newaxis, :]).astype(float)

        # hat_dk at end of trials # NOTE: only used by kalman_filter_trial_draft
        hat_dk_end = np.zeros(self.N_trials)

        # Beliefs after the last tone of each trial: p(r_k = r | H_{<k+1}) (21) and w_k(m) = p(d_k = m | H_{<k+1}) (22)
        rk_end_trials = np.zeros((self.N_trials, self.N_rules))
        dk_end_trials = np.zeros((self.N_trials, self.N_dpos))

        # Storing variable
        inf_states = {
            'hat_dk': hat_dk_end,
            'hat_rk': hat_rk,
            'hat_ck': hat_ck,
            'hat_y_mean': hat_y_mean,
            'hat_y_var': hat_y_var,
            'hat_dk_trials': hat_dk_trials,
            'hat_rk_trials': hat_rk_trials,
            'hat_ck_trials': hat_ck_trials,
            'hat_y_mean_ctx': hat_y_mean_ctx,
            'hat_y_var_ctx': hat_y_var_ctx,
            'hat_y_mean_ctx_trials': hat_y_mean_ctx_trials,
            'hat_y_var_ctx_trials': hat_y_var_ctx_trials,
            'hat_y_mean_ctx_trials_m': hat_y_mean_ctx_trials_m,
            'hat_y_var_ctx_trials_m': hat_y_var_ctx_trials_m,
            'hat_tau_ctx_trials_m': hat_tau_ctx_trials_m,
            'hat_b_ctx_trials_m': hat_b_ctx_trials_m,
            'hat_process_noise_ctx_trials_m': hat_process_noise_ctx_trials_m,
            'n_transitions_ctx_trials_m': n_transitions_ctx_trials_m,
            'lik_y_trials_m': lik_y_trials_m,
            'hat_dk_filtered': hat_dk_filtered,
            'hat_rk_filtered': hat_rk_filtered,
            'hat_ck_filtered': hat_ck_filtered,
            'hat_dk_filtered_trials': hat_dk_filtered_trials,
            'hat_rk_filtered_trials': hat_rk_filtered_trials,
            'hat_ck_filtered_trials': hat_ck_filtered_trials,
            'hat_x_mean_filtered_ctx_trials_m': hat_x_mean_filtered_ctx_trials_m,
            'hat_x_var_filtered_ctx_trials_m': hat_x_var_filtered_ctx_trials_m,
            'hat_x_mean_filtered_ctx': hat_x_mean_filtered_ctx,
            'hat_x_var_filtered_ctx': hat_x_var_filtered_ctx,
            'hat_x_mean_filtered_ctx_trials': hat_x_mean_filtered_ctx_trials,
            'hat_x_var_filtered_ctx_trials': hat_x_var_filtered_ctx_trials,
            'kf_params_m': [],
            'rk_end_trials': rk_end_trials,
            'dk_end_trials': dk_end_trials,
            'kf_state': None, # merged predictor after the last trial processed, from which every hypothesis m of the next trial starts (6a), (23)-(24)
            'kf_states_m': [], # predictor after the last tone of the current trial, one per hypothesis m (self.dpos_set order)
            'kf_states_end_trials': [], # merged predictor after each trial
            # 'hat_y_trials': self.hat_y_trials
        }

        return inf_states


    def p_ctx_i(self, p_dk_trials, j, k, m):
            """Compute the probability of each context given previous history, at timestep j of trial k.
            At any timestep j, p(c_t = dev | H_t) = p(d_k = j | H_t)
            p_ctx[0]: std context probability, p_ctx[1]: dev context probability
            p_dk_trials is (N_tones, N_trials, N_dpos), so we access p_dk_trials[j, k, j - self.dpos_min]
            """
            return np.array([1 - p_dk_trials[j, k, m], p_dk_trials[j, k, m]])


    def p_ctx(self, p_dk_trials):
        """Same as p_ctx_i but for all timesteps and trials available in p_dk_trials.
        Return p_ctx of shape (N_tones, N_trials, N_ctx), where p_ctx[:, :, 0] is the std context probability and p_ctx[:, :, 1] is the dev context probability.
        """
        p_ctx = np.zeros((p_dk_trials.shape[0], p_dk_trials.shape[1], self.N_ctx))
        for k in range(p_dk_trials.shape[1]): # p_dk_trials.shape[1] ~ N_trials
            for j in range(self.dpos_min, self.dpos_min + p_dk_trials.shape[2]): # p_dk_trials.shape[0] ~ N_tones
                p_ctx[j, k, :] = self.p_ctx_i(p_dk_trials, j, k, j - self.dpos_min) # p(d_k = j | H_t) for every j that can be considered a d_k (i.e. the m dimension)
        return p_ctx

    def kalman_filter_trial(self, inf_states, k, observation_noise=None):
        """Step 4 of deviant_position_inference_maths.md (preparatory loop): for each hypothesis m about the deviant
        position of trial k, runs the online Kalman filter of both processes (kf.kalman_online_step_multicontext,
        tau and b estimated online) over the N_tones tones of trial k, starting from the merged predictor of
        trial k-1, inf_states['kf_state'] (6a).

        Under m, the tone at position j comes from dev if j == m and from std otherwise (context probabilities 0 or
        1); std is updated at every tone, dev is updated once per trial, at j == m, from trial 1 (table of Step 4).

        Fills, for trial k and each m: inf_states['hat_y_mean_ctx_trials_m'], inf_states['hat_y_var_ctx_trials_m'] (prediction of
        y_t by each process, (6): mean of the predicted state, and its variance plus the observation noise),
        inf_states['hat_tau_ctx_trials_m'], inf_states['hat_b_ctx_trials_m'], inf_states['hat_process_noise_ctx_trials_m']
        (estimates of each process after the update with y_t), inf_states['hat_x_mean_filtered_ctx_trials_m'],
        inf_states['hat_x_var_filtered_ctx_trials_m'] (filtered state of each process after y_t, (6c)),
        inf_states['n_transitions_ctx_trials_m'] (number of
        transitions of each process in the running sums, after the update with y_t), and
        inf_states['kf_states_m'] (filtered state and running sums after the last tone, one dict per m, in the order
        of self.dpos_set).
        """
        if observation_noise is None:
            observation_noise = self.observation_noise_var

        if k == 0:
            # Beginning of trial 0 (6a): belief about each state at its first tone, start values of the parameters,
            # empty running sums (keys of kf._init_online_kf_state)
            inf_states['kf_state'] = {
                'mu': self.prior_state_means,
                'var': self.prior_state_vars,
                'tau': self.tau_init,
                'b': self.b_init,
                'process_noise': self.process_noise_init,
                'tau_numerator_sum': np.zeros(self.N_ctx),
                'tau_denominator_sum': np.zeros(self.N_ctx),
                'b_sum': np.zeros(self.N_ctx),
                'process_noise_sum': np.zeros(self.N_ctx),
                'n_transitions': np.zeros(self.N_ctx, dtype=int),
            }

        kf_states_m = []
        for i_m, m in enumerate(self.dpos_set):
            # Every hypothesis starts from the same state and running sums (6a)
            kf_state = inf_states['kf_state']

            for j in range(self.N_tones):
                # Under m, the tone at position j comes from one process only (context probabilities 0 or 1)
                context_probabilities = np.zeros(self.N_ctx)
                if j == m:
                    context_probabilities[DEV_ID] = 1
                else:
                    context_probabilities[STD_ID] = 1

                # std is updated at every tone except the first tone of trial 0, whose state is the prior itself; dev is updated once
                # per trial, at the deviant's position, from trial 1 (during trial 0 its state is the prior itself)
                contexts_updated = np.zeros(self.N_ctx, dtype=bool)
                contexts_updated[STD_ID] = not (k == 0 and j == 0)
                contexts_updated[DEV_ID] = (j == m) and (k >= 1)

                pred_means, pred_vars, kf_state = kf.kalman_online_step_multicontext(
                    self.y_trials[j, k], context_probabilities, kf_state, observation_noise,
                    self.estimate_process_noise, self.estimate_b_as_mean_filtered_state,
                    self.min_transitions_before_PE, self.max_tau_relative_change, contexts_updated
                )
                inf_states['hat_y_mean_ctx_trials_m'][j, k, :, i_m] = pred_means
                inf_states['hat_y_var_ctx_trials_m'][j, k, :, i_m] = pred_vars
                inf_states['hat_tau_ctx_trials_m'][j, k, :, i_m] = kf_state['tau']
                inf_states['hat_b_ctx_trials_m'][j, k, :, i_m] = kf_state['b']
                inf_states['hat_process_noise_ctx_trials_m'][j, k, :, i_m] = kf_state['process_noise']
                inf_states['n_transitions_ctx_trials_m'][j, k, :, i_m] = kf_state['n_transitions']
                inf_states['hat_x_mean_filtered_ctx_trials_m'][j, k, :, i_m] = kf_state['mu']
                inf_states['hat_x_var_filtered_ctx_trials_m'][j, k, :, i_m] = kf_state['var']

            kf_states_m.append(kf_state)

        inf_states['kf_states_m'] = kf_states_m
        return inf_states



    def merge_kf_states_over_dpos(self, kf_states_m, dpos_weights, kf_state_trial_start):
        """Step 7 of deviant_position_inference_maths.md: predictor from which every hypothesis m of the next trial
        starts, merged per process over the hypotheses m of the current trial.

        State: mean and variance of the mixture of the branches' filtered states, weighted by w_k(m) (23).
        Running sums: averaged with the same weights (24). Estimates: recomputed from the merged sums as in (6e)
        (kf.online_parameter_estimates); a process whose start-up is not over keeps the values of
        kf_state_trial_start, which are the same in every branch. The limit on the change of tau applies to the
        transitions of the whole trial, from the tau of kf_state_trial_start, as in each branch.

        Parameters
        ----------
        kf_states_m : list of dict
            Predictor after the last tone of the trial, one per hypothesis m (self.dpos_set order).
        dpos_weights : np.array, shape (N_dpos,)
            w_k(m) = p(d_k = m | H_{<k+1}) (22).
        kf_state_trial_start : dict
            Predictor from which every hypothesis of the trial started (6a).

        Returns
        -------
        merged_kf_state : dict
            Same keys as each dict of kf_states_m.
        """
        weights = dpos_weights[:, np.newaxis] # (N_dpos, 1), against arrays of shape (N_dpos, N_ctx)

        mu_m = np.array([kf_state['mu'] for kf_state in kf_states_m]) # (N_dpos, N_ctx)
        var_m = np.array([kf_state['var'] for kf_state in kf_states_m]) # (N_dpos, N_ctx)
        merged_mu = np.sum(weights * mu_m, axis=0)
        merged_var = np.sum(weights * var_m, axis=0) + np.sum(weights * (mu_m - merged_mu) ** 2, axis=0)

        merged_kf_state = {'mu': merged_mu, 'var': merged_var}
        for sum_name in ['tau_numerator_sum', 'tau_denominator_sum', 'b_sum', 'process_noise_sum']:
            sums_m = np.array([kf_state[sum_name] for kf_state in kf_states_m]) # (N_dpos, N_ctx)
            merged_kf_state[sum_name] = np.sum(weights * sums_m, axis=0)

        # Number of updates of each process: the same under every m
        merged_kf_state['n_transitions'] = kf_states_m[0]['n_transitions']

        merged_kf_state['tau'], merged_kf_state['b'], merged_kf_state['process_noise'] = kf.online_parameter_estimates(
            merged_kf_state['tau_numerator_sum'], merged_kf_state['tau_denominator_sum'], merged_kf_state['b_sum'],
            merged_kf_state['process_noise_sum'], merged_kf_state['n_transitions'],
            kf_state_trial_start['tau'], kf_state_trial_start['b'], kf_state_trial_start['process_noise'],
            np.ones(self.N_ctx, dtype=bool), self.estimate_process_noise, self.min_transitions_before_PE,
            self.max_tau_relative_change, kf_state_trial_start['n_transitions']
        )
        return merged_kf_state


    def trial_inference(self, inf_states, trial_k):

        # Trial start:
        # - predict prior about current trial's rule r_k given rule transition
        #   and last believes about possible previous trial's rule r_{k-1}
        #   --> for a given r: rho_k_00(r) = p(r_k = r | H_k_0) = sum_r'[ p(r_{k-1} = r' | H_k_0) * p(r_k = r | r_{k-1} = r') ]
        if trial_k == 0:
            Rk_t_0_prior = np.ones(self.N_rules) / self.N_rules # uniform prior for first trial, e.g. if N_rules = 2, then [0.5, 0.5]; shape: (N_rules,)
        else:
            Rk_t_0_prior = inf_states['rk_end_trials'][trial_k-1, :] @ self.pi_rules # belief after the last tone of trial k-1 (21); shape: (N_rules,)

        # - observe cue q_k
        # - update prior about r_k
        #   --> for a given r:  rho_k_t0(r) = p(r_k = r | H_k_0, q_k) = p(q_k | r_k = r) * rho_k_00(r) / sum_r'[ p(q_k | r_k = r') * rho_k_00(r') ]
        q_k = self.q_trials[0, trial_k] # cue of trial k: column index of pi_cues
        Rk_t_0_posterior = Rk_t_0_prior * self.pi_cues[:, q_k] / np.sum(Rk_t_0_prior * self.pi_cues[:, q_k]) # operation: (N_rules,) * (N_rules,) [element-wise] / (1) = (N_rules,)

        # - predict prior believes about possible deviant locations: P_k(m)  = p(d_k = m | H_{t_k}) = Σ_r p(d_k = m | r_k = r) · ρ_k(r)
        Dk_m = Rk_t_0_posterior @ self.P_D # shape: (N_dpos,)

        # Prepare KF predictions for each m hypothesis (Step 4)
        kf_state_trial_start = inf_states['kf_state'] # merged predictor of trial k-1, also needed by the merge (Step 7)
        inf_states = self.kalman_filter_trial(inf_states, trial_k)
        if trial_k == 0:
            kf_state_trial_start = inf_states['kf_state'] # set at the beginning of trial 0 by kalman_filter_trial

        # Under m, the tone at position j is predicted by the process that m places there (6): dev if j == m, std otherwise
        i_m_all = np.arange(self.N_dpos)

        # Trial loop
        for j in range(0, self.N_tones):
            t = trial_k * self.N_tones + j

            # (L_t(m)) Compute joint likelihood of all previously heard y (y_{t_k:t-1}) according to dpos_k = m hypothesis (8); empty product = 1 at j = 0
            joint_hat_y_m = np.prod(inf_states['lik_y_trials_m'][:j, trial_k, :], axis=0) # shape: (N_dpos,)

            # (Z_t) Likelihood of all previously heard y, marginalizing over m (9)
            joint_hat_y = np.sum(Dk_m * joint_hat_y_m) # sum((N_dpos,) * (N_dpos,)) = scalar

            # Probability of r_k = r and d_k = m given history until t/j (excluded): B_rm(r, m) = p(r_k = r, d_k = m | H_t) (10)
            B_rm = Rk_t_0_posterior[:, np.newaxis] * self.P_D * joint_hat_y_m[np.newaxis, :] / joint_hat_y # shape(N_rules, N_dpos) because: (N_rules, 1) * (N_rules, N_dpos) * (1, N_dpos) / (1,) = (N_rules, N_dpos) (adding to replace (...,) to (..., 1) for matrix multiplication)

            # Updated beliefs about r_k and d_k (11), (12)
            p_dk_j = np.sum(B_rm, axis=0) # sum over r; verify that it yields the same as Dk_m * joint_hat_y_m / joint_hat_y // shape: (N_dpos,)
            p_rk_j = np.sum(B_rm, axis=1) # sum over m; verify that it yields the same as rho_k_t0 * (np.sum(P_D * joint_hat_y_m) / joint_hat_y // shape: (N_rules,)

            # Store p_dk_j and p_rk_j in relevant associated variables:
            inf_states['hat_dk_trials'][j, trial_k, :] = p_dk_j
            inf_states['hat_rk_trials'][j, trial_k, :] = p_rk_j

            # p(c_t = c | H_t) (13): p(c_t = dev | H_t) = p(d_k = j | H_t), 0 if j is not a possible deviant position
            is_dpos_j = self.dpos_set == j
            if np.any(is_dpos_j):
                inf_states['hat_ck_trials'][j, trial_k, :] = self.p_ctx_i(inf_states['hat_dk_trials'], j, trial_k, np.flatnonzero(is_dpos_j)[0])
            else:
                inf_states['hat_ck_trials'][j, trial_k, :] = np.array([1., 0.])

            # Prediction of y_t under each m (6): mu_t(m), S_t(m), from the process that m places at position j
            context_of_tone_m = np.where(is_dpos_j, DEV_ID, STD_ID) # shape: (N_dpos,)
            hat_y_mean_m = inf_states['hat_y_mean_ctx_trials_m'][j, trial_k, context_of_tone_m, i_m_all] # shape: (N_dpos,)
            hat_y_var_m = inf_states['hat_y_var_ctx_trials_m'][j, trial_k, context_of_tone_m, i_m_all] # shape: (N_dpos,)

            # Mean and variance of the predictive density p(y_t | H_t), mixture over m (15), (16)
            inf_states['hat_y_mean'][t] = np.sum(p_dk_j * hat_y_mean_m)
            inf_states['hat_y_var'][t] = np.sum(p_dk_j * hat_y_var_m) + np.sum(p_dk_j * (hat_y_mean_m - inf_states['hat_y_mean'][t]) ** 2)

            # Prediction of y_t by each process, given that the tone comes from it: mean and variance of
            # p(y_t | c_t = c, H_t) = sum_m p(y_t | c_t = c, d_k = m, H_t) p(d_k = m | c_t = c, H_t), where
            # p(d_k = m | c_t = c, H_t) = p(c_t = c | d_k = m) p(d_k = m | H_t) / p(c_t = c | H_t) (Bayes' rule; (11), (13)),
            # and p(c_t = c | d_k = m) is 1 if m places process c at position j, 0 otherwise
            # - std: hypotheses m != j, whose predictions (6) are std's; NaN if p(c_t = std | H_t) = 0
            p_std_j = inf_states['hat_ck_trials'][j, trial_k, STD_ID]
            if p_std_j > 0:
                std_weights_m = np.where(is_dpos_j, 0., p_dk_j) / p_std_j # shape: (N_dpos,)
                hat_y_mean_std = np.sum(std_weights_m * hat_y_mean_m)
                hat_y_var_std = np.sum(std_weights_m * hat_y_var_m) + np.sum(std_weights_m * (hat_y_mean_m - hat_y_mean_std) ** 2)
            else:
                hat_y_mean_std = np.nan
                hat_y_var_std = np.nan
            inf_states['hat_y_mean_ctx_trials'][j, trial_k, STD_ID] = hat_y_mean_std
            inf_states['hat_y_var_ctx_trials'][j, trial_k, STD_ID] = hat_y_var_std

            # - dev: hypothesis m = j only, prediction (6); NaN if j is not a possible deviant position
            if np.any(is_dpos_j):
                inf_states['hat_y_mean_ctx_trials'][j, trial_k, DEV_ID] = hat_y_mean_m[is_dpos_j][0]
                inf_states['hat_y_var_ctx_trials'][j, trial_k, DEV_ID] = hat_y_var_m[is_dpos_j][0]
            else:
                inf_states['hat_y_mean_ctx_trials'][j, trial_k, DEV_ID] = np.nan
                inf_states['hat_y_var_ctx_trials'][j, trial_k, DEV_ID] = np.nan

            # # Evaluate likelihood of y_t, marginalized over the different m hypotheses -- the value stored at j is thus the prediction from j-1
            # inf_states['lik_y_trials'][j, trial_k, :] = np.sum(p_dk_j * inf_states['lik_y_trials_m'][j, trial_k, :]) # sum over m; verify that it yields the same as: p(d_k = j | H_t) · N(y_t; μ^dev_k, S^dev_k)  +  Σ_{m≠j} p(d_k = m | H_t) · N(y_t; μ^std_t(m), S^std_t(m))

            # Evaluate likelihood of y_t under the KF predictions under different m hypotheses (7)
            inf_states['lik_y_trials_m'][j, trial_k, :] = likelihood_observation(self.y_trials[j, trial_k], hat_y_mean_m, hat_y_var_m) # Evaluate y_t under the Kalman-estimated predictions for y_t, for different m hypotheses

            # Filtered beliefs after y_t (note L): as (8)-(12), with the tones of the trial up to and including y_t
            L_filtered_m = np.prod(inf_states['lik_y_trials_m'][:j + 1, trial_k, :], axis=0) # shape: (N_dpos,)
            Z_filtered = np.sum(Dk_m * L_filtered_m)
            B_filtered_rm = Rk_t_0_posterior[:, np.newaxis] * self.P_D * L_filtered_m[np.newaxis, :] / Z_filtered # shape: (N_rules, N_dpos)
            p_dk_filtered_j = np.sum(B_filtered_rm, axis=0) # shape: (N_dpos,)
            inf_states['hat_dk_filtered_trials'][j, trial_k, :] = p_dk_filtered_j
            inf_states['hat_rk_filtered_trials'][j, trial_k, :] = np.sum(B_filtered_rm, axis=1)
            if np.any(is_dpos_j):
                inf_states['hat_ck_filtered_trials'][j, trial_k, :] = self.p_ctx_i(inf_states['hat_dk_filtered_trials'], j, trial_k, np.flatnonzero(is_dpos_j)[0])
            else:
                inf_states['hat_ck_filtered_trials'][j, trial_k, :] = np.array([1., 0.])

            # Filtered state of each process, mixture over m weighted by p(d_k = m | H_t, y_t), as (23) at every tone
            x_mean_m = inf_states['hat_x_mean_filtered_ctx_trials_m'][j, trial_k] # shape: (N_ctx, N_dpos)
            x_var_m = inf_states['hat_x_var_filtered_ctx_trials_m'][j, trial_k] # shape: (N_ctx, N_dpos)
            x_mean = np.sum(p_dk_filtered_j * x_mean_m, axis=1) # shape: (N_ctx,)
            inf_states['hat_x_mean_filtered_ctx_trials'][j, trial_k, :] = x_mean
            inf_states['hat_x_var_filtered_ctx_trials'][j, trial_k, :] = np.sum(p_dk_filtered_j * x_var_m, axis=1) + np.sum(p_dk_filtered_j * (x_mean_m - x_mean[:, np.newaxis]) ** 2, axis=1)

            # End of trial:
            if j == self.N_tones - 1:
                # Keep one belief about r_k and d_k (Step 6), and one KF track for this trial (Step 7)

                # - L_end(m) = p(y_{8k}, ..., y_{8k+7} | d_k = m, H_{t_k}): product over ALL N_tones tones (18)
                L_end_m = np.prod(inf_states['lik_y_trials_m'][:, trial_k, :], axis=0) # shape: (N_dpos,)

                # - Z_end = p(y_{8k}, ..., y_{8k+7} | H_{t_k}) = sum_m P_k(m) * L_end(m) (19)
                Z_end = np.sum(Dk_m * L_end_m)

                # - b_end(r, m) = p(r_k = r, d_k = m | H_{<k+1}) = rho_k(r) * p(d_k = m | r_k = r) * L_end(m) / Z_end (20)
                B_end_rm = Rk_t_0_posterior[:, np.newaxis] * self.P_D * L_end_m[np.newaxis, :] / Z_end # shape: (N_rules, N_dpos); verify: same as B_rm (j = 7) * lik_y_trials_m[7, trial_k, :] / p(y_{8k+7} | H_t)
                inf_states['rk_end_trials'][trial_k] = np.sum(B_end_rm, axis=1) # p(r_k = r | H_{<k+1}), sum over m (21); used by the rule prior of trial k+1
                inf_states['dk_end_trials'][trial_k] = np.sum(B_end_rm, axis=0) # w_k(m) = p(d_k = m | H_{<k+1}), sum over r (22)

                # - Merge the predictors of the hypotheses m: start of every hypothesis of trial k+1 (23), (24)
                inf_states['kf_state'] = self.merge_kf_states_over_dpos(
                    inf_states['kf_states_m'], inf_states['dk_end_trials'][trial_k], kf_state_trial_start
                )
                inf_states['kf_states_end_trials'].append(inf_states['kf_state'])

        return inf_states


    def inference(self, init_states=True):
        if init_states:
            inf_states = self.initialize_inf()

        for trial_k in range(self.N_trials):
            inf_states = self.trial_inference(inf_states, trial_k)

        return inf_states

    
    def save_inference(self, inf_states, saving_path):
        """Save the per-tone inference outputs of one sequence (get_inference_df) as a CSV at saving_path (full file
        path)."""
        self.get_inference_df(inf_states).to_csv(saving_path, index=False)


    def get_inference_df(self, inf_states):
        """Per-tone inference outputs of one sequence as a df, one row per tone t = N_tones * k + j, with the HAudIn
        start values and settings as extra (constant) columns.

        Besides the predictions marginalized over the deviant positions m, the file holds:
        - {tau, b, process_noise}_end_of_trial_{std, dev}: estimates of the merged predictor after the last tone of
          trial k (23)-(24), repeated on the N_tones rows of trial k; process_noise is a variance
        - {hat_y_mean, hat_y_var}_{std, dev}_dpos_{m}: mean and variance of the prediction of y_t by each process under
          the hypothesis that the deviant of trial k is at position m (6)
        - {hat_tau, hat_b, hat_process_noise}_{std, dev}_dpos_{m}: estimates of each process under the hypothesis m,
          after the update with y_t (the values from which y_{t+1} is predicted; the values that predicted y_t are the
          ones of the previous row, or the end_of_trial ones of trial k-1 at the first tone of trial k)
        - p_dpos_{m}_filtered, p_rule_{r}_filtered, p_dev_filtered: beliefs after y_t is heard (note L); the columns
          without the suffix are the beliefs before y_t
        - hat_x_{mean, var}_filtered_{std, dev}: mean and variance of the filtered state of each process after y_t,
          mixture over m (note L); hat_x_{mean, var}_filtered_{std, dev}_dpos_{m}: the same under hypothesis m (6c)
        """
        inf_df = pd.DataFrame({
            'trial_no': np.repeat(np.arange(self.N_trials), self.N_tones),
            'relative_pos': np.tile(np.arange(self.N_tones), self.N_trials),
            'observation': self.y,
            'cue_index': self.q,
            'hat_y_mean': inf_states['hat_y_mean'],
            'hat_y_var': inf_states['hat_y_var'],
            'hat_y_mean_std': inf_states['hat_y_mean_ctx'][:, STD_ID],
            'hat_y_var_std': inf_states['hat_y_var_ctx'][:, STD_ID],
            'hat_y_mean_dev': inf_states['hat_y_mean_ctx'][:, DEV_ID],
            'hat_y_var_dev': inf_states['hat_y_var_ctx'][:, DEV_ID],
            'p_dev': inf_states['hat_ck'][:, DEV_ID],
        })

        # p(d_k = m | H_t), one column per deviant position m; p(r_k = r | H_t), one column per rule r
        p_dk = inf_states['hat_dk_trials'].transpose(1, 0, 2).reshape(-1, self.N_dpos)
        for i_m, m in enumerate(self.dpos_set):
            inf_df[f'p_dpos_{m}'] = p_dk[:, i_m]
        for r in range(self.N_rules):
            inf_df[f'p_rule_{r}'] = inf_states['hat_rk'][:, r]

        # Filtered beliefs and states, after y_t is heard (note L)
        for i_m, m in enumerate(self.dpos_set):
            inf_df[f'p_dpos_{m}_filtered'] = inf_states['hat_dk_filtered'][:, i_m]
        for r in range(self.N_rules):
            inf_df[f'p_rule_{r}_filtered'] = inf_states['hat_rk_filtered'][:, r]
        inf_df['p_dev_filtered'] = inf_states['hat_ck_filtered'][:, DEV_ID]
        for context_name, i_ctx in CTX_IDS.items():
            inf_df[f'hat_x_mean_filtered_{context_name}'] = inf_states['hat_x_mean_filtered_ctx'][:, i_ctx]
            inf_df[f'hat_x_var_filtered_{context_name}'] = inf_states['hat_x_var_filtered_ctx'][:, i_ctx]

        # Estimates of the merged predictor after the last tone of each trial, repeated on the rows of the trial
        end_of_trial_estimates = {
            'tau': np.array([kf_state['tau'] for kf_state in inf_states['kf_states_end_trials']]), # shape: (N_trials, N_ctx)
            'b': np.array([kf_state['b'] for kf_state in inf_states['kf_states_end_trials']]),
            'process_noise': np.array([kf_state['process_noise'] for kf_state in inf_states['kf_states_end_trials']]),
        }
        for name, values in end_of_trial_estimates.items():
            values_per_tone = np.repeat(values, self.N_tones, axis=0) # shape: (N_trials * N_tones, N_ctx)
            for context_name, i_ctx in CTX_IDS.items():
                inf_df[f'{name}_end_of_trial_{context_name}'] = values_per_tone[:, i_ctx]

        # Moments of the predictions and estimates of each process under each hypothesis m, one column per (process, m);
        # arrays (N_tones, N_trials, N_ctx, N_dpos) -> (N_trials * N_tones, N_ctx, N_dpos), flat tone order t = N_tones * k + j
        per_hypothesis_quantities = {
            'hat_y_mean': inf_states['hat_y_mean_ctx_trials_m'],
            'hat_y_var': inf_states['hat_y_var_ctx_trials_m'],
            'hat_tau': inf_states['hat_tau_ctx_trials_m'],
            'hat_b': inf_states['hat_b_ctx_trials_m'],
            'hat_process_noise': inf_states['hat_process_noise_ctx_trials_m'],
            'hat_x_mean_filtered': inf_states['hat_x_mean_filtered_ctx_trials_m'],
            'hat_x_var_filtered': inf_states['hat_x_var_filtered_ctx_trials_m'],
        }
        per_hypothesis_columns = {}
        for name, values in per_hypothesis_quantities.items():
            values_per_tone = values.transpose(1, 0, 2, 3).reshape(-1, self.N_ctx, self.N_dpos)
            for context_name, i_ctx in CTX_IDS.items():
                for i_m, m in enumerate(self.dpos_set):
                    per_hypothesis_columns[f'{name}_{context_name}_dpos_{m}'] = values_per_tone[:, i_ctx, i_m]
        inf_df = pd.concat([inf_df, pd.DataFrame(per_hypothesis_columns)], axis=1) # one concatenation: avoids a fragmented df

        # Start values and settings (one value per process -> one column per process)
        inf_df['estimate_process_noise'] = self.estimate_process_noise
        inf_df['estimate_b_as_mean_filtered_state'] = self.estimate_b_as_mean_filtered_state
        inf_df['observation_noise_sir'] = self.observation_noise_sir
        start_values = {
            'min_transitions_before_PE': np.broadcast_to(self.min_transitions_before_PE, (self.N_ctx,)),
            'max_tau_relative_change': np.broadcast_to(self.max_tau_relative_change, (self.N_ctx,)),
            'prior_state_mean': self.prior_state_means,
            'prior_state_var': self.prior_state_vars,
            'tau_init': self.tau_init,
            'b_init': self.b_init,
            'process_noise_init': self.process_noise_init,
        }
        for name, values in start_values.items():
            inf_df[f'{name}_std'] = values[STD_ID]
            inf_df[f'{name}_dev'] = values[DEV_ID]

        return inf_df


if __name__ == '__main__':
    pass
