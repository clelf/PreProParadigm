"""
Plot the hidden states inferred by HAudIn (kalman_full.py) for one run, compared with the true hidden states of the
generative process. This is the counterpart of plot_obs_and_models (visualize_model_predictions.py), which plots the
predictions of y_t: here every quantity is a filtered belief, i.e. after y_t is heard.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

sys.path.insert(0, '/home/clevyfidel/Documents/Workspace/PreProParadigm')
sys.path.insert(0, '/home/clevyfidel/Documents/Workspace/PreProParadigm/BehavModeling')

from models.kalman_full import STD_ID, DEV_ID
from visualize_model_predictions import (CONTEXT_COLORS, DPOS_COLORS, RULE_COLORS, create_stacked_panels,
                                         plot_category_probabilities, get_estimate_use_start_timesteps,
                                         plot_parameter_estimates)


# Colour of the true hidden state of the standard process in the first panel
TRUE_STATE_COLOR = 'tab:blue'


def plot_state_distributions(ax, state_means, state_variances, true_states, y_limits):
    """Plot the filtered distribution of the hidden state of each process, p(x_t^c | H_t, y_t) = N(x; mean_c,
    variance_c), as a background in the colour of the process (blue: std, red: dev), with the true hidden state of
    each process as a line of the same colour. Both states exist at every timestep, so the opacity is the density
    divided by its maximum (its value at the mean), without weighting by the probability of the context. The dev
    density is plotted over the std one.

    Args:
        ax: axes to plot on
        state_means: mean of the filtered state of each process, shape (T, N_ctx)
        state_variances: variance of the same filtered state, shape (T, N_ctx)
        true_states: true hidden state of each process, shape (T, N_ctx)
        y_limits: (lowest, highest) state value over which the densities are computed and plotted
    """
    n_timesteps = state_means.shape[0]
    y_grid = np.linspace(y_limits[0], y_limits[1], 400)
    legend_handles = []
    for i_ctx, context_label in [(STD_ID, 'std'), (DEV_ID, 'dev')]:
        scaled_density = np.exp(-0.5 * (y_grid[:, np.newaxis] - state_means[:, i_ctx]) ** 2 / state_variances[:, i_ctx])
        density_image = np.zeros((len(y_grid), n_timesteps, 4))
        density_image[:, :, :3] = mcolors.to_rgb(CONTEXT_COLORS[i_ctx])
        density_image[:, :, 3] = scaled_density
        ax.imshow(density_image, origin='lower', aspect='auto', interpolation='nearest',
                  extent=(-0.5, n_timesteps - 0.5, y_limits[0], y_limits[1]))
        ax.plot(np.arange(n_timesteps), true_states[:, i_ctx], color=CONTEXT_COLORS[i_ctx], linewidth=0.8)
        legend_handles.append(Patch(facecolor=CONTEXT_COLORS[i_ctx], alpha=0.5,
                                    label=rf'$p(x_t^{{\mathrm{{{context_label}}}}} \mid H_t, y_t)$'))
        legend_handles.append(plt.Line2D([0], [0], color=CONTEXT_COLORS[i_ctx], linewidth=0.8,
                                         label=rf'$x_t^{{\mathrm{{{context_label}}}}}$ (true)'))
    ax.set_ylim(y_limits)
    ax.set_ylabel('$x$', fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7)


def plot_inferred_and_true_states(true_states, inferred_std_states, save_path, title, fig_width, panel_height_scale,
                                  inference_model, inference_states, true_contexts, true_dpos, true_rules,
                                  true_parameters, comparison_parameter_estimates, show_abstract_level_probabilities,
                                  show_state_distributions, show_estimate_use_start, show_parameter_estimates):
    """Plot one run: the inferred hidden state of the standard process compared with its true hidden state, with
    optional panels below on the other hidden variables of HAudIn's inference (filtered beliefs, after y_t is heard).
    All panels share the x axis (timesteps); each has its own height, so adding panels extends the figure.

    Args:
        true_states: true hidden state of each process, shape (T, N_ctx), index STD_ID / DEV_ID
        inferred_std_states: list of (mean, standard deviation, colour, label) of the inferred hidden state of the
            standard process by each model, mean and standard deviation of shape (T,); plotted in order (first
            underneath), each as a line over a +/- 1 SD band
        save_path: full path of the .png to write
        fig_width: width of the figure, in inches
        panel_height_scale: factor applied to the height of every panel (PANEL_HEIGHTS of visualize_model_predictions)
        inference_model: HAudIn instance that produced inference_states
        inference_states: output of inference_model.inference()
        true_contexts: true context of each timestep (STD_ID / DEV_ID), shape (T,)
        true_dpos: true deviant position of each timestep (constant within a trial), shape (T,)
        true_rules: true rule of each timestep (constant within a trial), shape (T,)
        true_parameters: dict {'tau', 'b', 'process_noise'} of true parameter values, one per process, shape (N_ctx,),
            index STD_ID / DEV_ID; process_noise is a variance (sigma_q**2)
        comparison_parameter_estimates: dict {parameter name ('tau', 'b' or 'process_noise'): list of (estimates,
            colour, label)} of the estimates of other models (e.g. the old KF), estimates of shape (T,); a parameter
            left out of the dict gets no comparison line
        show_abstract_level_probabilities: add one panel per abstract level (context, deviant position, rule) with the
            filtered probabilities of its values, p(. | H_t, y_t), over a background coloured with its true value
        show_state_distributions: add one panel with the filtered distribution of the hidden state of both processes
            and their true hidden states (plot_state_distributions)
        show_estimate_use_start: add one vertical line per process, on every panel, after the timestep at which its
            estimates start being used (min_transitions_before_PE)
        show_parameter_estimates: add one panel per parameter (tau, b, process noise variance) with the estimates of
            each process after the merge at the end of each trial
    """
    n_timesteps = true_states.shape[0]
    x = np.arange(n_timesteps)

    # Panels, from top to bottom
    panel_names = ['hidden_states']
    if show_abstract_level_probabilities:
        panel_names += ['context_probabilities', 'dpos_probabilities', 'rule_probabilities']
    if show_state_distributions:
        panel_names.append('state_distributions')
    if show_parameter_estimates:
        panel_names += ['tau', 'b', 'process_noise']
    fig, axes_by_panel = create_stacked_panels(panel_names, fig_width, panel_height_scale)
    ax = axes_by_panel['hidden_states']

    # First panel: true hidden state of the standard process, and its inferred value by each model
    true_state_line, = ax.plot(x, true_states[:, STD_ID], color=TRUE_STATE_COLOR, linewidth=1)
    handles = [true_state_line]
    labels = [r'$x_t^{\mathrm{std}}$ (true)']
    for mean, sd, color, label in inferred_std_states:
        mean = np.asarray(mean, dtype=float)
        sd = np.asarray(sd, dtype=float)
        line, = ax.plot(x, mean, color=color, alpha=0.8, linewidth=1)
        band = ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.2)
        handles.append((band, line))
        labels.append(label)

    # Start of the use of each process's estimates, on every panel; keyed in the legend of the first panel
    if show_estimate_use_start:
        estimate_use_start_timesteps = get_estimate_use_start_timesteps(inference_model, inference_states)
        for i_ctx, context_label in [(STD_ID, 'std'), (DEV_ID, 'dev')]:
            if estimate_use_start_timesteps[i_ctx] is not None:
                for panel_ax in axes_by_panel.values():
                    panel_ax.axvline(estimate_use_start_timesteps[i_ctx] + 0.5, color=CONTEXT_COLORS[i_ctx],
                                     linestyle=':', linewidth=1.2)
                handles.append(plt.Line2D([0], [0], color=CONTEXT_COLORS[i_ctx], linestyle=':', linewidth=1.2))
                labels.append(context_label + r' $\hat{\theta}$ start')

    ax.set_xlim(-0.5, n_timesteps - 0.5)
    ax.set_xlabel('timestep')
    ax.set_ylabel('hidden state (std)')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_title(title, fontsize=8)
    ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7,
              handler_map={tuple: HandlerTuple(ndivide=None)})

    # Optional panels: filtered probabilities of the values of each abstract level, over its true value
    if show_abstract_level_probabilities:
        plot_category_probabilities(
            axes_by_panel['context_probabilities'], inference_states['hat_ck_filtered'], [STD_ID, DEV_ID],
            ['std', 'dev'], CONTEXT_COLORS, true_contexts, r'$p(c_t = c \mid H_t, y_t)$')
        dpos_colors = dict(zip(inference_model.dpos_set, DPOS_COLORS))
        plot_category_probabilities(
            axes_by_panel['dpos_probabilities'], inference_states['hat_dk_filtered'], inference_model.dpos_set,
            [f'dpos {m}' for m in inference_model.dpos_set], dpos_colors, true_dpos, r'$p(d_k = m \mid H_t, y_t)$')
        rule_values = np.arange(inference_model.N_rules)
        plot_category_probabilities(
            axes_by_panel['rule_probabilities'], inference_states['hat_rk_filtered'], rule_values,
            [f'rule {r}' for r in rule_values], RULE_COLORS, true_rules, r'$p(r_k = r \mid H_t, y_t)$')

    # Optional panel: filtered distribution of the hidden state of both processes, over the range of their true values
    # and inferred means
    if show_state_distributions:
        state_means = inference_states['hat_x_mean_filtered_ctx']
        state_values = np.concatenate([true_states.ravel(), state_means.ravel()])
        state_margin = 0.05 * (np.max(state_values) - np.min(state_values))
        y_limits = (np.min(state_values) - state_margin, np.max(state_values) + state_margin)
        plot_state_distributions(axes_by_panel['state_distributions'], state_means,
                                 inference_states['hat_x_var_filtered_ctx'], true_states, y_limits)

    # Optional panels: estimates of each parameter after the merge at the end of each trial
    if show_parameter_estimates:
        parameter_ylabels = {'tau': 'tau estimate', 'b': 'b estimate', 'process_noise': r'$\sigma_q^2$ estimate'}
        for parameter_name, ylabel in parameter_ylabels.items():
            if parameter_name in comparison_parameter_estimates:
                comparison_estimates = comparison_parameter_estimates[parameter_name]
            else:
                comparison_estimates = []
            plot_parameter_estimates(axes_by_panel[parameter_name], inference_model, inference_states, parameter_name,
                                     true_parameters[parameter_name], comparison_estimates, ylabel,
                                     show_legend=(parameter_name == 'tau'))

    # The timestep axis is labelled on the first panel and repeated at the bottom of the figure
    lower_panel_names = panel_names[1:]
    for panel_name in lower_panel_names[:-1]:
        axes_by_panel[panel_name].tick_params(axis='x', labelbottom=False)
    if len(lower_panel_names) > 0:
        axes_by_panel[lower_panel_names[-1]].set_xlabel('timestep')

    fig.savefig(save_path, bbox_inches='tight', pad_inches=0.1, dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    pass
