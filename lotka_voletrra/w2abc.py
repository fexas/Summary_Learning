"""
This file implements the W2-ABC (Wasserstein Distance-based ABC) for the Lotka-Volterra model.
Key functionalities:
1. Define simulation hyperparameters and the Lotka-Volterra forward model.
2. Calculate the Wasserstein distance between time series using the Curve Matching Distance (CMD).
3. Perform ABC rejection sampling based on the Wasserstein distance to estimate posterior parameters.
4. Summarize and save experimental results.
"""

# ============================================================================
# 1. Imports and Dependencies
# ============================================================================
import os
import numpy as np
import tensorflow as tf
from math import *
import matplotlib.pyplot as plt
import seaborn as sns
import time
import ot
import csv
from scipy.integrate import odeint
import warnings

# ============================================================================
# 2. Configuration & Hyperparameters
# ============================================================================
# parameters for data
N = 12800
n_points = 200  # n_points 
n = n_points  # sample_size
d = 4  # dimension of parameter theta
d_x = 2  # dimenision of x
p = 9  # dimension of summary statistics
Q = 1  # number of draw from \exp{\frac{\Vert \theta_i - \theta_j \Vert^2}{w}} in first penalty
batch_size = 256

# params for lv model
T_count = 20
x0 = 100
y0 = 50
p_lower_bounds = tf.constant([[0, 0, 0, 0]], dtype=tf.float32)
p_upper_bounds = tf.constant([[2, 0.1,  1, 0.1]], dtype=tf.float32)
p_lower_list = np.array([0, 0, 0, 0])
p_higher_list = np.array([2, 0.1,  1, 0.1])
true_ps = np.array([1, 0.01, 0.5, 0.01])
true_ps_tf = tf.convert_to_tensor(true_ps, dtype=tf.float32)
true_ps_ls = true_ps.tolist()

# tM matrix for wasserstein distance
u_times= np.arange(n_points) + 1
v_times = np.arange(n_points) + 1
u_times = u_times.astype(np.float32)
v_times = v_times.astype(np.float32)
tM = np.zeros((len(u_times), len(v_times)))
for i in range(len(u_times)):
    for j in range(len(v_times)):
        tM[i, j] = np.abs(u_times[i] - v_times[j])
        tM = np.power(tM, 1)

# params for w2abc
rng = np.random
N_proposal = 1000000

# color setting
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels=["\\theta_1","\\theta_2","\\theta_3","\\theta_4"]

# File paths
current_dir = os.getcwd()
fig_folder = "w2abc_fig"
os.makedirs(fig_folder, exist_ok=True)
ps_folder = "w2abc_ps"
os.makedirs(ps_folder, exist_ok=True)

quan_record_path = "w2_quan_record.csv"


# ============================================================================
# 3. Lotka-Volterra Model Components (ODE & Prior)
# ============================================================================

class lv_prior:
    def __init__(self):
        pass

    def random(self, batch_size):
        """Generate samples from the prior distribution for Lotka-Volterra model parameters.
        Prior: Uniform[0, 2] × [0, 0.1] × [0, 1] × [0, 0.1]
        """
        theta = np.random.uniform(p_lower_list, p_higher_list, size=(batch_size, 4))
        return theta
    
    def pdf(self, theta):
        """Calculate the prior PDF (joint density) for given parameters.
        Prior: Uniform[0, 2] × [0, 0.1] × [0, 1] × [0, 0.1]
        
        Args:
            theta: (batch_size, 4) array of parameters [alpha, beta, gamma, delta]
        
        Returns:
            pdf_vals: (batch_size,) array of PDF values
        """
        theta = np.atleast_2d(theta)
        batch_size = theta.shape[0]
        
        # Extract parameters
        alpha = theta[:, 0]
        beta = theta[:, 1]
        gamma = theta[:, 2]
        delta = theta[:, 3]
        
        # Uniform PDF: f(x) = 1/(b-a) if a <= x <= b, else 0
        # Bounds: alpha in [0, 2], beta in [0, 0.1], gamma in [0, 1], delta in [0, 0.1]
        bounds = np.array([[0, 2], [0, 0.1], [0, 1], [0, 0.1]])
        
        # Check if all parameters are within bounds
        in_bounds = np.ones(batch_size, dtype=bool)
        for i in range(4):
            in_bounds &= (theta[:, i] >= bounds[i, 0]) & (theta[:, i] <= bounds[i, 1])
        
        # Calculate PDF: uniform distribution has constant density within bounds
        # PDF = 1 / (product of interval lengths)
        interval_lengths = bounds[:, 1] - bounds[:, 0]  # [2, 0.1, 1, 0.1]
        normalization_constant = 1.0 / np.prod(interval_lengths)  # 1 / (2 * 0.1 * 1 * 0.1) = 50
        
        pdf_vals = np.where(in_bounds, normalization_constant, 0.0)
        
        return pdf_vals

def lotka_volterra_forward(params, n_obs, T_span, x0, y0):

    def lotka_volterra_equations(state, t, alpha, beta, gamma, delta):
        x, y = state
        dxdt = alpha * x - beta * x * y
        dydt = -gamma * y + delta * x * y
        return [dxdt, dydt]

    def ecology_model(
        alpha, beta, gamma, delta, t_span=[0, 5], t_steps=100, initial_state=[1, 1]
    ):
        t = np.linspace(t_span[0], t_span[1], t_steps)
        state = odeint(
            lotka_volterra_equations, initial_state, t, args=(alpha, beta, gamma, delta)
        )
        x, y = state.T  # Transpose to get x and y arrays

        return (
            x,  # Prey time series
            y,  # Predator time series
            t,  # time
        )

    # parameter for the Lotka-Volterra model
    t_steps = n_obs
    t_span = [0, T_span]
    alpha, beta, gamma, delta = params  # Direct use (no log transformation)
    x0_init = x0 + rng.normal(0, 1)
    y0_init = y0 + rng.normal(0, 1)
    x0_init = max(1e-3, x0_init)
    y0_init = max(1e-3, y0_init)
    initial_state = [x0_init, y0_init]
    noise_scale = 0.1

    x, y, t = ecology_model(
        alpha,
        beta,
        gamma,
        delta,
        t_span=t_span,
        t_steps=t_steps,
        initial_state=initial_state,
    )

    # add noise to the time series
    x += rng.normal(0, noise_scale, size=x.shape)
    y += rng.normal(0, noise_scale, size=y.shape)
    # ensure populations are non-negative
    x = np.maximum(x, 1e-3)
    y = np.maximum(y, 1e-3)

    # concatenate the observed time series of x and y
    observed_X = np.concatenate((x.reshape(-1, 1), y.reshape(-1, 1)), axis=1)

    return observed_X


def lv_sampler(theta):
    theta = np.atleast_2d(theta)
    X = np.zeros((theta.shape[0], n_points, 2))

    for j in range(theta.shape[0]):
        X[j] = lotka_volterra_forward(theta[j], n_points, T_count, x0, y0)
    return X


# ============================================================================
# 4. Wasserstein Distance & ABC Inference Logic
# ============================================================================
# Wasserstein distance for time series
def t_fast_wasserstein(p, penalty_lambda):
    """
    Wasserstein distance for time series
    Inputs
    -----------
    p: order of the wasserstein distance

    Outputs
    -----------
    distance: function which return p-wasserstein distance between two sets
    """
    try:
        if p > 0:

            def distance(u_values, v_values):
                """
                Inputs
                ---------
                u_values: dataset, type array or list, shape = (n,.)
                v_values: dataset, type array or list, shape = (n,.)

                Outputs
                ---------
                dist: scalar, value of distance
                """

                a, b = ot.unif(len(u_values)), ot.unif(len(v_values))

                # covert all datatype to float 32
                u_values = u_values.astype(np.float32)
                v_values = v_values.astype(np.float32)

                if np.array(u_values)[0].shape != ():
                    M = np.power(ot.dist(u_values, v_values, metric="euclidean"), 1)
                else:
                    M = np.zeros((len(u_values), len(v_values)))
                    for i in range(len(u_values)):
                        for j in range(len(v_values)):
                            M[i, j] = np.abs(u_values[i] - v_values[j])
                    M = np.power(M, 1)

                M = M + penalty_lambda * tM
                M = np.power(M, p)

                dist = np.power(ot.emd2(a, b, M), 1 / p)
                return dist

    except:
        print("p must be positive")
    return distance


# reject sampling
def reject_sampling(y_true, y_sampler, prior, distance, n_samples, threshold):
    """
    Inputs
    -------------
    y_true : Observations (y observed)
    y_sampler: function which takes two parameters theta at first and length
    prior: class
    distance: distance to use for ABC
    n_samples: number of particles
    ---------------
    Outputs:
    theta_list : np.array(), sampled particles
    list_epsilon: np.array(), distance between y_true and y_hat generated for all accepted samples
    --------------
    """
    
    theta_list = []
    accept_count = 0
    theta_proposal = prior.random(n_samples)
    y_hat_proposal = y_sampler(theta_proposal)
    
    for i in range(n_samples):
        d = distance(y_hat_proposal[i], y_true)

        if d < threshold:
            theta_list.append(theta_proposal[i])
            accept_count += 1
    
    accp_rate = accept_count / n_samples

    return np.array(theta_list), accp_rate


# ============================================================================
# 5. Runtime & Execution Logic
# ============================================================================


def run_w2abc(it):
    """
    Inputs
    -------------
    it: number of iterations
    ---------------
    """
    
    obs_data_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(obs_data_path)  # Shape: (n, d_x)

    x_target  = obs_xs.reshape(n,d_x)
    wasserstein_p = 2  # order of wasserstein distance
    wasserstein_lambda = (np.max(x_target) - np.min(x_target)) / n_points

    prior = lv_prior()
    tfw2d = t_fast_wasserstein(wasserstein_p, wasserstein_lambda)

    # determine threshold
    theta_sample = prior.random(5000)
    observation_sample = lv_sampler(theta_sample)
    distances = np.array([tfw2d(obs, x_target) for obs in observation_sample])
    threshold = np.quantile(distances, 0.001)  # 0.1% quantile as threshold
    print("Threshold for Wasserstein distance:", threshold)
    # if threshold is nan, using warning and return directly
    if np.isnan(threshold):
        warnings.warn("Threshold is NaN. Returning directly.")
        return
    # record the threshold
    with open(quan_record_path, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([it, threshold])

    time_start = time.time()
    wasserstein_theta, accp_rate = reject_sampling(
        y_true=x_target,
        y_sampler=lv_sampler,
        prior=prior,
        distance=tfw2d,
        n_samples=N_proposal,
        threshold=threshold
    )
    time_end = time.time()
    time_taken = time_end - time_start
    elapsed_time_str = time.strftime("%H:%M:%S", time.gmtime(time_taken))

    # save wasserstein_theta
    ps_path = os.path.join(ps_folder,f"w2abc_ps_{it}.npy")
    np.save(ps_path, wasserstein_theta)

    # calculate bias
    w2theta_mean = np.mean(wasserstein_theta, axis=0)
    bias = np.linalg.norm(w2theta_mean - true_ps, ord=2)
    bias_vec = np.abs(w2theta_mean - true_ps)


    def credible_interval(Y0):
        """
        :param Y0: [Np, d]
        :return: [d, 2]
        """
        Np_temp = Y0.shape[0]
        # if Y0 is a tensor, convert it to numpy array
        if isinstance(Y0, tf.Tensor):
            Y0_temp = Y0.numpy()
        else:
            Y0_temp = Y0
        Y0_temp = np.sort(Y0_temp, axis=0)
        low = Y0_temp[int(0.025 * Np_temp), :]
        high = Y0_temp[int(0.975 * Np_temp), :]
        return low, high

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 4, figsize=(20, 6))

    x_limits = [
        [0, 2],  # theta_0 (alpha)
        [0, 0.1],  # theta_1 (beta)
        [0, 1],  # theta_2 (gamma)
        [0, 0.1],  # theta_3 (delta)
    ]
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            wasserstein_theta[:, j],
            ax=axs[j],
            fill=False,
            label="W2ABC",
            color=est_color,
            linestyle="-",
            linewidth=1.5,
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    # 在每个子图上添加竖线表示真实参数的位置
    for ax, true_p in zip(axs, true_ps_ls):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    # 在每个子图上绘制 95% credible interval
    low, high = credible_interval(wasserstein_theta)
    credible_interval_length = high - low
    for i in range(d):
        # low, high = credible_interval(Y0)
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color=est_color, alpha=0.3
        )  # 填充带状区域
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    fig_path = os.path.join(fig_folder, f"w2abc_{it}.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

    return (
        elapsed_time_str,
        bias,  # Bias of W2ABC
        bias_vec,  # Bias vector of W2ABC
        accp_rate,  # Return acceptance rate for reject sampling
        low,  # Lower bound of credible interval
        high,  # Upper bound of credible interval
        credible_interval_length,  # Length of credible interval
    )


csv_file = "w2_lv_result1.csv"
credible_interval_file = "w2_lv_credible_interval1.csv"

with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "run_time",
            "bias",
            "acceptance_rate",  # Add acceptance rate column
            "bias_theta1",
            "bias_theta2",
            "bias_theta3",
            "bias_theta4",
        ]
    )

with open(credible_interval_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "interval_length_theta1",
            "interval_length_theta2",
            "interval_length_theta3",
            "interval_length_theta4",
            "low_Y0_1",
            "high_Y0_1",
            "low_Y0_2",
            "high_Y0_2",
            "low_Y0_3",
            "high_Y0_3",
            "low_Y0_4",
            "high_Y0_4",
            "coverage_rate",
            "coverage_param_1",
            "coverage_param_2",
            "coverage_param_3",
            "coverage_param_4",
        ]
    )

# -----------------------------
# Main Execution
# -----------------------------

for it in range(100):
    (
        elapsed_time_str,
        bias, 
        bias_vec,  # Bias vector of W2ABC
        accp_rate,  # Get acceptance rate from reject sampling
        low,  # Lower bound of credible interval
        high,  # Upper bound of credible interval
        credible_interval_length,  # Length of credible interval
    ) = run_w2abc(it)

    with open(csv_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([it, elapsed_time_str, bias, accp_rate, *bias_vec])

    # Calculate coverage rates
    coverage_params = [
        1 if (low[i] <= true_ps[i] <= high[i]) else 0
        for i in range(d)
    ]
    coverage_rate = 1 if all(coverage_params) else 0

    with open(credible_interval_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(
            [it, *credible_interval_length, 
                low[0], high[0],
                low[1], high[1],
                low[2], high[2],
                low[3], high[3],
                coverage_rate,
                *coverage_params]
            )

print("\n" + "="*60)
print("All experiments completed!")
print(f"Results saved to:")
print(f"  - {csv_file}")
print(f"  - {credible_interval_file}")
print("="*60)


# ============================================================================
# 6. Summary Statistics & Results Analysis
# ============================================================================

def _hms_to_seconds(hms: str) -> float:
    try:
        h, m, s = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    except Exception:
        return 0.0

def _seconds_to_hms(seconds: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(max(0, int(round(seconds)))))

run_time_seconds_list = []
bias_list = []
ci_len_lists = [[], [], [], []]
coverage_rate_list = []
coverage_param_lists = [[], [], [], []]

with open(csv_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 3:
            try:
                run_time_seconds_list.append(_hms_to_seconds(row[1]))
                bias_list.append(float(row[2]))
            except (ValueError, IndexError):
                pass

with open(credible_interval_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 5:
            try:
                # CI lengths: indices 1-4
                for i in range(4):
                    ci_len_lists[i].append(float(row[i+1]))
                
                # Coverage rate: index 13 (coverage_rate)
                if len(row) > 13:
                    coverage_rate_list.append(int(row[13]))
                
                # Coverage per param: indices 14-17
                if len(row) > 17:
                    for i in range(4):
                        coverage_param_lists[i].append(int(row[14+i]))
            except (ValueError, IndexError):
                pass

# compute average run time
avg_run_time_str = _seconds_to_hms(float(np.mean(run_time_seconds_list)) if run_time_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]

#  coverage rate 
avg_coverage_rate = float(np.mean(coverage_rate_list)) if coverage_rate_list else float("nan")

# per-parameter coverage rate
avg_coverage_params = [float(np.mean(lst)) if lst else float("nan") for lst in coverage_param_lists]

summary_file = "w2_lv_summary.csv"
with open(summary_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Average_Run_Time",
        "Average_Bias",
        "Median_Bias",
        "Average_CI_Length_1",
        "Average_CI_Length_2",
        "Average_CI_Length_3",
        "Average_CI_Length_4",
        "Average_Coverage_Rate",
        "Average_Coverage_Param_1",
        "Average_Coverage_Param_2",
        "Average_Coverage_Param_3",
        "Average_Coverage_Param_4",
    ])
    writer.writerow([
        avg_run_time_str,
        avg_bias,
        median_bias,
        avg_ci_lens[0] if len(avg_ci_lens) > 0 else float('nan'),
        avg_ci_lens[1] if len(avg_ci_lens) > 1 else float('nan'),
        avg_ci_lens[2] if len(avg_ci_lens) > 2 else float('nan'),
        avg_ci_lens[3] if len(avg_ci_lens) > 3 else float('nan'),
        avg_coverage_rate,
        avg_coverage_params[0] if len(avg_coverage_params) > 0 else float('nan'),
        avg_coverage_params[1] if len(avg_coverage_params) > 1 else float('nan'),
        avg_coverage_params[2] if len(avg_coverage_params) > 2 else float('nan'),
        avg_coverage_params[3] if len(avg_coverage_params) > 3 else float('nan'),
    ])

print(f"\nSummary statistics saved to: {summary_file}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Coverage Rate: {avg_coverage_rate:.4f}")
print(f"\n  Per-Parameter Coverage:")
for i in range(d):
    print(f"    Param {i+1}: {avg_coverage_params[i]:.4f}")