"""
This file implements the W2-ABC (Wasserstein Distance-based ABC) for the SIR model.
Key functionalities:
1. Define simulation hyperparameters and the SIR forward model.
2. Calculate the Wasserstein distance between time series using the Curve Matching Distance (CMD).
3. Perform ABC rejection sampling based on the Wasserstein distance to estimate posterior parameters.
4. Summarize and save experimental results.
"""
# ============================================================================
# 1. Hyperparameters and File Paths
# ============================================================================
# -----------------------------
# Imports and Dependencies
# ----------------------------- 
import os
from matplotlib.lines import lineStyles
import numpy as np
import tensorflow as tf
from math import *
from scipy.stats import beta
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pickle
import ot
import scipy
from scipy.stats import beta
import csv
import sys

# Model parameters
N = 12800  # Total population
T_steps = 100  # Number of time steps
dt = 0.5  # Time interval (0.5 means 2x sampling frequency)
d_theta_universal = 2  # Dimension of parameter theta (infection rate, recovery rate)
d_x_universal = 1  # Dimension of observed data x (new infections)
true_ps = np.array([0.41, 0.12])
true_ps_list = [0.41, 0.12]

# parameters for reject sampling 
reject_sampling_n_samples = 1000000

# File paths
current_dir = os.getcwd()
fig_folder = "w2abc_fig"
os.makedirs(fig_folder, exist_ok=True)
ps_folder = "w2abc_ps"
os.makedirs(ps_folder, exist_ok=True)

# tM matrix for wasserstein distance
u_times= np.arange(T_steps) + 1
v_times = np.arange(T_steps) + 1
u_times = u_times.astype(np.float32)
v_times = v_times.astype(np.float32)
tM = np.zeros((len(u_times), len(v_times)))
for i in range(len(u_times)):
    for j in range(len(v_times)):
        tM[i, j] = np.abs(u_times[i] - v_times[j])
        tM = np.power(tM, 1)

# color setting and upper labels
truth_color = "#FF6B6B"
est_color = "#4D96FF"
upper_labels = ["\\theta_1", "\\theta_2"]

# ============================================================================
# 2. SIR Model Components (Prior & Forward Simulation)
# ============================================================================


class sir_prior:
    def __init__(self):
        pass

    def random(self, batch_size):
        """Generate samples from the prior distribution for SIR parameters."""
        lambda_ = np.random.lognormal(
            mean=np.log(0.4), sigma=0.5, size=batch_size
        )  # Infection rate
        mu_ = np.random.lognormal(
            mean=np.log(1 / 8), sigma=0.4, size=batch_size
        )  # Recovery rate
        return np.stack([lambda_, mu_], axis=1)

    def pdf(self, theta):
        """Compute the probability density function for SIR parameters (Lognormal prior).
        """
        if len(theta.shape) == 2:
            lambda_ = theta[:, 0]  # Infection rate
            mu_ = theta[:, 1]  # Recovery rate
            
            # Lognormal PDF for lambda: mean=ln(0.4), sigma=0.5
            mu_lambda = np.log(0.4)
            sigma_lambda = 0.5
            log_lambda = np.log(lambda_)
            pdf_lambda = (1.0 / (lambda_ * sigma_lambda * np.sqrt(2 * np.pi))) * \
                         np.exp(-(log_lambda - mu_lambda)**2 / (2 * sigma_lambda**2))
            
            # Lognormal PDF for mu: mean=ln(1/8), sigma=0.4
            mu_mu = np.log(1.0 / 8.0)
            sigma_mu = 0.4
            log_mu = np.log(mu_)
            pdf_mu = (1.0 / (mu_ * sigma_mu * np.sqrt(2 * np.pi))) * \
                     np.exp(-(log_mu - mu_mu)**2 / (2 * sigma_mu**2))
            
            # Joint PDF (assuming independence)
            pdf = pdf_lambda * pdf_mu
            
        elif len(theta.shape) == 1:
            lambda_ = theta[0]  # Infection rate
            mu_ = theta[1]  # Recovery rate
            
            # Lognormal PDF for lambda: mean=ln(0.4), sigma=0.5
            mu_lambda = np.log(0.4)
            sigma_lambda = 0.5
            log_lambda = np.log(lambda_)
            pdf_lambda = (1.0 / (lambda_ * sigma_lambda * np.sqrt(2 * np.pi))) * \
                         np.exp(-(log_lambda - mu_lambda)**2 / (2 * sigma_lambda**2))
            
            # Lognormal PDF for mu: mean=ln(1/8), sigma=0.4
            mu_mu = np.log(1.0 / 8.0)
            sigma_mu = 0.4
            log_mu = np.log(mu_)
            pdf_mu = (1.0 / (mu_ * sigma_mu * np.sqrt(2 * np.pi))) * \
                     np.exp(-(log_mu - mu_mu)**2 / (2 * sigma_mu**2))
            
            # Joint PDF (assuming independence)
            pdf = pdf_lambda * pdf_mu
            
        return pdf


def sir_sampler(theta, T_steps):
    """Generate observations from the SIR model with noise.

    Args:
        theta (np.ndarray): SIR parameters with shape (batch_size, d)
        T_steps (int): Number of time steps to simulate

    Returns:
        np.ndarray: Observed new infections with shape (batch_size, T_steps)
    """
    # Ensure input is 2D array
    theta = np.atleast_2d(theta)
    lambda_ = theta[:, 0]  # Infection rate
    mu_ = theta[:, 1]  # Recovery rate
    batch_size = theta.shape[0]

    # Batch initialization
    N_German = 83000000
    I = np.random.gamma(2, 20, size=batch_size) / N_German  # Initial infected proportion
    S = 1 - I  # Initial susceptible proportion
    R = np.zeros_like(I)  # Initial recovered proportion
    sigma = 0.03  # Observation noise standard deviation

    I_new_obs_list = []
    
    # Total number of internal steps needed
    steps_per_obs = int(1.0 / dt)

    for obs_idx in range(T_steps):
        # For each observation, we perform multiple internal steps
        for step in range(steps_per_obs):
            # Scale the rate parameters by dt for smaller time steps
            I_new = lambda_ * S * I * dt

            # overflow protection
            I_new = np.where(I_new < S, I_new, S)

            S = S - I_new  # Update susceptible
            I = I + I_new - mu_ * I * dt  # Update infected
            R = R + mu_ * I * dt  # Update recovered
        
        # Add observation noise after all internal steps
        white_noise = np.random.normal(0, sigma, size=batch_size)
        I_new_obs = (1 + white_noise) * I_new
        I_new_obs = np.clip(I_new_obs, 0.0, 1.0)

        I_new_obs_list.append(I_new_obs)

    sir_observation = np.array(I_new_obs_list).T

    return sir_observation


# ============================================================================
# 3. Wasserstein Distance & ABC Inference Logic
# ============================================================================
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
    y_true : Observations (y observed) -- (T_steps, d_x_universal)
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
    iteration_count = 0

    theta = prior.random(n_samples) # (n_samples, d_theta_universal)
    y_hat = y_sampler(theta, T_steps) # (n_samples, T_steps, d_x_universal)

    for i in range(n_samples):
        d = distance(y_hat[i], y_true)

        if d < threshold:
            theta_list.append(theta[i])
            accept_count += 1

    accp_rate = accept_count / n_samples

    return np.array(theta_list), accp_rate


# ============================================================================
# 4. Experiments Execution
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
    x_target = obs_xs.reshape(T_steps,)  # Target observations for SIR model
    
    wasserstein_p = 2  # order of wasserstein distance
    wasserstein_lambda = (np.max(x_target) - np.min(x_target)) / T_steps  # penalty coefficient for tfw2d

    prior = sir_prior()
    tfw2d = t_fast_wasserstein(wasserstein_p, wasserstein_lambda)

    # determine threshold
    theta_sample = prior.random(5000)  # Sample from prior to determine threshold
    observation_sample = sir_sampler(theta_sample, T_steps)  # Generate observations
    distances = np.array([
        tfw2d(obs,x_target) for obs in observation_sample
    ])  # Calculate distances
    reject_sampling_threshold = np.quantile(distances, 0.001)  # 1% quantile as threshold
    print("Threshold for Wasserstein distance:", reject_sampling_threshold)

    # -------------------------
    # run reject sampling
    # -------------------------
    
    print("Wasserstein ABC Reject Sampling starting...")    
    start_time = time.time()
    wasserstein_theta, accp_rate = reject_sampling(
        x_target,
        sir_sampler,
        prior,
        tfw2d,
        n_samples=reject_sampling_n_samples,
        threshold=reject_sampling_threshold,
    )
    end_time = time.time()
    elapsed_time_str = time.strftime("%H:%M:%S", time.gmtime(end_time - start_time))

    # save wasserstein_theta
    ps_path = os.path.join(ps_folder,f"w2abc_ps_{it}.npy")
    np.save(ps_path, wasserstein_theta)

    # calculate bias
    w2theta_mean = np.mean(wasserstein_theta, axis=0)
    bias = np.linalg.norm(w2theta_mean - true_ps, ord=2)
    bias_vec = np.abs(w2theta_mean - true_ps)

    # construct 95% credible interval for each parameter
    def credible_interval(Y0, true_params=None):
        """
        :param Y0: [Np, d]
        :param true_params: True parameter values for coverage rate calculation
        :return: (low, high, coverage_rate, coverage_by_param)
        """
        Np_temp = Y0.shape[0]
        Y0_temp = np.array(Y0)
        Y0_temp = np.sort(Y0_temp, axis=0)
        low = Y0_temp[int(0.025 * Np_temp), :]
        high = Y0_temp[int(0.975 * Np_temp), :]
        
        # Calculate coverage rate and per-parameter coverage
        coverage_rate = None
        coverage_by_param = None
        if true_params is not None:
            true_params = np.array(true_params)
            # Check if each parameter falls within its credible interval
            in_ci = (true_params >= low) & (true_params <= high)
            # Individual coverage for each parameter (0 or 1)
            coverage_by_param = in_ci.astype(int)
            # Overall coverage: 1 only if ALL parameters are covered
            coverage_rate = 1 if np.all(in_ci) else 0
        
        return low, high, coverage_rate, coverage_by_param

    # plot estimate posterior
    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    x_limits = {
        0: (0.3, 0.6),
        1: (0, 0.2),
    }
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d_theta_universal)):
        sns.kdeplot(
            wasserstein_theta[:, j],
            ax=axs[j],
            label="W2ABC",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    for ax, true_p in zip(axs, true_ps_list):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    # plot 95% credible interval
    low, high, coverage_rate_w2abc, coverage_by_param_w2abc = credible_interval(wasserstein_theta, true_params=true_ps_list)
    ci_length = high - low
    for i in range(d_theta_universal):
        axs[i].fill_betweenx(axs[i].get_ylim(), low[i], high[i], color=est_color, alpha=0.3)
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    # save figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    graph_path = os.path.join(fig_folder, f"sir_w2abc_{it}.png")
    plt.savefig(graph_path)
    plt.close()

    return (
        elapsed_time_str,
        bias,
        bias_vec,
        low,
        high,
        accp_rate,
        ci_length,
        coverage_rate_w2abc,
        coverage_by_param_w2abc,
    )


# ============================================================================
# 5. Summary Statistics & Results Analysis
# ============================================================================


csv_file = "w2_sir_result1.csv"
credible_interval_file = "w2_sir_credible_interval1.csv"

with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "run_time",
            "bias",
            "bias_1",
            "bias_2",
            "acceptance_rate",
            "coverage_rate_w2abc",
            "coverage_param1_w2abc",
            "coverage_param2_w2abc",
        ]
    )

with open(credible_interval_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "ci_length_1",
            "ci_length_2",
            "low_Y0_1",
            "high_Y0_1",
            "low_Y0_2",
            "high_Y0_2",
        ]
    )

# ========================================
# Main Execution
# ========================================

for it in range(100):
    (
        elapsed_time_str,
        bias,
        bias_vec,
        low,
        high,
        accp_rate,
        ci_length,
        coverage_rate_w2abc,
        coverage_by_param_w2abc,
    ) = run_w2abc(it)

    with open(csv_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([
            it, 
            elapsed_time_str, 
            bias, 
            bias_vec[0], 
            bias_vec[1], 
            accp_rate,
            coverage_rate_w2abc,
            coverage_by_param_w2abc[0],
            coverage_by_param_w2abc[1],
        ])
    with open(credible_interval_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([it, *ci_length, low[0], high[0], low[1], high[1]])


# ==========================================
# SUMMARY STATISTICS
# ==========================================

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
coverage_rate_w2abc_list = []
coverage_param1_w2abc_list = []
coverage_param2_w2abc_list = []
ci_len_lists = [[], []]

with open(csv_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 9:
            try:
                run_time_seconds_list.append(_hms_to_seconds(row[1]))
                bias_list.append(float(row[2]))
                coverage_rate_w2abc_list.append(float(row[6]))
                coverage_param1_w2abc_list.append(float(row[7]))
                coverage_param2_w2abc_list.append(float(row[8]))
            except (ValueError, IndexError):
                pass

with open(credible_interval_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 3:
            try:
                # CI lengths: indices 1-2
                for i in range(2):
                    ci_len_lists[i].append(float(row[i+1]))
            except (ValueError, IndexError):
                pass

avg_run_time_str = _seconds_to_hms(float(np.mean(run_time_seconds_list)) if run_time_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")

avg_coverage_rate_w2abc = float(np.mean(coverage_rate_w2abc_list)) if coverage_rate_w2abc_list else float("nan")

avg_coverage_param1_w2abc = float(np.mean(coverage_param1_w2abc_list)) if coverage_param1_w2abc_list else float("nan")
avg_coverage_param2_w2abc = float(np.mean(coverage_param2_w2abc_list)) if coverage_param2_w2abc_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]

summary_file = "w2_sir_summary.csv"
with open(summary_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Average_Run_Time",
        "Average_Bias",
        "Median_Bias",
        "Average_CI_Length_1",
        "Average_CI_Length_2",
        "Average_Coverage_Rate_W2ABC",
        "Average_Coverage_Param1_W2ABC",
        "Average_Coverage_Param2_W2ABC",
    ])
    writer.writerow([
        avg_run_time_str,
        avg_bias,
        median_bias,
        avg_ci_lens[0] if len(avg_ci_lens) > 0 else float('nan'),
        avg_ci_lens[1] if len(avg_ci_lens) > 1 else float('nan'),
        avg_coverage_rate_w2abc,
        avg_coverage_param1_w2abc,
        avg_coverage_param2_w2abc,
    ])

print(f"\nSummary statistics saved to: {summary_file}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Average Coverage Rate (W2ABC): {avg_coverage_rate_w2abc:.4f}")
print(f"  Average Coverage Param1 (W2ABC): {avg_coverage_param1_w2abc:.4f}")
print(f"  Average Coverage Param2 (W2ABC): {avg_coverage_param2_w2abc:.4f}")
