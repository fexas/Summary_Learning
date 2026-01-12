"""
This file implements the Wasserstein distance-based Approximate Bayesian Computation (W2-ABC) for the Toy Example.
Key functionalities:
1. Define hyperparameters and file paths for the experiments.
2. Define the simulator model and prior distributions for the Toy Example.
3. Implement Fast Wasserstein distance calculations using optimal transport.
4. Run the ABC rejection sampling algorithm based on the Wasserstein metric.
5. Summarize and save experimental results.
"""

# -----------------------------
# Imports and Dependencies
# -----------------------------
import os
import numpy as np
import tensorflow as tf
from math import *
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pickle
import ot
import scipy
from scipy.stats import beta
import csv
import sys

# ============================================================================
# 1. Hyperparameters and File Paths
# ============================================================================
# parameters for data
N = 12800  #  data_size
n = 50  # sample_size
d = 5  # dimension of parameter theta
d_x = 3  # dimenision of x
N_proposal = 5000000 # number of particles for proposal distribution

# color setting
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels=["\\theta_1","\\theta_2","\\theta_3","\\theta_4","\\theta_5"]

# File paths
current_dir = os.getcwd()
fig_folder = "w2abc_fig"
os.makedirs(fig_folder, exist_ok=True)
ps_folder = "w2abc_ps"
os.makedirs(ps_folder, exist_ok=True)
rng = np.random

# ============================================================================
# 2. Data Generation Components (Toy Example)
# ============================================================================

class toy_prior:
    def __init__(self):
        pass

    def random(self, batch_size):
        """Generate samples from the prior distribution for toy model parameters."""
        theta = np.random.uniform(-3, 3, size=(batch_size, d))
        theta[:, 1] = theta[:, 0] ** 2 + np.random.randn(batch_size) * 0.1
        return theta


class SimulatorModel:
    """
    Base class for a simulator model.
    """

    def __init__(self):

        self.n_sims = 0

    def sim(self, ps):

        raise NotImplementedError("simulator model must be implemented as a subclass")


class Stats:
    """
    Identity summary stats.
    """

    def __init__(self):
        pass

    @staticmethod
    def calc(ps):
        return ps

    # prepare_cond_input

def prepare_cond_input(xy, dtype):
    """
    Prepares the conditional input for model evaluation.
    :param xy: tuple (x, y) for evaluating p(y|x)
    :param dtype: data type
    :return: prepared x, y and flag whether single datapoint input
    """

    x, y = xy
    x = np.asarray(x, dtype=dtype)
    y = np.asarray(y, dtype=dtype)

    one_datapoint = False

    if x.ndim == 1:

        if y.ndim == 1:
            x = x[np.newaxis, :]
            y = y[np.newaxis, :]
            one_datapoint = True

        else:
            x = np.tile(x, [y.shape[0], 1])

    else:

        if y.ndim == 1:
            y = np.tile(y, [x.shape[0], 1])

        else:
            assert x.shape[0] == y.shape[0], "wrong sizes"

    return x, y, one_datapoint


class Model(SimulatorModel):
    """
    Simulator model.
    """

    def __init__(self):

        SimulatorModel.__init__(self)
        self.n_data = n

    def sim(self, ps, rng=np.random):
        """
        Simulate data at parameters ps.
        """

        ps = np.asarray(ps, float)

        if ps.ndim == 1:
            return self.sim(ps[np.newaxis, :], rng=rng)[0]

        n_sims = ps.shape[0]

        m0, m1, s0, s1, r = self._unpack_params(ps)

        us = rng.randn(n_sims, self.n_data, 2)  
        xs = np.empty_like(us)

        xs[:, :, 0] = s0 * us[:, :, 0] + m0
        xs[:, :, 1] = s1 * (r * us[:, :, 0] + np.sqrt(1.0 - r**2) * us[:, :, 1]) + m1

        self.n_sims += n_sims  

        return xs.reshape([n_sims, 2 * self.n_data])

    def sim_preserved_shape(self, ps, rng=np.random):
        """
        Simulate data at parameters ps.
        """

        ps = np.asarray(ps, float)

        if ps.ndim == 1:
            return self.sim(ps[np.newaxis, :], rng=rng)[0]

        n_sims = ps.shape[0]

        m0, m1, s0, s1, r = self._unpack_params(ps)

        us = rng.randn(n_sims, self.n_data, 2)  
        xs = np.empty_like(us)

        xs[:, :, 0] = s0 * us[:, :, 0] + m0
        xs[:, :, 1] = s1 * (r * us[:, :, 0] + np.sqrt(1.0 - r**2) * us[:, :, 1]) + m1

        self.n_sims += n_sims  

        return xs

    def eval(self, px, log=True):
        """
        Evaluate probability of data given parameters.
        """

        ps, xs, one_datapoint = prepare_cond_input(px, float)

        m0, m1, s0, s1, r = self._unpack_params(ps)
        logdet = np.log(s0) + np.log(s1) + 0.5 * np.log(1.0 - r**2)

        xs = xs.reshape([xs.shape[0], self.n_data, 2])
        us = np.empty_like(xs)

        us[:, :, 0] = (xs[:, :, 0] - m0) / s0
        us[:, :, 1] = (xs[:, :, 1] - m1 - s1 * r * us[:, :, 0]) / (
            s1 * np.sqrt(1.0 - r**2)
        )
        us = us.reshape([us.shape[0], 2 * self.n_data])

        L = np.sum(scipy.stats.norm.logpdf(us), axis=1) - self.n_data * logdet[:, 0]
        L = L[0] if one_datapoint else L

        return L if log else np.exp(L)

    @staticmethod
    def _unpack_params(ps):
        """
        Unpack parameters ps to m0, m1, s0, s1, r.
        """

        assert ps.shape[1] == 5, "wrong size"

        m0 = ps[:, [0]]
        m1 = ps[:, [1]]
        s0 = ps[:, [2]] ** 2
        s1 = ps[:, [3]] ** 2
        r = np.tanh(ps[:, [4]])

        return m0, m1, s0, s1, r
    
def stereo_proj(A):
    X_comp = A[..., 0]
    Y_comp = A[..., 1]

    new_X_comp = 2 * X_comp / (1 + X_comp**2 + Y_comp**2)
    new_Y_comp = 2 * Y_comp / (1 + X_comp**2 + Y_comp**2)
    Z_comp = (-1 + X_comp**2 + Y_comp**2) / (1 + X_comp**2 + Y_comp**2)

    result = np.stack([new_X_comp, new_Y_comp, Z_comp], axis=-1)

    return result
    
def toy_sampler(theta):
    observation = Stats().calc(Model().sim(theta, rng=rng))
    observation = observation.reshape(theta.shape[0], n, 2)  
    observation = stereo_proj(observation)  # Apply stereo projection
    return observation

# ============================================================================
# 3. Wasserstein Distance Definitions
# ============================================================================
# Wasserstein Distance Calculation
# -----------------------------
def fast_wasserstein(p):
    """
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
                if np.array(u_values)[0].shape != ():
                    M = np.power(ot.dist(u_values, v_values, metric="euclidean"), p)
                else:
                    M = np.zeros((len(u_values), len(v_values)))
                    for i in range(len(u_values)):
                        for j in range(len(v_values)):
                            M[i, j] = np.abs(u_values[i] - v_values[j])
                    M = np.power(M, p)

                dist = np.power(ot.emd2(a, b, M), 1 / p)
                return dist

    except:
        print("p must be positive")
    return distance

# ============================================================================
# 4. Main Experiment Execution (W2-ABC Rejection Sampling)
# ============================================================================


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

# -----------------------------
# Kernel and MMD Computation
# -----------------------------


def compute_kernel(x, y, h_mmd):
    x_size = tf.shape(x)[0]
    y_size = tf.shape(y)[0]
    dim = tf.shape(x)[1]

    tiled_x = tf.tile(
        tf.reshape(x, tf.stack([x_size, 1, dim])), tf.stack([1, y_size, 1])
    )
    tiled_y = tf.tile(
        tf.reshape(y, tf.stack([1, y_size, dim])), tf.stack([x_size, 1, 1])
    )
    return tf.exp(-tf.reduce_sum(tf.square(tiled_x - tiled_y), axis=2) / (2 * h_mmd))


def compute_mmd(x, y, h_mmd):
    x_kernel = compute_kernel(x, x, h_mmd)
    y_kernel = compute_kernel(y, y, h_mmd)
    xy_kernel = compute_kernel(x, y, h_mmd)
    return (
        tf.reduce_mean(x_kernel)
        + tf.reduce_mean(y_kernel)
        - 2 * tf.reduce_mean(xy_kernel)
    )


# -----------------------------
# run SMC or reject sampling
# -----------------------------


def run_w2abc(it):
    """
    Inputs
    -------------
    it: number of iterations
    ---------------
    """
    
    obs_data_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(obs_data_path)  # Shape: (n, d_x)
    posterior_data_path = os.path.join(current_dir, "data", f"ps_{it}.npy")
    ps = np.load(posterior_data_path)
    file_path = os.path.join(current_dir, "data", f"h_mmd_{it}.npy")
    h_mmd = np.load(file_path)  # bandwidth of MMD
    h_mmd = h_mmd**2

    x_target  = obs_xs.reshape(1,n,2)
    x_target = stereo_proj(x_target)  # Apply stereo projection
    x_target = x_target.reshape(n,d_x)

    prior = toy_prior()
    fw2d = fast_wasserstein(2)

    # determine threshold
    theta_sample = prior.random(5000)
    observation_sample = toy_sampler(theta_sample)
    distances = np.array([fw2d(obs, x_target) for obs in observation_sample])
    threshold = np.quantile(distances, 0.001)  # 0.1% quantile as threshold
    print("Threshold for Wasserstein distance:", threshold)

    time_start = time.time()
    wasserstein_theta, accp_rate = reject_sampling(
        y_true=x_target,
        y_sampler=toy_sampler,
        prior=prior,
        distance=fw2d,
        n_samples=N_proposal,
        threshold=threshold
    )
    time_end = time.time()
    time_taken = time_end - time_start
    elapsed_time_str = time.strftime("%H:%M:%S", time.gmtime(time_taken))

    w2_theta_path = os.path.join(ps_folder,f"w2_ps_{it}.npy")
    np.save(w2_theta_path,wasserstein_theta)

    mmd_w2 = compute_mmd(
        tf.convert_to_tensor(wasserstein_theta, dtype=tf.float32),
        tf.convert_to_tensor(ps, dtype=tf.float32),
        h_mmd,  
    )

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 5, figsize=(25, 6))
    true_ps = [1, 1, -1.0, -0.9, 0.6]

    x_limits = [
        [0.7, 1.3],  # theta_0
        [0.6, 1.4],  # theta_1
        [-1.5, 1.5],  # theta_2
        [-1.5, 1.5],  # theta_3
        [0, 1.2],  # theta_4
    ]

    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            ps[:, j],
            ax=axs[j],
            fill=False,
            label="posterior",
            color=truth_color,
            linestyle="-.",
            linewidth=1.5,
        )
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

    # save figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    plt.tight_layout(pad=3.0)
    fig_path = os.path.join(fig_folder, f"w2abc_{it}.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

    return (
        elapsed_time_str,
        mmd_w2.numpy(),  # Bias of W2ABC
        accp_rate,  # Return acceptance rate for reject sampling
    )


csv_file = "w2_50_result1.csv"

with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "run_time",
            "mmd",
            "acceptance_rate",  # Add acceptance rate column
        ]
    )


# -----------------------------
# Main Execution
# -----------------------------

for it in range(10):
    (
        elapsed_time_str,
        mmd,  # Get MMD for W2ABC
        accp_rate,  # Get acceptance rate from reject sampling
    ) = run_w2abc(it)

    with open(csv_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([it, elapsed_time_str, mmd, accp_rate])


# ============================================================================
# Generate Summary Statistics
# ============================================================================

import time

def time_str_to_seconds(time_str):
    """Convert HH:MM:SS format to seconds"""
    parts = time_str.split(':')
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])

def seconds_to_time_str(seconds):
    """Convert seconds to HH:MM:SS format"""
    return time.strftime("%H:%M:%S", time.gmtime(seconds))

# Read the result file
run_times_sec = []
mmd_values = []

with open(csv_file, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        run_times_sec.append(time_str_to_seconds(row['run_time']))
        mmd_values.append(float(row['mmd']))

# Calculate statistics
run_time_mean_sec = np.mean(run_times_sec)
run_time_mean_str = seconds_to_time_str(run_time_mean_sec)

mmd_mean = np.mean(mmd_values)
mmd_median = np.median(mmd_values)

# Write summary to CSV
summary_file = "w2abc_50_summary.csv"
with open(summary_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Average Runtime", run_time_mean_str])
    writer.writerow(["MMD Mean", f"{mmd_mean:.6f}"])
    writer.writerow(["MMD Median", f"{mmd_median:.6f}"])

print(f"\n✅ Summary statistics saved to {summary_file}")
print(f"   Average Runtime: {run_time_mean_str}")
print(f"   MMD Mean: {mmd_mean:.6f}, Median: {mmd_median:.6f}")