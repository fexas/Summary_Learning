# -----------------------------
# SIR Model with BayesFlow Inference
# -----------------------------
# This file implements a Susceptible-Infected-Recovered (SIR) model with Bayesian inference
# using the BayesFlow framework. It includes model definitions, training procedures,
# and MCMC refinement for parameter estimation.
# -----------------------------
# Imports and Dependencies
# -----------------------------
import os
import gc
import scipy
import numpy as np
import tensorflow as tf
import bayesflow as bf
import math
import csv
import scipy
from scipy import integrate
import tensorflow_probability as tfp
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Sequential
from bayesflow.helper_networks import EquivariantModule, InvariantModule
import seaborn as sns
import matplotlib.pyplot as plt
from bayesflow.default_settings import OPTIMIZER_DEFAULTS
from sklearn.metrics.pairwise import pairwise_distances
from tensorflow.keras.callbacks import Callback
from functools import partial
import time
from bayesflow.networks import InvertibleNetwork, SequenceNetwork
from tensorflow.keras.layers import GRU, LSTM, Bidirectional, Dense, LayerNormalization, Conv1D
from tensorflow.keras.models import Sequential
from bayesflow import default_settings as defaults
from bayesflow.helper_networks import EquivariantModule, InvariantModule, MultiConv1D
import pickle
from scipy.stats import beta



# -----------------------------
# Model Parameters
# -----------------------------
N = 12800  # Population size
T_steps = 100  # Number of time steps 
dt = 0.5  # Time interval between observations
n = T_steps # Alias for time steps

d = 2  # Dimension of parameter theta [lambda, mu]
d_x = 1  # Dimension of observation variable x
p = 2 * d # 2 * d  # Dimension of summary statistics
Q = 1  # Number of draws for penalty term calculation
batch_size = 256  # Batch size for training

# Bayesflow hyperparameters
default_lr = 0.002 # 0.0005
epochs = 400 # 500
Np = 1000  # Number of theta estimates to generate

# Summary Network parameters
num_conv_filters =  16
lstm_units = 32
kernel_size = 10 # 5 # 15的时候看上去有位移，是不是要更大一些？（像那个blog写的一样）
summary_dim = p


# MCMC Parameters Setup
Ns = 5  # Number of draws for empirical likelihood estimator
N_proposal = Np  # Number of proposals for MCMC (run N_proposal chains)
burn_in = 99  # 199  # Number of burn-in steps
n_samples = 1
thin = 10
# Remark
# accp quantile_level - 0.002
# 0.02 -- accp_rate 
var_1 = (np.exp(0.5**2) - 1) * np.exp(2 * np.log(0.4) + 0.5**2)
var_2 = (np.exp(0.4**2) - 1) * np.exp(2 * np.log(1/8) + 0.4**2)
std_1 = np.sqrt(var_1)
std_2 = np.sqrt(var_2)

proposed_std = 0.5
quantile_level = 0.005
epsilon_upper_bound = 1000.0 # 0.02 # 0.02

# color setting and upper labels
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels = ["\\theta_1", "\\theta_2"]

# -----------------------------
# File Paths and Directories
# -----------------------------
current_dir = os.getcwd()

# Create output directories if they don't exist
fig_folder = "bf_fig"
os.makedirs(fig_folder, exist_ok=True)

gif_folder = "bf_gif"
os.makedirs(gif_folder, exist_ok=True)

bf_ps_folder = "bf_ps"
os.makedirs(bf_ps_folder, exist_ok=True)

debug_txt_path = os.path.join(current_dir, "bf_debug.txt")

# -----------------------------
# Random Number Generation and True Parameters
# -----------------------------
rng = np.random
true_ps = np.array([0.41, 0.12])
true_ps_tf = tf.constant([0.41, 0.12], dtype=tf.float32)

# SIR Model Components


# Prior distribution function to generate parameters
def prior(batch_size):
    # Infection rate
    lambda_ = np.random.lognormal(
        mean=np.log(0.4), sigma=0.5, size=batch_size
    )  # Infection rate
    mu_ = np.random.lognormal(mean=np.log(1 / 8), sigma=0.4, size=batch_size)  # Recovery rate

    theta = np.stack([lambda_, mu_], axis=1)
    return theta


# Function to generate a single parameter sample from the prior
def _Prior():
    theta = prior(1)
    theta = np.reshape(theta, (d))
    return theta


# Function to generate observations based on parameters and time steps

def generate_observation(theta, T, dt=dt):
    """
    Generate SIR observations with specified time step.
    
    Args:
        theta: Parameters (lambda, mu)
        T: Number of observations to return
        dt: Time interval between observations (default 1.0)
             dt=1.0: observation every 1 unit time (original)
             dt=0.5: observation every 0.5 unit time (2x sampling frequency)
    """
    # Add dimension check and reshape
    theta = np.atleast_2d(theta)  # 确保输入是二维数组
    lambda_ = theta[:, 0]
    mu_ = theta[:, 1]
    batch_size = theta.shape[0]  # 获取当前批次大小

    # 修改为批量初始化
    N_German = 83000000
    # sample initial infected from Gamma distribution (2, 20)
    I = np.random.gamma(2, 20, size=batch_size) / N_German  #  prior from bayesflow examples

    # I = beta.rvs(1, 100, size=batch_size)  # 添加size参数
    S = 1 - I
    R = np.zeros_like(I)
    sigma = 0.03

    I_new_obs_list = []
    
    # Total number of internal steps needed
    # If dt=0.5, we need 2 internal steps to produce 1 observation
    # If dt=1.0, we need 1 internal step per observation
    steps_per_obs = int(1.0 / dt)

    for obs_idx in range(T):
        # For each observation, we perform multiple internal steps
        for step in range(steps_per_obs):
            # Scale the rate parameters by dt for smaller time steps
            I_new = lambda_ * S * I * dt

            # overflow protection
            I_new = np.where(I_new < S, I_new, S)

            S = S - I_new
            I = I + I_new - mu_ * I * dt
            R = R + mu_ * I * dt
        
        # Record observation after all internal steps
        white_noise = np.random.normal(0, sigma, size=batch_size)  # 批量生成噪声
        I_new_obs = (1 + white_noise) * I_new
        I_new_obs = np.clip(I_new_obs, 0.0, 1.0)
        I_new_obs_list.append(I_new_obs)

    return np.array(I_new_obs_list).T


def generate_dataset(theta_candidate, T, dt=dt):
    X = generate_observation(theta_candidate, T, dt=dt)
    X = np.array(X)
    X = X.astype(np.float32)
    return X



# Simulator function to generate simulated data
def _simulator(theta):
    """
    :param theta: Shape must be (batch_size, 2).
                  batch_size can be any positive integer (including 2).
                  Each sample corresponds to a parameter combination [lambda_, mu_].
    :return: Shape is (batch_size, 100, 1).
    """
    # Ensure input is a 2D array (batch_size, 2)
    theta = np.atleast_2d(theta)

    # Generate batch observations
    X = generate_observation(theta, T_steps, dt=dt)  # Returns shape (batch_size, 100)

    # Reshape to (batch_size, 100, 1)
    return tf.reshape(X, [theta.shape[0], n, d_x])



# =====================================================
# Time Series Standardization
# =====================================================

class TimeSeriesStandardizer:
    """
    Compute and store standardization parameters (mean and std) for time series data.
    Supports computing statistics from training data and applying z-score normalization.
    """
    
    def __init__(self, epsilon=1e-8):
        """
        Initialize the standardizer.
        
        Args:
            epsilon: Small value to prevent division by zero
        """
        self.mean = None
        self.std = None
        self.epsilon = epsilon
    
    def fit(self, X_data):
        """
        Compute mean and std from training data.
        
        Args:
            X_data: Training data of shape (num_samples, time_steps, num_channels)
                    or (time_steps, num_channels) for single observation
        
        Returns:
            self: For method chaining
        """
        # Ensure 3D shape
        if len(X_data.shape) == 2:
            X_data = np.expand_dims(X_data, axis=0)
        
        # Compute mean and std across samples and time steps
        # Result shape: (num_channels,)
        self.mean = np.mean(X_data, axis=(0, 1), keepdims=False)
        self.std = np.std(X_data, axis=(0, 1), keepdims=False)
        
        # Prevent division by zero
        self.std = np.maximum(self.std, self.epsilon)
        
        return self
    
    def transform(self, X_data):
        """
        Apply z-score standardization: (x - mean) / std
        
        Args:
            X_data: Data to standardize, shape (batch_size, time_steps, channels)
                    or (time_steps, channels)
        
        Returns:
            Standardized data with same shape as input
        """
        if self.mean is None or self.std is None:
            raise ValueError("Standardizer has not been fitted yet. Call fit() first.")
        
        # Z-score normalization
        return (X_data - self.mean) / self.std
    
    def get_params(self):
        """Return mean and std as dict."""
        return {
            'mean': self.mean,
            'std': self.std
        }


class StandardizationLayer(tf.keras.layers.Layer):
    """
    Apply z-score standardization layer: (x - mean) / std
    This layer stores mean and std as non-trainable constants.
    """
    
    def __init__(self, mean=None, std=None, **kwargs):
        """
        Initialize standardization layer.
        
        Args:
            mean: Mean values to use for standardization, shape (num_channels,)
            std: Std values to use for standardization, shape (num_channels,)
        """
        super(StandardizationLayer, self).__init__(**kwargs)
        
        # Store the values as TensorFlow constants
        if mean is not None and std is not None:
            self.mean_val = tf.constant(mean, dtype=tf.float32)
            self.std_val = tf.constant(std, dtype=tf.float32)
        else:
            self.mean_val = None
            self.std_val = None
        
        self.epsilon = 1e-8
    
    def call(self, x):
        """
        Apply z-score standardization.
        
        Args:
            x: Input tensor of shape (..., num_channels)
        
        Returns:
            Standardized tensor with same shape
        """
        if self.mean_val is None or self.std_val is None:
            # If no standardization parameters, return input unchanged
            return x
        
        # Ensure std doesn't cause division by zero
        std_safe = tf.maximum(self.std_val, self.epsilon)
        
        # Z-score normalization: (x - mean) / std
        return (x - self.mean_val) / std_safe


# =====================================================
# Time Series Conv1D+LSTM for SIR (single channel)
# =====================================================

class TimeSeriesConvLSTM(keras.layers.Layer):
    """Conv1D on time axis, then LSTM for time series processing.
    
    For SIR model with single-channel data (d_x=1).
    Architecture:
    1. Apply Conv1D on the single channel
    2. Pass through LSTM to get summary features
    """
    
    def __init__(self, num_conv_filters=32, lstm_units=64, kernel_size=15, **kwargs):
        super(TimeSeriesConvLSTM, self).__init__(**kwargs)
        self.num_conv_filters = num_conv_filters
        self.lstm_units = lstm_units
        self.kernel_size = kernel_size
        
        # Single Conv1D for SIR (only d_x=1 channel)
        self.conv = Conv1D(
            filters=num_conv_filters,
            kernel_size=kernel_size,
            activation='relu',
            padding='same'
        )
        
        # LSTM after convolution
        self.lstm = LSTM(lstm_units, return_sequences=False)
    
    def call(self, x, training=None, **kwargs):
        """Forward pass with convolution then LSTM.
        
        Args:
            x: Input tensor of shape (batch_size, time_steps, 1)
        
        Returns:
            Output of shape (batch_size, lstm_units)
        """
        # Apply Conv1D
        conv_out = self.conv(x, training=training)  # (B, T, filters)
        
        # Pass through LSTM
        lstm_output = self.lstm(conv_out, training=training)  # (B, lstm_units)
        
        return lstm_output


# =====================================================
# Conv+LSTM Summary Network for SIR (BayesFlow Compatible)
# =====================================================

class SummaryNetwork(keras.layers.Layer):
    """Conv1D+LSTM-based time series summarization for SIR model.

    Compresses SIR time series into fixed-length summary statistics.
    Includes z-score standardization layer for improved feature scaling.
    Compatible with BayesFlow framework and MCMC refinement.

    Args:
        summary_dim (int): Dimension of output summary statistics
        num_conv_filters (int): Number of Conv1D filters
        lstm_units (int): Number of LSTM units
        kernel_size (int): Conv1D kernel size
        mean (numpy array): Mean values for standardization
        std (numpy array): Std values for standardization
    """

    def __init__(
        self,
        summary_dim=8,
        num_conv_filters=32,
        lstm_units=64,
        kernel_size=15,
        mean=None,
        std=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.summary_dim = summary_dim
        self.num_conv_filters = num_conv_filters
        self.lstm_units = lstm_units
        self.kernel_size = kernel_size

        
        # Sub-components
        # Standardization layer with computed mean and std
        self.standardizer = StandardizationLayer(mean=mean, std=std)
        
        self.conv_lstm = TimeSeriesConvLSTM(
            num_conv_filters=num_conv_filters,
            lstm_units=lstm_units,
            kernel_size=kernel_size,
        )
        self.summary_output = Dense(summary_dim, activation='linear')

    def call(self, time_series, **kwargs):
        """Process SIR time series to generate summary statistics.

        Args:
            time_series: Input tensor of shape (batch_size, time_steps, 1)
            **kwargs: Additional arguments for BayesFlow compatibility

        Returns:
            Summary statistics of shape (batch_size, summary_dim)
        """
        # Handle 4D tensor case from BayesFlow configurator
        if len(time_series.shape) == 4:
            time_series = tf.squeeze(time_series, axis=1)
        
        # Get training mode from stage parameter or training kwarg
        training = kwargs.get("stage") == "training" if "stage" in kwargs else kwargs.get("training", False)
        
        # Apply standardization: z-score normalization
        x = self.standardizer(time_series)
        
        # Process through Conv1D and LSTM
        x = self.conv_lstm(x, training=training)

        # Generate summary statistics
        summary = self.summary_output(x)
        
        return summary

    def get_config(self):
        """Configuration for serialization."""
        config = super().get_config()
        config.update({
            "summary_dim": self.summary_dim,
            "num_conv_filters": self.num_conv_filters,
            "lstm_units": self.lstm_units,
            "kernel_size": self.kernel_size,
        })
        return config


## run experiment
def run_experiments(it):
    
    dtype = np.float32
    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)  # Shape: (n * d_x)

    # Load training data to compute standardization parameters
    file_path_train = os.path.join(current_dir, "data", f"x_train_bf_{it}.pkl")
    with open(file_path_train, "rb") as pickle_file:
        x_train_bf = pickle.load(pickle_file)
    
    # Extract X data for standardization computation
    X_train = x_train_bf["sim_data"]  # Shape: (num_samples, n, d_x)
    
    # =====================================================
    # Initialize Time Series Standardizer
    # =====================================================
    standardizer = TimeSeriesStandardizer(epsilon=1e-8)
    standardizer.fit(X_train)
    mean_vals, std_vals = standardizer.get_params()['mean'], standardizer.get_params()['std']
    print(f"Standardization parameters:")
    print(f"  Mean: {mean_vals}")
    print(f"  Std: {std_vals}")

    gru_units = 64

    # Generate training set
    prior = bf.simulation.Prior(prior_fun=_Prior)
    simulator = bf.simulation.Simulator(simulator_fun=_simulator)
    bayesflow = bf.simulation.GenerativeModel(prior=prior, simulator=simulator)

    # Conv+LSTM Summary Network for SIR (replacing GRUSummary)
    # Note: d_x=1 for SIR (only infected count), so only 1 Conv1D needed
    summary_net = SummaryNetwork(
        summary_dim=p,
        num_conv_filters=num_conv_filters,
        lstm_units=lstm_units,  # Use gru_units value (64)
        kernel_size=kernel_size,
        mean=mean_vals,
        std=std_vals,
    )
    summary_net.build(input_shape=(None, n, d_x))
    inference_net = bf.networks.InvertibleNetwork(num_params=d, num_coupling_layers=5)
    amortizer = bf.amortizers.AmortizedPosterior(inference_net, summary_net)
    trainer = bf.trainers.Trainer(
        amortizer=amortizer, generative_model=bayesflow, default_lr=default_lr
    )

    # View network structure
    # amortizer.summary()
    # amortizer.summary_net.summary()

    # Load pre-generated offline data
    file_path = os.path.join(current_dir, "data", f"x_train_bf_{it}.pkl")
    with open(file_path, "rb") as pickle_file:
        offline_data = pickle.load(pickle_file)

    print("offline_data sim data shape", offline_data["sim_data"].shape)

    # Start training
    start_train_time = time.time()
    trainer.train_offline(
        offline_data, epochs=epochs, batch_size=batch_size, validation_sims=batch_size
    )
    end_train_time = time.time()
    elapsed_train_time = end_train_time - start_train_time
    elapsed_train_time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_train_time))

    # Clean up offline data
    del offline_data
    gc.collect()

    # Prepare target data
    x_target = obs_xs.reshape(1, n, d_x)

    # Sample from the posterior distribution
    bf_ps = amortizer.sample({"summary_conditions": x_target}, n_samples=Np)

    # Save the sampling results
    file_path = os.path.join(bf_ps_folder, f"bf_ps_{it}.npy")
    np.save(file_path, bf_ps)

    # Calculate bias
    bf_ps_mean = tf.reduce_mean(bf_ps, axis=0)
    bias = tf.norm(bf_ps_mean - true_ps_tf, ord="euclidean", axis=None)
    bias_vec = tf.abs(bf_ps_mean - true_ps_tf)
    proposed_cov_root = tf.math.reduce_std(bf_ps, axis=0)

    def credible_interval(Y0, true_params=None):
        """
        :param Y0: [Np, d]
        :param true_params: True parameter values for coverage rate calculation
        :return: (low, high, coverage_rate, coverage_by_param)
        
        Coverage rate: 0 or 1 (all parameters must be within CI to be 1)
        coverage_by_param: individual coverage for each parameter (0 or 1)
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

    # Set plot style
    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    true_ps = [0.41, 0.12]

    # Set x-axis limits for each subplot
    x_limits = {
        0: (0.3, 0.6),
        1: (0, 0.2),
    }

    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            bf_ps[:, j],
            ax=axs[j],
            fill=False,
            label="BF",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    # Add vertical lines to indicate the true parameter values
    for ax, true_p in zip(axs, true_ps):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    # Calculate and plot credible intervals
    low, high, coverage_rate_bf, coverage_by_param_bf = credible_interval(bf_ps, true_params=true_ps)
    for i in range(d):
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color=est_color, alpha=0.3
        )  # Fill the credible interval area
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    # Save the figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    graph_file = os.path.join(fig_folder, f"sir_bf_experiment_{it}.png")
    plt.savefig(graph_file)
    plt.close()

    # -----------------------------
    # MCMC Refinement Overview
    # -----------------------------
    # Refinement using Monte Carlo ABC with weight being calculated as a kernel regression estimator or direct sample estimation
    # This section implements MCMC to refine the parameter estimation results.

    TX_target_ = summary_net(tf.convert_to_tensor(x_target, dtype=tf.float32))

    # -----------------------------
    # Calculate Bandwidth for Likelihood Estimator
    # -----------------------------
    N0 = 5000
    xx = tf.convert_to_tensor(x_target)
    xx = tf.tile(xx, [N0, 1, 1])
    Theta0 = amortizer.sample({"summary_conditions": x_target}, n_samples=N0)

    xn_0 = generate_observation(Theta0, T_steps,dt=dt)
    xn_0 = np.array(xn_0)
    xn_0 = xn_0.reshape(N0, n, d_x)
    xn_0 = tf.convert_to_tensor(xn_0, dtype=tf.float32)
    TT = summary_net(xn_0)
    Diff = tf.reduce_sum((summary_net(xx) - TT) ** 2, axis=1)
    Diff = tf.sqrt(Diff)
    Diff = tf.cast(Diff, dtype=tf.float32)
    quan1 = np.quantile(Diff.numpy(), quantile_level)  
    quan1 = min(quan1, epsilon_upper_bound)  # Ensure quan1 does not exceed the upper bound
    quan1 = tf.constant(quan1, dtype=tf.float32)


    # -----------------------------
    # Create Folders for Saving Figures
    # -----------------------------

    # create a new folder under bf_gif_folder named "bf_gif_{it}"
    temp_gif_folder = os.path.join(gif_folder, f"bf_gif_{it}")
    # make the folder if it does not exist
    os.makedirs(temp_gif_folder, exist_ok=True)

    for i in range(d):
        theta_i_gif_folder = os.path.join(temp_gif_folder, f"theta_{i+1}")
        os.makedirs(theta_i_gif_folder, exist_ok=True)

    # -----------------------------
    # Plotting Function Definition
    # -----------------------------
    # Plot estimated proposals every 10 steps
    def plot(Theta_seq, bf_ps, true_ps, temp_gif_folder, steps, truncate_window=1):

        # Truncate the sequence to the last few proposals
        Theta_seq1 = tf.concat(Theta_seq[steps - truncate_window : (steps)], axis=0)
        Theta_est = Theta_seq1

        # 绘图
        sns.set_style("whitegrid")

        x_limits = {
        0: (0.3, 0.6),
        1: (0, 0.2),
        }

        for j in range(d):

            temp_j_gif_folder = os.path.join(temp_gif_folder, f"theta_{j + 1}")
            os.makedirs(temp_j_gif_folder, exist_ok=True)

            # Create a new figure
            sns.set_style("whitegrid")
            fig, ax = plt.subplots(figsize=(6, 4))

            if j in x_limits:
                ax.set_xlim(x_limits[j])
                ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

            # plot the KDE for the current parameter
            sns.kdeplot(
                bf_ps[:, j],
                ax=ax,
                fill=False,
                label="BF",
                color="blue",
                linewidth=1,
                linestyle="-",
            )
            sns.kdeplot(
                Theta_est[:, j],
                ax=ax,
                fill=False,
                label="BF+ABC-MCMC",
                color="green",
                linewidth=1,
                linestyle="-",
            )
            # Add a vertical line to indicate the true parameter value
            ax.axvline(true_ps[j], color="r", linestyle="--", linewidth=1)
            low, high, _ = credible_interval(bf_ps, true_params=true_ps)
            low_refined, high_refined, _ = credible_interval(Theta_est, true_params=true_ps)
            ax.axvline(low[j], color="b", linestyle="--", linewidth=1)
            ax.axvline(high[j], color="b", linestyle="--", linewidth=1)
            ax.axvline(low_refined[j], color="g", linestyle="--", linewidth=1)
            ax.axvline(high_refined[j], color="g", linestyle="--", linewidth=1)
            # Set title and labels
            ax.set_title(f"theta{j + 1} distributionat step {steps}")
            ax.set_xlabel(f"theta{j + 1}")
            ax.set_ylabel("Density")
            ax.legend()
            # Save the figure
            graph_file = os.path.join(
                temp_j_gif_folder, f"sir_bf_theta_{j+1}_steps_{steps}.png"
            )
            plt.savefig(graph_file)

    # -----------------------------
    # Function to Generate Initial MCMC Proposals
    # -----------------------------
    def generate_initial_proposal_mcmc(N_proposal):
        xx_proposal = tf.convert_to_tensor(x_target)
        xx_proposal = tf.tile(xx_proposal, [N_proposal, 1, 1])
        Theta_proposal = amortizer.sample(
            {"summary_conditions": x_target}, n_samples=N_proposal
        )
        Theta_proposal = tf.convert_to_tensor(Theta_proposal, dtype=tf.float32)
        # Truncate Theta_proposal to ensure values are within [0, 1]
        Theta_proposal = tf.clip_by_value(Theta_proposal, 0, 1)
        return Theta_proposal

    # -----------------------------
    # Function to Calculate Prior Density
    # -----------------------------
    def prior(theta):
        log_theta = tf.math.log(theta)
        # todo
        prior_lambd = tf.math.exp(-(log_theta[:,0] - tf.math.log(0.4))**2 / (2 * 0.5**2))
        prior_mu = tf.math.exp(-(log_theta[:,1] - tf.math.log(1/8))**2 / (2 * 0.4**2))
        prior_ = prior_lambd * prior_mu
        prior_ = tf.cast(prior_, "float32")
        return prior_

    def simulate_summary_data(theta, nsims):
        """Generate simulated data from the model and calculate summary statistics"""

        sim_X = np.zeros((theta.shape[0], nsims, n, d_x))

        theta_expand = tf.tile(tf.expand_dims(theta, axis=1), [1, nsims, 1])
        for i_sim in range(theta.shape[0]):
            sim_x_ = generate_observation(theta_expand[i_sim].numpy(), T_steps,dt = dt)
            sim_X[i_sim] = tf.expand_dims(sim_x_, axis=2)

        TX_ = np.zeros((theta.shape[0], nsims, p))
        for j_sim in range(nsims):
            TX_[:, j_sim, :] = summary_net(sim_X[:, j_sim, :, :]).numpy()
        TX_ = tf.convert_to_tensor(TX_, dtype=tf.float32)

        return TX_
    
    def distance(TX_sim, TX_target):
        """Calculate the distance between simulated data and target data"""
        return tf.reduce_sum((TX_sim - TX_target) ** 2, axis=-1)

    def approximate_likelihood(theta, nsims, epsilon):
        """Approximate the likelihood of the parameters"""
        TX_sim = simulate_summary_data(theta, nsims)
        dist = distance(TX_sim, TX_target_)
        kde_ = tf.reduce_mean(tf.exp(-dist / (2 * epsilon**2)), axis=-1)
        return kde_

    def mcmc_refinement(
        N_proposal=1,
        n_samples=5000,
        burn_in=2000,
        thin=10,
        nsims=50,
        epsilon=0.1,
        proposed_std=0.5,
    ):
        """Run ABC-MCMC sampling.

        Args:
            N_proposal (int, optional): Number of MCMC chains to run simultaneously. Defaults to 1.
            n_samples (int, optional): Total number of samples to generate. Defaults to 5000.
            burn_in (int, optional): Length of the burn-in period. Defaults to 2000.
            thin (int, optional): Sampling interval to reduce autocorrelation. Defaults to 10.
            nsims (int, optional): Number of simulations for likelihood approximation. Defaults to 50.
            epsilon (float, optional): Bandwidth parameter for likelihood approximation. Defaults to 0.1.
        """

        samples = []
        accepted = 0

        # Initialize MCMC proposals
        current_theta = generate_initial_proposal_mcmc(N_proposal)
        current_theta = tf.clip_by_value(
            current_theta, clip_value_min=0.0, clip_value_max=1.0
        )
        current_prior = prior(current_theta)
        current_likelihood = approximate_likelihood(current_theta, nsims, epsilon)
        current_ratio = current_prior * current_likelihood

        for i_mcmc in range(n_samples + burn_in):
            
            jump = tf.random.normal(
                shape=current_theta.shape, mean=0, stddev=proposed_cov_root
            ) * proposed_std

            proposed_theta = current_theta + jump
            proposed_prior = prior(proposed_theta)
            proposed_likelihood = approximate_likelihood(proposed_theta, nsims, epsilon)
            proposed_ratio = proposed_prior * proposed_likelihood

            acceptance_prob = tf.minimum(1.0, proposed_ratio / current_ratio)
            u = tf.random.uniform(shape=(N_proposal,), minval=0.0, maxval=1.0)

            accept_mask = u < acceptance_prob
            accept_mask_2d = tf.expand_dims(accept_mask, axis=1)
            if i_mcmc >= burn_in:
                accepted += tf.reduce_sum(tf.cast(accept_mask, tf.float32))

            current_theta = tf.where(accept_mask_2d, proposed_theta, current_theta)
            current_ratio = tf.where(accept_mask, proposed_ratio, current_ratio)

            if i_mcmc >= burn_in and (i_mcmc - burn_in) % thin == 0:
                samples.append(current_theta)

        acceptance_rate = accepted / (n_samples * N_proposal)
        samples = tf.concat(samples, axis=0)

        return samples, acceptance_rate

    # -----------------------------
    # Run MCMC Refinement Multiple Times
    # -----------------------------

    start_refined_time = time.time()
    Theta_mcmc, accp_rate = mcmc_refinement(
        N_proposal=N_proposal,
        n_samples=n_samples,
        burn_in=burn_in,
        thin=thin,
        nsims=Ns,
        epsilon=quan1,
        proposed_std=proposed_std,
    )
    refined_time_end = time.time()
    elapsed_refined_time = refined_time_end - start_refined_time
    elapsed_refined_time_str = time.strftime(
        "%H:%M:%S", time.gmtime(elapsed_refined_time)
    )
    
    # Save MCMC results
    mcmc_file_path = os.path.join(bf_ps_folder, f"bf_mcmc_{it}.npy")
    np.save(mcmc_file_path, Theta_mcmc.numpy())

    # -----------------------------
    # Calculate Bias for MCMC Results
    # -----------------------------

    Theta_mcmc_mean = tf.reduce_mean(Theta_mcmc, axis=0)
    refined_bias = tf.norm(Theta_mcmc_mean - true_ps_tf, ord="euclidean", axis=None)
    refined_bias_vec = tf.abs(Theta_mcmc_mean - true_ps_tf)
    refined_bias_vec = tf.cast(refined_bias_vec, "float32")

    # -----------------------------
    # Plot Final Posterior Estimation
    # -----------------------------


    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    true_ps = [0.41, 0.12]

    x_limits = {
        0: (0.3, 0.6),
        1: (0, 0.2),
    }

    # Set x-axis limits for each subplot
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels,range(d)):
        sns.kdeplot(
            bf_ps[:, j],
            ax=axs[j],
            fill=False,
            label="BF",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )
        sns.kdeplot(
            Theta_mcmc[:, j],
            ax=axs[j],
            fill=False,
            label="BF+ABC-MCMC",
            color=refined_color,
            linewidth=1.5,
            linestyle="-",
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    # Add vertical lines to indicate the true parameter values
    for ax, true_p in zip(axs, true_ps):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low_Y0, high_Y0, _, coverage_by_param_bf_check = credible_interval(bf_ps, true_params=true_ps)
    low_Y0_refined, high_Y0_refined, coverage_rate_mcmc_refined, coverage_by_param_mcmc_refined = credible_interval(Theta_mcmc, true_params=true_ps)
    ci_lengths = high_Y0 - low_Y0
    ci_lengths_refined = high_Y0_refined - low_Y0_refined

    for i in range(d):
        axs[i].axvline(low_Y0[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high_Y0[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(low_Y0_refined[i], color=refined_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high_Y0_refined[i], color=refined_color, linestyle="--", linewidth=1.5)


    # Save the figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    plt.tight_layout(pad=3.0)
    graph_file = os.path.join(fig_folder, f"sir_bf_refined_experiment_{it}.png")
    plt.savefig(graph_file)
    plt.close()

    return (
        bias,
        refined_bias,
        elapsed_train_time_str,
        elapsed_refined_time_str,
        low_Y0,
        high_Y0,
        low_Y0_refined,
        high_Y0_refined,
        bias_vec,
        refined_bias_vec,
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
        coverage_rate_bf,
        coverage_rate_mcmc_refined,
        coverage_by_param_bf,
        coverage_by_param_mcmc_refined,
    )


csv_file = "bf_sir_result1.csv"
credible_interval_file = "bf_sir_credible_interval1.csv"

with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "train_time",
            "refined_time",
            "bias",
            "refined_bias",
            "bias_1",
            "bias_2",
            "refined_bias_1",
            "refined_bias_2",
            "acceptance_rate",
            "coverage_rate_bf",
            "coverage_rate_refined",
            "coverage_param1_bf",
            "coverage_param2_bf",
            "coverage_param1_refined",
            "coverage_param2_refined",
        ]
    )

with open(credible_interval_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "ci_length_1",
            "ci_length_2",
            "ci_length_refined_1",
            "ci_length_refined_2",
            "low_Y0_1",
            "high_Y0_1",
            "low_Y0_2",
            "high_Y0_2",
            "low_Y0_refined_1",
            "high_Y0_refined_1",
            "low_Y0_refined_2",
            "high_Y0_refined_2",
        ]
    )


for it in range(100):

    (
        bias,
        refined_bias,
        elapsed_train_time_str,
        elapsed_refined_time_str,
        low_Y0,
        high_Y0,
        low_Y0_refined,
        high_Y0_refined,
        bias_vec,
        refined_bias_vec,
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
        coverage_rate_bf,
        coverage_rate_refined,
        coverage_by_param_bf,
        coverage_by_param_mcmc_refined,
    ) = run_experiments(it)

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                it,
                elapsed_train_time_str,
                elapsed_refined_time_str,
                bias.numpy(),
                refined_bias.numpy(),
                bias_vec[0].numpy(),
                bias_vec[1].numpy(),
                refined_bias_vec[0].numpy(),
                refined_bias_vec[1].numpy(),
                accp_rate.numpy(),
                coverage_rate_bf,
                coverage_rate_refined,
                coverage_by_param_bf[0],
                coverage_by_param_bf[1],
                coverage_by_param_mcmc_refined[0],
                coverage_by_param_mcmc_refined[1],
            ]
        )

    with open(credible_interval_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                it,
                *ci_lengths,
                *ci_lengths_refined,
                low_Y0[0],
                high_Y0[0],
                low_Y0[1],
                high_Y0[1],
                low_Y0_refined[0],
                high_Y0_refined[0],
                low_Y0_refined[1],
                high_Y0_refined[1],
            ]
        )


# ==================== SUMMARY STATISTICS ====================
# 计算全部试验的统计摘要

# 辅助函数：HMS 转秒
def _hms_to_seconds(hms: str) -> float:
    try:
        h, m, s = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    except Exception:
        return 0.0

# 辅助函数：秒 转 HMS
def _seconds_to_hms(seconds: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(max(0, int(round(seconds)))))

# 初始化统计列表
train_time_seconds_list = []
refined_time_seconds_list = []
bias_list = []
refined_bias_list = []
coverage_rate_bf_list = []
coverage_rate_refined_list = []
coverage_param1_bf_list = []
coverage_param2_bf_list = []
coverage_param1_refined_list = []
coverage_param2_refined_list = []
ci_len_lists = [[], []]
ci_len_refined_lists = [[], []]

# 从 CSV 文件读取数据进行统计
with open(csv_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  # 跳过表头
    for row in reader:
        if len(row) >= 16:  # 新增 coverage rate 和 per-param coverage 列
            try:
                train_time_seconds_list.append(_hms_to_seconds(row[1]))
                refined_time_seconds_list.append(_hms_to_seconds(row[2]))
                bias_list.append(float(row[3]))
                refined_bias_list.append(float(row[4]))
                coverage_rate_bf_list.append(float(row[10]))
                coverage_rate_refined_list.append(float(row[11]))
                coverage_param1_bf_list.append(float(row[12]))
                coverage_param2_bf_list.append(float(row[13]))
                coverage_param1_refined_list.append(float(row[14]))
                coverage_param2_refined_list.append(float(row[15]))
            except (ValueError, IndexError):
                pass

# 从 credible_interval_file 读取 CI 长度数据
with open(credible_interval_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  # 跳过表头
    for row in reader:
        if len(row) >= 5:
            try:
                # CI lengths before refinement: indices 1-2
                for i in range(2):
                    ci_len_lists[i].append(float(row[i+1]))
                # CI lengths after refinement: indices 3-4
                for i in range(2):
                    ci_len_refined_lists[i].append(float(row[i+3]))
            except (ValueError, IndexError):
                pass

# 计算统计指标
avg_train_time_str = _seconds_to_hms(float(np.mean(train_time_seconds_list)) if train_time_seconds_list else 0.0)
avg_refined_time_str = _seconds_to_hms(float(np.mean(refined_time_seconds_list)) if refined_time_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
avg_refined_bias = float(np.mean(refined_bias_list)) if refined_bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")
median_refined_bias = float(np.median(refined_bias_list)) if refined_bias_list else float("nan")

# 新增 coverage rate 统计
avg_coverage_rate_bf = float(np.mean(coverage_rate_bf_list)) if coverage_rate_bf_list else float("nan")
avg_coverage_rate_refined = float(np.mean(coverage_rate_refined_list)) if coverage_rate_refined_list else float("nan")

# 单参数 coverage rate 统计
avg_coverage_param1_bf = float(np.mean(coverage_param1_bf_list)) if coverage_param1_bf_list else float("nan")
avg_coverage_param2_bf = float(np.mean(coverage_param2_bf_list)) if coverage_param2_bf_list else float("nan")
avg_coverage_param1_refined = float(np.mean(coverage_param1_refined_list)) if coverage_param1_refined_list else float("nan")
avg_coverage_param2_refined = float(np.mean(coverage_param2_refined_list)) if coverage_param2_refined_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]
avg_ci_ref_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_refined_lists]

# 创建总结文件
summary_file = "sir_bf_summary.csv"
with open(summary_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Average_Run_Time",
        "Average_Refined_Run_Time",
        "Average_Bias",
        "Average_Refined_Bias",
        "Median_Bias",
        "Median_Refined_Bias",
        "Average_CI_Length_1",
        "Average_CI_Length_2",
        "Average_Refined_CI_Length_1",
        "Average_Refined_CI_Length_2",
        "Average_Coverage_Rate_BF",
        "Average_Coverage_Rate_Refined",
        "Average_Coverage_Param1_BF",
        "Average_Coverage_Param2_BF",
        "Average_Coverage_Param1_Refined",
        "Average_Coverage_Param2_Refined",
    ])
    writer.writerow([
        avg_train_time_str,
        avg_refined_time_str,
        avg_bias,
        avg_refined_bias,
        median_bias,
        median_refined_bias,
        avg_ci_lens[0] if len(avg_ci_lens) > 0 else float('nan'),
        avg_ci_lens[1] if len(avg_ci_lens) > 1 else float('nan'),
        avg_ci_ref_lens[0] if len(avg_ci_ref_lens) > 0 else float('nan'),
        avg_ci_ref_lens[1] if len(avg_ci_ref_lens) > 1 else float('nan'),
        avg_coverage_rate_bf,
        avg_coverage_rate_refined,
        avg_coverage_param1_bf,
        avg_coverage_param2_bf,
        avg_coverage_param1_refined,
        avg_coverage_param2_refined,
    ])

print(f"\nSummary statistics saved to: {summary_file}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Average Refined Bias: {avg_refined_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Median Refined Bias: {median_refined_bias:.6f}")
print(f"  Average Coverage Rate (BF): {avg_coverage_rate_bf:.4f}")
print(f"  Average Coverage Rate (Refined): {avg_coverage_rate_refined:.4f}")
print(f"  Average Coverage Param1 (BF): {avg_coverage_param1_bf:.4f}")
print(f"  Average Coverage Param2 (BF): {avg_coverage_param2_bf:.4f}")
print(f"  Average Coverage Param1 (Refined): {avg_coverage_param1_refined:.4f}")
print(f"  Average Coverage Param2 (Refined): {avg_coverage_param2_refined:.4f}")
