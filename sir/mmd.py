# SIR Model with Standard MMD and MCMC Refinement
# This script implements a stochastic SIR model with MMD (not SliceMMD) parameter estimation
# followed by MCMC refinement for improved posterior sampling.
# Key difference: Uses standard MMD loss instead of Slice MMD

# -----------------------------
# Imports and Dependencies
# -----------------------------
import os
import gc
import numpy as np
import tensorflow as tf
import math
import csv
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import Callback
from functools import partial
import time
from tensorflow.keras.layers import LayerNormalization
from scipy.stats import beta

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

physical_devices = tf.config.list_physical_devices("GPU")
if physical_devices:
    try:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        print(f"成功配置GPU: {physical_devices[0]}")
    except RuntimeError as e:
        print("GPU内存配置失败:", e)

# -----------------------------
# Configuration Parameters
# -----------------------------
# Model parameters
N = 12800 # Total population
T_steps = 100  # Number of time steps (was 50 with dt=1.0, now 100 with dt=0.5)
n = T_steps  # Alias for time steps
dt = 0.5  # Time interval (0.5 means 2x sampling frequency)

d = 2  # Dimension of parameter theta (infection rate, recovery rate)
d_x = 1  # Dimension of observation variable x
p = 2 * d  #  2 * d  # Dimension of summary statistics
Q = 1  # Number of draws for penalty term

# Neural Network parameters
M = 50  # Number of theta estimates for MMD calculation
n_samples_z = 20  # Number of unit vectors in S^{d-1} for slicing
Np = 1000  # 20000  # Number of theta estimates to generate
batch_size = 256  # Batch size for neural network training
default_lr = 0.002 # 0.003 # 0.001  # 0.00025  # 0.0005
epochs = 500 # 700

# MCMC Parameters Setup
Ns = 5  # Number of draws for empirical likelihood estimator
N_proposal = Np # Number of proposals for MCMC (run N_proposal chains)
burn_in = 99  # 199  # Number of burn-in steps
n_samples = 1
thin = 10

m2_lambd = (np.exp(0.5**2))*np.exp(2*np.log(0.4)+0.5**2)
m2_mu = (np.exp(0.4**2))*np.exp(2*np.log(1/8)+0.4**2)
var_1 = (np.exp(0.5**2) - 1) * np.exp(2 * np.log(0.4) + 0.5**2)
var_2 = (np.exp(0.4**2) - 1) * np.exp(2 * np.log(1/8) + 0.4**2)
std_1 = np.sqrt(var_1)
std_2 = np.sqrt(var_2)

proposed_std = 0.5 #$ 0.05 # np.sqrt(1 / (n*d)) * 0.2 # 0.5
quantile_level = 0.005 # 0.05 no difference with 0.01
epsilon_upper_bound = 1000 # 0.02 

# color setting and upper labels
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels = ["\\theta_1", "\\theta_2"]


# -----------------------------
# File Path Configuration
# -----------------------------
current_dir = os.getcwd()

# Create output directories if they don't exist
fig_folder = "mmd_fig"
os.makedirs(fig_folder, exist_ok=True)

gif_folder = "mmd_gif"
os.makedirs(gif_folder, exist_ok=True)

ps_folder = "mmd_ps"
os.makedirs(ps_folder, exist_ok=True)

debug_txt_path = "mmd_debug.txt"  # Debug output file
quan1_record_csv = "quan1_record_mmd.csv"

# -----------------------------
# Data Loading and Preparation
# -----------------------------
rng = np.random

# True parameter values (infection rate, recovery rate)
true_ps = np.array([0.41, 0.12])
true_ps_tf = tf.constant([0.41, 0.12], dtype=tf.float32)

dtype = np.float32  


# -----------------------------
# SIR Model Functions
# -----------------------------


def prior(batch_size):
    # lambda_ = np.random.uniform(0, 1, size=batch_size)  # 感染率
    # mu_ = np.random.uniform(0, 1, size=batch_size)  # 恢复率

    lambda_ = np.random.lognormal(
        mean=np.log(0.4), sigma=0.5, size=batch_size
    )  # 感染率
    mu_ = np.random.lognormal(mean=np.log(1 / 8), sigma=0.4, size=batch_size)  # 恢复率

    theta = np.stack([lambda_, mu_], axis=1)
    return theta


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
    sigma = 0.05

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


# -----------------------------
# Adaptive Multi-Scale Summary Network for SIR
# Designed for [0,1]-bounded time series with long-tail zeros
# -----------------------------
class AdaptiveMultiScaleSummary(keras.layers.Layer):
    """Adaptive multi-scale summary network for SIR time series.
    
    Handles [0,1]-bounded observations with long-tail zeros by:
    1. Using bidirectional processing to capture both rise and decay phases
    2. Multi-scale temporal features (local, regional, global)
    3. Attention-based importance weighting for sparse regions
    4. Logarithmic transformation for sparse tail handling
    
    Args:
        summary_dim (int): Dimension of output summary statistics
        hidden_units (int): Number of hidden units in dense layers
        dropout_rate (float): Dropout rate for regularization
    """
    
    def __init__(
        self,
        summary_dim=8,
        hidden_units=64,
        dropout_rate=0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.summary_dim = summary_dim
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        
        # Bidirectional LSTM for capturing temporal patterns both ways
        self.bilstm = keras.layers.Bidirectional(
            keras.layers.LSTM(hidden_units, return_sequences=True, dropout=dropout_rate)
        )
        
        # Attention-based weighting for non-zero regions
        # Uses dense layers to learn importance scores
        self.attention_dense1 = keras.layers.Dense(hidden_units, activation="relu")
        self.attention_dense2 = keras.layers.Dense(1, activation="sigmoid")
        
        # Multi-scale feature extractors
        # Local scale: uses small convolution
        self.local_conv = keras.layers.Conv1D(
            filters=hidden_units,
            kernel_size=5,
            padding="same",
            activation="relu"
        )
        
        # Regional scale: uses larger convolution
        self.regional_conv = keras.layers.Conv1D(
            filters=hidden_units,
            kernel_size=15,
            padding="same",
            activation="relu",
            dilation_rate=2
        )
        
        # Layer normalization
        self.norm1 = LayerNormalization()
        self.norm2 = LayerNormalization()
        
        # Feature aggregation layers
        self.agg_dense1 = keras.layers.Dense(hidden_units, activation="relu")
        self.agg_dropout = keras.layers.Dropout(dropout_rate)
        self.agg_dense2 = keras.layers.Dense(summary_dim)
    
    def call(self, time_series, training=False):
        """Process SIR time series to generate summary statistics.
        
        Args:
            time_series (tf.Tensor): Input tensor of shape (batch_size, T, 1)
            training (bool): Whether in training mode
            
        Returns:
            tf.Tensor: Summary statistics of shape (batch_size, summary_dim)
        """
        # Ensure float32
        time_series = tf.cast(time_series, tf.float32)
        
        # ========== Path 1: Bidirectional LSTM with Attention ==========
        # Use BiLSTM to capture temporal dependencies in both directions
        lstm_out = self.bilstm(time_series, training=training)  # (batch, T, 2*hidden)
        
        # Learn attention weights based on magnitude
        # Penalize zero-regions, emphasize non-zero regions
        attention_scores = self.attention_dense1(lstm_out, training=training)
        attention_scores = self.attention_dense2(attention_scores, training=training)  # (batch, T, 1)
        
        # Apply attention: higher weight for non-zero regions
        lstm_attended = lstm_out * attention_scores
        
        # Global statistics from attended sequence
        lstm_mean = tf.reduce_mean(lstm_attended, axis=1)  # (batch, 2*hidden)
        lstm_max = tf.reduce_max(lstm_attended, axis=1)
        lstm_min = tf.reduce_min(lstm_attended, axis=1)
        
        # ========== Path 2: Multi-scale Convolution Analysis ==========
        # Extract features at different temporal scales
        
        # Local features (short-term variations)
        local_feat = self.local_conv(time_series)
        local_feat = self.norm1(local_feat)
        local_mean = tf.reduce_mean(local_feat, axis=1)
        local_max = tf.reduce_max(local_feat, axis=1)
        
        # Regional features (medium-term trends)
        regional_feat = self.regional_conv(time_series)
        regional_feat = self.norm2(regional_feat)
        regional_mean = tf.reduce_mean(regional_feat, axis=1)
        regional_max = tf.reduce_max(regional_feat, axis=1)
        
        # ========== Path 3: Statistical Features ==========
        # Directly compute statistical moments
        ts_mean = tf.reduce_mean(time_series, axis=1)
        ts_std = tf.math.reduce_std(time_series, axis=1)
        ts_max = tf.reduce_max(time_series, axis=1)
        ts_min = tf.reduce_min(time_series, axis=1)
        
        # Count non-zero elements (sparsity indicator)
        non_zero_count = tf.reduce_sum(
            tf.cast(time_series > 1e-6, tf.float32), 
            axis=1
        )
        sparsity = non_zero_count / tf.cast(tf.shape(time_series)[1], tf.float32)
        
        # Log-space statistics for tail behavior
        # Apply log1p to capture sparse tail dynamics
        log_ts = tf.math.log1p(time_series)
        log_mean = tf.reduce_mean(log_ts, axis=1)
        log_std = tf.math.reduce_std(log_ts, axis=1)
        
        # ========== Combine all features ==========
        all_features = tf.concat(
            [
                lstm_mean, lstm_max, lstm_min,
                local_mean, local_max,
                regional_mean, regional_max,
                ts_mean, ts_std, ts_max, ts_min,
                sparsity,
                log_mean, log_std,
            ],
            axis=1
        )
        
        # Aggregate through dense layers
        aggregated = self.agg_dense1(all_features, training=training)
        aggregated = self.agg_dropout(aggregated, training=training)
        summary = self.agg_dense2(aggregated)
        
        return summary
    
    def get_config(self):
        """Get layer configuration for serialization."""
        config = super().get_config()
        config.update(
            {
                "summary_dim": self.summary_dim,
                "hidden_units": self.hidden_units,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config


# -----------------------------
# Neural Network Definition
# -----------------------------


class NN(keras.Model):
    """Neural network model for SIR parameter estimation using MMD loss (NOT SliceMMD)."""

    def __init__(self, G, T, iteration_index, **kwargs):
        super(NN, self).__init__(**kwargs)
        self.G = G  # Generator network
        self.T = T  # Summary network
        self.iteration_index = iteration_index
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker]
    

    def MMD(self, theta, Gtheta, scale=True):
        """
        Computes the Maximum Mean Discrepancy (MMD) between two sets of samples theta and Gtheta.
        This is the STANDARD MMD (not Slice MMD).
        
        Args:
            theta: [batch_size, d]
            Gtheta: [batch_size, M, d]
            scale: bool, if True apply dimension-wise scaling based on parameter variances
        """
        
        # Apply optional anisotropic scaling (same as in SliceMMD for consistency)
        if scale:
            scale_lambd = 1 / np.sqrt(var_1)
            scale_mu = 1 / np.sqrt(var_2)

            scale_vec = tf.constant([scale_lambd, scale_mu], dtype=tf.float32)
            theta = theta * scale_vec  # [B, d] * [d]
            Gtheta = Gtheta * scale_vec  # [B, M, d] * [d]

        bandwidth = tf.constant([16 / n, 9 / n, 4 / n], "float32")
        bandwidth = tf.reshape(bandwidth, (bandwidth.shape[0], 1, 1, 1))

        theta_ = tf.expand_dims(theta, 1)  # (N,1,d)    

        gg = tf.einsum("ijk,ikl->ijl", Gtheta, tf.transpose(Gtheta, perm=[0, 2, 1]))
        gt = tf.einsum("ijk,ikl->ijl", Gtheta, tf.transpose(theta_, perm=[0, 2, 1]))

        rg = tf.reduce_sum(tf.square(Gtheta), axis=2, keepdims=True)  # (N,M,1)
        rt = tf.reduce_sum(tf.square(theta_), axis=2, keepdims=True)  # (N,1,1)

        SE_gg = rg - 2 * gg + tf.transpose(rg, perm=[0, 2, 1])  # (N,M,M)
        SE_gt = rg - 2 * gt + tf.transpose(rt, perm=[0, 2, 1])  # (N,M,1)

        K_gg = tf.exp(-0.5 * tf.expand_dims(SE_gg, axis=0) / bandwidth)
        K_gt = tf.exp(-0.5 * tf.expand_dims(SE_gt, axis=0) / bandwidth)

        # Standard MMD with unbiased estimator
        mmd = tf.reduce_mean(K_gg) * M**2 / (M * (M - 1)) - 2 * tf.reduce_mean(K_gt)

        return mmd

    def train_step(self, x_train):
        """Perform one training step with MMD loss calculation.

        Args:
            x_train: Input data batch

        Returns:
            dict: Dictionary containing loss metric
        """
        # Reshape input data
        x_train_ = tf.reshape(x_train, (batch_size, d + n * d_x))
        Theta_ = x_train_[:, 0:d]
        X_ = x_train_[:, d : n * d_x + d]
        X_ = tf.reshape(X_, (batch_size, n, d_x))

        # Generate normal random noise
        Z = tf.random.normal(shape=[batch_size, M, d])

        with tf.GradientTape() as tape:
            TX_ = self.T(X_, training=True)
            TX_ = tf.expand_dims(TX_, axis=1)
            TX_ = tf.tile(TX_, [1, M, 1])
            Z_and_TX = tf.concat((Z, TX_), axis=-1)
            Z_and_TX = tf.reshape(Z_and_TX, (batch_size * M, d + p))
            G_theta = self.G(Z_and_TX)
            G_theta = tf.reshape(G_theta, (batch_size, M, d))
            # Use standard MMD (not SliceMMD)
            loss = self.MMD(theta=Theta_, Gtheta=G_theta, scale=True)

        grads = tape.gradient(loss, self.trainable_weights)

        grads, _ = tf.clip_by_global_norm(grads, clip_norm=1.0)

        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(loss)

        return {"loss": self.total_loss_tracker.result()}


def run_experiments(it):
    """Main function to run SIR parameter estimation experiments with MMD.

    Args:
        it (int): Experiment iteration number
    """

    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)  # Shape: (n, d_x)
    x_target = obs_xs.reshape(1, n, d_x)  # Reshape for model input

    # -----------------------------
    # Summary Network Definition
    # -----------------------------
    gru_units = 64
    summary_dim = p

    # -----------------------------
    # Summary Network: Adaptive Multi-Scale for SIR
    # Replaces GRU with multi-scale architecture
    # -----------------------------

    T = AdaptiveMultiScaleSummary(summary_dim=summary_dim, hidden_units=gru_units, dropout_rate=0.1)

    # -----------------------------
    # Generator Network Definition
    # -----------------------------
    intermediate_dim_G = 256 # 128
    G_inputs = keras.Input(shape=([p + d]))  # Input: z_i & T(x_{1:n}^i)

    x = layers.Dense(
        units=intermediate_dim_G,
        activation="relu",
        kernel_regularizer=regularizers.l1(0.01),
    )(G_inputs)
    x = layers.Dense(
        units=intermediate_dim_G,
        activation="relu",
        kernel_regularizer=regularizers.l1(0.01),
    )(x)
    G_outputs = layers.Dense(units=d)(x)

    G = keras.Model(G_inputs, G_outputs, name="G")
    G.summary()

    nn = NN(G=G, T=T, iteration_index=it)

    # -----------------------------
    # Training Utilities
    # -----------------------------
    class LossHistory(Callback):
        """Callback to track training loss history."""

        def __init__(self):
            super().__init__()
            self.epoch_losses = []

        def on_epoch_end(self, epoch, logs=None):
            self.epoch_losses.append(logs["loss"])

    loss_history = LossHistory()

    schedule = tf.keras.optimizers.schedules.CosineDecay(
        default_lr, epochs * batch_size, name="lr_decay"
    )

    OPTIMIZER_DEFAULTS = {"global_clipnorm": 1.0}
    nn_optimizer = tf.keras.optimizers.Adam(schedule, **OPTIMIZER_DEFAULTS)

    nn.compile(optimizer=nn_optimizer, run_eagerly=False)

    # load training data
    file_path = os.path.join(current_dir, "data", f"x_train_{it}.npy")
    x_train = np.load(file_path)

    train_time_start = time.time()

    nn.fit(
        x_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        callbacks=[loss_history],
    )

    train_time_end = time.time()
    elapsed_train_time_str = time.strftime(
        "%H:%M:%S", time.gmtime(train_time_end - train_time_start)
    )

    # delete x_train
    del x_train
    gc.collect()

    # plot and save losses
    plt.figure()
    plt.plot(loss_history.epoch_losses)
    plt.title("MMD Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    loss_plot_path = os.path.join(fig_folder, f"training_loss_lr_{default_lr}_{it}.png")
    plt.savefig(loss_plot_path)
    plt.close()

    ## generate predicted theta
    xx = tf.convert_to_tensor(x_target, dtype=tf.float32)
    xx = tf.tile(xx, [Np, 1, 1])
    x = nn.T(xx)
    Y = tf.random.normal(shape=[Np, d])
    YY = tf.concat([Y, x], 1)
    Y0 = nn.G(YY)

    # save theta
    ps_path = os.path.join(ps_folder, f"mmd_ps_{it}.npy")
    np.save(ps_path, Y0.numpy())

    # caluate bias
    Y0_mean = tf.reduce_mean(Y0, axis=0)
    bias = tf.norm(Y0_mean - true_ps_tf, ord="euclidean", axis=None)
    bias_vec = tf.abs(Y0_mean - true_ps_tf)

    # calulate the standard deviation
    proposed_cov_root = tf.math.reduce_std(Y0, axis=0)

    # construct 95% credible interval for each parameter with empirical value Y0

    def credible_interval(Y0):
        """
        :param Y0: [Np, d]
        :return: [d, 2]
        """
        Np_temp = Y0.shape[0]
        Y0_temp = np.array(Y0)
        Y0_temp = np.sort(Y0_temp, axis=0)
        low = Y0_temp[int(0.025 * Np_temp), :]
        high = Y0_temp[int(0.975 * Np_temp), :]
        return low, high

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    true_ps = [0.41, 0.12]

    x_limits = {
        0: (0, 0.6),
        1: (0, 0.3),
    }
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            Y0[:, j],
            ax=axs[j],
            fill=False,
            label="MMD",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    for ax, true_p in zip(axs, true_ps):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    # plot 95% credible interval
    low, high = credible_interval(Y0)
    for i in range(d):
        # low, high = credible_interval(Y0)
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color=est_color, alpha=0.3
        )
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    # save figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    graph_path = os.path.join(fig_folder, f"sir_mmd_{it}.png")
    plt.savefig(graph_path)
    plt.close()

    # -----------------------------
    # MCMC Refinement Overview
    # -----------------------------

    TX_target_ = nn.T(tf.convert_to_tensor(x_target, dtype=tf.float32))

    # -----------------------------
    # Calculate Bandwidth for Likelihood Estimator
    # -----------------------------
    N0 = 5000
    xx = tf.convert_to_tensor(x_target, dtype=tf.float32)  # Shape: (1, n, d_x)
    xx = tf.tile(xx, [N0, 1, 1])  # Shape: (N0, n, d_x)
    x = nn.T(xx)  # Shape: (N0, p)
    Y = tf.random.normal(shape=[N0, d])
    YY = tf.concat([Y, x], 1)
    Theta0 = nn.G(YY)
    Theta0 = tf.cast(Theta0, "float32")
    Theta0 = tf.clip_by_value(Theta0, 0, 1)  # Ensure Theta0 is within [0,1]

    xn_0 = generate_observation(Theta0.numpy(), T_steps, dt=dt )
    xn_0 = np.array(xn_0)
    xn_0 = xn_0.reshape(N0, n, d_x)
    xn_0 = tf.convert_to_tensor(xn_0, dtype=tf.float32)

    TT = nn.T(xn_0)
    Diff = tf.reduce_sum((nn.T(xx) - TT) ** 2, axis=1)
    Diff = tf.sqrt(Diff)
    Diff = tf.cast(Diff, "float32")
    quan1 = np.quantile(Diff.numpy(), quantile_level)
    # record the quan1 value in a CSV file
    with open(quan1_record_csv, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([quan1])
    quan1 = min(quan1, epsilon_upper_bound)
    quan1 = tf.constant(quan1, dtype=tf.float32)

    # -----------------------------
    # Create Folders for Saving Figures
    # -----------------------------
    # Create a new folder under mmd_gif_folder named 'mmd_gif_{it}'
    temp_gif_folder = os.path.join(gif_folder, f"mmd_gif_{it}")
    os.makedirs(temp_gif_folder, exist_ok=True)

    for i in range(d):
        theta_i_gif_folder = os.path.join(temp_gif_folder, f"theta_{i+1}")
        os.makedirs(theta_i_gif_folder, exist_ok=True)

    # -----------------------------
    # Plotting Function Definition
    # -----------------------------
    # Plot estimated proposals every 10 steps
    def plot(Theta_seq, Y0, true_ps, temp_gif_folder, steps, truncate_window=1):
        # Truncate the sequence to the last few proposals
        Theta_seq1 = tf.concat(Theta_seq[steps - truncate_window : steps], axis=0)
        Theta_est = Theta_seq1

        # Define x-axis limits for each parameter
        x_limits = {
            0: (0, 0.8),
            1: (0, 0.3),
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

            # Plot the KDE for the MMD estimation
            sns.kdeplot(
                Y0[:, j],
                ax=ax,
                fill=False,
                label="MMD",
                color="blue",
                linewidth=1,
                linestyle="-",
            )
            # Plot the KDE for the MMD+ABC-MCMC estimation
            sns.kdeplot(
                Theta_est[:, j],
                ax=ax,
                fill=False,
                label="MMD+ABC-MCMC",
                color="green",
                linewidth=1,
                linestyle="-",
            )

            # Add a vertical line to indicate the true parameter value
            ax.axvline(true_ps[j], color="r", linestyle="--", linewidth=1)

            # Calculate and plot credible intervals
            low_Y0, high_Y0 = credible_interval(Y0)
            low_Y0_refined, high_Y0_refined = credible_interval(Theta_est)
            ax.axvline(low_Y0[j], color="b", linestyle="--", linewidth=1)
            ax.axvline(high_Y0[j], color="b", linestyle="--", linewidth=1)
            ax.axvline(low_Y0_refined[j], color="g", linestyle="--", linewidth=1)
            ax.axvline(high_Y0_refined[j], color="g", linestyle="--", linewidth=1)

            # Set title and labels
            ax.set_title(f"theta{j + 1} distribution at step {steps}")
            ax.set_xlabel(f"theta{j + 1}")
            ax.set_ylabel("Density")
            ax.legend()

            # Save the figure
            graph_file = os.path.join(
                temp_j_gif_folder, f"sir_mmd_steps_{steps}_theta_{j + 1}.png"
            )
            plt.savefig(graph_file)
            plt.close(fig)

    # -----------------------------
    # Function to Generate Initial MCMC Proposals
    # -----------------------------
    def generate_initial_proposal_mcmc(N_proposal):
        xx_proposal = tf.convert_to_tensor(x_target)
        xx_proposal = tf.tile(xx_proposal, [N_proposal, 1, 1])
        x_proposal = nn.T(xx_proposal)
        Y = tf.random.normal(shape=[N_proposal, d])
        YY = tf.concat([Y, x_proposal], 1)
        Theta_proposal = nn.G(YY)
        # Truncate Theta_proposal to ensure values are within [0, 1]
        # Theta_proposal = tf.clip_by_value(Theta_proposal, 0, 1) # 10.30 modification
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
            sim_x_ = generate_observation(theta_expand[i_sim].numpy(), T_steps, dt=dt)
            sim_X[i_sim] = tf.expand_dims(sim_x_, axis=2)

        TX_ = np.zeros((theta.shape[0], nsims, p))
        for j_sim in range(nsims):
            TX_[:, j_sim, :] = nn.T(sim_X[:, j_sim, :, :]).numpy()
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
            # Alternative
            # accepted += tf.reduce_sum(tf.cast(accept_mask, tf.float32))

            current_theta = tf.where(accept_mask_2d, proposed_theta, current_theta)
            current_ratio = tf.where(accept_mask, proposed_ratio, current_ratio)

            if i_mcmc >= burn_in and (i_mcmc - burn_in) % thin == 0:
                samples.append(current_theta)

        acceptance_rate = accepted / (n_samples * N_proposal)
        # Alternative
        # acceptance_rate = accepted / ( (n_samples + burn_in) * N_proposal)
        samples = tf.concat(samples, axis=0)

        return samples, acceptance_rate

    # -----------------------------
    # Run MCMC Refinement Multiple Times
    # -----------------------------

    refined_time_start = time.time()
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
    elapsed_refined_time_str = time.strftime(
        "%H:%M:%S", time.gmtime(refined_time_end - refined_time_start)
    )

    # save MCMC results
    ps_path = os.path.join(ps_folder, f"mmd_mcmc_{it}.npy")
    np.save(ps_path, Theta_mcmc.numpy())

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
    true_ps = [0.41, 0.12]

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    true_ps = [0.41, 0.12]

    x_limits = {
        0: (0, 0.6),
        1: (0, 0.3),
    }
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    # Plot KDE for MMD+ABC-MCMC estimation
    for upper_label, j in zip(upper_labels, range(d)):

        sns.kdeplot(
            Y0[:, j],
            ax=axs[j],
            fill=False,
            label="MMD",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )

        sns.kdeplot(
            Theta_mcmc[:, j],
            ax=axs[j],
            fill=False,
            label="MMD+ABC-MCMC",
            color=refined_color,
            linewidth=1.5,
            linestyle="-",
        )

        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    # Add vertical lines to indicate true parameter values
    for ax, true_p in zip(axs, true_ps):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    # Bug fix: Change Theta_est to Theta_mcmc
    low_Y0, high_Y0 = credible_interval(Y0)
    low_Y0_refined, high_Y0_refined = credible_interval(Theta_mcmc)
    ci_lengths = high_Y0 - low_Y0
    ci_lengths_refined = high_Y0_refined - low_Y0_refined

    for i in range(d):
        axs[i].axvline(low_Y0[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high_Y0[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(
            low_Y0_refined[i], color=refined_color, linestyle="--", linewidth=1.5
        )
        axs[i].axvline(
            high_Y0_refined[i], color=refined_color, linestyle="--", linewidth=1.5
        )

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    plt.tight_layout(pad=3.0)
    graph_path = os.path.join(fig_folder, f"sir_mmd_refined_{it}.png")
    plt.savefig(graph_path)
    plt.close()

    return (
        elapsed_train_time_str,
        elapsed_refined_time_str,
        bias,
        refined_bias,
        low_Y0,
        high_Y0,
        low_Y0_refined,
        high_Y0_refined,
        bias_vec,
        refined_bias_vec,
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
    )


csv_file = "mmd_sir_result1.csv"
credible_interval_file = "mmd_sir_credible_interval1.csv"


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
            "mcmc_accp_rate",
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

for it in range(10):  # 10 iterations with different learning rates

    (
        elapsed_train_time_str,
        elapsed_refined_time_str,
        bias,
        refined_bias,
        low_Y0,
        high_Y0,
        low_Y0_refined,
        high_Y0_refined,
        bias_vec,
        refined_bias_vec,
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
    ) = run_experiments(it)

    with open(csv_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(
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
            ]
        )

    with open(credible_interval_file, "a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(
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
