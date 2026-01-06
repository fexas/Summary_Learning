# SIR Model with Neural Network and MCMC Refinement
# This script implements a stochastic SIR model with neural network parameter estimation
# followed by MCMC refinement for improved posterior sampling.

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
from tensorflow.keras.layers import LayerNormalization, LSTM, Conv1D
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
dt = 0.5  # Time interval (0.5 means 2x sampling frequency)
n = T_steps  # Total number of time steps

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
epochs = 600 

# Summary Network parameters
num_conv_filters =  16
lstm_units = 32
kernel_size = 10 # 5 # 15的时候看上去有位移，是不是要更大一些？（像那个blog写的一样）
summary_dim = p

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

proposed_std = 0.5 # 0.2 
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
fig_folder = "nn_fig"
os.makedirs(fig_folder, exist_ok=True)

gif_folder = "nn_gif"
os.makedirs(gif_folder, exist_ok=True)

ps_folder = "nn_ps"
os.makedirs(ps_folder, exist_ok=True)

debug_txt_path = "nn_debug.txt"  # Debug output file
quan1_record_csv = "quan1_record.csv"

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
    
    def fit_transform(self, X_data):
        """Fit and transform in one step."""
        self.fit(X_data)
        return self.transform(X_data)
    
    def inverse_transform(self, X_standardized):
        """
        Reverse the standardization: x_original = x_standardized * std + mean
        
        Args:
            X_standardized: Standardized data
        
        Returns:
            Original scale data
        """
        if self.mean is None or self.std is None:
            raise ValueError("Standardizer has not been fitted yet.")
        
        return X_standardized * self.std + self.mean
    
    def get_params(self):
        """Return mean and std as dict."""
        return {
            'mean': self.mean,
            'std': self.std
        }
    
    def set_params(self, mean, std):
        """Set mean and std from external values."""
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)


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
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'epsilon': self.epsilon,
        })
        return config


# =====================================================
# Time Series Conv1D+LSTM Summary Network for SIR
# =====================================================

class TimeSeriesConvLSTM(tf.keras.layers.Layer):
    """Conv1D on time axis, then LSTM for time series processing.
    
    For SIR model with single-channel data (d_x=1).
    Architecture:
    1. Apply Conv1D on the single channel
    2. Pass through LSTM to get summary features
    """
    
    def __init__(self, num_conv_filters=32, lstm_units=64, kernel_size=10, **kwargs):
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
    
    def call(self, x, training=None):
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
    Compatible with MCMC refinement.
    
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
        self.summary_output = keras.layers.Dense(summary_dim)
    
    def call(self, time_series, **kwargs):
        """Process SIR time series to generate summary statistics.
        
        Args:
            time_series: Input tensor of shape (batch_size, time_steps, 1)
            **kwargs: Additional arguments (training mode, etc.)
        
        Returns:
            Summary statistics of shape (batch_size, summary_dim)
        """
        # Handle 4D tensor case (from BayesFlow configurator)
        if len(time_series.shape) == 4:
            time_series = tf.squeeze(time_series, axis=1)
        
        # Get training mode
        training = kwargs.get("training", False)
        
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
            "dropout_rate": self.dropout_rate,
        })
        return config


# =====================================================
# DEPRECATED: Adaptive Multi-Scale Summary Network
# =====================================================
# Replaced by SummaryNetwork above


# -----------------------------
# Neural Network Definition
# -----------------------------


class NN(keras.Model):
    """Neural network model for SIR parameter estimation using MMD loss."""

    def __init__(self, G, T, iteration_index, **kwargs):
        super(NN, self).__init__(**kwargs)
        self.G = G  # Generator network
        self.T = T  # Summary network
        self.iteration_index = iteration_index
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker]
    

    def MMD(self, theta, Gtheta):
        """
        Computes the Maximum Mean Discrepancy (MMD) between two sets of samples theta and Gtheta.
        Args:
            theta: [batch_size, d]
            Gtheta: [batch_size, M, d]
        """

        bandwidth = tf.constant([3/(2*n), 1/(1*n), 1/(2*n)], "float32")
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

        # mmd = tf.reduce_mean(K_gg) - 2 * tf.reduce_mean(K_gt)
        mmd = tf.reduce_mean(K_gg) * M**2 / (M * (M - 1)) - 2 * tf.reduce_mean(K_gt)

        return mmd

    def MMD_alter2(self, theta, Gtheta, bandwidths=None, include_constant_term=False, scale=True):
        """Unbiased RBF MMD^2 between Gtheta (M samples) and a degenerate target at theta.

        For each item i in the batch, compares the empirical set {Gtheta[i, : , :]}
        against a single target point theta[i, :]. Uses an unbiased estimator for the
        model-model term (off-diagonal only) and the cross term averaged over M. The
        target-target term is a constant for RBF kernels and is omitted by default
        (no effect on gradients).

        Args:
            theta: Tensor of shape [B, d]
            Gtheta: Tensor of shape [B, M, d]
            bandwidths: Optional 1D tensor/list of RBF bandwidths. If None, uses
                a multi-scale set: [1/(2n), 1/(5n), 1/(10n), 1/(20n)].
            include_constant_term: If True, adds the constant E_tt term (=1 per bandwidth),
                which does not affect gradients.
            scale: bool, default True. If True, apply internal anisotropic scaling vector
                defined in this function. Currently set to scale_vec = [1.0, 2.0] (length must
                match d=2). This effectively increases the second dimension's distance weight
                by 4x in the RBF kernel.

        Returns:
            Scalar tensor: mean over batch of the multi-scale unbiased MMD^2.
        """
        theta = tf.convert_to_tensor(theta, dtype=tf.float32)
        Gtheta = tf.convert_to_tensor(Gtheta, dtype=tf.float32)

        # Apply optional anisotropic scaling (ARD-style length-scale via input scaling)
        if scale:
            # Internal default per-dimension scaling; assumes d == 2
            m2_lambd = (np.exp(0.5**2))*np.exp(2*np.log(0.4)+0.5**2)
            m2_mu = (np.exp(0.4**2))*np.exp(2*np.log(1/8)+0.4**2)
            scale_coef = np.sqrt(m2_lambd / m2_mu)
            
            scale_vec = tf.constant([1.0, scale_coef], dtype=tf.float32)
            theta = theta * scale_vec  # [B, d] * [d]
            Gtheta = Gtheta * scale_vec  # [B, M, d] * [d]

        B = tf.shape(theta)[0]
        M_ = tf.shape(Gtheta)[1]

        if bandwidths is None:
            bandwidths = tf.constant([
                2.0 / n,
                1.0 / n,
                1.0 / (5.0 * n),
            ], dtype=tf.float32)
        else:
            bandwidths = tf.cast(bandwidths, tf.float32)

        # Pairwise squared distances among generated samples (per batch item)
        # SE_gg[b] = (M x M)
        GG = tf.matmul(Gtheta, Gtheta, transpose_b=True)                    # [B, M, M]
        rg = tf.reduce_sum(tf.square(Gtheta), axis=2, keepdims=True)        # [B, M, 1]
        SE_gg = rg - 2.0 * GG + tf.transpose(rg, perm=[0, 2, 1])            # [B, M, M]

        # Off-diagonal mask
        M_int = Gtheta.shape[1] if Gtheta.shape[1] is not None else None
        if M_int is None:
            # Create mask dynamically when M is only known at runtime
            eye = tf.eye(M_, dtype=tf.float32)
            mask_off = 1.0 - eye                                           # [M, M]
        else:
            mask_off = 1.0 - tf.eye(M_int, dtype=tf.float32)                # [M, M]

        # Kernel values for model-model term, averaged off-diagonal per bandwidth
        # K_gg has shape [K, B, M, M]
        K_gg = tf.exp(-0.5 * tf.expand_dims(SE_gg, axis=0) / bandwidths[:, None, None, None])
        K_gg_off = K_gg * mask_off[None, None, :, :]
        denom = tf.cast(M_ * (M_ - 1), tf.float32)
        E_gg = tf.reduce_sum(K_gg_off, axis=[2, 3]) / tf.maximum(denom, 1.0)  # [K, B]

        # Cross term between generated samples and target point
        theta_exp = tf.expand_dims(theta, axis=1)                           # [B, 1, d]
        diff_gt = Gtheta - theta_exp                                        # [B, M, d]
        SE_gt = tf.reduce_sum(tf.square(diff_gt), axis=2)                   # [B, M]
        # K_gt: [K, B, M]
        K_gt = tf.exp(-0.5 * tf.expand_dims(SE_gt, axis=0) / bandwidths[:, None, None])
        E_gt = tf.reduce_mean(K_gt, axis=2)                                  # [K, B]

        # Optional constant target-target term (per bandwidth it's 1.0 for RBF)
        if include_constant_term:
            E_tt = tf.ones_like(E_gg)                                       # [K, B]
            mmd_by_bw = E_gg - 2.0 * E_gt + E_tt
        else:
            mmd_by_bw = E_gg - 2.0 * E_gt

        # Average across bandwidths, then across batch
        mmd_per_batch = tf.reduce_mean(mmd_by_bw, axis=0)                   # [B]
        mmd = tf.reduce_mean(mmd_per_batch)                                 # scalar
        return mmd


    def SliceMMD(self, theta, Gtheta, scale=True):
        
        """
        Args:
        theta: [batch_size,d]
        Gtheta: [batch_size,M,d]

        """
        
        if scale:
            scale_lambd = 1 / np.sqrt(2 * var_1)
            scale_mu = 1 / np.sqrt(2 * var_2)

            scale_vec = tf.constant([scale_lambd, scale_mu], dtype=tf.float32)
            theta = theta * scale_vec  # [B, d] * [d]
            Gtheta = Gtheta * scale_vec  # [B, M, d] * [d]
        
        
        bandwidth = tf.constant(
            [1 / (2 * n)], "float32"
        )
        
        constant = tf.sqrt(1 / bandwidth)

        unit_vectors = tf.random.normal(shape=(d, n_samples_z))
        unit_vectors_norm = tf.norm(unit_vectors, axis=0, keepdims=True)
        unit_vectors = unit_vectors / unit_vectors_norm  # (d,L)

        Gtheta_diff = tf.expand_dims(Gtheta, 2) - tf.expand_dims(Gtheta, 1)
        slice_Gtheta_diff = tf.matmul(Gtheta_diff, unit_vectors)
        loss_term1 = tf.reduce_mean(
            constant[:, None, None, None, None]
            * tf.exp(
                -0.5
                * tf.square(slice_Gtheta_diff)
                / bandwidth[:, None, None, None, None]
            )
        )

        Gtheta_minus_theta = Gtheta - tf.expand_dims(theta, 1)
        slice_Gtheta_minus_theta = tf.matmul(Gtheta_minus_theta, unit_vectors)
        loss_term2 = tf.reduce_mean(
            constant[:, None, None, None]
            * tf.exp(
                -0.5
                * tf.square(slice_Gtheta_minus_theta)
                / bandwidth[:, None, None, None]
            )
        )

        # slice_MMD_loss = loss_term1 - 2 * loss_term2
        slice_MMD_loss = loss_term1 * M**2 / (M * (M - 1)) - 2 * loss_term2

        return slice_MMD_loss

    def train_step(self, x_train):
        """Perform one training step with MMD / Slice MMD calculation.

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
            # loss =  self.SliceMMD(theta=Theta_, Gtheta=G_theta) 
            # loss =  self.MMD_alter2(theta=Theta_, Gtheta=G_theta) 
            loss =  self.SliceMMD(theta=Theta_, Gtheta=G_theta) 

        grads = tape.gradient(loss, self.trainable_weights)

        grads, _ = tf.clip_by_global_norm(grads, clip_norm=1.0)

        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(loss)

        return {"loss": self.total_loss_tracker.result()}


def run_experiments(it):
    """Main function to run SIR parameter estimation experiments.

    Args:
        it (int): Experiment iteration number
    """

    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)  # Shape: (n, d_x)
    x_target = obs_xs.reshape(1, n, d_x)  # Reshape for model input

    # Load training data first to compute standardization parameters
    file_path = os.path.join(current_dir, "data", f"x_train_{it}.npy")
    x_train_full = np.load(file_path)
    
    # Extract X data for standardization
    # x_train_full format: [Theta_1, X_1, Theta_2, X_2, ...] flattened
    # Total columns: d + n*d_x = 2 + 200*1 = 202
    num_samples = x_train_full.shape[0]
    X_train = x_train_full[:, d:d+n*d_x].reshape(num_samples, n, d_x)
    
    print(f"Data loaded: X_train shape {X_train.shape}")
    
    # =====================================================
    # Initialize Time Series Standardizer
    # =====================================================
    standardizer = TimeSeriesStandardizer(epsilon=1e-8)
    standardizer.fit(X_train)
    mean_vals, std_vals = standardizer.get_params()['mean'], standardizer.get_params()['std']
    print(f"Standardization parameters:")
    print(f"  Mean: {mean_vals}")
    print(f"  Std: {std_vals}")

    # =====================================================
    # Summary Network Definition with Standardization
    # =====================================================
    # Create Conv+LSTM Summary Network with standardization
    T = SummaryNetwork(
        summary_dim=summary_dim,
        num_conv_filters=num_conv_filters,
        lstm_units=lstm_units,
        kernel_size=kernel_size,
        mean=mean_vals,
        std=std_vals,
    )
    T.build(input_shape=(None, n, d_x))
    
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

    # Use training data already loaded (x_train_full)
    # x_train_full already contains [Theta, flattened_X] format
    x_train = x_train_full

    train_time_start = time.time()

    # For Conv+LSTM Summary Network, use tuple format (Theta, X)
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

    # Clean up
    del x_train
    gc.collect()

    # plot and save losses
    plt.figure()
    plt.plot(loss_history.epoch_losses)
    plt.title("Training Loss Curve")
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
    ps_path = os.path.join(ps_folder, f"nn_ps_{it}.npy")
    np.save(ps_path, Y0.numpy())

    # caluate bias
    Y0_mean = tf.reduce_mean(Y0, axis=0)
    bias = tf.norm(Y0_mean - true_ps_tf, ord="euclidean", axis=None)
    bias_vec = tf.abs(Y0_mean - true_ps_tf)
    # calulate the standard deviation
    proposed_cov_root = tf.math.reduce_std(Y0, axis=0)

    # construct 95% credible interval for each parameter with empirical value Y0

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

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    true_ps = [0.41, 0.12]

    x_limits = {
        0: (0.3, 0.6),
        1: (0, 0.2),
    }
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            Y0[:, j],
            ax=axs[j],
            fill=False,
            label="SMMD",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    for ax, true_p in zip(axs, true_ps):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    # plot 95% credible interval
    low, high, coverage_rate_nn, coverage_by_param_nn = credible_interval(Y0, true_params=true_ps)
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
    graph_path = os.path.join(fig_folder, f"sir_nn_{it}.png")
    plt.savefig(graph_path)
    plt.close()

    # -----------------------------
    # MCMC Refinement Overview
    # -----------------------------
    # Refinement using Monte Carlo ABC with weight being calculated as a kernel regression estimator or direct sample estimation
    # This section implements MCMC to refine the parameter estimation results.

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
    # Create a new folder under nn_gif_folder named 'nn_gif_{it}'
    temp_gif_folder = os.path.join(gif_folder, f"nn_gif_{it}")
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

            # Plot the KDE for the SMMD estimation
            sns.kdeplot(
                Y0[:, j],
                ax=ax,
                fill=False,
                label="SMMD",
                color="blue",
                linewidth=1,
                linestyle="-",
            )
            # Plot the KDE for the SMMD+ABC-MCMC estimation
            sns.kdeplot(
                Theta_est[:, j],
                ax=ax,
                fill=False,
                label="SMMD+ABC-MCMC",
                color="green",
                linewidth=1,
                linestyle="-",
            )

            # Add a vertical line to indicate the true parameter value
            ax.axvline(true_ps[j], color="r", linestyle="--", linewidth=1)

            # Calculate and plot credible intervals
            low_Y0, high_Y0, _ = credible_interval(Y0, true_params=true_ps)
            low_Y0_refined, high_Y0_refined, _ = credible_interval(Theta_est, true_params=true_ps)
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
                temp_j_gif_folder, f"sir_nn_steps_{steps}_theta_{j + 1}.png"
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

    # def prior(theta):
    #     """Calculate the prior density of the parameters"""
    #     mask_ = tf.logical_and(theta >= 0.0, theta <= 1.0)
    #     prior_ = tf.cast(tf.reduce_prod(tf.cast(mask_, "float32"), axis=-1), "float32")
    #     return prior_
    
    def prior(theta):
        log_theta = tf.math.log(theta)
        # todo
        prior_lambd = tf.math.exp(-(log_theta[:,0] - tf.math.log(0.4))**2 / (2 * 0.5**2))
        prior_mu = tf.math.exp(-(log_theta[:,1] - tf.math.log(1/8))**2 / (2 * 0.4**2))
        prior_ = prior_lambd * prior_mu
        prior_ = tf.cast(prior_, "float32")
        return prior_


    def simulate_summary_data(theta, nsims):
        """Generate simulated data from the model and calculate summary statistics.
        
        Note: Conv+LSTM Summary Network expects (batch_size, n, d_x) shaped input.
        """

        sim_X = np.zeros((theta.shape[0], nsims, n, d_x))

        theta_expand = tf.tile(tf.expand_dims(theta, axis=1), [1, nsims, 1])
        for i_sim in range(theta.shape[0]):
            sim_x_ = generate_observation(theta_expand[i_sim].numpy(), T_steps, dt=dt)
            sim_X[i_sim] = tf.expand_dims(sim_x_, axis=2)

        TX_ = np.zeros((theta.shape[0], nsims, p))
        for j_sim in range(nsims):
            # Conv+LSTM Summary Network call
            # Input: (batch_size, n, d_x) where batch_size=theta.shape[0], n=100, d_x=1
            X_input = tf.convert_to_tensor(sim_X[:, j_sim, :, :], dtype=tf.float32)
            TX_[:, j_sim, :] = nn.T(X_input).numpy()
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
    ps_path = os.path.join(ps_folder, f"nn_mcmc_{it}.npy")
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
        0: (0.3, 0.6),
        1: (0, 0.2),
    }
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    # Plot KDE for SMMD+ABC-MCMC estimation
    for upper_label, j in zip(upper_labels, range(d)):

        sns.kdeplot(
            Y0[:, j],
            ax=axs[j],
            fill=False,
            label="SMMD",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )

        sns.kdeplot(
            Theta_mcmc[:, j],
            ax=axs[j],
            fill=False,
            label="SMMD+ABC-MCMC",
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
    low_Y0, high_Y0, _, coverage_by_param_nn_check = credible_interval(Y0, true_params=true_ps)
    low_Y0_refined, high_Y0_refined, coverage_rate_mcmc_refined, coverage_by_param_mcmc_refined = credible_interval(Theta_mcmc, true_params=true_ps)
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
    graph_path = os.path.join(fig_folder, f"sir_nn_refined_{it}.png")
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
        coverage_rate_nn,
        coverage_rate_mcmc_refined,
        coverage_by_param_nn,
        coverage_by_param_mcmc_refined,
    )


csv_file = "nn_sir_result1.csv"
credible_interval_file = "nn_sir_credible_interval1.csv"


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
            "coverage_rate_nn",
            "coverage_rate_refined",
            "coverage_param1_nn",
            "coverage_param2_nn",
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

for it in range(100):  # 10 iterations with different learning rates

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
        coverage_rate_nn,
        coverage_rate_mcmc_refined,
        coverage_by_param_nn,
        coverage_by_param_mcmc_refined,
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
                coverage_rate_nn,
                coverage_rate_mcmc_refined,
                coverage_by_param_nn[0],
                coverage_by_param_nn[1],
                coverage_by_param_mcmc_refined[0],
                coverage_by_param_mcmc_refined[1],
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
coverage_rate_nn_list = []
coverage_rate_refined_list = []
coverage_param1_nn_list = []
coverage_param2_nn_list = []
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
                coverage_rate_nn_list.append(float(row[10]))
                coverage_rate_refined_list.append(float(row[11]))
                coverage_param1_nn_list.append(float(row[12]))
                coverage_param2_nn_list.append(float(row[13]))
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
avg_coverage_rate_nn = float(np.mean(coverage_rate_nn_list)) if coverage_rate_nn_list else float("nan")
avg_coverage_rate_refined = float(np.mean(coverage_rate_refined_list)) if coverage_rate_refined_list else float("nan")

# 单参数 coverage rate 统计
avg_coverage_param1_nn = float(np.mean(coverage_param1_nn_list)) if coverage_param1_nn_list else float("nan")
avg_coverage_param2_nn = float(np.mean(coverage_param2_nn_list)) if coverage_param2_nn_list else float("nan")
avg_coverage_param1_refined = float(np.mean(coverage_param1_refined_list)) if coverage_param1_refined_list else float("nan")
avg_coverage_param2_refined = float(np.mean(coverage_param2_refined_list)) if coverage_param2_refined_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]
avg_ci_ref_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_refined_lists]

# 创建总结文件
summary_file = "sir_nn_summary.csv"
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
        "Average_Coverage_Rate_NN",
        "Average_Coverage_Rate_Refined",
        "Average_Coverage_Param1_NN",
        "Average_Coverage_Param2_NN",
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
        avg_coverage_rate_nn,
        avg_coverage_rate_refined,
        avg_coverage_param1_nn,
        avg_coverage_param2_nn,
        avg_coverage_param1_refined,
        avg_coverage_param2_refined,
    ])

print(f"\nSummary statistics saved to: {summary_file}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Average Refined Bias: {avg_refined_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Median Refined Bias: {median_refined_bias:.6f}")
print(f"  Average Coverage Rate (NN): {avg_coverage_rate_nn:.4f}")
print(f"  Average Coverage Rate (Refined): {avg_coverage_rate_refined:.4f}")
print(f"  Average Coverage Param1 (NN): {avg_coverage_param1_nn:.4f}")
print(f"  Average Coverage Param2 (NN): {avg_coverage_param2_nn:.4f}")
print(f"  Average Coverage Param1 (Refined): {avg_coverage_param1_refined:.4f}")
print(f"  Average Coverage Param2 (Refined): {avg_coverage_param2_refined:.4f}")
