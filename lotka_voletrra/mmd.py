"""
This file implements the MMD-based amortized inference for the Lotka-Volterra model.
Key functionalities:
1. Define simulation hyperparameters and the Lotka-Volterra forward model.
2. Build a CNN+LSTM network to learn summary statistics using the MMD (Maximum Mean Discrepancy) loss.
3. Use the learned summary statistics for posterior refinement via ABC-MCMC.
4. Summarize and save experimental results.
"""
import os
import gc
import numpy as np
import tensorflow as tf
import math
import csv
from scipy.integrate import odeint
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import Callback
import seaborn as sns
import matplotlib.pyplot as plt
import time
from tensorflow.keras.layers import LSTM, Bidirectional, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D

# ============================================================================
# 1. Simulation & MMD Hyperparameters
# ============================================================================

# GPU setup
physical_devices = tf.config.list_physical_devices("GPU")
if physical_devices:
    try:
        for gpu in physical_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Successfully enabled GPU: {physical_devices}")
    except RuntimeError as e:
        print(e)

print("GPU Availability:", tf.test.is_gpu_available())
print("TensorFlow:", tf.__version__)
print("running on lv_nn_test.py")

N = 12800
n_points = 200
n = n_points
d = 4  # dimension of parameter theta
d_x = 2  # dimension of x
p = 2 * d  # dimension of summary statistics
T_count = 20
x0 = 100
y0 = 50
p_lower_bounds = tf.constant([[0, 0, 0, 0]], dtype=tf.float32)
p_upper_bounds = tf.constant([[2, 0.1,  1, 0.1]], dtype=tf.float32)
p_lower_list = np.array([0, 0, 0, 0])
p_higher_list = np.array([2, 0.1,  1, 0.1])
dtype = np.float32

## NN's parameters
batch_size = 256
M = 75
n_samples_z = 20
default_lr = 0.0005
epochs =  800 
Np = 1000

# Summary Network parameters
num_conv_filters = 32
lstm_units = 64
kernel_size = 15

# scale factor
std_th1, std_th2, std_th3, std_th4 = np.sqrt((p_lower_list - p_higher_list)**2 / 12)
scale_vec = tf.constant([1/std_th1, 1/std_th2, 1/std_th3, 1/std_th4], dtype=tf.float32)

# MCMC Parameters Setup
Ns = 5
N_proposal = 1000
burn_in = 99 
n_samples = 1
thin = 10
proposed_std = 0.5 
quantile_level = 0.005
epsilon_upper_bound = 1000

# color setting
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels=["\\theta_1","\\theta_2","\\theta_3","\\theta_4"]

# file path
current_dir = os.getcwd()

fig_folder = "mmd_fig"
os.makedirs(fig_folder, exist_ok=True)

ps_folder = "mmd_ps"
os.makedirs(ps_folder, exist_ok=True)

quan1_record_csv = "quan1_record.csv"

# load data
rng = np.random
true_ps = np.array([1, 0.01, 0.5, 0.01])
true_ps_tf = tf.convert_to_tensor(true_ps, dtype=tf.float32)
true_ps_ls = true_ps.tolist()


def lotka_volterra_forward(params, n_obs, T_span, x0, y0):
    """
    Forward simulation of Lotka-Volterra model.
    
    Args:
        params: [alpha, beta, gamma, delta]
        n_obs: number of time points
        T_span: total time span
        x0, y0: initial populations
    
    Returns:
        observed_X: (n_obs, 2) array with prey and predator time series
    """

    def lotka_volterra_equations(state, t, alpha, beta, gamma, delta):
        x, y = state
        dxdt = alpha * x - beta * x * y
        dydt = - gamma * y + delta * x * y
        return [dxdt, dydt]

    def ecology_model(alpha, beta, gamma, delta, t_span=[0, 5], t_steps=100, initial_state=[1, 1]):
        t = np.linspace(t_span[0], t_span[1], t_steps)
        state = odeint(lotka_volterra_equations, initial_state, t, args=(alpha, beta, gamma, delta))
        x, y = state.T
        
        return (x, y, t)
    
    # parameter for the Lotka-Volterra model
    t_steps = n_obs
    t_span = [0, T_span]
    alpha, beta, gamma, delta = np.array(params)
    x0_init = x0 + rng.normal(0, 1)
    y0_init = y0 + rng.normal(0, 1)
    x0_init = max(1e-3, x0_init)
    y0_init = max(1e-3, y0_init)
    initial_state = [x0_init, y0_init]
    noise_scale = 0.1
    x, y, t = ecology_model(
        alpha, beta, gamma, delta,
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


def simulate_lv_params(
    theta,
    n_points=n_points,
    x0=x0,
    y0=y0,
    T=T_count,
    to_tensor=True,
):
    """
    Simulates a batch of LV datasets given parameters.
    """
    theta = np.atleast_2d(theta)
    
    X = np.zeros((theta.shape[0], n_points, 2))

    for j in range(theta.shape[0]):
        X[j] = lotka_volterra_forward(theta[j], n_points, T, x0, y0)

    if to_tensor:
        return tf.convert_to_tensor(X, dtype=tf.float32)
    return X


# ============================================================================
# 2. Lotka-Volterra Model Components (ODE & Simulator)
# ============================================================================

# =====================================================
# Log Transformation Layer
# =====================================================

class LogTransformationLayer(tf.keras.layers.Layer):
    """
    Apply log(1+x) transformation to input data.
    This is applied at the input of the Summary Network.
    """
    
    def __init__(self, **kwargs):
        super(LogTransformationLayer, self).__init__(**kwargs)
    
    def call(self, x):
        """
        Apply log(1+abs(x)) transformation.
        
        Args:
            x: Input tensor of any shape
        
        Returns:
            Transformed tensor of same shape
        """
        return tf.math.log(1.0 + tf.abs(x))
    
    def get_config(self):
        return super().get_config()


# =====================================================
# Time Series CNN+LSTM Summary Network
# =====================================================

class TimeSeriesConvLSTM(tf.keras.layers.Layer):
    """
    Conv1D on time axis, then LSTM for time series with multiple species.
    
    Architecture:
    1. Apply Conv1D separately on each channel (along time axis)
    2. Concatenate the convolved channels
    3. Pass through LSTM to get summary features
    """
    
    def __init__(self, num_conv_filters=32, lstm_units=64, kernel_size=10, **kwargs):
        super(TimeSeriesConvLSTM, self).__init__(**kwargs)
        self.num_conv_filters = num_conv_filters
        self.lstm_units = lstm_units
        self.kernel_size = kernel_size
        
        # Separate Conv1D for each channel (on time axis)
        self.prey_conv = Conv1D(filters=num_conv_filters, kernel_size=kernel_size, 
                                activation='relu', padding='same')
        self.predator_conv = Conv1D(filters=num_conv_filters, kernel_size=kernel_size, 
                                    activation='relu', padding='same')
        
        # Shared LSTM after concatenation
        self.lstm = LSTM(lstm_units, return_sequences=False)
    
    def call(self, x, training=None):
        """Forward pass with channel-separated convolution then LSTM.
        
        Args:
            x: Input tensor of shape (batch_size, time_steps, 2)
               x[:, :, 0] = prey time series
               x[:, :, 1] = predator time series
        
        Returns:
            Output of shape (batch_size, lstm_units)
        """
        # Separate channels
        prey = x[:, :, 0:1]              # (B, T, 1)
        predator = x[:, :, 1:2]          # (B, T, 1)
        
        # Apply Conv1D independently on each channel (time axis)
        prey_conv = self.prey_conv(prey, training=training)           # (B, T, filters)
        predator_conv = self.predator_conv(predator, training=training)  # (B, T, filters)
        
        # Concatenate convolved features
        combined = tf.concat([prey_conv, predator_conv], axis=-1)     # (B, T, 2*filters)
        
        # Pass through LSTM
        lstm_output = self.lstm(combined, training=training)          # (B, lstm_units)
        
        return lstm_output


# ============================================================================
# 3. Neural Network Architectures (Summary Network)
# ============================================================================

# =====================================================
# Neural Network Model
# =====================================================

class NN(keras.Model):
    """Neural network model for LV parameter estimation using MMD loss."""

    def __init__(self, G, T, **kwargs):
        super(NN, self).__init__(**kwargs)
        self.G = G  # Generator network
        self.T = T  # Summary network
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker]

    def MMD(self, theta, Gtheta, scale=True):
        """
        Computes the standard Maximum Mean Discrepancy (MMD) between two sets of samples theta and Gtheta.
        This is the standard MMD (NOT SliceMMD).
        
        Args:
            theta: [batch_size, d]
            Gtheta: [batch_size, M, d]
            scale: bool, if True apply dimension-wise scaling based on parameter variances
        """
        
        # Apply anisotropic scaling (same as in SliceMMD for consistency)
        if scale:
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
        mmd = tf.reduce_mean(K_gg) * M / (M - 1) - 2 * tf.reduce_mean(K_gt)

        return mmd

    def train_step(self, x_train):
        """Perform one training step with MMD calculation.

        Args:
            x_train: tuple (Theta, X)
        
        Returns:
            dict: Dictionary containing loss metric
        """
        # Handle tuple format (Theta, X)
        if isinstance(x_train, tuple):
            Theta_, X_ = x_train
        else:
            raise ValueError("Expected tuple (Theta, X) format")
        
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
            loss = self.MMD(theta=Theta_, Gtheta=G_theta)

        grads = tape.gradient(loss, self.trainable_weights)
        grads, _ = tf.clip_by_global_norm(grads, clip_norm=1.0)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(loss)

        return {"loss": self.total_loss_tracker.result()}


# =====================================================
# 4. Main Experiment Function
# =====================================================

def run_experiments(it):
    """
    Run one complete experiment iteration.
    
    Data preprocessing:
    - Load raw X_train
    - Construct Summary Network with Log transformation at input
    - Train without pre-normalization
    - MCMC refinement with raw data
    """

    # Load observed data
    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)  # (n_points, d_x)
    x_target = obs_xs.reshape(1, n_points, d_x)

    # Load training data
    x_train_legacy = np.load(os.path.join(current_dir, "data", f"x_train_{it}.npy"))
    Theta_train = x_train_legacy[:, 0:d]
    X_train = x_train_legacy[:, d : n * d_x + d].reshape(-1, n, d_x)
    
    print(f"Data loaded: Theta_train shape {Theta_train.shape}, X_train shape {X_train.shape}")

    # =====================================================
    # Build Summary Network with Log Transformation
    # =====================================================
    summary_dim = p

    T_inputs = keras.Input(shape=(n, d_x))
    
    # Log transformation at input
    x = LogTransformationLayer()(T_inputs)
    
    # Time-axis convolution + LSTM
    x = TimeSeriesConvLSTM(num_conv_filters=num_conv_filters, 
                          lstm_units=lstm_units, 
                          kernel_size=kernel_size)(x)
    
    # Output layer
    T_outputs = layers.Dense(units=summary_dim, activation="linear")(x)

    T = keras.Model(inputs=T_inputs, outputs=T_outputs)
    print("Summary Network T:")
    T.summary()

    # =====================================================
    # Build Generator Network
    # =====================================================
    intermediate_dim_G = 256
    G_inputs = keras.Input(shape=([p + d]))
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
    print("Generator Network G:")
    G.summary()

    nn = NN(G=G, T=T)

    # =====================================================
    # Training Setup
    # =====================================================
    class LossHistory(Callback):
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

    # =====================================================
    # Training
    # =====================================================
    # Pass raw X_train without any preprocessing
    train_dataset = tf.data.Dataset.from_tensor_slices(
        (Theta_train, X_train)
    ).shuffle(buffer_size=N).batch(batch_size)

    print("Starting training...")
    train_time_start = time.time()
    nn.fit(train_dataset, epochs=epochs, verbose=1, callbacks=[loss_history])
    train_time_end = time.time()

    elapsed_train_time_str = time.strftime(
        "%H:%M:%S", time.gmtime(train_time_end - train_time_start)
    )
    print(f"Training completed in {elapsed_train_time_str}")

    # Release memory
    del Theta_train, X_train
    gc.collect()

    # =====================================================
    # Plot Training Loss
    # =====================================================
    plt.figure()
    plt.plot(loss_history.epoch_losses)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    loss_plot_path = os.path.join(fig_folder, f"training_loss_lr_{default_lr}_{it}.png")
    plt.savefig(loss_plot_path)
    plt.close()

    # =====================================================
    # Generate Initial Predictions
    # =====================================================
    xx = tf.convert_to_tensor(x_target, dtype=tf.float32)
    xx = tf.tile(xx, [Np, 1, 1])
    x = nn.T(xx)
    Y = tf.random.normal(shape=[Np, d])
    YY = tf.concat([Y, x], 1)
    Y0 = nn.G(YY)

    # Save predictions
    ps_path = os.path.join(ps_folder, f"lv_mmd_ps_{it}.npy")
    np.save(ps_path, Y0.numpy())

    # Calculate bias
    Y0_mean = tf.reduce_mean(Y0, axis=0)
    bias = tf.norm(Y0_mean - true_ps_tf, ord="euclidean", axis=None)
    proposed_cov_root = tf.math.reduce_std(Y0, axis=0)

    # =====================================================
    # Plot Initial Posterior
    # =====================================================
    def credible_interval(Y0):
        Np_temp = Y0.shape[0]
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
        [np.exp(-0.4), np.exp(0.4)],
        [np.exp(-5.2), np.exp(-4.0)],
        [np.exp(-0.85), np.exp(-0.55)],
        [np.exp(-5.2), np.exp(-4.0)],
    ]
    
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            Y0[:, j],
            ax=axs[j],
            label="MMD",
            color=est_color,
            linestyle="-",
            linewidth=1.5,
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    for ax, true_p in zip(axs, true_ps_ls):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low, high = credible_interval(Y0)
    for i in range(4):
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color=est_color, alpha=0.3
        )
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    graph_path = os.path.join(fig_folder, f"lv_mmd_{it}.png")
    plt.savefig(graph_path)
    plt.close()

    # =====================================================
    # MCMC Refinement
    # =====================================================
    print("Starting MCMC refinement...")
    
    x_target_tf = tf.convert_to_tensor(x_target, dtype=tf.float32)
    TX_target_ = nn.T(x_target_tf)

    # Calculate bandwidth
    N0 = 5000
    xx = x_target_tf
    xx = tf.tile(xx, [N0, 1, 1])
    x = nn.T(xx)
    Y = tf.random.normal(shape=[N0, d])
    YY = tf.concat([Y, x], 1)
    Theta0 = nn.G(YY)
    Theta0 = tf.cast(Theta0, "float32")

    xn_0 = simulate_lv_params(Theta0, n_points=n_points, x0=x0, y0=y0, T=T_count, to_tensor=False)
    xn_0 = xn_0.reshape(N0, n, d_x)
    xn_0 = tf.convert_to_tensor(xn_0, dtype=tf.float32)

    TT = nn.T(xn_0)
    Diff = tf.reduce_sum((nn.T(xx) - TT) ** 2, axis=1)
    Diff = tf.sqrt(Diff)
    Diff = tf.cast(Diff, dtype=tf.float32)
    quan1 = np.quantile(Diff.numpy(), quantile_level)
    
    with open(quan1_record_csv, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([quan1])
    
    quan1 = min(quan1, epsilon_upper_bound)
    quan1 = tf.constant(quan1, dtype=tf.float32)

    # =====================================================
    # MCMC Helper Functions
    # =====================================================
    def prior(theta):
        """Calculate prior density."""
        mask_ = tf.logical_and(theta >= p_lower_bounds, theta <= p_upper_bounds)
        prior_ = tf.cast(
            tf.reduce_prod(tf.cast(mask_, "float32"), axis=-1),
            "float32",
        )
        return prior_
    
    def simulate_summary_data(theta, nsims):
        """Generate simulated data and calculate summary statistics."""
        sim_X = np.zeros((theta.shape[0], nsims, n_points, d_x))
        for i_sim in range(theta.shape[0]):
            for j_sim in range(nsims):
                sim_X[i_sim, j_sim] = lotka_volterra_forward(
                    theta[i_sim], n_points, T_count, x0, y0
                )
        
        TX_ = np.zeros((theta.shape[0], nsims, p))
        for j_sim in range(nsims):
            sim_X_tf = tf.convert_to_tensor(sim_X[:, j_sim, :, :], dtype=tf.float32)
            TX_[:, j_sim, :] = nn.T(sim_X_tf).numpy()
        
        TX_ = tf.convert_to_tensor(TX_, dtype=tf.float32)
        return TX_

    def distance(TX_sim, TX_target):
        """Calculate distance."""
        return tf.reduce_sum((TX_sim - TX_target) ** 2, axis=-1)

    def approximate_likelihood(theta, nsims, epsilon):
        """Approximate likelihood."""
        TX_sim = simulate_summary_data(theta, nsims)
        dist = distance(TX_sim, TX_target_)
        kde_ = tf.reduce_mean(tf.exp(- dist / (2 * epsilon**2)), axis=-1)
        return kde_

    # =====================================================
    # MCMC Sampling
    # =====================================================
    def mcmc_refinement(
        N_proposal=1,
        n_samples=5000,
        burn_in=2000,
        thin=10,
        nsims=50,
        epsilon=0.1,
        proposed_std=0.5,
    ):
        """Run ABC-MCMC sampling."""
        
        samples = []
        accepted = 0

        # Initialize
        print("Initializing MCMC...")
        xx_proposal = x_target_tf
        xx_proposal = tf.tile(xx_proposal, [N_proposal, 1, 1])
        x_proposal = nn.T(xx_proposal)
        Y = tf.random.normal(shape=[N_proposal, d])
        YY = tf.concat([Y, x_proposal], 1)
        current_theta = nn.G(YY)
        current_theta = tf.cast(current_theta, "float32")
        
        current_prior = prior(current_theta)
        current_likelihood = approximate_likelihood(current_theta, nsims, epsilon)
        current_ratio = current_prior * current_likelihood

        print("Running MCMC chain...")
        for i_mcmc in range(n_samples + burn_in):
            if (i_mcmc + 1) % 100 == 0:
                print(f"  MCMC iteration {i_mcmc + 1}/{n_samples + burn_in}")
            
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
    print(f"MCMC completed in {elapsed_refined_time_str}")

    # Save MCMC results
    mcmc_path = os.path.join(ps_folder, f"lv_mmd_mcmc_{it}.npy")
    np.save(mcmc_path, Theta_mcmc.numpy())

    # Calculate MCMC bias
    Theta_mcmc_mean = tf.reduce_mean(Theta_mcmc, axis=0)
    refined_bias = tf.norm(Theta_mcmc_mean - true_ps_tf, ord="euclidean", axis=None)

    # =====================================================
    # Plot MCMC Results
    # =====================================================
    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 4, figsize=(20, 6))
    
    x_limits = [
        [np.exp(-0.4), np.exp(0.4)],
        [np.exp(-5.2), np.exp(-4.0)],
        [np.exp(-0.85), np.exp(-0.55)],
        [np.exp(-5.2), np.exp(-4.0)],
    ]
    
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            Y0[:,j],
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

    for ax, true_p in zip(axs, true_ps_ls):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low_Y0, high_Y0 = credible_interval(Y0)
    low_Y0_refined, high_Y0_refined = credible_interval(Theta_mcmc)
    ci_lengths = high_Y0 - low_Y0
    ci_lengths_refined = high_Y0_refined - low_Y0_refined

    for i in range(d):
        axs[i].axvline(low_Y0[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high_Y0[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(low_Y0_refined[i], color=refined_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high_Y0_refined[i], color=refined_color, linestyle="--", linewidth=1.5)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    plt.tight_layout(pad=3.0)
    graph_path = os.path.join(fig_folder, f"lv_mmd_refined_{it}.png")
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
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
    )


# =====================================================
# Main Execution
# =====================================================

if __name__ == "__main__":
    csv_file = "mmd_lv_result_test.csv"
    credible_interval_file = "mmd_lv_credible_interval_test.csv"

    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Experiment_Index",
                "train_time",
                "refined_time",
                "bias",
                "refined_bias",
                "accp_rate",
            ]
        )

    with open(credible_interval_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Experiment_Index",
                "ci_lengths_1",
                "ci_lengths_2",
                "ci_lengths_3",
                "ci_lengths_4",
                "ci_lengths_refined_1",
                "ci_lengths_refined_2",
                "ci_lengths_refined_3",
                "ci_lengths_refined_4",
                "low_Y0_1",
                "high_Y0_1",
                "low_Y0_2",
                "high_Y0_2",
                "low_Y0_3",
                "high_Y0_3",
                "low_Y0_4",
                "high_Y0_4",
                "low_Y0_refined_1",
                "high_Y0_refined_1",
                "low_Y0_refined_2",
                "high_Y0_refined_2",
                "low_Y0_refined_3",
                "high_Y0_refined_3",
                "low_Y0_refined_4",
                "high_Y0_refined_4",
                "coverage_rate",
                "coverage_rate_refined",
                "coverage_param_1",
                "coverage_param_2",
                "coverage_param_3",
                "coverage_param_4",
                "coverage_param_1_refined",
                "coverage_param_2_refined",
                "coverage_param_3_refined",
                "coverage_param_4_refined",
            ]
        )

    for it in range(100):
        print(f"\n{'='*60}")
        print(f"Running experiment {it + 1}/10...")
        print(f"{'='*60}")
        
        (
            train_time_str,
            refined_time_str,
            bias,
            refined_bias,
            low_Y0,
            high_Y0,
            low_Y0_refined,
            high_Y0_refined,
            accp_rate,
            ci_lengths,
            ci_lengths_refined,
        ) = run_experiments(it)
        
        print(f"Experiment {it + 1} completed.")
        print(f"  Initial Bias: {bias.numpy():.6f}")
        print(f"  Refined Bias: {refined_bias.numpy():.6f}")
        print(f"  Acceptance Rate: {accp_rate.numpy():.4f}")

        with open(csv_file, "a", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(
                [
                    it,
                    train_time_str,
                    refined_time_str,
                    bias.numpy(),
                    refined_bias.numpy(),
                    accp_rate.numpy(),
                ]
            )

        # Calculate coverage rates
        # Initial (MMD)
        coverage_params = [
            1 if (low_Y0[i] <= true_ps[i] <= high_Y0[i]) else 0
            for i in range(d)
        ]
        coverage_rate = 1 if all(coverage_params) else 0
        
        # Refined (MMD+ABC-MCMC)
        coverage_params_refined = [
            1 if (low_Y0_refined[i] <= true_ps[i] <= high_Y0_refined[i]) else 0
            for i in range(d)
        ]
        coverage_rate_refined = 1 if all(coverage_params_refined) else 0
        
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
                    low_Y0[2],
                    high_Y0[2],
                    low_Y0[3],
                    high_Y0[3],
                    low_Y0_refined[0],
                    high_Y0_refined[0],
                    low_Y0_refined[1],
                    high_Y0_refined[1],
                    low_Y0_refined[2],
                    high_Y0_refined[2],
                    low_Y0_refined[3],
                    high_Y0_refined[3],
                    coverage_rate,
                    coverage_rate_refined,
                    *coverage_params,
                    *coverage_params_refined,
                ]
            )

    print("\n" + "="*60)
    print("All experiments completed!")
    print(f"Results saved to:")
    print(f"  - {csv_file}")
    print(f"  - {credible_interval_file}")
    print("="*60)


# ==================== SUMMARY STATISTICS ====================


def _hms_to_seconds(hms: str) -> float:
    try:
        h, m, s = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    except Exception:
        return 0.0


def _seconds_to_hms(seconds: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(max(0, int(round(seconds)))))


train_time_seconds_list = []
refined_time_seconds_list = []
bias_list = []
refined_bias_list = []
ci_len_lists = [[], [], [], []]
ci_len_refined_lists = [[], [], [], []]
coverage_rate_list = []
coverage_rate_refined_list = []
coverage_param_lists = [[], [], [], []]
coverage_param_refined_lists = [[], [], [], []]

with open(csv_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 6:
            try:
                train_time_seconds_list.append(_hms_to_seconds(row[1]))
                refined_time_seconds_list.append(_hms_to_seconds(row[2]))
                bias_list.append(float(row[3]))
                refined_bias_list.append(float(row[4]))
            except (ValueError, IndexError):
                pass

with open(credible_interval_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 9:
            try:
                # CI lengths before refinement: indices 1-4
                for i in range(4):
                    ci_len_lists[i].append(float(row[i+1]))
                # CI lengths after refinement: indices 5-8
                for i in range(4):
                    ci_len_refined_lists[i].append(float(row[i+5]))
                
                # Coverage rate: indices 25-26 (coverage_rate and coverage_rate_refined)
                if len(row) > 26:
                    coverage_rate_list.append(int(row[25]))
                    coverage_rate_refined_list.append(int(row[26]))
                
                # Coverage per param: indices 27-30 (initial), 31-34 (refined)
                if len(row) > 34:
                    for i in range(4):
                        coverage_param_lists[i].append(int(row[27+i]))
                    for i in range(4):
                        coverage_param_refined_lists[i].append(int(row[31+i]))
            except (ValueError, IndexError):
                pass

avg_train_time_str = _seconds_to_hms(float(np.mean(train_time_seconds_list)) if train_time_seconds_list else 0.0)
avg_refined_time_str = _seconds_to_hms(float(np.mean(refined_time_seconds_list)) if refined_time_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
avg_refined_bias = float(np.mean(refined_bias_list)) if refined_bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")
median_refined_bias = float(np.median(refined_bias_list)) if refined_bias_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]
avg_ci_ref_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_refined_lists]

avg_coverage_rate = float(np.mean(coverage_rate_list)) if coverage_rate_list else float("nan")
avg_coverage_rate_refined = float(np.mean(coverage_rate_refined_list)) if coverage_rate_refined_list else float("nan")

avg_coverage_params = [float(np.mean(lst)) if lst else float("nan") for lst in coverage_param_lists]
avg_coverage_params_refined = [float(np.mean(lst)) if lst else float("nan") for lst in coverage_param_refined_lists]

summary_file = "mmd_lv_summary.csv"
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
        "Average_CI_Length_3",
        "Average_CI_Length_4",
        "Average_Refined_CI_Length_1",
        "Average_Refined_CI_Length_2",
        "Average_Refined_CI_Length_3",
        "Average_Refined_CI_Length_4",
        "Average_Coverage_Rate",
        "Average_Coverage_Rate_Refined",
        "Average_Coverage_Param_1",
        "Average_Coverage_Param_2",
        "Average_Coverage_Param_3",
        "Average_Coverage_Param_4",
        "Average_Coverage_Param_1_Refined",
        "Average_Coverage_Param_2_Refined",
        "Average_Coverage_Param_3_Refined",
        "Average_Coverage_Param_4_Refined",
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
        avg_ci_lens[2] if len(avg_ci_lens) > 2 else float('nan'),
        avg_ci_lens[3] if len(avg_ci_lens) > 3 else float('nan'),
        avg_ci_ref_lens[0] if len(avg_ci_ref_lens) > 0 else float('nan'),
        avg_ci_ref_lens[1] if len(avg_ci_ref_lens) > 1 else float('nan'),
        avg_ci_ref_lens[2] if len(avg_ci_ref_lens) > 2 else float('nan'),
        avg_ci_ref_lens[3] if len(avg_ci_ref_lens) > 3 else float('nan'),
        avg_coverage_rate,
        avg_coverage_rate_refined,
        avg_coverage_params[0] if len(avg_coverage_params) > 0 else float('nan'),
        avg_coverage_params[1] if len(avg_coverage_params) > 1 else float('nan'),
        avg_coverage_params[2] if len(avg_coverage_params) > 2 else float('nan'),
        avg_coverage_params[3] if len(avg_coverage_params) > 3 else float('nan'),
        avg_coverage_params_refined[0] if len(avg_coverage_params_refined) > 0 else float('nan'),
        avg_coverage_params_refined[1] if len(avg_coverage_params_refined) > 1 else float('nan'),
        avg_coverage_params_refined[2] if len(avg_coverage_params_refined) > 2 else float('nan'),
        avg_coverage_params_refined[3] if len(avg_coverage_params_refined) > 3 else float('nan'),
    ])

print(f"\nSummary statistics saved to: {summary_file}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Average Refined Bias: {avg_refined_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Median Refined Bias: {median_refined_bias:.6f}")
print(f"\n  Coverage Rate (Initial): {avg_coverage_rate:.4f}")
print(f"  Coverage Rate (Refined): {avg_coverage_rate_refined:.4f}")
print(f"\n  Per-Parameter Coverage (Initial):")
for i in range(d):
    print(f"    Param {i+1}: {avg_coverage_params[i]:.4f}")
print(f"\n  Per-Parameter Coverage (Refined):")
for i in range(d):
    print(f"    Param {i+1}: {avg_coverage_params_refined[i]:.4f}")
