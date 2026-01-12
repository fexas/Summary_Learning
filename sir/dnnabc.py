"""
This file implements the DNN-ABC (Deep Neural Network Based ABC) for the SIR model.
Key functionalities:
1. Define simulation hyperparameters and the SIR forward model.
2. Build a CNN+LSTM network to learn summary statistics that map data to parameter estimates.
3. Train the network to minimize MSE between predicted and true parameters.
4. Perform rejection sampling (ABC) using the learned summary statistics.
5. Summarize and save experimental results.
"""
import os
import numpy as np
import tensorflow as tf
import csv
from tensorflow import keras
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.layers import  LayerNormalization
import time
from scipy.stats import beta

# ============================================================================
# 1. Hyperparameters and File Paths
# ============================================================================
N = 12800
T_steps = 100
n = T_steps
dt = 0.5  # Time interval (0.5 means 2x sampling frequency)
d = 2  # dimension of parameter theta
d_x = 1  # dimenision of x
p = d  # dimension of summary statistics (now same as d since output is direct parameter prediction)
Q = 1  # number of draw from \exp{\frac{\Vert \theta_i - \theta_j \Vert^2}{w}} in first penalty

## NN's parameters
M = 50  # number of hat_theta_i to estimate MMD
L = 20  # number of unit vector in  S^{d-1} to draw
lambda_1 = 0  # coefficient for 1st penalty
batch_size = 256
OPTIMIZER_DEFAULTS = {"global_clipnorm": 1.0}

num_conv_filters = 16
lstm_units = 32
kernel_size = 10

# color setting and upper labels
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels = ["\\theta_1", "\\theta_2"]

# file path
current_dir = os.getcwd()
fig_folder = "dnnabc_fig"
os.makedirs(fig_folder, exist_ok=True)
ps_folder = "dnnabc_ps"
os.makedirs(ps_folder, exist_ok=True)


## DNNABC's parameters
default_lr = 0.0005
batch_size = 256

# ============================================================================
# 2. SIR Model Components (Prior & Forward Simulation)
# ============================================================================

def prior(batch_size):
    lambda_ = np.random.lognormal(
        mean=np.log(0.4), sigma=0.5, size=batch_size
    )  
    mu_ = np.random.lognormal(mean=np.log(1 / 8), sigma=0.4, size=batch_size)  

    theta = np.stack([lambda_, mu_], axis=1)
    return theta


def generate_observation(theta, T, dt=dt):
    """
    Generate SIR observations with specified time step.
    
    Args:
        theta: Parameters (lambda, mu)
        T: Number of observations to return
        dt: Time interval between observations
    """
    # Add dimension check and reshape
    theta = np.atleast_2d(theta)  
    lambda_ = theta[:, 0]
    mu_ = theta[:, 1]
    batch_size = theta.shape[0]  

    N_German = 83000000
    I = np.random.gamma(2, 20, size=batch_size) / N_German
    S = 1 - I
    R = np.zeros_like(I)
    sigma = 0.03

    I_new_obs_list = []
    
    # Total number of internal steps needed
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
        white_noise = np.random.normal(0, sigma, size=batch_size)
        I_new_obs = (1 + white_noise) * I_new
        I_new_obs = np.clip(I_new_obs, 0.0, 1.0)
        I_new_obs_list.append(I_new_obs)

    return np.array(I_new_obs_list).T


def generate_dataset(theta_candidate, T, dt=dt):
    X = generate_observation(theta_candidate, T, dt=dt)
    X = np.array(X)
    X = X.astype(np.float32)
    return X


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


# ============================================================================
# 3. Summary Network
# ============================================================================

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


# -----------------------------------------------------
# Time Series Conv1D+LSTM Summary Network for SIR
# -----------------------------------------------------


class TimeSeriesConvLSTM(keras.layers.Layer):
    """Conv1D on time axis, then LSTM for time series processing.
    
    For SIR model with single-channel data (d_x=1).
    """
    
    def __init__(self, num_conv_filters=32, lstm_units=64, kernel_size=10, **kwargs):
        super(TimeSeriesConvLSTM, self).__init__(**kwargs)
        self.num_conv_filters = num_conv_filters
        self.lstm_units = lstm_units
        self.kernel_size = kernel_size
        
        # Single Conv1D for SIR (only d_x=1 channel)
        self.conv = keras.layers.Conv1D(
            filters=num_conv_filters,
            kernel_size=kernel_size,
            activation='relu',
            padding='same'
        )
        
        # LSTM after convolution
        self.lstm = keras.layers.LSTM(lstm_units, return_sequences=False)
    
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


class ConvLSTMParameterNetwork(keras.layers.Layer):
    """Conv1D+LSTM-based network for direct parameter prediction.
    
    Takes time series data and directly predicts the parameters (theta).
    Includes z-score standardization layer for data preprocessing.
    Output dimension equals d (number of parameters).
    
    Args:
        num_conv_filters (int): Number of Conv1D filters
        lstm_units (int): Number of LSTM units
        kernel_size (int): Conv1D kernel size
        output_dim (int): Number of parameters to predict
        mean (np.ndarray): Mean values for standardization
        std (np.ndarray): Std values for standardization
    """
    
    def __init__(
        self,
        num_conv_filters=32,
        lstm_units=64,
        kernel_size=15,
        output_dim=2,
        mean=None,
        std=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_conv_filters = num_conv_filters
        self.lstm_units = lstm_units
        self.kernel_size = kernel_size
        self.output_dim = output_dim
        
        # Add standardization layer as first preprocessing step
        self.standardization = StandardizationLayer(mean=mean, std=std)
        
        # Sub-components
        self.conv_lstm = TimeSeriesConvLSTM(
            num_conv_filters=num_conv_filters,
            lstm_units=lstm_units,
            kernel_size=kernel_size,
        )
        # Output layer: predict parameters directly
        self.parameter_output = keras.layers.Dense(output_dim, activation='sigmoid')
    
    def call(self, time_series, **kwargs):
        """Process SIR time series to predict parameters directly.
        
        Args:
            time_series: Input tensor of shape (batch_size, time_steps, 1)
            **kwargs: Additional arguments (training mode, etc.)
        
        Returns:
            Predicted parameters of shape (batch_size, output_dim)
        """
        # Handle 4D tensor case if needed
        if len(time_series.shape) == 4:
            time_series = tf.squeeze(time_series, axis=1)
        
        # Get training mode
        training = kwargs.get("training", False)
        
        # Apply z-score standardization
        x = self.standardization(time_series)
        
        # Process through Conv1D and LSTM
        x = self.conv_lstm(x, training=training)
        
        # Predict parameters directly (with sigmoid for [0,1] range)
        parameters = self.parameter_output(x)
        
        return parameters




# ------------------------------------------
# DNN ABC for Direct Parameter Prediction
# ------------------------------------------

class DNNABC(keras.Model):
    def __init__(self, T, **kwargs):
        super(DNNABC, self).__init__(**kwargs)
        self.T = T
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker]

    def train_step(self, data):
        data1 = tf.reshape(data, (batch_size, d + n * d_x))
        Theta = data1[:, :d]
        X = data1[:, d:]
        X = tf.reshape(X, (-1, n, d_x))

        with tf.GradientTape() as tape:

            mse = tf.keras.losses.MeanSquaredError()
            mse_loss = mse(self.T(X), Theta)

        grads = tape.gradient(mse_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(mse_loss)
        return {"loss": self.total_loss_tracker.result()}

    def predict(self, x_obs):
        return self.T(x_obs)


def compute_abc_metric(dnnabc, x, x_target):

    x = tf.convert_to_tensor(x, dtype=tf.float32)
    x = tf.reshape(x, (1, n, d_x))

    S_x = dnnabc.predict(x)
    S_x_obs = dnnabc.predict(x_target)

    mse = tf.keras.losses.MeanSquaredError()
    mse_loss = mse(S_x, S_x_obs)

    return mse_loss

# ============================================================================
# 4. Running Experiments
# ============================================================================


def run_experiments(it):
    
    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)  # (n, d_x)
    x_target = obs_xs.reshape(1, n, d_x)
    
    # load training data
    file_path = os.path.join(current_dir, "data", f"x_train_{it}.npy")
    x_train = np.load(file_path)

    batch_size = 256
    epochs = 600
    default_lr = 0.0005
    true_ps = [0.41, 0.12]
    true_ps_tf = tf.convert_to_tensor(true_ps, dtype=tf.float32)

    # -----------------------------------------------------
    # Initialize Time Series Standardizer
    # -----------------------------------------------------
    standardizer = TimeSeriesStandardizer(epsilon=1e-8)
    standardizer.fit(x_train)
    
    # Get standardization parameters
    std_params = standardizer.get_params()
    mean_std = std_params['mean']
    std_std = std_params['std']
    
    # -----------------------------
    # Summary Network Definition 
    # -----------------------------
    T = ConvLSTMParameterNetwork(
        num_conv_filters=num_conv_filters, 
        lstm_units=lstm_units, 
        kernel_size=kernel_size, 
        output_dim=d,
        mean=mean_std,
        std=std_std
    )


    dnnabc = DNNABC(T)

    schedule = tf.keras.optimizers.schedules.CosineDecay(
        default_lr, epochs * batch_size, name="lr_decay"
    )

    dnnabc_optimizer = tf.keras.optimizers.Adam(schedule, **OPTIMIZER_DEFAULTS)

    dnnabc.compile(optimizer=dnnabc_optimizer, run_eagerly=False)

    # Train with raw data - StandardizationLayer in network will standardize automatically
    dnnabc.fit(x_train, epochs=epochs, batch_size=batch_size, verbose=0)

    # ------------------------------------------
    # ABC posterior sampling via reject sampling
    # ------------------------------------------

    ## determine threshold
    N_ref = 5000
    Theta_ref = prior(N_ref)
    X_ref = generate_dataset(Theta_ref, T_steps)
    X_ref = tf.convert_to_tensor(X_ref, dtype=tf.float32)
    X_ref = tf.reshape(X_ref, (N_ref, n, d_x))
    
    # Pass raw data to network - StandardizationLayer will standardize automatically
    TX_ref = dnnabc.predict(X_ref)
    TX_diff_ref = TX_ref - dnnabc.predict(x_target)
    TX_diff_ref = tf.reduce_sum(TX_diff_ref**2, axis=-1)
    threshold = np.quantile(TX_diff_ref.numpy(),0.001)


    N_simulation = 1000
    iter_num = 1000

    for i in range(iter_num):

        Theta_candidate = prior(N_simulation)
        X_candidate = generate_dataset(Theta_candidate, T_steps)
        Theta_candidate = tf.convert_to_tensor(Theta_candidate, dtype=tf.float32)
        X_candidate = tf.convert_to_tensor(X_candidate, dtype=tf.float32)
        X_candidate = tf.reshape(X_candidate, (N_simulation, n, d_x))

        # Pass raw data to network - StandardizationLayer will standardize automatically
        T_X_candidate = dnnabc.predict(X_candidate)
        diff = T_X_candidate - dnnabc.predict(x_target)
        mse = tf.reduce_sum(diff**2, axis=1)

        if i == 0:
            mse_ = mse
            Theta_candidate_ = Theta_candidate
        else:
            mse_ = tf.concat([mse_, mse], axis=0)
            Theta_candidate_ = tf.concat([Theta_candidate_, Theta_candidate], axis=0)

    idx = tf.where(mse_ < threshold)
    idx = tf.squeeze(idx, axis=1)

    Theta_accp = tf.gather(Theta_candidate_, idx)
    accp_rate = idx.shape[0] / (N_simulation * iter_num)

    # save result
    ps_path = os.path.join(ps_folder,f"sir_dnnabc_{it}.npy")
    np.save(ps_path, Theta_accp.numpy())

    # calculate bias
    true_ps_tf = tf.convert_to_tensor(true_ps, dtype=tf.float32)
    Theta_accp_mean = tf.reduce_mean(Theta_accp, axis=0)
    bias = tf.norm(Theta_accp_mean - true_ps_tf, ord="euclidean", axis=None)

    bias_vec = tf.abs(Theta_accp_mean - true_ps_tf)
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

    # plot the results

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    true_ps = [0.4, 0.15]

    x_limits = {
        0: (0, 0.6),
        1: (0, 0.3),
    }
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            Theta_accp[:, j],
            ax=axs[j],
            fill=False,
            label="DNNABC",
            color=est_color,
            linewidth=1.5,
            linestyle="-",
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    for ax, true_p in zip(axs, true_ps):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low, high, coverage_rate, coverage_by_param = credible_interval(Theta_accp, true_params=true_ps)
    ci_length = high - low
    for i in range(d):
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color="b", alpha=0.3
        )  
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)


    # save figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(fig_folder, f"sir_dnnabc_{it}.png"))
    plt.close()

    return accp_rate, bias, bias_vec, low, high, ci_length, coverage_rate, coverage_by_param


output_file = f"dnnabc_sir_result1.csv"
with open(output_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "runtime",
            "accpt_rate",
            "bias",
            "bias_1",
            "bias_2",
            "ci_length_1",
            "ci_length_2",
            "low_1",
            "high_1",
            "low_2",
            "high_2",
            "coverage_rate",
            "coverage_param1",
            "coverage_param2",
        ]
    )

#=============================================
#4. Main Execution Loop and Results Collection
#=============================================

for it in range(100):

    start_time = time.time()
    accp_rate, bias, bias_vec, low, high, ci_length, coverage_rate, coverage_by_param = run_experiments(it)
    end_time = time.time()

    elapsed_time = end_time - start_time
    elapsed_time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))

    with open(output_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                it,
                elapsed_time_str,
                accp_rate,
                bias.numpy(),
                bias_vec[0].numpy(),
                bias_vec[1].numpy(),
                *ci_length,
                low[0],
                high[0],
                low[1],
                high[1],
                coverage_rate,
                coverage_by_param[0],
                coverage_by_param[1],
            ]
        )


# ============================================================================
# 5. Summary Statistics & Results Analysis
# ============================================================================

# ==================== SUMMARY STATISTICS ====================

def _hms_to_seconds(hms: str) -> float:
    try:
        h, m, s = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    except Exception:
        return 0.0


def _seconds_to_hms(seconds: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(max(0, int(round(seconds)))))

runtime_seconds_list = []
bias_list = []
coverage_rate_list = []
ci_len_lists = [[], []]

with open(output_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 14: 
            try:
                runtime_seconds_list.append(_hms_to_seconds(row[1]))
                bias_list.append(float(row[3]))
                # CI lengths: indices 6-7
                for i in range(2):
                    ci_len_lists[i].append(float(row[i+6]))
                coverage_rate_list.append(float(row[13]))
            except (ValueError, IndexError):
                pass

avg_runtime_str = _seconds_to_hms(float(np.mean(runtime_seconds_list)) if runtime_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")

avg_coverage_rate = float(np.mean(coverage_rate_list)) if coverage_rate_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]

summary_file = "dnnabc_sir_summary.csv"
with open(summary_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Average_Runtime",
        "Average_Bias",
        "Median_Bias",
        "Average_CI_Length_1",
        "Average_CI_Length_2",
        "Average_Coverage_Rate",
    ])
    writer.writerow([
        avg_runtime_str,
        avg_bias,
        median_bias,
        avg_ci_lens[0] if len(avg_ci_lens) > 0 else float('nan'),
        avg_ci_lens[1] if len(avg_ci_lens) > 1 else float('nan'),
        avg_coverage_rate,
    ])

print(f"\nSummary statistics saved to: {summary_file}")
print(f"  Average Runtime: {avg_runtime_str}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Average CI Length 1: {avg_ci_lens[0]:.6f}")
print(f"  Average CI Length 2: {avg_ci_lens[1]:.6f}")
print(f"  Average Coverage Rate: {avg_coverage_rate:.4f}")