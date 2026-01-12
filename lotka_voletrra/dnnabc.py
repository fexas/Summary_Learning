"""
This file implements the DNN-ABC (Deep Neural Network Based ABC) for the Lotka-Volterra model.
Key functionalities:
1. Define simulation hyperparameters and the Lotka-Volterra forward model.
2. Build a CNN+LSTM network to learn summary statistics that map data to parameter estimates.
3. Train the network to minimize MSE between predicted and true parameters.
4. Perform rejection sampling (ABC) using the learned summary statistics.
5. Summarize and save experimental results.
"""
import os
from scipy.integrate import odeint
import numpy as np
import tensorflow as tf
import csv
from scipy.integrate import odeint
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Conv1D
import seaborn as sns
import matplotlib.pyplot as plt
import time
import warnings

# ============================================================================
# 1. Simulation & DNN-ABC Hyperparameters
# ============================================================================
current_dir = os.getcwd()
fig_folder = "dnnabc_fig"
os.makedirs(fig_folder, exist_ok=True)
ps_folder = "dnnabc_ps"
os.makedirs(ps_folder, exist_ok=True)
quan1_record_csv = "dnn_quan1_record.csv"

# parameters for data (synchronized with lv_nn_prior.py)
N = 12800  #  data_size
n_points = 200  # n_points 
n = n_points  # sample_size
d = 4  # dimension of parameter theta
d_x = 2  # dimenision of x
p = d  # dimension of summary statistics (matches lv_nn_prior)
T_count = 20  # updated to match lv_nn_prior
x0 = 100  # updated to match lv_nn_prior
y0 = 50   # updated to match lv_nn_prior
p_lower_bounds = tf.constant([[0, 0, 0, 0]], dtype=tf.float32)
p_upper_bounds = tf.constant([[2, 0.1, 1, 0.1]], dtype=tf.float32)
p_lower_list = np.array([0, 0, 0, 0])
p_higher_list = np.array([2, 0.1, 1, 0.1])
true_ps = np.array([1, 0.01, 0.5, 0.01])  # linear space (matches lv_nn_prior)
true_ps_tf = tf.convert_to_tensor(true_ps, dtype=tf.float32)
true_ps_ls = true_ps.tolist()
rng = np.random

## DNNABC's parameters
default_lr = 0.0005
epochs = 800
batch_size = 256
OPTIMIZER_DEFAULTS = {"global_clipnorm": 1.0}

# MCMC-like / ABC Parameters
# scale factor
std_th1, std_th2, std_th3, std_th4 = np.sqrt((p_lower_list - p_higher_list)**2 / 12)
scale_vec = tf.constant([1/std_th1, 1/std_th2, 1/std_th3, 1/std_th4], dtype=tf.float32)

dtype = np.float32

# color setting
truth_color = "#FF6B6B"
est_color = "#4D96FF"
upper_labels=["\\theta_1","\\theta_2","\\theta_3","\\theta_4"]

# ============================================================================
# 2. Lotka-Volterra Model Components (ODE & Simulator)
# ============================================================================
def _Prior(batch_size):
    """
    Generate prior samples for theta.
    """
    theta = np.random.uniform(p_lower_list, p_higher_list, size=(batch_size, 4))
    return theta

def lotka_volterra_forward(params, n_obs, T_span, x0, y0):
    """
    Solve Lotka-Volterra ODE and add noise.
    """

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
    alpha, beta, gamma, delta = params  # params are already in linear space
    # Add noise to initial conditions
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


def simulate_lv_params(
    theta,
    n_points=n_points,
    x0=100,
    y0=50,
    T=20,
):
    """
    Simulates a batch of LV datasets.
    """

    theta = np.atleast_2d(theta)
    X = np.zeros((theta.shape[0], n_points, d_x))

    for j in range(theta.shape[0]):
        X[j] = lotka_volterra_forward(theta[j], n_points, T, x0, y0)

    return X


# ============================================================================
# 3. Neural Network Architectures (Summary Learning)
# ============================================================================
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


# =====================================================
# MultiConv1D (kept for compatibility)
# =====================================================


class MultiConv1D(tf.keras.layers.Layer):  
    """Implements an inception-inspired 1D convolutional layer using different kernel sizes."""

    def __init__(self, settings):
        """Creates an inception-like Conv1D layer

        Parameters
        ----------
        settings  : dict
            A dictionary which holds the arguments for the internal ``Conv1D`` layers.
        """
        super().__init__()  
        self.settings = settings
        self.convs = None
        self.dim_red = None

    def build(self, input_shape):
        self.convs = [
            Conv1D(kernel_size=f, **self.settings["layer_args"])
            for f in range(
                self.settings["min_kernel_size"], self.settings["max_kernel_size"]
            )
        ]

        dim_red_args = {
            k: v
            for k, v in self.settings["layer_args"].items()
            if k not in ["kernel_size", "strides"]
        }
        dim_red_args["kernel_size"] = 1
        dim_red_args["strides"] = 1
        self.dim_red = Conv1D(**dim_red_args)
        super().build(input_shape)  

    def call(self, x):  
        """Performs a forward pass through the layer.

        Parameters
        ----------
        x   : tf.Tensor
            Input of shape (batch_size, n_time_steps, n_time_series)

        Returns
        -------
        out : tf.Tensor
            Output of shape (batch_size, n_time_steps, n_filters)
        """
        out = self._multi_conv(x)
        out = self.dim_red(out)
        return out

    def _multi_conv(self, x):  
        """Applies the convolutions with different sizes and concatenates outputs."""
        return tf.concat([conv(x) for conv in self.convs], axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({"settings": self.settings})
        return config

# DNN ABC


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
            
            # Apply scaling to both self.T(X) and Theta for fair comparison
            TX_scaled = self.T(X) * scale_vec
            Theta_scaled = Theta * scale_vec
            
            mse_loss = mse(TX_scaled, Theta_scaled)

        grads = tape.gradient(mse_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(mse_loss)
        return {"loss": self.total_loss_tracker.result()}

    def predict(self, x_obs):
        return self.T(x_obs)

def run_experiments(it):

    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)
    x_target = obs_xs.reshape((1, n, d_x))
    x_target = tf.convert_to_tensor(x_target, dtype=tf.float32)

    # load training data
    file_path = os.path.join(current_dir, "data", f"x_train_{it}.npy")
    x_train = np.load(file_path)

    # summary network (CNN+LSTM, matching lv_nn_prior.py)
    num_conv_filters = 32
    lstm_units = 64
    summary_dim = p

    T_inputs = keras.Input(shape=(n, d_x))
    
    # Log transformation at input (from lv_nn_prior.py)
    x = LogTransformationLayer()(T_inputs)
    
    # Time-axis convolution + LSTM (from lv_nn_prior.py)
    x = TimeSeriesConvLSTM(num_conv_filters=num_conv_filters, 
                          lstm_units=lstm_units, 
                          kernel_size=15)(x)
    
    # Output layer
    T_outputs = keras.layers.Dense(units=summary_dim, activation="linear")(x)

    T = keras.Model(inputs=T_inputs, outputs=T_outputs)

    dnnabc = DNNABC(T)

    schedule = tf.keras.optimizers.schedules.CosineDecay(
        default_lr, epochs * batch_size, name="lr_decay"
    )

    dnnabc_optimizer = tf.keras.optimizers.Adam(schedule, **OPTIMIZER_DEFAULTS)

    dnnabc.compile(optimizer=dnnabc_optimizer, run_eagerly=False)

    dnnabc.fit(x_train, epochs=epochs, batch_size=batch_size, verbose=1)

    # Determine Threshold
    N_ref = 5000
    Theta_ref = _Prior(N_ref)
    X_ref = simulate_lv_params(Theta_ref,n_points,x0,y0,T_count)
    X_ref = tf.convert_to_tensor(X_ref, dtype=tf.float32)
    TX_ref = dnnabc.T(X_ref)
    TX_to_target_ref = TX_ref - dnnabc.T(x_target)
    TX_to_target_ref = tf.reduce_sum(TX_to_target_ref**2, axis=-1)
    threshold = np.quantile(TX_to_target_ref.numpy(), 0.001)
    with open(quan1_record_csv, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([threshold])

    if Theta_ref.shape[0] == 0:
        warnings.warn("Error: Theta_ref is empty - prior sampling failed")
    elif np.isnan(Theta_ref).any():
        warnings.warn(f"Warning: NaN values found in Theta_ref. Count: {np.isnan(Theta_ref).sum()}")

    if X_ref.shape[0] == 0:
        warnings.warn("Error: X_ref is empty - simulation failed")
    elif np.isnan(X_ref.numpy()).any():
        warnings.warn(f"Warning: NaN values found in X_ref. Count: {np.isnan(X_ref.numpy()).sum()}")

    if np.isnan(TX_ref.numpy()).any():
        warnings.warn(f"Warning: NaN values found in TX_ref. Count: {np.isnan(TX_ref.numpy()).sum()}")
    elif np.isnan(dnnabc.T(x_target).numpy()).any():
        warnings.warn("Warning: NaN values found in dnnabc.T(x_target)")

    if np.isnan(TX_to_target_ref.numpy()).any():
        warnings.warn(f"Warning: NaN values found in TX_to_target_ref. Count: {np.isnan(TX_to_target_ref.numpy()).sum()}")
    
    # ABC_posterior

    N_simulation = 1000
    iter_num = 1000

    for i in range(iter_num):

        Theta_candidate = _Prior(N_simulation)
        X_candidate = simulate_lv_params(
            Theta_candidate, n_points, x0, y0, T_count
        )
        X_candidate = tf.convert_to_tensor(X_candidate, dtype=tf.float32)
        T_X_candidate = dnnabc.T(X_candidate)
        diff = T_X_candidate - dnnabc.T(x_target)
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

    # save Theta_accp
    ps_path = os.path.join(ps_folder,f"dnnabc_ps_{it}.npy")
    np.save(ps_path, Theta_accp.numpy())

    Theta_accp_mean = tf.reduce_mean(Theta_accp, axis=0)
    Theta_accp_mean = tf.cast(Theta_accp_mean, dtype=tf.float32)
    bias = tf.norm(Theta_accp_mean - true_ps_tf, ord="euclidean", axis=None)

    # plot the results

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

    for ax, true_p in zip(axs, true_ps_ls):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low, high, coverage_rate, coverage_by_param = credible_interval(Theta_accp, true_params=true_ps)
    ci_length = high - low
    for i in range(4):
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color="b", alpha=0.3
        )  
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    # save figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(fig_folder, f"dnnabc_lv_{it}.png"))
    plt.close()

    return bias.numpy(), accp_rate, low, high, ci_length, coverage_rate, coverage_by_param


output_file = f"dnnabc_lv_results1.csv"
credible_interval_file = f"dnnabc_lv_credible_interval1.csv"

with open(output_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["Experiment_Index", "runtime", "bias", "accpt_rate", 
         "coverage_rate", "coverage_param1", "coverage_param2", "coverage_param3", "coverage_param4"]
    )


with open(credible_interval_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "Credible_Interval_Length_Theta1",
            "Credible_Interval_Length_Theta2",
            "Credible_Interval_Length_Theta3",
            "Credible_Interval_Length_Theta4",
            "low_Y0_1",
            "high_Y0_1",
            "low_Y0_2",
            "high_Y0_2",
            "low_Y0_3",
            "high_Y0_3",
            "low_Y0_4",
            "high_Y0_4",
        ]
    )


it = 0

for it in range(100):

    start_time = time.time()
    bias, accp_rate, low, high, ci_length, coverage_rate, coverage_by_param = run_experiments(it)
    end_time = time.time()

    elapsed_time = end_time - start_time
    elapsed_time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))

    with open(output_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([it, elapsed_time_str, bias, accp_rate, 
                        coverage_rate, coverage_by_param[0], coverage_by_param[1], 
                        coverage_by_param[2], coverage_by_param[3]])

    with open(credible_interval_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                it,
                *ci_length,
                low[0],
                high[0],
                low[1],
                high[1],
                low[2],
                high[2],
            ]
        )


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
coverage_param_lists = [[], [], [], []] 
ci_len_lists = [[], [], [], []]

with open(output_file, "r") as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        if len(row) >= 9:
            try:
                runtime_seconds_list.append(_hms_to_seconds(row[1]))
                bias_list.append(float(row[2]))
                coverage_rate_list.append(int(row[4]))
                
                for i in range(4):
                    coverage_param_lists[i].append(int(row[5+i]))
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
            except (ValueError, IndexError):
                pass

avg_runtime_str = _seconds_to_hms(float(np.mean(runtime_seconds_list)) if runtime_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")

avg_coverage_rate = float(np.mean(coverage_rate_list)) if coverage_rate_list else float("nan")

avg_coverage_params = [float(np.mean(lst)) if lst else float("nan") for lst in coverage_param_lists]

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]

summary_file = "dnnabc_lv_summary.csv"
with open(summary_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Average_Runtime",
        "Average_Bias",
        "Median_Bias",
        "Average_CI_Length_1",
        "Average_CI_Length_2",
        "Average_CI_Length_3",
        "Average_CI_Length_4",
        "Average_Coverage_Rate",
        "Average_Coverage_Param1",
        "Average_Coverage_Param2",
        "Average_Coverage_Param3",
        "Average_Coverage_Param4",
    ])
    writer.writerow([
        avg_runtime_str,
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
print(f"  Average Runtime: {avg_runtime_str}")
print(f"  Average Bias: {avg_bias:.6f}")
print(f"  Median Bias: {median_bias:.6f}")
print(f"  Average CI Length 1: {avg_ci_lens[0]:.6f}")
print(f"  Average CI Length 2: {avg_ci_lens[1]:.6f}")
print(f"  Average CI Length 3: {avg_ci_lens[2]:.6f}")
print(f"  Average CI Length 4: {avg_ci_lens[3]:.6f}")
print(f"  Average Coverage Rate: {avg_coverage_rate:.4f}")
print(f"  Average Coverage Param1: {avg_coverage_params[0]:.4f}")
print(f"  Average Coverage Param2: {avg_coverage_params[1]:.4f}")
print(f"  Average Coverage Param3: {avg_coverage_params[2]:.4f}")
print(f"  Average Coverage Param4: {avg_coverage_params[3]:.4f}")