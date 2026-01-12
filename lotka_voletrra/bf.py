"""
This file implements the BayesFlow (BF) method for the Lotka-Volterra predator-prey model.
Key functionalities:
1. Define simulation hyperparameters and the Lotka-Volterra ODE simulator.
2. Build a neural summary network (CNN+LSTM) and an invertible inference network (Coupling Flows).
3. Train the amortized posterior using BayesFlow's training utilities.
4. Use the learned summary statistics for posterior refinement via ABC-MCMC.
5. Summarize and save experimental results.
"""
import os
import gc
import numpy as np 
import tensorflow as tf
import bayesflow as bf
import math
import csv
from scipy.integrate import odeint
import seaborn as sns
import matplotlib.pyplot as plt
import time
import pickle
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.layers import LSTM, Conv1D

# ============================================================================
# 1. Simulation & Inference Hyperparameters
# ============================================================================
N = 12800
n_points = 200  # n_points 
n = n_points  # sample_size
d = 4  # dimension of parameter theta
d_x = 2  # dimenision of x
p = 2 * d  # dimension of summary statistics
T = 20
x0 = 100
y0 = 50
p_lower_bounds = tf.constant([[0, 0, 0, 0]], dtype=tf.float32)
p_upper_bounds = tf.constant([[2, 0.1,  1, 0.1]], dtype=tf.float32)
p_lower_list = np.array([0, 0, 0, 0])
p_higher_list = np.array([2, 0.1,  1, 0.1])

batch_size = 256
default_lr = 0.002 
epochs = 500
Np = 1000
# scale factor
std_th1, std_th2, std_th3, std_th4 = np.sqrt((p_lower_list - p_higher_list)**2 / 12)
scale_vec = tf.constant([1/std_th1, 1/std_th2, 1/std_th3, 1/std_th4], dtype=tf.float32)

# MCMC & Sampling Parameters
Ns = 5  
N_proposal = 1000  
burn_in = 99
n_samples = 1
thin = 10
proposed_std = 0.5 
quantile_level = 0.005
epsilon_upper_bound = 1000

# Visualization Styling
truth_color = "#FF6B6B"
est_color = "#4D96FF"
refined_color = "#6BCB77"
upper_labels=["\\theta_1","\\theta_2","\\theta_3","\\theta_4"]

# load data
current_dir = os.getcwd()

fig_folder = "bf_fig"
os.makedirs(fig_folder, exist_ok=True)

bf_ps_folder = "bf_ps"
os.makedirs(bf_ps_folder, exist_ok=True)
debug_txt_path = os.path.join(current_dir, "bf_debug.txt")

rng = np.random
true_ps = np.array([1, 0.01, 0.5, 0.01])
true_ps_tf = tf.convert_to_tensor(true_ps, dtype=tf.float32)
true_ps_ls = true_ps.tolist()

dtype = np.float32

# ============================================================================
# 2. Lotka-Volterra Model Components (ODE & Simulator)
# ============================================================================
def _Prior():
    """
    Sample parameters from the uniform prior.
    """
    theta = np.random.uniform(p_lower_list, p_higher_list)
    return theta

def lotka_volterra_forward(params,n_obs,T_span,x0,y0):
    """
    A single forward simulation of the Lotka-Volterra system.
    """
    def lotka_volterra_equations(state, t, alpha, beta, gamma, delta):
        x, y = state
        dxdt = alpha * x - beta * x * y
        dydt = - gamma * y + delta * x * y
        return [dxdt, dydt]

    def ecology_model(alpha, beta, gamma, delta, t_span=[0, 5], t_steps=100, initial_state=[1, 1]):
        t = np.linspace(t_span[0], t_span[1], t_steps)
        state = odeint(lotka_volterra_equations, initial_state, t, args=(alpha, beta, gamma, delta))
        x, y = state.T  # Transpose to get x and y arrays
        
        return (
            x,  # Prey time series
            y,  # Predator time series
            t,  # time
        )
    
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
    x0=x0,
    y0=y0,
    T=T,
    to_tensor=True,
):
    """
    Batch simulation for Lotka-Volterra datasets.
    """

    theta = np.atleast_2d(theta)
    
    X = np.zeros((theta.shape[0], n_points, 2))

    for j in range(theta.shape[0]):
        X[j] = lotka_volterra_forward(theta[j], n_points, T, x0, y0)

    if to_tensor:
        return tf.convert_to_tensor(X, dtype=tf.float32)
    return X


def _simulator(theta, n_points=n_points, T=T, x0=x0, y0=y0):
    X = lotka_volterra_forward(theta, n_points, T, x0, y0)
    return X


# ============================================================================
# 3. Neural Network Architectures (Summary & Inference Networks)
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


# =====================================================
# Time Series CNN+LSTM Summary Network
# =====================================================

class TimeSeriesConvLSTM(tf.keras.layers.Layer):
    """
    A neural summary network using CNN and LSTM for time-series extraction.
    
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
# Conv+LSTM Summary Network (BayesFlow Compatible)
# =====================================================

class SummaryNetwork(keras.layers.Layer):
    """Conv1D+LSTM-based time series summarization layer for BayesFlow.
    
    Compresses time series data into fixed-length summary statistics using
    channel-separated Conv1D layers followed by LSTM processing.
    Can be directly used with BayesFlow's AmortizedPosterior.
    
    Architecture:
    1. Log transformation at input: log(1 + |x|)
    2. Channel-wise Conv1D processing (separate prey/predator)
    3. LSTM feature extraction
    4. Layer normalization
    5. Dense output layer for summary statistics
    
    Args:
        summary_dim (int): Dimension of output summary statistics. Default: 8
        num_conv_filters (int): Number of filters in Conv1D layers. Default: 32
        lstm_units (int): Number of units in LSTM layer. Default: 64
        kernel_size (int): Kernel size for Conv1D layers. Default: 15
        dropout_rate (float): Dropout rate for regularization. Default: 0.1
        **kwargs: Additional keyword arguments passed to Layer
    
    Example:
        >>> summary_net = ConvLSTMSummaryNetwork(
        ...     summary_dim=8,
        ...     num_conv_filters=32,
        ...     lstm_units=64,
        ...     kernel_size=15
        ... )
        >>> amortizer = bf.amortizers.AmortizedPosterior(inference_net, summary_net)
    """
    
    def __init__(
        self,
        summary_dim=8,
        num_conv_filters=32,
        lstm_units=64,
        kernel_size=15,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.summary_dim = summary_dim
        self.num_conv_filters = num_conv_filters
        self.lstm_units = lstm_units
        self.kernel_size = kernel_size

        
        # Sub-components
        self.log_transform = LogTransformationLayer()
        self.conv_lstm = TimeSeriesConvLSTM(
            num_conv_filters=num_conv_filters,
            lstm_units=lstm_units,
            kernel_size=kernel_size,
        )
        self.summary_output = keras.layers.Dense(summary_dim, activation="linear")
    
    def call(self, time_series, **kwargs):
        """Process time series data to generate summary statistics.
        
        BayesFlow compatible call method that handles different input shapes.
        
        Args:
            time_series (tf.Tensor): Input tensor of shape (batch_size, time_steps, channels)
                where channels typically is 2 (prey and predator for LV model).
                Can also handle 4D tensors from BayesFlow configurator.
            **kwargs: Additional keyword arguments (including 'training' for training mode)
        
        Returns:
            tf.Tensor: Summary statistics of shape (batch_size, summary_dim)
        """
        # Handle 4D tensor case (from BayesFlow configurator)
        if len(time_series.shape) == 4:
            time_series = tf.squeeze(time_series, axis=1)
        
        # Get training mode from kwargs
        training = kwargs.get("training", False)
        
        # Apply log transformation
        x = self.log_transform(time_series)
        
        # Process through Conv1D and LSTM
        x = self.conv_lstm(x, training=training)
        
        # Generate summary statistics
        summary = self.summary_output(x)
        
        return summary
    
    def get_config(self):
        """Return configuration dictionary for serialization."""
        config = super().get_config()
        config.update({
            "summary_dim": self.summary_dim,
            "num_conv_filters": self.num_conv_filters,
            "lstm_units": self.lstm_units,
            "kernel_size": self.kernel_size,
            "dropout_rate": self.dropout_rate,
        })
        return config



def kronecker_product(mat1, mat2):
    """Computes the Kronecker product two matrices."""
    m1, n1 = mat1.get_shape().as_list()
    mat1_rsh = tf.reshape(mat1, [m1, 1, n1, 1])
    m2, n2 = mat2.get_shape().as_list()
    mat2_rsh = tf.reshape(mat2, [1, m2, 1, n2])
    return tf.reshape(mat1_rsh * mat2_rsh, [m1 * m2, n1 * n2])


def compute_kernel1(x, y):
    x_size = tf.shape(x)[0]
    y_size = tf.shape(y)[0]
    dim = tf.shape(x)[1]

    tiled_x = tf.tile(
        tf.reshape(x, tf.stack([x_size, 1, dim])), tf.stack([1, y_size, 1])
    )
    tiled_y = tf.tile(
        tf.reshape(y, tf.stack([1, y_size, dim])), tf.stack([x_size, 1, 1])
    )
    return tf.reduce_sum(tf.square(tiled_x - tiled_y), axis=2)


# ============================================================================
# 4. Main Experiment Function
# ============================================================================

def run_experiments(it):
    """
    Main experiment loop for a single iteration.
    Includes BayesFlow training, sampling, and MCMC refinement.
    """
    
    file_path = os.path.join(current_dir, "data", f"obs_xs_{it}.npy")
    obs_xs = np.load(file_path)  # (n, d_x)

    # generate training set
    prior = bf.simulation.Prior(prior_fun=_Prior)
    simulator = bf.simulation.Simulator(simulator_fun=_simulator)
    bayesflow = bf.simulation.GenerativeModel(prior=prior, simulator=simulator)
    
    # Build summary network using ConvLSTMSummaryNetwork
    summary_net = SummaryNetwork(
        summary_dim=p,
        num_conv_filters=32,
        lstm_units=64,
        kernel_size=15
    )
    
    # Display network architecture (build it first)
    summary_net.build(input_shape=(None, n, d_x))

    inference_net = bf.networks.InvertibleNetwork(num_params=d, num_coupling_layers=5)

    amortizer = bf.amortizers.AmortizedPosterior(inference_net, summary_net)

    trainer = bf.trainers.Trainer(
        amortizer=amortizer, generative_model=bayesflow, default_lr=default_lr
    )

    file_path = os.path.join(current_dir, "data", f"x_train_bf_{it}.pkl")
    with open(file_path, "rb") as pickle_file:
        offline_data = pickle.load(pickle_file)

    start_train_time = time.time()
    trainer.train_offline(
        offline_data, epochs=epochs, batch_size=batch_size, validation_sims=batch_size
    )
    end_train_time = time.time()
    elapsed_train_time = end_train_time - start_train_time
    elapsed_train_time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_train_time))

    del offline_data
    gc.collect()

    x_target = obs_xs.reshape(1, n, d_x)

    bf_ps = amortizer.sample({"summary_conditions": x_target}, n_samples=Np)

    # save bf_ps
    bf_ps_path = os.path.join(bf_ps_folder, f"bf_lv_ps_{it}.npy")
    np.save(bf_ps_path, bf_ps)

    bf_ps_mean = tf.reduce_mean(bf_ps, axis=0)
    bias = tf.norm(bf_ps_mean - true_ps_tf, ord="euclidean", axis=None)
    proposed_cov_root = tf.math.reduce_std(bf_ps, axis=0)
    
    def credible_interval(Y0):
        """
        :param Y0: [Np, d]
        :return: [d, 2]
        """
        Np_temp = Y0.shape[0]
        # if Y0 is tensor, convert it to numpy array
        if isinstance(Y0, tf.Tensor):
            Y0_temp = Y0.numpy()
        else:
            Y0_temp = Y0
        Y0_temp = np.sort(Y0_temp, axis=0)
        low = Y0_temp[int(0.025 * Np_temp), :]
        high = Y0_temp[int(0.975 * Np_temp), :]
        return low, high

    # ploitting bf results
    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 4, figsize=(20, 6))

    x_limits = [
        [np.exp(-0.4), np.exp(0.4)],  # theta_0
        [np.exp(-5.2), np.exp(-4.0)],  # theta_1
        [np.exp(-0.85), np.exp(-0.55)],  # theta_2
        [np.exp(-5.2), np.exp(-4.0)],  # theta_3
    ]
    for j, ax in enumerate(axs):
        ax.set_xlim(x_limits[j])
        ax.set_xticks(np.linspace(x_limits[j][0], x_limits[j][1], 5))

    for upper_label, j in zip(upper_labels, range(d)):
        sns.kdeplot(
            bf_ps[:, j],
            ax=axs[j],
            label="BF",
            color=est_color,
            linestyle="-",
            linewidth=1.5,
        )
        axs[j].set_title(f"${upper_label}$", pad=15)
        axs[j].set_ylabel("")

    for ax, true_p in zip(axs, true_ps_ls):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low, high = credible_interval(bf_ps)
    for i in range(4):
        axs[i].fill_betweenx(
            axs[i].get_ylim(), low[i], high[i], color=est_color, alpha=0.3
        )  
        axs[i].axvline(low[i], color=est_color, linestyle="--", linewidth=1.5)
        axs[i].axvline(high[i], color=est_color, linestyle="--", linewidth=1.5)

    # save figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    plt.tight_layout(pad=3.0)
    graph_file = os.path.join(fig_folder, f"bf_lv_{it}.png")
    plt.savefig(graph_file)
    plt.close()    
    
    # -----------------------------
    # MCMC Refinement Overview
    # -----------------------------
    # Refinement using Monte Carlo ABC with weight being calculated as a kernel regression estimator or direct sample estimation
    # This section implements MCMC to refine the parameter estimation results.    
    
    TX_target_ = summary_net(x_target)  # (1, p)
    # -----------------------------
    # Calculate Bandwidth for Likelihood Estimator
    # -----------------------------
    N0 = 5000
    xx = tf.convert_to_tensor(x_target)
    xx = tf.tile(xx, [N0, 1, 1])
    Theta0 = amortizer.sample({"summary_conditions": x_target}, n_samples=N0)

    xn_0 = simulate_lv_params(Theta0, n_points=n_points, x0=x0, y0=y0, T=T, to_tensor=False)
    xn_0 = xn_0.reshape(N0, n, d_x)
    xn_0 = tf.convert_to_tensor(xn_0,dtype=tf.float32)

    TT = summary_net(xn_0)
    Diff = tf.reduce_sum((summary_net(xx) - TT) ** 2, axis=1)
    Diff = tf.sqrt(Diff)
    Diff = tf.cast(Diff, dtype=tf.float32)
    quan1 = np.quantile(Diff.numpy(), quantile_level) 
    quan1 = min(quan1, epsilon_upper_bound)
    quan1 = tf.constant(quan1, dtype=tf.float32)
    
    
    # -----------------------------
    # Function to Generate Initial MCMC Proposals
    # -----------------------------
    def generate_initial_proposal_mcmc(N_proposal):
        xx_proposal = tf.convert_to_tensor(x_target)
        xx_proposal = tf.tile(xx_proposal, [N_proposal, 1, 1])
        Theta_proposal = amortizer.sample(
            {"summary_conditions": x_target}, n_samples=N_proposal
        )
        Theta_proposal = tf.cast(Theta_proposal, "float32")
        return Theta_proposal
    
    # -----------------------------
    # Function to Calculate Prior Density
    # -----------------------------
    def prior(theta):
        """Calculate the prior density of the parameters
        Prior ranges: alpha[0.0,2.0], beta[0.0,0.1], gamma[0.0,1.0], delta[0.0,0.1]
        Args:
            theta: shape (N, 4), where each row is [alpha, beta, gamma, delta]
        Returns:
            prior_: shape (N,), binary indicator (1.0 if in bounds, 0.0 otherwise)
        """
        
        # Broadcasting: theta (N,4) compared with bounds (1,4) -> mask (N,4)
        mask_ = tf.logical_and(theta >= p_lower_bounds, theta <= p_upper_bounds)
        # Reduce along dimension 1 (parameters): if all 4 params are in bounds, result is 1.0
        prior_ = tf.cast(
            tf.reduce_prod(tf.cast(mask_, "float32"), axis=-1),
            "float32",
        )
        return prior_
    
    def simulate_summary_data(theta, nsims):
        """Generate simulated data from the model and calculate summary statistics"""

        sim_X = np.zeros((theta.shape[0], nsims, n_points, d_x))
        for i_sim in range(theta.shape[0]):
            for j_sim in range(nsims):
                sim_X[i_sim, j_sim] = lotka_volterra_forward(
                    theta[i_sim], n_points, T, x0, y0
                )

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
        kde_ = tf.reduce_mean(tf.exp(- dist / (2 * epsilon**2)), axis=-1)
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
    end_refined_time = time.time()
    elapsed_refined_time = end_refined_time - start_refined_time
    elapsed_refined_time_str = time.strftime(
        "%H:%M:%S", time.gmtime(elapsed_refined_time)
    )

    # save MCMC results
    mcmc_path = os.path.join(bf_ps_folder, f"bf_lv_mcmc_{it}.npy")
    np.save(mcmc_path, Theta_mcmc.numpy())

    # -----------------------------
    # Calculate Bias for MCMC Results
    # -----------------------------

    Theta_mcmc_mean = tf.reduce_mean(Theta_mcmc, axis=0)
    refined_bias = tf.norm(Theta_mcmc_mean - true_ps_tf, ord="euclidean", axis=None)
    refined_bias_vec = tf.abs(Theta_mcmc_mean - true_ps_tf)
    refined_bias_vec = tf.cast(refined_bias_vec, "float32")

    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 4, figsize=(20, 6))

    x_limits = [
        [np.exp(-0.4), np.exp(0.4)],  # theta_0
        [np.exp(-5.2), np.exp(-4.0)],  # theta_1
        [np.exp(-0.85), np.exp(-0.55)],  # theta_2
        [np.exp(-5.2), np.exp(-4.0)],  # theta_3
    ]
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

    for ax, true_p in zip(axs, true_ps_ls):
        ax.axvline(true_p, color=truth_color, linestyle="-", linewidth=1.5)

    low_Y0, high_Y0 = credible_interval(bf_ps)
    low_Y0_refined, high_Y0_refined = credible_interval(Theta_mcmc)
    ci_lengths = high_Y0 - low_Y0
    ci_lengths_refined = high_Y0_refined - low_Y0_refined

    # check whether confidence interval covers for each truth (create a vector to record)
    cover_vec = np.logical_and(
        (true_ps >= low_Y0), (true_ps <= high_Y0)
    )
    cover_vec_refined = np.logical_and(
        (true_ps >= low_Y0_refined), (true_ps <= high_Y0_refined)
    )
    
    cover_vec = cover_vec.astype(int)
    cover_vec_refined = cover_vec_refined.astype(int)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    plt.tight_layout(pad=3.0)
    graph_file = os.path.join(fig_folder, f"bf_lv_refined_experiment_{it}.png")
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
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
        cover_vec,
        cover_vec_refined,
    )


csv_file = "bf_lv_result1.csv"
credible_interval_file = "bf_lv_credible_interval1.csv"
server = "HPC3"

with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Experiment_Index",
            "server",
            "train_time",
            "refined_time",
            "accp_rate",
            "bias",
            "refined_bias",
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
        ]
    )
    
summary_file = "bf_lv_summary.csv"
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
        "Coverage_Rate",
        "Refined_Coverage_Rate",
        "Coverage_Rate_1",
        "Coverage_Rate_2",
        "Coverage_Rate_3",
        "Coverage_Rate_4",
        "Refined_Coverage_Rate_1",
        "Refined_Coverage_Rate_2",
        "Refined_Coverage_Rate_3",
        "Refined_Coverage_Rate_4",
    ])



# -----------------------------
# Aggregate metrics for summary_file
# -----------------------------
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
total_cover_hits = 0
total_cover_refined_hits = 0
total_cover_params = 0
cover_hits_dim = np.zeros(d, dtype=int)
cover_hits_refined_dim = np.zeros(d, dtype=int)
cover_total_dim = np.zeros(d, dtype=int)


csv_file = "bf_lv_result1.csv"
server = "HPC3"
credible_interval_file = "bf_lv_credible_interval1.csv"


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
        accp_rate,
        ci_lengths,
        ci_lengths_refined,
        cover_vec,
        cover_vec_refined,
    ) = run_experiments(it)

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                it,
                server,
                elapsed_train_time_str,
                elapsed_refined_time_str,
                accp_rate.numpy(),
                bias.numpy(),
                refined_bias.numpy(),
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
            ]
        )

    # -----------------------------
    # Collect metrics for summary
    # -----------------------------
    train_time_seconds_list.append(_hms_to_seconds(elapsed_train_time_str))
    refined_time_seconds_list.append(_hms_to_seconds(elapsed_refined_time_str))

    try:
        bias_list.append(float(bias.numpy()))
    except Exception:
        bias_list.append(float(bias))

    try:
        refined_bias_list.append(float(refined_bias.numpy()))
    except Exception:
        refined_bias_list.append(float(refined_bias))

    ci_arr = np.array(ci_lengths, dtype=float).reshape(-1)
    ci_ref_arr = np.array(ci_lengths_refined, dtype=float).reshape(-1)
    for i in range(min(4, ci_arr.size)):
        ci_len_lists[i].append(float(ci_arr[i]))
    for i in range(min(4, ci_ref_arr.size)):
        ci_len_refined_lists[i].append(float(ci_ref_arr[i]))

    # Coverage accumulation
    if isinstance(cover_vec, (list, tuple, np.ndarray)):
        c = np.array(cover_vec, dtype=int).reshape(-1)
        total_cover_hits += int(np.sum(c))
        total_cover_params += int(c.size)
        if c.size >= d:
            cover_hits_dim += c[:d]
            cover_total_dim += 1
    else:
        total_cover_hits += int(cover_vec)
        total_cover_params += 1

    if isinstance(cover_vec_refined, (list, tuple, np.ndarray)):
        cr = np.array(cover_vec_refined, dtype=int).reshape(-1)
        total_cover_refined_hits += int(np.sum(cr))
        if cr.size >= d:
            cover_hits_refined_dim += cr[:d]
    else:
        total_cover_refined_hits += int(cover_vec_refined)


# -----------------------------
# Compute and write summary metrics
# -----------------------------
avg_train_time_str = _seconds_to_hms(float(np.mean(train_time_seconds_list)) if train_time_seconds_list else 0.0)
avg_refined_time_str = _seconds_to_hms(float(np.mean(refined_time_seconds_list)) if refined_time_seconds_list else 0.0)

avg_bias = float(np.mean(bias_list)) if bias_list else float("nan")
avg_refined_bias = float(np.mean(refined_bias_list)) if refined_bias_list else float("nan")
median_bias = float(np.median(bias_list)) if bias_list else float("nan")
median_refined_bias = float(np.median(refined_bias_list)) if refined_bias_list else float("nan")

avg_ci_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_lists]
avg_ci_ref_lens = [float(np.mean(lst)) if lst else float("nan") for lst in ci_len_refined_lists]

coverage_rate = float(total_cover_hits / total_cover_params) if total_cover_params > 0 else float("nan")
refined_coverage_rate = float(total_cover_refined_hits / total_cover_params) if total_cover_params > 0 else float("nan")

coverage_rate_dim = np.full(d, np.nan, dtype=float)
refined_coverage_rate_dim = np.full(d, np.nan, dtype=float)
with np.errstate(divide='ignore', invalid='ignore'):
    for i in range(d):
        if cover_total_dim[i] > 0:
            coverage_rate_dim[i] = cover_hits_dim[i] / cover_total_dim[i]
            refined_coverage_rate_dim[i] = cover_hits_refined_dim[i] / cover_total_dim[i]

with open(summary_file, "a", newline="") as f:
    writer = csv.writer(f)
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
        coverage_rate,
        refined_coverage_rate,
        float(coverage_rate_dim[0]) if d > 0 else float('nan'),
        float(coverage_rate_dim[1]) if d > 1 else float('nan'),
        float(coverage_rate_dim[2]) if d > 2 else float('nan'),
        float(coverage_rate_dim[3]) if d > 3 else float('nan'),
        float(refined_coverage_rate_dim[0]) if d > 0 else float('nan'),
        float(refined_coverage_rate_dim[1]) if d > 1 else float('nan'),
        float(refined_coverage_rate_dim[2]) if d > 2 else float('nan'),
        float(refined_coverage_rate_dim[3]) if d > 3 else float('nan'),
    ])
