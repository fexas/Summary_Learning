"""
This file handles data generation for the Lotka-Volterra predator-prey model.
Key functionalities:
1. Define hyperparameters and configuration for simulation.
2. Implement the Lotka-Volterra ODE solver and forward simulation with noise.
3. Generate synthetic training datasets and save them for downstream inference tasks.
"""
import os
import numpy as np
import tensorflow as tf
from scipy.integrate import odeint
import random as rng
import pickle

# ============================================================================
# 1. Simulation Hyperparameters
# ============================================================================
N = 12800
n_points = 200  # Number of time points (sample size)
n = n_points
d = 4  # Dimension of parameters theta (alpha, beta, gamma, delta)
d_x = 2  # Dimension of observation x (prey, predator)
p = 9  # Dimension of summary statistics
batch_size = 256
T_count = 20  # Time span for the simulation
x0 = 100  # Initial number of prey
y0 = 50  # Initial number of predator

# Ground truth parameters for generating observed data
true_ps = np.array([1, 0.01, 0.5, 0.01])

# Data storage folder
data_folder = "data"
os.makedirs(data_folder, exist_ok=True)

# ============================================================================
# 2. Lotka-Volterra Model Components (ODE & Prior)
# ============================================================================
rng = np.random 
p_lower_list = np.array([0, 0, 0, 0]) 
p_higher_list = np.array([2, 0.1,  1, 0.1])

def _Prior(batch_size):
    """
    Generate prior samples for parameters theta.
    """
    theta = np.random.uniform(p_lower_list, p_higher_list, size=(batch_size, 4))
    return theta


def lotka_volterra_forward(params, n_obs, T_span, x0, y0):
    """
    Perform a single forward simulation of the Lotka-Volterra model.
    """

    def lotka_volterra_equations(state, t, alpha, beta, gamma, delta):
        """
        Differential equations for the Lotka-Volterra model.
        Parameter descriptions:
        - alpha: Natural growth rate of prey 
        - beta: Predation rate, representing hunting efficiency 
        - gamma: Natural death rate of predators 
        - delta: Predator efficiency, representing the rate of converting prey into predator growth
        """
        x, y = state
        dxdt = alpha * x - beta * x * y
        dydt = - gamma * y + delta * x * y
        return [dxdt, dydt]

    def ecology_model(alpha, beta, gamma, delta, t_span=[0, 5], t_steps=100, initial_state=[1, 1]):
        """
        Solve the ODE system for given parameters.
        """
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
    x0_init = x0 + rng.normal(0, 1)
    y0_init = y0 + rng.normal(0, 1)
    x0_init = max(1e-3, x0_init)
    y0_init = max(1e-3, y0_init)
    alpha, beta, gamma, delta = np.array(params)
    initial_state = [x0_init, y0_init]
    noise_scale = 0.1

    x, y, t = ecology_model(alpha, beta, gamma, delta, t_span=t_span, t_steps=t_steps, initial_state=initial_state)
    
    # add noise to the time series
    x += rng.normal(0, noise_scale, size=x.shape)
    y += rng.normal(0, noise_scale, size=y.shape)
    # ensure populations are non-negative
    x = np.maximum(x, 1e-3)
    y = np.maximum(y, 1e-3)

    # concatenate the observed time series of x and y
    observed_X = np.concatenate((x.reshape(-1, 1), y.reshape(-1, 1)), axis=1)

    return observed_X   

def simulate_lv_params(theta, n_points=500, x0=10, y0=5, T=15, to_tensor=True):
    """
    Simulates a batch of Lotka-Volterra datasets given a set of parameters theta.
    """

    theta = np.atleast_2d(theta)
    X = np.zeros((theta.shape[0], n_points, 2))

    for j in range(theta.shape[0]):
        X[j] = lotka_volterra_forward(theta[j], n_points, T, x0, y0)

    if to_tensor:
        return tf.convert_to_tensor(X, dtype=tf.float32)
    return X

# ============================================================================
# 3. Main Data Generation Script
# ============================================================================
def data_generation(iteration):
    """
    Generates observed data (obs_xs) and training data for a specific iteration.
    """

    # gennerate obs_xs
    obs_xs = lotka_volterra_forward(true_ps, n_points, T_count, x0, y0)
    np.save(os.path.join(data_folder, f"obs_xs_{iteration}.npy"), obs_xs)  # （n, d_x）

    # generate training datasets
    Theta = _Prior(N)
    X = simulate_lv_params(Theta, n_points, x0, y0, T_count, False)
    XS = X.reshape(-1, n * d_x)
    Theta = Theta.astype("float32")
    X = X.astype("float32")
    XS = XS.astype("float32")

    ## nn and score matching
    x_train = np.concatenate((Theta, XS), axis=1)

    # bayesflow
    keys = [
        "prior_non_batchable_context",
        "prior_batchable_context",
        "prior_draws",
        "sim_non_batchable_context",
        "sim_batchable_context",
        "sim_data",
    ]

    x_train_bf = dict.fromkeys(keys)
    x_train_bf["prior_draws"] = Theta
    x_train_bf["sim_data"] = X  

    print("obs_xs.shape: ", obs_xs.shape)
    print("x_train.shape: ", x_train.shape)

    np.save(os.path.join(data_folder, f"x_train_{iteration}.npy"), x_train)
    file_path = os.path.join(data_folder, f"x_train_bf_{iteration}.pkl")
    with open(file_path, "wb") as pickle_file:
        pickle.dump(x_train_bf, pickle_file)
        
# Run the generation process across multiple iterations
for i in range(100):
    data_generation(i)
    print(f"Generating dataset {i}...")
