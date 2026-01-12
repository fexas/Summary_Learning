"""
This file handles data generation for the SIR (Susceptible-Infectious-Recovered) model.
Key functionalities:
1. Define the prior distribution for SIR parameters (lambda and mu).
2. Implement the SIR stochastic simulation to generate infectious population time series.
3. Generate and save synthetic training datasets and observed data across multiple iterations.
"""
import numpy as np
from scipy.stats import beta
import os
import pickle

# ============================================================================
# 1. Hyperparameters and File Paths
# ============================================================================
batch_size = 12800
T = 100  # Number of observations (was 50 with dt=1.0, now 100 with dt=0.5)
dt = 0.5  # Time interval (0.5 means 2x sampling frequency)
n = T  # Total number of time steps
d_x = 1

# Data storage folder
data_folder = "data"
os.makedirs(data_folder, exist_ok=True)

# ============================================================================
# 2. SIR Model Components (Prior & Forward Simulation)
# ============================================================================
def prior(batch_size):
    """
    Sample parameters theta = [lambda, mu] from log-normal priors.
    """

    lambda_ = np.random.lognormal(
        mean=np.log(0.4), sigma=0.5, size=batch_size
    )  
    mu_ = np.random.lognormal(mean=np.log(1 / 8), sigma=0.4, size=batch_size)  

    theta = np.stack([lambda_, mu_], axis=1)
    return theta


def generate_observation(theta, T, dt=1.0):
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
    theta = np.atleast_2d(theta)  
    lambda_ = theta[:, 0]
    mu_ = theta[:, 1]
    batch_size = theta.shape[0]  

    N_German = 83000000
    # sample initial infected from Gamma distribution (2, 20)
    I = np.random.gamma(2, 20, size=batch_size) / N_German  #  prior from bayesflow examples

    # I = beta.rvs(1, 100, size=batch_size)  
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
        white_noise = np.random.normal(0, sigma, size=batch_size)  
        I_new_obs = (1 + white_noise) * I_new
        I_new_obs = np.clip(I_new_obs, 0.0, 1.0)
        I_new_obs_list.append(I_new_obs)

    return np.array(I_new_obs_list).T


def generate_dataset(theta_candidate, T, dt=1.0):
    """
    Helper function to generate normalized dataset.
    """
    X = generate_observation(theta_candidate, T, dt=dt)
    X = np.array(X)
    X = X.astype(np.float32)
    return X

# ============================================================================
# 3. Main Data Generation Loop
# ============================================================================
for iteration in range(100):
    # generate training dataset
    Theta = prior(batch_size)
    X = generate_dataset(Theta, T, dt=dt)
    X = X.reshape(batch_size, n, d_x)
    XS = X.reshape(-1, n * d_x)
    Theta = Theta.astype("float32")
    X = X.astype("float32")
    XS = XS.astype("float32")
    
    print(f"Generating dataset {iteration}...")
    print(f"  Theta.shape: {Theta.shape}")
    print(f"  X.shape: {X.shape}")


    # generate obs_xs
    true_ps = np.array([[0.41, 0.12]])
    obs_xs = generate_observation(true_ps, T, dt=dt)
    np.save(os.path.join(data_folder, f"obs_xs_{iteration}.npy"), obs_xs)  # (n, d_x)

    ## training dataset for nn and score matching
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


    np.save(os.path.join(data_folder, f"x_train_{iteration}.npy"), x_train)
    file_path = os.path.join(data_folder, f"x_train_bf_{iteration}.pkl")
    with open(file_path, "wb") as pickle_file:
        pickle.dump(x_train_bf, pickle_file)
