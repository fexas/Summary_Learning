import os
import numpy as np
import tensorflow as tf
from scipy.integrate import odeint
import random as rng
import pickle

N = 12800
n_points = 200  # n_points
n = n_points  # sample_size
d = 4  # dimension of parameter theta
d_x = 2  # dimenision of x
p = 9  # dimension of summary statistics
Q = 1  # number of draw from \exp{\frac{\Vert \theta_i - \theta_j \Vert^2}{w}} in first penalty
batch_size = 256
T_count = 20
x0 = 100  # initial number of prey
y0 = 50  # initial number of predator

true_ps = np.array([1, 0.01, 0.5, 0.01])

# data
data_folder = "data"
os.makedirs(data_folder, exist_ok=True)

# lotka_volterra_model
rng = np.random 
p_lower_list = np.array([0, 0, 0, 0]) 
p_higher_list = np.array([2, 0.1,  1, 0.1])

def _Prior(batch_size):
    theta = np.random.uniform(p_lower_list, p_higher_list, size=(batch_size, 4))
    return theta


def lotka_volterra_forward(params,n_obs,T_span,x0,y0):

    def lotka_volterra_equations(state, t, alpha, beta, gamma, delta):
        """
        Lotka-Volterra模型的微分方程
        参数说明:
        - alpha: 猎物的自然增长率 (prey growth rate) [0.6,1.4]
        - beta: 捕食率，表示捕食者对猎物的捕食效率 (predation rate) [0.005, 0.01]
        - gamma: 捕食者的自然死亡率 (predator death rate) [0.30, 0.70]
        - delta: 捕食者的转化率，表示捕食猎物转化为捕食者增长的效率 (predator efficiency)
        alpha (猎物增长率): Uniform(0.0, 2.0) [0.6, 1.5]
        beta (捕食率): Uniform(0.0, 0.1) [0.005, 0.01]
        gamma (捕食者死亡率): Uniform(0.0, 1.0) [0.30, 0.65]
        delta (捕食者转化率): Uniform(0.0, 0.1) [0.007,0.011]
        """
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
    # 参数解释: alpha(猎物增长率), beta(捕食率), gamma(捕食者死亡率), delta(捕食者转化率)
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

def simulate_lv_params(
    theta,
    n_points=500,
    x0=10,
    y0=5,
    T=15,
    to_tensor=True,
):
    """
    Simulates a batch of Ricker datasets given parameters.
    """

    theta = np.atleast_2d(theta)
    X = np.zeros((theta.shape[0], n_points, 2))

    for j in range(theta.shape[0]):
        X[j] = lotka_volterra_forward(theta[j], n_points, T, x0, y0)

    if to_tensor:
        return tf.convert_to_tensor(X, dtype=tf.float32)
    return X

def data_generation(iteration):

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
        
for i in range(100):
    data_generation(i)
    print(f"Generating dataset {i}...")
