# Consistent Estimation of Summary Statistic for Likelihood-free Bayesian Inference

This repository contains the code and implementation for the paper **"Consistent Estimation of Summary Statistic for Likelihood-free Bayesian Inference"**.

It includes the implementation of our proposed methods as well as comparison methods across three standard benchmarks:

1. Toy Example
2. SIR (Susceptible-Infectious-Recovered) Model
3. Lotka-Volterra (LV) Model

## Structure

The repository is organized by benchmark tasks. Each folder contains the data generation script and the implementation of various methods for that specific task.

### Benchmarks

- **`toy_example/`**: Contains code for the Toy Example benchmark.
- **`sir/`**: Contains code for the SIR model benchmark.
- **`lotka_voletrra/`**: Contains code for the Lotka-Volterra (LV) benchmark.

### Methods

Each benchmark folder includes implementations of the following methods:

- **SMMD** (`smmd.py`): Slice Maximum Mean Discrepancy  method.
- **MMD** (`mmd.py`): Maximum Mean Discrepancy based method.
- **BayesFlow** (`bf.py`): Implementation related to BayesFlow.
- **DNN-ABC** (`dnnabc.py`): DNN ABC.
- **W2ABC** (`w2abc.py`): Wasserstein ABC.

## Usage

Each folder follows a similar structure:

1. **Data Generation**: Use `data_generation.py` to generate the dataset for the specific benchmark.
2. **Run Methods**: Execute the respective python script (e.g., `smmd.py`, `bf.py`) to run the specific method on the benchmark.

### Notes

- **Toy Example**: The default setting in the toy example is `n = 50`.

## License

See the [LICENSE](LICENSE) file for details.
