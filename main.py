import numpy as np
import torch

from src.pinn import PINN
from src.plotter import (
    plot_forward_solution,
    plot_inverse_solution,
    plot_noisy_data,
    plot_omega0_history,
    plot_training_loss,
    print_summary,
)
from src.problem import make_problem
from src.trainer import ForwardTrainer, InverseTrainer

N_COLLOCATION = 300
N_DATA = 50
EPOCHS_FORWARD = 15000
EPOCHS_INVERSE = 20000
LR = 1e-3
NOISE_STD = 0.05
OMEGA0_INIT = 1.5
HIDDEN_DIMS = [64, 64, 64, 64]
SEED = 42


def main() -> None:
    torch.manual_seed(SEED)

    problem = make_problem()
    print(
        f"Variant 1: omega0={problem.omega0}, delta={problem.delta}, "
        f"x(0)={problem.x0}, x'(0)={problem.dx0}, T={problem.T}"
    )
    print(f"Damping type : {problem.damping_type}")
    print(f"Damped freq  : omega = {problem.omega:.6f} rad/s\n")

    print("=== Part 2: Forward PINN ===")
    forward_pinn = PINN(HIDDEN_DIMS)
    forward_trainer = ForwardTrainer(
        problem,
        forward_pinn,
        n_collocation=N_COLLOCATION,
        epochs=EPOCHS_FORWARD,
        lr=LR,
        lambda_ic=10.0,
        lambda_phys=1.0,
    )
    forward_result = forward_trainer.train()

    print(f"\n=== Part 4: Noisy data (N={N_DATA}, sigma={NOISE_STD}) ===")
    rng = np.random.default_rng(SEED)
    t_data = np.linspace(0.0, problem.T, N_DATA)
    x_exact_data = np.vectorize(problem.exact)(t_data)
    x_noisy = x_exact_data + rng.normal(0.0, NOISE_STD, N_DATA)

    print(f"\n=== Part 5: Inverse PINN (estimate omega0, known delta={problem.delta}) ===")
    inverse_pinn = PINN(HIDDEN_DIMS)
    inverse_trainer = InverseTrainer(
        problem,
        inverse_pinn,
        t_data=t_data,
        x_data=x_noisy,
        n_collocation=N_COLLOCATION,
        epochs=EPOCHS_INVERSE,
        lr=LR,
        omega0_init=OMEGA0_INIT,
        lambda_ic=1.0,
        lambda_phys=1.0,
        lambda_data=10.0,
    )
    inverse_result = inverse_trainer.train()

    print()
    print_summary(problem, forward_result.mae, inverse_result.omega0_estimated)

    plot_forward_solution(problem, forward_result)
    plot_training_loss(forward_result.losses, "Forward PINN", "forward_loss.png")
    plot_noisy_data(problem, t_data, x_noisy)
    plot_inverse_solution(problem, t_data, x_noisy, inverse_result)
    plot_omega0_history(inverse_result.omega0_history, problem.omega0)
    plot_training_loss(inverse_result.losses, "Inverse PINN", "inverse_loss.png")


if __name__ == "__main__":
    main()
