import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from src.problem import OscillatorProblem
from src.trainer import ForwardResult, InverseResult

STYLE = "seaborn-v0_8-whitegrid"
DPI = 120
FIG_WIDE = (12, 5)
FIG_TALL = (10, 4)


def plot_forward_solution(problem: OscillatorProblem, result: ForwardResult) -> None:
    """
    Compare PINN approximation with the exact solution for the forward problem.

    Args:
        problem: oscillator parameters
        result: ForwardResult from ForwardTrainer.train()
    """
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=FIG_WIDE, dpi=DPI)

    ax.plot(result.t_eval, result.x_exact, label=r"Exact $x(t)$", color="black", linewidth=2.5)
    ax.plot(
        result.t_eval,
        result.x_pinn,
        label=r"PINN $\hat{x}(t)$",
        color="#E63946",
        linestyle="--",
        linewidth=1.8,
    )
    ax.set_title(
        rf"Forward PINN vs exact: $\omega_0={problem.omega0}$, "
        rf"$\delta={problem.delta}$, $x(0)={problem.x0}$",
        fontsize=14,
    )
    ax.set_xlabel("$t$", fontsize=13)
    ax.set_ylabel("$x(t)$", fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("forward_solution.png", dpi=DPI)
    plt.show()


def plot_training_loss(losses: NDArray[np.float64], label: str, filename: str) -> None:
    """
    Plot training loss on a logarithmic scale.

    Args:
        losses: loss value at each epoch
        label: descriptive label for the plot title
        filename: output PNG filename
    """
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=FIG_TALL, dpi=DPI)

    ax.semilogy(losses, color="#2196F3", linewidth=1.5)
    ax.set_title(f"Training loss — {label}", fontsize=14)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Loss (log scale)", fontsize=13)
    plt.tight_layout()
    plt.savefig(filename, dpi=DPI)
    plt.show()


def plot_noisy_data(
    problem: OscillatorProblem,
    t_data: NDArray[np.float64],
    x_noisy: NDArray[np.float64],
) -> None:
    """
    Plot exact solution overlaid with noisy measurements.

    Args:
        problem: oscillator parameters
        t_data: measurement time points
        x_noisy: noisy displacement values
    """
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=FIG_WIDE, dpi=DPI)

    t_fine = np.linspace(0.0, problem.T, 500)
    ax.plot(
        t_fine,
        np.vectorize(problem.exact)(t_fine),
        label=r"Exact $x(t)$",
        color="black",
        linewidth=2.0,
    )
    ax.scatter(
        t_data,
        x_noisy,
        label=r"Noisy data $\mathcal{N}(0,\,0.05^2)$",
        color="#FF9800",
        s=22,
        zorder=5,
    )
    ax.set_title(r"Exact solution with Gaussian noise $\mathcal{N}(0,\,0.05^2)$", fontsize=14)
    ax.set_xlabel("$t$", fontsize=13)
    ax.set_ylabel("$x(t)$", fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("noisy_data.png", dpi=DPI)
    plt.show()


def plot_inverse_solution(
    problem: OscillatorProblem,
    t_data: NDArray[np.float64],
    x_noisy: NDArray[np.float64],
    result: InverseResult,
) -> None:
    """
    Plot inverse PINN reconstruction against exact solution and noisy data.

    Args:
        problem: true oscillator parameters
        t_data: measurement time points
        x_noisy: noisy displacement values
        result: InverseResult from InverseTrainer.train()
    """
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=FIG_WIDE, dpi=DPI)

    ax.plot(result.t_eval, result.x_exact, label=r"Exact $x(t)$", color="black", linewidth=2.5)
    ax.plot(
        result.t_eval,
        result.x_pinn,
        label=rf"PINN ($\hat{{\omega}}_0 = {result.omega0_estimated:.4f}$)",
        color="#E63946",
        linestyle="--",
        linewidth=1.8,
    )
    ax.scatter(t_data, x_noisy, color="#FF9800", s=22, zorder=5, label="Noisy data")
    ax.set_title(
        rf"Inverse PINN: true $\omega_0={problem.omega0}$, "
        rf"estimated $\hat{{\omega}}_0={result.omega0_estimated:.4f}$",
        fontsize=14,
    )
    ax.set_xlabel("$t$", fontsize=13)
    ax.set_ylabel("$x(t)$", fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("inverse_solution.png", dpi=DPI)
    plt.show()


def plot_omega0_history(omega0_history: NDArray[np.float64], omega0_true: float) -> None:
    """
    Show convergence of the estimated omega0 parameter over training epochs.

    Args:
        omega0_history: estimated omega0 at each epoch
        omega0_true: ground-truth value of omega0
    """
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=FIG_TALL, dpi=DPI)

    ax.plot(omega0_history, color="#2196F3", linewidth=1.5, label=r"$\hat{\omega}_0$")
    ax.axhline(
        omega0_true,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=rf"True $\omega_0 = {omega0_true}$",
    )
    ax.set_title(r"Convergence of estimated $\omega_0$", fontsize=14)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel(r"$\hat{\omega}_0$", fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("omega0_convergence.png", dpi=DPI)
    plt.show()


def print_summary(
    problem: OscillatorProblem,
    forward_mae: float,
    omega0_estimated: float,
) -> None:
    """
    Print a summary table of key results.

    Args:
        problem: oscillator parameters
        forward_mae: mean absolute error for the forward PINN
        omega0_estimated: estimated omega0 from the inverse PINN
    """
    sep = "=" * 52
    print(sep)
    print(f"{'Parameter':<25} {'True':>12} {'Estimated':>12}")
    print(sep)
    print(f"{'omega0':<25} {problem.omega0:>12.4f} {omega0_estimated:>12.4f}")
    print(f"{'delta (fixed)':<25} {problem.delta:>12.4f} {'—':>12}")
    print(f"{'|omega0 error|':<25} {'—':>12} {abs(omega0_estimated - problem.omega0):>12.4f}")
    print(sep)
    print(f"Forward PINN MAE: {forward_mae:.4e}")
    print(sep)
