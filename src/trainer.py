from dataclasses import dataclass

import numpy as np


@dataclass
class OscillatorProblem:
    """Damped harmonic oscillator: x'' + 2*delta*x' + omega0^2*x = 0."""

    omega0: float
    delta: float
    x0: float
    dx0: float
    T: float

    @property
    def omega(self) -> float:
        """
        Damped oscillation frequency.

        Returns:
            sqrt(omega0^2 - delta^2)
        """
        return float(np.sqrt(self.omega0**2 - self.delta**2))

    @property
    def damping_type(self) -> str:
        """
        Damping regime based on the relation between delta and omega0.

        Returns:
            'underdamped', 'critically damped', or 'overdamped'
        """
        if self.delta < self.omega0:
            return "underdamped"
        if np.isclose(self.delta, self.omega0):
            return "critically damped"
        return "overdamped"

    def exact(self, t: float) -> float:
        """
        Analytical solution for the underdamped case (delta < omega0).

        Args:
            t: time point
        Returns:
            displacement x(t)
        """
        w = self.omega
        a = self.x0
        b = (self.dx0 + self.delta * self.x0) / w
        return float(np.exp(-self.delta * t) * (a * np.cos(w * t) + b * np.sin(w * t)))


def make_problem() -> OscillatorProblem:
    """
    Variant 1: omega0=2.0, delta=0.3, x(0)=1.0, x'(0)=0, T=12.

    Returns:
        OscillatorProblem configured for variant 1.
    """
    return OscillatorProblem(omega0=2.0, delta=0.3, x0=1.0, dx0=0.0, T=12.0)
