"""Centered, absorbing-sphere first-passage kernels for isotropic diffusion.

The solver uses nm and microseconds.  For sphere radius b and diffusivity D,
u = D*t/b**2 is dimensionless time.  This module describes a particle that
starts at the CENTER of an otherwise empty sphere, with absorbing boundary.

Its survival probability is

    S(u) = 2 sum_{n=1}^infinity (-1)**(n+1) exp(-n*n*pi*pi*u).

At small u the complementary image expansion avoids cancellation:

    1-S(u) = 2/sqrt(pi*u) sum_{k=0}^infinity
             exp(-(k+1/2)**2/u).

The exit direction is uniform and independent of exit time.  To interrupt a
domain before its exit, sample the killed heat kernel conditional on survival.
Do NOT use an unconstrained Gaussian for that operation.  Previously sampled
future exit times must be discarded after a survival-only interruption.

The kernels are numerically truncated to roughly double precision, rather
than being approximate Brownian time stepping.  They apply only to isotropic,
force-free translation; approximating an anisotropic body this way is a
separate modeling choice made by the caller.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq


_PI2 = math.pi**2
_SERIES_TOL = 2.0e-16
_SWITCH_U = 0.08
_MAX_DRAWS = 100_000


def _finite_nonnegative(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative; got {value!r}")
    return result


def _finite_positive(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}")
    return result


def _small_time_cdf(u: float) -> float:
    # Factor out the k=0 term; subsequent relative terms are exp(-k(k+1)/u).
    # At u<=0.08 their first ratio is <=exp(-25), then decreases rapidly.
    log_leading = math.log(2.0) - 0.5 * math.log(math.pi * u) - 0.25 / u
    if log_leading < -745.0:
        return 0.0
    correction = 1.0
    for k in range(1, 100):
        term = math.exp(-k * (k + 1) / u)
        correction += term
        if term < _SERIES_TOL:
            break
    else:
        raise ArithmeticError("Small-time first-passage series failed to converge")
    return min(1.0, max(0.0, math.exp(log_leading) * correction))


def _large_time_survival(u: float) -> float:
    # Factoring the first eigenvalue also keeps extremely small tails accurate.
    correction = 1.0
    for n in range(2, 100):
        term = math.exp(-_PI2 * (n * n - 1) * u)
        correction += term if n % 2 else -term
        # Alternating, decreasing terms: next omitted term bounds the error.
        if term < _SERIES_TOL:
            break
    else:
        raise ArithmeticError("First-passage survival series failed to converge")
    return min(1.0, max(0.0, 2.0 * math.exp(-_PI2 * u) * correction))


def centered_exit_cdf(dimensionless_time: float) -> float:
    """P(T<=t) at u=D*t/b**2 for a centered absorbing sphere."""
    u = _finite_nonnegative(dimensionless_time, "dimensionless_time")
    if u == 0.0:
        return 0.0
    return _small_time_cdf(u) if u <= _SWITCH_U else 1.0 - _large_time_survival(u)


def centered_survival_probability(dimensionless_time: float) -> float:
    """P(T>t) at u=D*t/b**2; E[u_T]=1/6 and Var[u_T]=1/90."""
    u = _finite_nonnegative(dimensionless_time, "dimensionless_time")
    if u == 0.0:
        return 1.0
    return 1.0 - _small_time_cdf(u) if u <= _SWITCH_U else _large_time_survival(u)


def sample_exit_time(
    radius_nm: float, diffusion_nm2_per_us: float, rng: np.random.Generator
) -> float:
    """Draw first exit time in microseconds, starting at the sphere center.

    The inverse CDF is solved with a bracketed root.  For tail probability q,
    S(u)<=2 exp(-pi**2*u) gives a guaranteed upper bracket.  Using the CDF or
    survival representation according to q avoids subtracting a tiny tail.
    Root tolerance is about 1e-14 in u, plus relative double-precision error.
    """
    b = _finite_positive(radius_nm, "radius_nm")
    d = _finite_positive(diffusion_nm2_per_us, "diffusion_nm2_per_us")
    q = max(float(rng.random()), np.finfo(float).tiny)
    upper = (math.log(2.0) - math.log(q)) / _PI2
    if q > 0.5:
        target = 1.0 - q
        root_function = lambda u: centered_exit_cdf(u) - target
    else:
        root_function = lambda u: q - centered_survival_probability(u)
    # The analytical tail bound can evaluate a few ulps below q because
    # exp/log round independently. Widen only that failed upper bracket;
    # retain the same uniform draw, survival function and root tolerances.
    if q <= 0.5 and root_function(upper) < 0.0:
        for _ in range(32):
            upper = math.nextafter(upper, math.inf)
            if root_function(upper) >= 0.0:
                break
        else:
            raise ArithmeticError("First-passage upper bracket failed after 32 ulps")
    u = brentq(root_function, 0.0, upper, xtol=1.0e-14, rtol=8.0 * np.finfo(float).eps)
    result = u * (b * b / d)
    if not math.isfinite(result) or result <= 0.0:
        raise ArithmeticError("Nonfinite or nonpositive sampled first-passage time")
    return result


def _uniform_direction(rng: np.random.Generator) -> np.ndarray:
    for _ in range(100):
        direction = rng.normal(size=3)
        norm = float(np.linalg.norm(direction))
        if norm > 0.0 and math.isfinite(norm):
            return direction / norm
    raise ArithmeticError("Unable to sample a nonzero uniform direction")


def sample_exit_displacement(radius_nm: float, rng: np.random.Generator) -> np.ndarray:
    """Draw displacement on the absorbing sphere boundary, in nm."""
    return _finite_positive(radius_nm, "radius_nm") * _uniform_direction(rng)


def _killed_over_free_radial_ratio(x: float, u: float) -> float:
    """Exact killed/free heat-kernel ratio using stable paired image terms.

    For 0<x<1 the ratio is
      1 + sum_{k>=1} exp[-k(k-x)/u]
           * {1+exp(-2kx/u)+(2k/x)*expm1(-2kx/u)}.
    It lies in [0,1].  expm1 removes the removable cancellation near x=0.
    At small u the first omitted image has exponential suppression; terms
    k>=2 are bounded using exp[-k(k-1)/u]*(2+4k*k/u).
    """
    ratio = 1.0
    for k in range(1, 100):
        if x == 0.0:
            term = math.exp(-k * k / u) * (2.0 - 4.0 * k * k / u)
        else:
            z = 2.0 * k * x / u
            bracket = 1.0 + math.exp(-z) + (2.0 * k / x) * math.expm1(-z)
            term = math.exp(-k * (k - x) / u) * bracket
        ratio += term
        next_k = k + 1
        bound = math.exp(-next_k * (next_k - 1) / u) * (2.0 + 4.0 * next_k * next_k / u)
        if bound < _SERIES_TOL:
            break
    else:
        raise ArithmeticError("Conditional image series failed to converge")
    if not math.isfinite(ratio) or ratio < -1.0e-11 or ratio > 1.0 + 1.0e-11:
        raise ArithmeticError(f"Invalid killed/free heat-kernel ratio: {ratio}")
    return min(1.0, max(0.0, ratio))


def _sample_small_time_position(u: float, rng: np.random.Generator) -> np.ndarray:
    # Proposing the full free Gaussian and rejecting killed paths gives total
    # acceptance S(u), which is at least about 0.82 for u<=0.08.
    scale = math.sqrt(2.0 * u)
    for _ in range(_MAX_DRAWS):
        point = rng.normal(scale=scale, size=3)
        x = float(np.linalg.norm(point))
        if x >= 1.0:
            continue
        if float(rng.random()) < _killed_over_free_radial_ratio(x, u):
            return point
    raise ArithmeticError("Conditional small-time sampler exhausted rejection budget")


def _spectral_weights(u: float) -> tuple[list[tuple[int, float]], float]:
    weights = []
    bound = 1.0
    for n in range(2, 100):
        weight = math.exp(-_PI2 * (n * n - 1) * u)
        weights.append((n, weight))
        bound += n * n * weight
        next_n = n + 1
        next_term = next_n * next_n * math.exp(-_PI2 * (next_n * next_n - 1) * u)
        # At u>=0.08 each following term is <0.01 of its predecessor once
        # this stopping rule is reached; a factor 2 safely bounds the tail.
        if 2.0 * next_term < _SERIES_TOL:
            break
    else:
        raise ArithmeticError("Conditional spectral series failed to converge")
    return weights, bound + _SERIES_TOL


def _sample_large_time_position(u: float, rng: np.random.Generator) -> np.ndarray:
    # Radial killed density: 2*pi*x sum n*sin(n*pi*x)*exp(-n²*pi²*u).
    # Propose h(x)=pi*x*sin(pi*x).  Its correction factor is
    # A(x)=1+sum_{n>=2} n*U_{n-1}(cos(pi*x))*exp[-(n²-1)*pi²*u].
    # Since |U_{n-1}(cos(theta))|<=n, 1+sum n²*weight is an envelope.
    weights, bound = _spectral_weights(u)
    for _ in range(_MAX_DRAWS):
        # Proposal 2*x followed by sin(pi*x) rejection samples h exactly.
        x = math.sqrt(float(rng.random()))
        if x == 0.0 or float(rng.random()) >= math.sin(math.pi * x):
            continue
        cosine = math.cos(math.pi * x)
        previous, current = 1.0, 2.0 * cosine
        correction = 1.0
        for n, weight in weights:
            correction += n * current * weight
            previous, current = current, 2.0 * cosine * current - previous
        if not math.isfinite(correction) or correction < -1.0e-11 or correction > bound + 1.0e-11:
            raise ArithmeticError(f"Invalid conditional spectral correction: {correction}")
        if float(rng.random()) * bound < max(0.0, correction):
            return x * _uniform_direction(rng)
    raise ArithmeticError("Conditional large-time sampler exhausted rejection budget")


def sample_surviving_displacement(
    radius_nm: float,
    diffusion_nm2_per_us: float,
    elapsed_us: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw nm displacement conditional on no sphere exit up to elapsed_us.

    Every domain must have started at its center at its own creation time.
    This routine samples P(X_t in dx | T>t); it does not condition on a
    particular preselected future exit time.  Return points stay inside b.
    """
    b = _finite_positive(radius_nm, "radius_nm")
    d = _finite_positive(diffusion_nm2_per_us, "diffusion_nm2_per_us")
    elapsed = _finite_nonnegative(elapsed_us, "elapsed_us")
    if elapsed == 0.0:
        return np.zeros(3)
    u = d * elapsed / (b * b)
    if not math.isfinite(u):
        raise ValueError("Dimensionless elapsed time must be finite")
    if u == 0.0:
        # Products may underflow only for times far below floating-point
        # spatial resolution; this limit is the initial point mass.
        return np.zeros(3)
    point = _sample_small_time_position(u, rng) if u < _SWITCH_U else _sample_large_time_position(u, rng)
    result = b * point
    if not np.all(np.isfinite(result)) or float(np.linalg.norm(result)) >= b:
        raise ArithmeticError("Invalid conditional sphere displacement")
    return result
