"""Retrieval that uses the gradient of the forward model.

Nested sampling needs thousands of likelihood evaluations because it has no
gradient to follow, while the differentiable atmosphere does have one, so the
posterior is located with a quasi-Newton optimiser and then described by a
Laplace approximation around the maximum a posteriori point.

1. the posterior is maximised over an unconstrained vector ``u`` that is mapped
   onto the fitting parameters through their own priors, so the bounds and
   priors from the input file are respected exactly;
2. the Hessian of the negative log posterior at the optimum gives a Gaussian
   covariance that is then transformed back to parameter space, from which
   posterior samples, medians and error bars follow.

What changes with JAX is how the arithmetic is scheduled. Nothing is executed
eagerly: the objective and its gradient are traced once, the whole optimiser
loop is compiled into a single program, and the Hessian is taken with
forward-over-reverse mode, which costs one reverse pass per parameter instead of
the reverse pass over a reverse pass that differentiating a gradient would cost.
A fit is therefore a handful of XLA programs with no python callback between
them.

What happens after the mode is chosen depends on the ``sampler`` option:
``laplace`` draws from the Gaussian, ``nuts`` runs an exact Hamiltonian chain,
and ``smc`` tempers a particle population and returns the evidence alongside
the posterior.

The quasi-Newton step itself is :func:`optax.lbfgs`, an L-BFGS with a
strong-Wolfe zoom line search, which is the same algorithm the torch
implementation used. It is used rather than :func:`jax.scipy.optimize.minimize`
because the latter aborts the whole optimisation when a line search fails to
satisfy the Wolfe conditions, and a retrieval objective that spans many orders
of magnitude between its parameters fails those conditions easily; optax keeps
the best step it found and carries on.
"""

import os
import time
import typing as t

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import optax

from taurex import OutputSize
from taurex.core.priors import Gaussian
from taurex.core.priors import Prior
from taurex.core.priors import Uniform
from taurex.model import ForwardModel
from taurex.optimizer.optimizer import AUTO_LOG_DECADES
from taurex.optimizer.optimizer import Optimizer
from taurex.spectrum import BaseSpectrum
from taurex.util import quantile_corner

from .model import Atmosphere


Array = jax.Array

_OPTIMIZER_REVISION = "2026-12 population metric + random-walk refresh"
"""Marker printed at the start of a fit, so a stale cluster install is visible."""

_NON_FINITE_OBJECTIVE = 1e10
"""Finite penalty used where the model cannot be evaluated.

A ``nan`` in the chi-squared makes the L-BFGS line search take a ``nan`` step
and the next parameters explode; a large finite value is rejected by the line
search instead. The penalty is far above any real retrieval objective, so it
never competes with a valid point.
"""

_GRADIENT_CLIP = 1e4
"""Largest component of a mode-search gradient.

The unconstrained objective is well scaled (gradients of order one to a
hundred); a much larger value means the transform or the model has hit a
non-finite region. Clipping it keeps a single bad evaluation from throwing the
optimiser across the prior.
"""

_FIT_PLATEAU_STEPS = 10
"""Consecutive non-improving steps after which a mode fit is stopped.

A retrieval objective plateaus above any useful gradient tolerance, and the
L-BFGS line search then keeps taking tiny or zero steps without the gradient
falling. Ten steps in a row with a relative improvement below
:data:`_FIT_PLATEAU_REL_TOL` is a plateau, and stopping there saves the
remaining iterations.
"""

_FIT_PLATEAU_REL_TOL = 1e-6
"""Relative objective improvement that counts as progress in a mode fit."""

_SCOUT_GRADIENT_CAP = 1e4
"""Largest starting gradient a prior-scout point may have.

A prior draw can score well and still sit on a cloud-deck or chemistry edge,
where the objective has a kink rather than a slope and the L-BFGS line search
thrashes. On the 50k fit the kink-dominated candidates had a median gradient of
``1.8e5`` while the smooth basin is of order one, so ``1e4`` separates them even
for a draw far from the basin. The first screen looked only at the top 32 by
score and found zero smooth points; the smooth basin sits below the kink band,
so the screen now covers the whole scout.
"""

_ADAM_POLISH_STARTS = 4
"""Stalled starts the serial Adam polish is allowed to touch.

The polish runs on the fitting rank after the distributed fit, while every
other rank waits for the broadcast, so its cost must not grow with the start
count. Only the best-scoring stalled starts can win the best-start selection
or seed a useful SMC mode.
"""

_ADAM_POLISH_STEPS = 60
"""Adam steps in that polish.

A stalled L-BFGS point sits on a kink or a plateau; Adam only has to move it
off. Sixty steps is enough for that and bounds the serial tail at
``4 x 60`` model gradients. The old code ran the full iteration budget on
every stalled start, which with sixteen starts is what kept the 4 Dec run in
the fit for more than twenty minutes.
"""

_PROFILE_BATCH_BYTES = 8 * 1024 * 1024
"""Working set the batched profile evaluation is allowed to use."""

_PROFILE_ARRAYS_PER_DRAW = 5
"""Roughly how many ``(nlayers, nwn)`` arrays one forward pass keeps live."""

_SMC_BATCH_BYTES = 8 * 1024 * 1024 * 1024
"""Working set one batched SMC particle update is allowed to use per rank.

The 50k retrieval measured 270 MB per particle in flight and 11.7 GB resident
per rank at a batch of 8, on a node whose peak use was 72 of 264 GB and whose
load1 peaked at ~70 of 128 cores. The batch, not the memory, was the small
knob, so the budget is doubled.
"""

_SMC_ARRAYS_PER_PARTICLE = 12
"""Roughly how many ``(nlayers, nwn)`` arrays one particle keeps live."""

_SMC_MAX_VMAP_PARTICLES = 4
"""Shard size below which particles are moved one at a time.

``vmap`` keeps one model working set live per particle at once, and the HMC
leapfrogs then run with that whole batch allocated. On a shard of a few
particles the vmap buys little - XLA runs the batch on one core either way -
while the multiplier is what decides how many ranks fit on a node.
"""

_SMC_PROPOSAL_DOF = 4.0
"""Degrees of freedom of the Student-t proposal built from the mode."""

_SMC_PRIOR_MIX = 0.1
"""Prior share of the SMC proposal, which bounds the importance weights."""

_SMC_BROAD_MIX = 0.25
"""Share of the non-prior proposal mass given to a prior-scale Student-t.

The mode covariance is a local, often strongly anisotropic Gaussian. When the
posterior is a broad or curved ridge, even a correctly centred Gaussian can be
too narrow by orders of magnitude in some direction, and multiplying the whole
covariance (the scale search) cannot fix a single direction. A defensive
t-Student at the prior scale around the best mode keeps those particles' weights
finite, at the price of a small loss of efficiency where the local Gaussian was
already right.
"""

_SMC_SCOUT_COMPONENTS = 12
"""Broad proposal components built from the best prior-scout draws.

The fitted modes describe one basin each. On the 50k fit the posterior is
bimodal in the radius and the two solutions lie several local standard
deviations apart, so a mixture of local Gaussians still had an importance ESS
of one particle. The scout draws already cover the posterior region itself,
so they supply components whose support is that region.
"""

_SMC_SCOUT_MIX = 0.5
"""Share of the non-prior proposal mass given to those scout components."""

_SMC_MODE_WEIGHT_FLOOR = 0.25
"""Smallest mixture weight of a distinct mode, as a fraction of an equal share.

A multi-start fit scores a mode it did not converge on below the basin's true
height, which can starve a genuine second basin of particles. The floor only
changes the proposal, and SMC reweights against the true target, so coverage of
every basin is worth a little importance-sampling variance.
"""

_SMC_TARGET_ACCEPT = 0.8
"""HMC acceptance rate the step size of the SMC inner kernel aims for."""

_SMC_STEP_GAIN = 1.0
"""Multiplicative gain of the SMC step-size controller, per stage."""

_SMC_MIN_STEP = 1e-4
"""Smallest SMC HMC step size, in metric-whitened units."""

_SMC_MAX_STEP = 1.0
"""Largest SMC HMC step size, in metric-whitened units.

With the metric equal to the target covariance, the whitened target has unit
scale, so the four-leapfrog trajectory the SMC kernel uses is already unstable
above a step of about one. A controller that leaves this range is reacting to a
wrong metric, not to a hard posterior, so the bounds keep that reaction from
turning into a frozen population.
"""

_SMC_MAX_KHAT = 0.7
"""Largest weight tail index whose importance estimate is trusted.

A generalised Pareto fit to the largest importance weights gives the tail
index ``k``. ``k >= 0.7`` means the estimate is dominated by a handful of
draws (Vehtari et al. 2024), so the shortcut is refused and the particles are
tempered instead.
"""

_SMC_ADAM_STEP = 0.05
"""Adam step of the mode fit when ``smc_fit = adam``.

The fit runs in unconstrained space, where the prior is a standard normal, so
a coordinate step of a few hundredths crosses the prior in the sixty steps an
SMC fit is allowed.
"""


def _tempered_log_weights(
    beta: float, log_like: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``beta * log L`` with the ``0 * -inf = 0`` convention.

    A particle whose model cannot be evaluated has ``log L = -inf``. At
    ``beta = 0`` its tempered likelihood is exactly one, not ``0 * -inf`` (which
    is ``nan``); at ``beta > 0`` it must stay ``-inf`` so it gets zero weight.
    ``np.nan_to_num`` is the wrong tool here: it replaces ``-inf`` with
    ``-1.8e308``, which overflows again when the ESS doubles the log weights and
    is what made the ESS solver pick an increment that collapsed the stage.
    """
    scaled = np.asarray(log_like, dtype=float)
    if beta == 0.0:
        return np.zeros_like(scaled)
    scaled = beta * scaled
    return np.where(np.isnan(scaled), -np.inf, scaled)


def _effective_sample_size(log_weights: npt.NDArray[np.float64]) -> float:
    """Kish effective sample size of unnormalised log weights.

    The quantity is shift invariant, so it can be applied to unnormalised
    weights. It returns the count itself, not its logarithm.
    """
    from scipy import special as scipy_special

    values = np.asarray(log_weights, dtype=float)
    return float(
        np.exp(
            2.0 * scipy_special.logsumexp(values)
            - scipy_special.logsumexp(2.0 * values)
        )
    )


def _tempering_increment(
    log_like: npt.NDArray[np.float64],
    target_fraction: float,
    max_delta: float,
) -> float:
    """Largest increment that leaves ``target_fraction`` of the particles effective.

    The returned increment is the one whose tempered weights
    ``exp(delta * log_like)`` have an effective sample size of
    ``target_fraction * N``. The comparison is done in logarithms: the ESS is a
    *count* and must be compared with ``target_fraction * N`` (or its log with
    ``log(target_fraction * N)``), not with ``log(target_fraction * N)``
    directly. Comparing a count with a logarithm makes the solver target an ESS
    of ``log(N)`` particles, which collapses every stage to a handful of
    particles and freezes the population.

    Parameters
    ----------
    log_like:
        Log likelihood of the particles the increment will reweight

    target_fraction:
        Fraction of the particles that must stay effective, in ``(0, 1)``

    max_delta:
        Largest increment allowed, normally the remaining tempering range

    Returns
    -------
    float
        The largest increment whose tempered ESS is still at the target
    """
    fraction = float(target_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError(
            f"target_fraction must lie in (0, 1), not {target_fraction!r}"
        )
    values = np.asarray(log_like, dtype=float)
    target_log = np.log(fraction * values.size)

    def objective(delta: float) -> float:
        ess = _effective_sample_size(_tempered_log_weights(delta, values))
        if not np.isfinite(ess):
            # Every particle has zero density at this increment; treat it as the
            # worst possible sample so the bisection moves towards zero.
            ess = 1.0
        return np.log(max(ess, 1.0)) - target_log

    limit = float(max_delta)
    if objective(limit) >= 0.0:
        return limit
    if objective(0.0) <= 0.0:
        return 0.0
    low, high = 0.0, limit
    for _ in range(60):
        middle = 0.5 * (low + high)
        if objective(middle) > 0.0:
            low = middle
        else:
            high = middle
    return low


def _smc_step_update(
    step_size: float,
    accepted: float,
    target: float = _SMC_TARGET_ACCEPT,
) -> float:
    """Update the SMC HMC step size after one tempering stage.

    Stan's dual averaging (``mu - sqrt(t)/gamma * h_bar``) needs hundreds of
    iterations on one fixed target. A tempering ladder has a handful of stages
    and the target changes at every one, so the same controller overshoots: on
    the 11-parameter WFC3 run a first stage with acceptance 0.87 multiplied the
    step from 0.5 to 5.64, the next stage rejected every particle, and four
    stages later the step was 1.3e-3. At that size each particle moves about
    0.005 of a posterior standard deviation per stage, so the population is no
    longer rejuvenated and the posterior is just the resampled proposal.

    A bounded multiplicative update has the same fixed point without the
    transient. The bounds (``_SMC_MIN_STEP``, ``_SMC_MAX_STEP``) are in
    whitened units, where a target covariance metric makes the posterior unit
    scale: a step outside them means the metric is wrong, not the posterior
    hard.

    Parameters
    ----------
    step_size:
        Step size the finished stage used

    accepted:
        Mean HMC acceptance rate of that stage

    target:
        Acceptance rate to aim for

    Returns
    -------
    float
        Step size for the next stage
    """
    updated = float(step_size) * np.exp(
        _SMC_STEP_GAIN * (float(accepted) - float(target))
    )
    if not np.isfinite(updated):
        # A non-finite acceptance is a broken stage, not a reason to lose the
        # step size the ladder has built so far.
        return float(np.clip(step_size, _SMC_MIN_STEP, _SMC_MAX_STEP))
    return float(np.clip(updated, _SMC_MIN_STEP, _SMC_MAX_STEP))


def _is_positive_definite(matrix: npt.NDArray[np.float64]) -> bool:
    """Whether a finite symmetric matrix has a strictly positive spectrum."""
    values = np.asarray(matrix, dtype=float)
    if not np.all(np.isfinite(values)):
        return False
    try:
        eigenvalues = np.linalg.eigvalsh(0.5 * (values + values.T))
    except np.linalg.LinAlgError:
        return False
    return bool(eigenvalues.size and eigenvalues[0] > 0.0)


def _annealed_metric(
    beta: float,
    posterior_covariance: npt.NDArray[np.float64],
    prior_precision: t.Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]:
    """HMC metric for the tempered target at ``beta``.

    The tempered target is ``p(u) L(u)^beta``. To first order its precision at
    the mode is ``P_prior + beta P_like``, which is the same linear
    interpolation of precision as ``(1-beta) P_prior + beta P_posterior``
    because ``P_posterior = P_prior + P_like``. That is what this builds.

    Why it matters on this retrieval: the radius is constrained by the transit
    depth with a curvature about ``1e6`` in ``u``, three orders of magnitude
    above the prior's. A particle population drawn from the prior cannot
    resolve that curvature, so the empirical particle covariance has no stiff
    direction at all. At the first non-zero tempering step the target is
    already stiff there, the HMC step has to collapse to stay stable, and the
    population stops being rejuvenated. Interpolating the precision keeps the
    likelihood curvature in the metric from the first stage on.

    Parameters
    ----------
    beta:
        Tempering parameter in ``[0, 1]``

    posterior_covariance:
        Laplace covariance at the mode, in ``u``

    prior_precision:
        Precision of the unconstrained prior, by default ``3/pi^2`` times the
        identity. The u-space prior is the standard logistic whatever the
        parameter prior is (the cube-to-parameter map is a probability integral
        transform), and ``3/pi^2`` is also the floor the covariance clipping
        uses, so the two agree in the directions the data do not constrain.

    Returns
    -------
    :obj:`numpy.ndarray`
        Positive definite metric (inverse mass matrix) for that ``beta``
    """
    posterior = np.asarray(posterior_covariance, dtype=float)
    posterior = 0.5 * (posterior + posterior.T)
    dimension = posterior.shape[0]
    if prior_precision is None:
        prior_precision = (3.0 / np.pi**2) * np.eye(dimension)
    prior_precision = np.asarray(prior_precision, dtype=float)
    beta = float(np.clip(beta, 0.0, 1.0))
    if not _is_positive_definite(posterior):
        return np.linalg.inv(prior_precision)
    posterior_precision = np.linalg.inv(posterior)
    precision = (1.0 - beta) * prior_precision + beta * posterior_precision
    precision = 0.5 * (precision + precision.T)
    # A tiny ridge only guards the inversion; it is far below any physical
    # scale (the stiffest direction has a precision of order 1e6).
    ridge = 1e-12 * max(float(np.max(np.diag(precision))), 1.0)
    precision = precision + ridge * np.eye(dimension)
    metric = np.linalg.inv(precision)
    metric = 0.5 * (metric + metric.T)
    if not _is_positive_definite(metric):
        return posterior if beta >= 0.5 else np.linalg.inv(prior_precision)
    return metric


def _blend_metric_precision(
    first: npt.NDArray[np.float64],
    second: npt.NDArray[np.float64],
    weight_second: float = 0.5,
) -> npt.NDArray[np.float64]:
    """Blend two HMC metrics in precision space, not in covariance space.

    The particle covariance is a useful correction in the soft directions, but
    it cannot see a stiff direction the population has not resolved. Blending
    covariances lets that missing precision dominate (a wide covariance added
    to a narrow one is still wide); blending precisions keeps the stiff term
    and only averages the curvature each estimate actually measures.

    Parameters
    ----------
    first:
        Metric to keep most of

    second:
        Metric to mix in

    weight_second:
        Share of ``second``'s precision in the blend

    Returns
    -------
    :obj:`numpy.ndarray`
        Positive definite blend
    """
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    if not _is_positive_definite(left):
        return right
    if not _is_positive_definite(right):
        return left
    weight = float(np.clip(weight_second, 0.0, 1.0))
    precision = (1.0 - weight) * np.linalg.inv(left) + weight * np.linalg.inv(
        right
    )
    precision = 0.5 * (precision + precision.T)
    metric = np.linalg.inv(precision)
    metric = 0.5 * (metric + metric.T)
    return metric if _is_positive_definite(metric) else left


def _merge_start_shards(
    shards: t.Sequence[t.Tuple], dimension: int
) -> t.Tuple[t.Any, t.Any, t.Any, t.Any, t.Any, t.Any]:
    """Combine the per-rank multi-start fit shards into global arrays.

    Each shard is ``(indices, maps, states, gradient_norms, steps, trials,
    scores)`` for the starts that rank fitted, in increasing index order; an
    inactive rank sends an empty shard. The arrays are concatenated in rank
    order, and every rank builds the same result, which is what lets the SMC
    root rank own the mixture and every NUTS rank its covariance without
    another broadcast. The start order downstream is irrelevant (the mixture
    sorts by score and the best start is chosen by ``argmin``), so the shards
    are not re-indexed.

    Parameters
    ----------
    shards:
        One tuple per rank, as produced by the fit

    dimension:
        Number of fitted parameters, used to validate the maps

    Returns
    -------
    :obj:`tuple`
        ``maps, states, gradient_norms, steps, trials, scores`` for every start

    """
    used = [shard for shard in shards if np.asarray(shard[0]).size > 0]
    if not used:
        raise RuntimeError(
            "the multi-start fit produced no starts on any rank"
        )
    maps = np.concatenate(
        [np.asarray(shard[1], dtype=float) for shard in used], axis=0
    )
    if maps.shape[1] != dimension:
        raise ValueError(
            f"merged start maps have {maps.shape[1]} columns, expected "
            f"{dimension}"
        )
    gradient_norms = np.concatenate(
        [np.asarray(shard[3], dtype=float) for shard in used]
    )
    steps = np.concatenate(
        [np.asarray(shard[4], dtype=np.int64) for shard in used]
    )
    trials = np.concatenate(
        [np.asarray(shard[5], dtype=np.int64) for shard in used]
    )
    scores = np.concatenate(
        [np.asarray(shard[6], dtype=float) for shard in used]
    )
    if used[0][2] is None:
        states = None
    else:
        states = jax.tree.map(
            lambda *leaves: jnp.concatenate(
                [jnp.asarray(leaf) for leaf in leaves], axis=0
            ),
            *[shard[2] for shard in used],
        )
    return maps, states, gradient_norms, steps, trials, scores


_NUTS_MAX_RHAT = 1.01
"""Strict upper limit for the rank-normalised split R-hat."""

_NUTS_MIN_ESS = 400.0
"""Minimum bulk effective sample size accepted for a NUTS run."""

_NUTS_MIN_CHAINS = 4
"""Fewest chains a split-chain diagnostic is meaningful with."""

_NUTS_INIT_SCALE = 0.5
"""Spread of the non-mode NUTS starts, in whitened units."""

_NUTS_CHUNK_DRAWS = 32
"""Draws per NUTS chunk when the run is long enough to be split.

One compiled NUTS call prints nothing until it ends, so a job that spends two
hours in it is indistinguishable from one that hung. Splitting the draws into
equal chunks costs nothing (the compiled program is the same length, so it is
built once) and lets the run report draws, leapfrogs, divergences and elapsed
time as it goes, and stop as soon as the pooled diagnostics pass.
"""

_NUTS_AUTO_CHUNK_MIN = 96
"""Shortest chain that is split into chunks automatically.

Below this the whole chain is a single call: the per-chunk collective and
diagnostics would be a measurable share of a run that is already brief, and
the unit tests and small fits want exactly the requested number of draws.
"""
"""Spread of the per-chain NUTS starting points in the whitened space.

Multi-chain warm-up starts every chain at its own point, so the chains are not
identical at draw zero and the split-chain diagnostics measure something. The
scale is in units of the Laplace whitening, where the posterior is roughly a
standard normal, so half a standard deviation is a small, safe jitter.
"""

_NUMPYRO_MISSING = "\n".join(
    [
        "!" * 78,
        "NUTS requires numpyro, and numpyro is not installed.",
        "",
        "Install it, then resubmit:",
        "    pip install numpyro",
        "or install the plugin with its extra:",
        "    pip install .[differentiable]",
        "",
        "There is no blackjax fallback: numpyro is the required sampler.",
        "Use sampler = laplace or sampler = smc if this install cannot",
        "have numpyro.",
        "!" * 78,
    ]
)
"""Unmissable message when the required NumPyro install is missing."""


def _numpyro_modules() -> t.Tuple[t.Any, t.Any, t.Any, t.Any, t.Any]:
    """Return the NumPyro pieces the NUTS sampler needs.

    numpyro is a required dependency of the ``nuts`` sampler. The import is
    inside the call so that ``laplace`` and ``smc`` still work on an install
    where the sampler library was stripped, but there is no silent fallback to
    another NUTS implementation: a missing numpyro is an error with a message
    that a cluster log cannot hide.
    """
    try:
        import numpyro
        import numpyro.distributions as dist
        from numpyro.distributions import constraints
        from numpyro.infer import MCMC, NUTS
    except ImportError as error:
        raise ImportError(_NUMPYRO_MISSING) from error
    return numpyro, dist, constraints, MCMC, NUTS


def _numpyro_model(
    objective: t.Callable[[Array], Array],
    centre: Array,
    factor: Array,
) -> t.Callable[[], None]:
    """NumPyro model for the whitened target ``u = centre + factor @ v``.

    The improper uniform in ``v`` plus ``numpyro.factor`` of the existing log
    density samples exactly the optimiser's objective: no prior is applied
    twice, and the transform to parameters is the caller's.
    """
    numpyro, dist, constraints, _, _ = _numpyro_modules()
    dimension = int(np.asarray(centre).shape[0])

    def model() -> None:
        v = numpyro.sample(
            "v",
            dist.ImproperUniform(
                constraints.real_vector, (), (dimension,)
            ),
        )
        numpyro.factor("log_density", -objective(centre + factor @ v))

    return model


def _rank_normalise(chains: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Rank-normal transform pooled over every chain (Vehtari et al. 2021).

    The ranks are taken across *all* draws, not within one chain: ranking each
    chain separately maps a shifted chain onto the same standard normal and
    would hide the very difference the diagnostic is meant to find.
    """
    from scipy.stats import norm

    values = np.asarray(chains, dtype=float)
    shape = values.shape
    flat = values.reshape(-1)
    order = np.argsort(np.argsort(flat))
    transformed = norm.ppf((order + 0.375) / (flat.size + 0.25))
    return transformed.reshape(shape)


def _split_chains(chains: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Split every chain in half, doubling the chain count."""
    values = np.asarray(chains, dtype=float)
    half = values.shape[-1] // 2
    return np.concatenate([values[:, :half], values[:, half : 2 * half]], axis=0)


def _rhat_from_chains(chains: npt.NDArray[np.float64]) -> float:
    """Classic between/within chain R-hat of already split chains."""
    _, draws = chains.shape
    means = chains.mean(axis=1)
    within = chains.var(axis=1, ddof=1).mean()
    if not np.isfinite(within) or within <= 0.0:
        return float("inf")
    between = draws * means.var(ddof=1)
    variance = (draws - 1.0) / draws * within + between / draws
    return float(np.sqrt(variance / within))


def _rank_rhat(chains: npt.NDArray[np.float64]) -> float:
    """Worst of rank-normalised and folded rank-normalised split R-hat."""
    values = np.asarray(chains, dtype=float)
    if values.shape[0] < 2 or values.shape[1] < 4:
        return float("nan")
    split = _split_chains(values)
    positive = _rhat_from_chains(_rank_normalise(split))
    folded = _rhat_from_chains(
        _rank_normalise(np.abs(split - np.median(values)))
    )
    return max(positive, folded)


def _ess_autocorr(chains: npt.NDArray[np.float64]) -> float:
    """Effective sample size from the initial positive sequence.

    The estimator is the Stan/ArviZ one: the autocorrelation is measured
    against the between-plus-within variance, and Geyer's initial positive
    sequence truncates the sum so that a noisy tail cannot inflate it.
    """
    chains = np.asarray(chains, dtype=float)
    n_chains, draws = chains.shape
    means = chains.mean(axis=1)
    within = chains.var(axis=1, ddof=1).mean()
    if not np.isfinite(within) or within <= 0.0:
        return 0.0
    variance = (draws - 1.0) / draws * within + means.var(ddof=1)
    if not np.isfinite(variance) or variance <= 0.0:
        return 0.0
    autocovariance = np.empty(draws)
    for lag in range(draws):
        products = (
            (chains[:, : draws - lag] - means[:, None])
            * (chains[:, lag:] - means[:, None])
        ).sum(axis=1)
        autocovariance[lag] = products.sum() / (n_chains * draws)
    rho = 1.0 - (within - autocovariance) / variance
    rho[0] = 1.0
    pairs = []
    for lag in range(0, draws - 1, 2):
        total = rho[lag] + rho[lag + 1]
        if total < 0.0:
            break
        pairs.append(total)
    tau = -1.0 + 2.0 * float(np.sum(pairs))
    tau = max(tau, 1.0 / np.log10(n_chains * draws))
    return float(n_chains * draws / tau)


def _bulk_ess(chains: npt.NDArray[np.float64]) -> float:
    """Rank-normalised split-chain bulk effective sample size."""
    values = np.asarray(chains, dtype=float)
    if values.shape[0] < 2 or values.shape[1] < 4:
        return float("nan")
    return _ess_autocorr(_rank_normalise(_split_chains(values)))


def _tail_ess(chains: npt.NDArray[np.float64]) -> float:
    """Smallest effective sample size of the 5% and 95% tail indicators."""
    values = np.asarray(chains, dtype=float)
    if values.shape[0] < 2 or values.shape[1] < 4:
        return float("nan")
    flat = values.reshape(-1)
    estimates = []
    for quantile in (0.05, 0.95):
        threshold = float(np.quantile(flat, quantile))
        indicator = (values <= threshold).astype(float)
        estimates.append(_ess_autocorr(indicator))
    finite = [value for value in estimates if np.isfinite(value)]
    return float(min(finite)) if finite else float("nan")


def _finite_extreme(values: t.List[float], largest: bool) -> float:
    """Max or min over the finite entries, ``nan`` when there are none."""
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return float("nan")
    return float(max(finite) if largest else min(finite))


def _nuts_diagnostics(
    chains: npt.NDArray[np.float64],
    names: t.Sequence[str],
    divergences: int,
) -> t.Dict[str, t.Any]:
    """Rank-normalised split R-hat, bulk/tail ESS and divergence count.

    ``chains`` is ``(num_chains, num_draws, num_parameters)`` in parameter
    space. The thresholds are the ones exojax's NUTS benchmark uses:
    ``R-hat < 1.01``, bulk ESS at least 400, at least four chains and no
    divergent transitions.
    """
    values = np.asarray(chains, dtype=float)
    n_chains, n_draws, n_parameters = values.shape
    per_parameter: t.Dict[str, t.Dict[str, float]] = {}
    for index in range(n_parameters):
        parameter = values[:, :, index]
        per_parameter[str(names[index])] = {
            "rhat": _rank_rhat(parameter),
            "ess_bulk": _bulk_ess(parameter),
            "ess_tail": _tail_ess(parameter),
        }
    rhats = [record["rhat"] for record in per_parameter.values()]
    bulks = [record["ess_bulk"] for record in per_parameter.values()]
    tails = [record["ess_tail"] for record in per_parameter.values()]
    max_rhat = _finite_extreme(rhats, largest=True)
    min_bulk = _finite_extreme(bulks, largest=False)
    min_tail = _finite_extreme(tails, largest=False)
    failing = [
        name
        for name, record in per_parameter.items()
        if not (np.isfinite(record["rhat"]) and record["rhat"] < _NUTS_MAX_RHAT)
        or not (
            np.isfinite(record["ess_bulk"])
            and record["ess_bulk"] >= _NUTS_MIN_ESS
        )
    ]
    passed = (
        n_chains >= _NUTS_MIN_CHAINS
        and np.isfinite(max_rhat)
        and max_rhat < _NUTS_MAX_RHAT
        and np.isfinite(min_bulk)
        and min_bulk >= _NUTS_MIN_ESS
        and int(divergences) == 0
        and not failing
    )
    return {
        "max_rhat": max_rhat,
        "min_ess_bulk": min_bulk,
        "min_ess_tail": min_tail,
        "divergences": int(divergences),
        "num_chains": int(n_chains),
        "num_draws": int(n_draws),
        "passed": bool(passed),
        "failing_parameters": failing,
        "per_parameter": per_parameter,
    }


def _as_bool(value: t.Any) -> bool:
    """Read an option the input file hands over as text.

    The config reader returns every value as a string, and ``bool("False")``
    is ``True``, so a switch set to off in an input file would silently be on.
    Only the spellings below are accepted; anything else raises rather than
    guessing which way the user meant.
    """
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1", "on"):
            return True
        if lowered in ("false", "no", "0", "off"):
            return False
        raise ValueError(f"Cannot read {value!r} as a boolean")
    return bool(value)


def _pareto_khat(log_weights: npt.NDArray[np.float64]) -> float:
    """Tail index of the importance weights.

    The weights of a proposal are reliable only while their largest values do
    not carry the estimate. Following Pareto-smoothed importance sampling
    (Vehtari, Simpson, Gelman, Yao and Gabry 2024), a generalised Pareto
    distribution is fitted to the ``min(N/5, 3 sqrt(N))`` largest weights: a
    shape ``k < 0.5`` has a finite variance, ``0.5 <= k < 0.7`` is usable with
    a large Monte Carlo error, and ``k >= 0.7`` means a few particles decide
    the answer. The fit is a diagnostic, not a correction: the caller refuses
    the importance estimate above the limit and tempers instead.

    Parameters
    ----------
    log_weights:
        Unnormalised log weights, one per particle

    Returns
    -------
    float
        The fitted shape parameter, or ``inf`` when the sample is too small or
        the fit is not finite
    """
    from scipy.stats import genpareto

    values = np.asarray(log_weights, dtype=float)
    finite = values[np.isfinite(values)]
    count = finite.size
    cut = min(count // 5, int(3.0 * np.sqrt(count)))
    if cut < 5:
        return float("inf")
    tail = np.sort(finite)[-cut:]
    # The generalised Pareto is fitted to the ratios, not to their logarithms:
    # a Pareto tail of index k in the weights is an exponential tail in the
    # log weights, whose fitted shape would be zero whatever the weights do.
    # The threshold is the smallest ratio of the tail, so the excesses start
    # at zero and ``floc = 0`` is exact. A spread of more than e^50 between
    # the smallest and largest tail weight is already past any usable index,
    # and exponentiating it would overflow.
    if float(tail[-1] - tail[0]) > 50.0:
        return float("inf")
    excess = np.exp(tail - tail[0]) - 1.0
    if not np.all(np.isfinite(excess)) or excess[-1] <= 0.0:
        return 0.0
    shape, _, scale = genpareto.fit(excess, floc=0.0)
    if not np.isfinite(shape) or not np.isfinite(scale) or scale <= 0.0:
        return float("inf")
    return float(shape)


def _sanitise_log_likelihood(
    log_like: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
    transform_of: t.Callable[[Array], Array],
    where: str,
    warning: t.Optional[t.Callable[..., None]] = None,
) -> npt.NDArray[np.float64]:
    """Report non-finite log likelihoods and give them zero weight.

    A ``nan`` or ``inf`` log likelihood describes a point of zero density, the
    same as a ``-inf`` one, and a handful of prior draws land there whenever
    the model has a validity edge (a temperature the cross-sections do not
    cover, a microphysics term that overflows). Left alone a ``nan`` poisons
    the effective sample size of every stage through ``logsumexp``, which is
    what froze the tempering parameter at zero and turned the evidence into
    ``nan``; as ``-inf`` it carries zero weight and the run proceeds.

    The run is only refused when fewer than two particles are usable, because
    then there is no effective sample size to temper with and the model is
    broken on the whole sample rather than at its edges.

    Parameters
    ----------
    log_like:
        Log likelihood of the particles

    positions:
        The same particles in unconstrained space, for the report

    transform_of:
        Compiled map from ``u`` to the parameters, used for that report

    where:
        Description of the moment, for the message

    warning:
        Logger method to report through; nothing is reported when None

    Returns
    -------
    :obj:`numpy.ndarray`
        The log likelihood with every non-finite entry replaced by ``-inf``
    """
    finite = np.isfinite(log_like)
    unusable = int(finite.size - np.count_nonzero(finite))
    if unusable == 0:
        return log_like
    theta = np.asarray(
        transform_of(jnp.asarray(positions[~finite], dtype=jnp.float64))
    )
    detail = "; ".join(
        f"particle {int(index)} has log L {float(log_like[index])!r} at "
        f"parameters {np.array2string(theta[shown], precision=5)}"
        for shown, index in enumerate(np.flatnonzero(~finite)[:3])
    )
    if np.count_nonzero(finite) < 2:
        raise ValueError(
            f"log likelihood is not finite for {unusable} of {log_like.size} "
            f"particles at {where}: {detail}. The model returns nan or "
            "overflows at those parameters, so there is no effective sample "
            "size to temper with; fix the model there"
        )
    if warning is not None:
        warning(
            "log likelihood is not finite for %d of %d particles at %s: %s. "
            "They carry zero weight, which costs part of the sample but not "
            "the run; check the model at those parameters",
            unusable,
            log_like.size,
            where,
            detail,
        )
    return np.where(finite, log_like, -np.inf)


_BROADCAST_FIT_FIELDS = (
    "_map",
    "_median",
    "_samples",
    "_covariance",
    "_u_covariance",
    "_log_posterior",
    "_log_likelihood",
    "_fisher",
    "_jitter_map",
    "_n_physical",
    "_weights",
    "_log_evidence",
    "_log_evidence_error",
    "_smc_parameters",
    "_nuts_parameters",
    "_pilot_parameters",
    "iterations",
    "function_evaluations",
    "gradient_evaluations",
    "compile_time",
    "fit_time",
    "laplace_time",
)
"""Results a fit produces, sent from the root rank to the rest of the job."""


class PriorTransform:
    """Cube to parameter map built from a taurex prior.

    Mirrors :meth:`taurex.optimizer.optimizer.Optimizer.prior_transform`, which
    evaluates the inverse cumulative distribution of the prior, but in JAX so
    that a gradient can flow from the parameters back to the cube.

    Parameters
    ----------
    prior:
        The taurex prior of a fitting parameter

    name:
        Parameter name, used in error messages

    dtype:
        Floating point dtype of the working arrays

    """

    def __init__(
        self,
        prior: Prior,
        name: str,
        dtype: jnp.dtype,
    ) -> None:
        """Initialise the transform.

        Parameters
        ----------
        prior:
            The taurex prior of a fitting parameter

        name:
            Parameter name, used in error messages

        dtype:
            Floating point dtype of the working arrays

        """
        self.name = name
        self.dtype = dtype

        # The kind is decided by the public class rather than by the presence
        # of a private attribute, and the uniform bounds come from the public
        # accessor, so a future prior that changes its internals does not
        # silently take the wrong branch here. LogUniform and LogGaussian are
        # subclasses and are handled by the same two cases: the parameter is
        # already in the prior's own space, which is log space for a log prior.
        if isinstance(prior, Uniform):
            self._kind = "uniform"
            low, high = prior.boundaries()
            self._low = float(low)
            self._high = float(high)
            self.bounds = (min(self._low, self._high), max(self._low, self._high))
        elif isinstance(prior, Gaussian):
            self._kind = "gaussian"
            self._loc = float(prior._loc)
            self._scale = float(prior._scale)
            self.bounds = None
        else:
            raise NotImplementedError(
                f"Cannot differentiate through the prior {type(prior).__name__} "
                f"of {name}. Uniform, LogUniform, Gaussian and LogGaussian are "
                "supported."
            )

    def forward(self, cube: Array) -> Array:
        """Map a cube coordinate onto the parameter.

        Parameters
        ----------
        cube:
            Value in ``(0, 1)``

        Returns
        -------
        :obj:`jax.Array`
            Parameter value in the space the optimizers use, which is the space
            the prior is defined in

        """
        if self._kind == "uniform":
            return self._low + cube * (self._high - self._low)
        # The inverse normal CDF diverges at the edges of the cube, so the
        # argument is pulled just inside them. The clip sits at about five and
        # a half sigma, far enough out that it does not change a usable prior.
        root_two = np.sqrt(2.0)
        argument = jnp.clip(2.0 * cube - 1.0, -1.0 + 1e-12, 1.0 - 1e-12)
        return self._loc + self._scale * root_two * jax.scipy.special.erfinv(argument)

    def inverse(self, theta: float) -> float:
        """Cube coordinate of a parameter value.

        Parameters
        ----------
        theta:
            Parameter in prior space

        Returns
        -------
        float
            Cube coordinate in ``(0, 1)``

        """
        if self._kind == "uniform":
            return float((theta - self._low) / (self._high - self._low))
        from scipy.special import ndtr

        return float(ndtr((theta - self._loc) / self._scale))

    def log_prior(self, theta: Array) -> Array:
        """Log density of the prior in parameter space.

        A flat prior contributes a constant, which is dropped: it shifts the
        posterior but neither its mode nor its curvature.

        Parameters
        ----------
        theta:
            Parameter value, possibly carrying a gradient

        Returns
        -------
        :obj:`jax.Array`
            Log prior density, up to an additive constant

        """
        if self._kind == "uniform":
            return jnp.zeros((), dtype=self.dtype)
        return -0.5 * ((theta - self._loc) / self._scale) ** 2

    def log_abs_derivative(self, cube: Array) -> Array:
        """Log of ``|d theta / d u|`` for the cube-to-parameter map.

        The maximum a posteriori fit deliberately drops this Jacobian so that
        its optimum is the chi-squared minimum, but a sampler must keep it: the
        density in unconstrained space is the density in parameter space times
        this factor. Dropping it biases the draws towards the bounds, and it is
        also what gives the unconstrained tails their slope, so without it a
        Hamiltonian trajectory in the saturated part of the sigmoid has no
        force to turn it around.

        Parameters
        ----------
        cube:
            Value in ``(0, 1)``, before the sigmoid is applied

        Returns
        -------
        :obj:`jax.Array`
            ``log|d theta / d u|``

        """
        # Every transform has d c / d u = c (1 - c) from the sigmoid.
        common = jnp.log(cube) + jnp.log1p(-cube)
        if self._kind == "uniform":
            return jnp.log(self._high - self._low) + common
        argument = jnp.clip(2.0 * cube - 1.0, -1.0 + 1e-12, 1.0 - 1e-12)
        standard = np.sqrt(2.0) * jax.scipy.special.erfinv(argument)
        return jnp.log(self._scale * np.sqrt(2.0 * np.pi)) + 0.5 * standard**2 + common

    def log_normalisation(self) -> float:
        """Constant that turns the sampler prior into a normalised density.

        :meth:`log_prior` drops the constant of the parameter-space prior, and
        :meth:`log_abs_derivative` keeps the constant of the cube-to-parameter
        map. For a mode search that is harmless, since a constant has no
        gradient, but an evidence integral is an absolute number: without this
        correction ``log Z`` carries one ``log`` of a prior width per
        parameter. The two constants cancel for a Gaussian and do not for a
        uniform prior, so the correction is the difference.

        Returns
        -------
        float
            Constant to add to ``log_prior + log_abs_derivative``

        """
        if self._kind == "uniform":
            return -float(np.log(self._high - self._low))
        return -float(np.log(self._scale * np.sqrt(2.0 * np.pi)))


class LaplaceOptimizer(Optimizer):
    """Retrieval by maximum a posteriori fit plus a Laplace approximation."""

    def __init__(
        self,
        observed: t.Optional[BaseSpectrum] = None,
        model: t.Optional[ForwardModel] = None,
        num_samples: t.Optional[int] = 2000,
        max_iterations: t.Optional[int] = 200,
        max_lbfgs_iterations: t.Optional[int] = 40,
        memory_size: t.Optional[int] = 10,
        scale_init_precond: t.Optional[bool] = True,
        gradient_tolerance: t.Optional[float] = 1e-10,
        smc_fit_tolerance: t.Optional[float] = 1e-4,
        smc_max_iterations: t.Optional[int] = 60,
        prior_dominated_sigma: t.Optional[float] = 3.0,
        seed: t.Optional[int] = 0,
        device: t.Optional[str] = None,
        sigma_fraction: t.Optional[float] = 0.02,
        sampler: t.Optional[str] = "laplace",
        n_starts: t.Optional[int] = 1,
        n_scout: t.Optional[int] = 0,
        start_scale: t.Optional[float] = 0.5,
        smc_modes: t.Optional[int] = 1,
        smc_mode_merge: t.Optional[float] = 0.5,
        num_warmup: t.Optional[int] = 500,
        num_chains: t.Optional[int] = 4,
        max_num_doublings: t.Optional[int] = 10,
        dense_mass_matrix: t.Optional[bool] = False,
        nuts_progress: t.Optional[bool] = False,
        nuts_target_accept: t.Optional[float] = 0.8,
        nuts_find_step: t.Optional[bool] = False,
        nuts_chunk: t.Optional[int] = 0,
        nuts_early_stop: t.Optional[bool] = False,
        nuts_min_draws: t.Optional[int] = 100,
        num_particles: t.Optional[int] = 128,
        num_mcmc_steps: t.Optional[int] = 1,
        smc_hmc_steps: t.Optional[int] = 3,
        smc_start: t.Optional[str] = "laplace",
        smc_metric: t.Optional[str] = "auto",
        smc_fit: t.Optional[str] = "lbfgs",
        smc_target_ess: t.Optional[float] = 0.5,
        smc_polish_ess: t.Optional[float] = 0.15,
        smc_max_delta: t.Optional[float] = 0.5,
        smc_min_delta: t.Optional[float] = 0.0,
        smc_max_steps: t.Optional[int] = 50,
        smc_step_size: t.Optional[float] = 0.5,
        smc_batch_size: t.Optional[int] = None,
        smc_population_weight: t.Optional[float] = 0.5,
        smc_refresh_steps: t.Optional[int] = 0,
        smc_refresh_step: t.Optional[float] = 1.0,
        pilot_warmup: t.Optional[int] = 75,
        pilot_samples: t.Optional[int] = 0,
        pilot_blend: t.Optional[float] = None,
        jitter: t.Optional[bool] = False,
        jitter_scale: t.Optional[float] = None,
        **kwargs: t.Any,
    ) -> None:
        """Initialise the optimizer.

        Parameters
        ----------
        observed:
            Observation to fit to, supplied by the input file driver

        model:
            Forward model to fit, supplied by the input file driver

        num_samples:
            Number of posterior samples drawn from the Laplace approximation

        max_iterations:
            Maximum number of quasi-Newton optimiser steps

        max_lbfgs_iterations:
            Maximum number of line search evaluations allowed per optimiser
            step.

        memory_size:
            Number of curvature pairs the L-BFGS keeps. Ten pairs is the usual
            choice and is ample for the handful of parameters a retrieval
            fits; setting it to zero turns the method into steepest descent
            with a line search.

        scale_init_precond:
            Scale the initial inverse Hessian estimate by the reciprocal of the
            gradient magnitude. This caps the first step at a unit Euclidean
            ball, which stops the line search from wasting its budget on a step
            that the wildly different scales of the parameters make hopeless.
            It is on by default and is what makes the fit converge from the
            parameter values in the input file without any hand tuning.

        gradient_tolerance:
            Convergence tolerance on the gradient norm. Retrieval objectives
            are flat enough that this is usually not reached before
            ``max_iterations``; the fit then stops there and says so.

        smc_fit_tolerance:
            Convergence tolerance on the gradient norm for the mode search
            that seeds the ``smc`` proposal. It defaults to ``1e-4`` rather
            than ``gradient_tolerance``: the mode only centres the proposal,
            the posterior comes from the particles, and a retrieval fit that
            is still chasing a gradient of ``1e-10`` can spend most of the
            run doing it. On a three-parameter test the same posterior and
            ``log Z`` came out of a dozen iterations at ``1e-4`` and 200 at
            ``1e-10``. Set it equal to ``gradient_tolerance`` to restore the
            strict mode search.

        smc_max_iterations:
            Hard cap on the mode-search iterations for ``smc``, whatever the
            gradient tolerance is. A retrieval objective can plateau above
            any useful gradient tolerance, and the fit then runs until
            ``max_iterations``; the proposal only needs the mode it has
            already found. ``max_iterations`` is still the cap for the other
            samplers, whose reported MAP is the point of the fit.

        prior_dominated_sigma:
            How far the *data* error bar along a posterior direction has to
            exceed the prior standard deviation before the sampler treats that
            direction as prior dominated (default 3; ``None`` or 0 disables).
            The data curvature is the Hessian of the negative log posterior at
            the mode minus its prior-and-Jacobian part, and it is diagonalised:
            the flatness that defines a retrieval is a degeneracy, a
            combination of parameters the data leave free, so a coordinate test
            misses it. A prior-dominated direction has a posterior equal to the
            prior, but the clipped Laplace covariance can still be far narrower
            than the prior there, which stretches the whitened target and
            lengthens every trajectory. Such a direction is whitened with the
            prior's own variance in ``u`` (the logistic ``pi^2/3``) instead. The
            sampler's target is unchanged: it already samples the prior there.

        seed:
            Seed for the posterior draws, so a retrieval is reproducible

        device:
            JAX platform to run on, for example ``cpu``. By default JAX uses
            its own default device, which is the GPU when one is visible.

        sigma_fraction:
            Fraction of the posterior samples reused when the post-processing
            translates them into profile uncertainties. The Laplace draws are
            already independent samples of the posterior, so this can be far
            smaller than the chain thinning the sampling optimizers need. It
            is kept only for the fallback numpy post-processing: the JAX
            optimizer computes the profile bands from all the draws with
            :func:`jax.vmap` in one compiled call.

        sampler:
            ``laplace`` (default) describes the posterior with a Gaussian
            centred on the mode, which is fast and needs no tuning but cannot
            represent curvature or multimodality and gives no evidence.
            ``nuts`` runs NumPyro's No-U-Turn Sampler started at
            the mode, with the Laplace covariance as its initial inverse mass
            matrix, and returns exact, equally weighted posterior draws. Use
            ``nuts`` when the posterior is not Gaussian or when the error bars
            from the Laplace approximation look suspect. The chains start at
            the mode, so they describe that basin; only a nested sampler can
            answer whether another region of the prior carries posterior mass.
            ``smc`` runs adaptive tempered Sequential Monte Carlo with a
            fixed-length HMC kernel, the particle filter version of the same
            gradient sampler. It draws a defensive mixture of a Student-t
            built from the mode and the Laplace covariance and of the prior,
            so the proposal can miss a region without the weights becoming
            unbounded, and it computes the initial weights exactly. When the
            proposal is good the posterior and the evidence come out of those
            weights with no gradient evaluations at all; only the part the
            proposal gets wrong is corrected by tempering and HMC. It also has
            a prior start, which reaches a second mode that the mode search
            never found, but pays for that with far more stages. The evidence
            is returned as ``log_evidence``. The zero-gradient shortcut is
            taken only when the proposal weights also pass a Pareto
            tail-index check (``k-hat <= 0.7``); a proposal whose largest
            weights decide the answer is tempered instead. It requires
            ``blackjax >= 1.7``.

        n_starts:
            Number of independent starting points for the mode search. Each
            start perturbs the unconstrained vector by ``start_scale`` in
            logit space and the fits are run together with :func:`jax.vmap`,
            so a multi-start costs little more than a single start and escapes
            the local minima a flat retrieval objective is prone to. The
            point with the best posterior is kept.

        n_scout:
            Number of prior draws evaluated (forward passes only) to choose
            where the multi-start fits begin (default 0, disabled). A retrieval
            likelihood is flat over most of the prior, so perturbing the point
            in the input file by ``start_scale`` explores only its immediate
            neighbourhood and every fit can land in the same basin. Evaluating
            the posterior at a few hundred prior draws is cheap - no gradient,
            no line search - and the best of them, spaced by ``start_scale``,
            seed the local fits. This is the cheap global exploration that a
            nested sampler gets for free and a purely local fit does not. The
            point from the input file is always kept as one start.

        start_scale:
            Standard deviation, in unconstrained logit space, of the
            perturbation applied to the extra starting points. One is a
            sensible default; the base point itself is always included.

        smc_modes:
            Number of distinct posterior modes kept as components of the
            ``smc`` proposal (default 1, the single Laplace Gaussian). When
            ``n_starts > 1`` the fits that land in different basins are kept
            and the proposal becomes a weighted mixture of their Student-t
            approximations, so mass in a second mode no longer collapses the
            importance weights to one particle. The weights are the posterior
            density at each mode, not a hand-set mixture; a start that
            converges to an already kept basin is dropped. A retrieval whose
            cloud/chemistry degeneracy splits the posterior needs this to
            avoid the long tempering ladder a single-mode proposal earns.

        smc_mode_merge:
            Euclidean distance in ``u`` below which two fitted starts are
            considered the same mode and only the heavier one is kept. The
            unconstrained prior spans roughly six units, so the default of one
            half merges numerical duplicates without merging a genuine second
            basin.

        num_warmup:
            Warm-up steps for the NUTS window adaptation, per chain. ``laplace``
            and ``smc`` need no warm-up of their own.

        num_chains:
            Number of NUTS chains. The posterior draws are split evenly across
            them, so a chain run also gives a crude convergence check.

        max_num_doublings:
            Longest NUTS trajectory, as a power of two: a draw integrates at
            most ``2 ** max_num_doublings`` leapfrog steps, and each of those
            is one gradient of the model. This is therefore the worst case
            cost of one draw, and the knob to turn down when the progress
            message reports a trajectory that long; lowering it truncates
            trajectories that had not turned around yet, which biases the
            draws, so it is a budget rather than a tuning parameter.

        dense_mass_matrix:
            Adapt a full mass matrix in the warm-up instead of a diagonal one.
            The diagonal form can only fix the scale of each whitened
            coordinate, not the correlations between them, so it leaves
            whatever the Laplace covariance got wrong in place; a dense metric
            measures the correlation from the warm-up draws and removes it. It
            needs ``num_warmup`` to be at least a few times the number of
            fitted parameters to estimate the matrix, and it changes nothing
            when the Laplace whitening was already accurate.

        nuts_progress:
            Draw NumPyro's progress bar. The whole NUTS run is one compiled
            call, so without it the job says nothing between the first line and
            the end; a run that takes hours is indistinguishable from a hung
            one. It is off by default because a batch log does not want a
            carriage-return bar, and on for the cluster submitter.

        nuts_target_accept:
            Acceptance rate NumPyro's dual averaging aims for in the warm-up
            (default 0.8). A lower value makes longer steps and therefore
            shorter trajectories and fewer model gradients per draw, at the
            cost of more divergent transitions; a higher one does the reverse.
            With the Laplace whitening already in place 0.8 is close to the
            cheapest setting that stays bias free.

        nuts_find_step:
            Let NumPyro pick the initial step size with its own heuristic
            instead of starting from one. The whitening makes a step of order
            one reasonable, so this is off by default; turn it on when the
            Laplace covariance is old or the warm-up reports divergences.

        nuts_chunk:
            Draws per NUTS chunk (default 0, automatic). The draws are split
            into equal chunks of this length so the run reports as it goes and
            can stop early; all chunks share one compiled program. Zero splits
            only chains of at least :data:`_NUTS_AUTO_CHUNK_MIN` draws, into
            chunks of :data:`_NUTS_CHUNK_DRAWS`; a positive value is used as
            is. The total is padded up by less than one chunk when the chain
            length does not divide.

        nuts_early_stop:
            Stop drawing when the pooled rank-normalised split R-hat, bulk ESS
            and divergence count pass the convergence test, instead of always
            spending the full ``num_samples`` (default off). The check runs at
            every chunk boundary over the chains of every MPI rank, so all
            ranks stop together. A posterior that has converged in 400 draws no
            longer pays for 3000.

        nuts_min_draws:
            Draws per chain that must be collected before ``nuts_early_stop``
            may fire (default 100). R-hat from a handful of draws is noise, so
            this is the floor that keeps the early stop from trusting it.

        num_particles:
            Number of particles the ``smc`` sampler carries. It defaults to
            128, not ``num_samples``: the proposal path costs one forward pass
            per particle, so this is also the number of posterior draws and of
            likelihood evaluations before any gradient is spent. The Monte
            Carlo error of the evidence and the draws falls as one over its
            square root.

        num_mcmc_steps:
            HMC transitions applied to every particle in every tempering
            stage of the ``smc`` sampler. One full transition already moves a
            particle across the posterior, so the default is a single one; a
            second is only worth it when a stage makes a large jump in the
            tempering parameter.

        smc_hmc_steps:
            Leapfrog steps in each HMC transition of the ``smc`` sampler. This
            fixes the cost of a transition: ``smc_hmc_steps`` model gradients
            per particle, independent of the posterior. It replaces the
            adaptive NUTS trajectory, whose worst case is thousands of
            gradients per draw. Three is the default because the tempering
            stages, not the trajectory, do most of the decorrelation; raise it
            when a stage has to make a large jump.

        smc_start:
            ``laplace`` (default) starts the particles from a Student-t built
            from the mode and the Laplace covariance, with prior-corrected
            initial weights. The Student-t has four degrees of freedom, so it
            has heavier tails than the Gaussian and its weights are bounded.
            ``prior`` draws the particles from the prior instead, which is
            slower but can find a posterior mode the mode search never
            reached, and is the right choice when multi-modality is suspected.

        smc_metric:
            Where the proposal and the HMC metric of the ``smc`` sampler come
            from. ``auto`` (default) uses the inverse Hessian that the mode fit
            already accumulated in its L-BFGS updates when the fit converged,
            and computes the Laplace Hessian only when it has not: the Hessian
            costs one model gradient per fitted parameter, the most expensive
            step of the setup, while a converged fit describes the curvature
            well enough to propose from. ``hessian`` always computes it and
            ``lbfgs`` always uses the fit's own approximation. The proposal ESS
            in the log says whether the approximation held.

        smc_fit:
            How the ``smc`` sampler finds the mode it proposes from. ``lbfgs``
            (default) is the quasi-Newton fit with a line search, and it leaves
            an inverse-Hessian approximation behind that ``smc_metric = auto``
            proposes from. ``adam`` replaces it with plain Adam steps: the
            compiled program is then the model forward and backward plus
            elementwise updates, instead of a loop around a nested line search
            that traces the model again, which on a large atmosphere is the
            difference between minutes and a quarter of an hour of
            compilation. Adam leaves no curvature behind, so the proposal and
            the HMC metric start from the prior and the metric then follows the
            particles from stage to stage. ``none`` skips the mode search
            altogether: no fit, no gradient of the model, and therefore no
            fourteen-minute compilation, because the run tempers from the
            prior instead (``smc_start = prior``). The draws and the evidence
            are then built entirely from likelihood evaluations and HMC moves,
            at the cost of more tempering stages.

        smc_target_ess:
            Fraction of the particles the ``smc`` tempering schedule keeps
            effective at the end of a stage, and the fraction the initial
            proposal must keep for the run to skip HMC at all. The next
            tempering increment is the largest one that leaves this fraction
            of the particles effective; a smaller value takes fewer, larger
            stages and a larger value takes more, smaller ones.
        smc_polish_ess:
            Fraction of the particles the proposal must keep for ``smc`` to
            accept it with one HMC polish at ``beta = 1`` instead of
            tempering it. This covers the common middle case: the weights are
            not good enough to trust as they are, but they are good enough
            that resampling and moving the particles once is cheaper and more
            accurate than a ladder of tempering stages. The evidence error
            reports the weight degeneracy either way; below this fraction the
            proposal is abandoned for the prior start.

        smc_max_delta:
            Largest increase of the tempering parameter in one ``smc`` stage.
            The default of one half allows two stages, which is enough to
            correct a proposal that is off by a moderate amount without
            spending a long chain of stages on it.

        smc_min_delta:
            Smallest increase of the tempering parameter in one ``smc`` stage.
            The ESS schedule can ask for increments a thousandth of the range
            when the prior and the likelihood disagree strongly, and each of
            those stages pays for a full HMC update of every particle. A
            positive floor bounds the number of stages at
            ``ceil(1 / smc_min_delta)``, at the cost of a lower effective
            sample size in those stages; the estimate stays unbiased but its
            variance grows. The default of zero leaves the ESS schedule free.

        smc_max_steps:
            Maximum number of tempering stages. Reaching it before the
            tempering parameter is one means the run stopped on a tempered
            target: the draws and the evidence would then describe that
            target, not the posterior, and the run says so.

        smc_step_size:
            Initial HMC step size of the ``smc`` inner kernel. The metric is
            the Laplace covariance, so a step of order one is the natural
            scale and this only sets where the dual averaging starts.

        smc_batch_size:
            Number of particles evaluated together in the ``smc`` sampler.
            ``None`` (default) sizes the batch from a fixed memory budget
            using the model's layer and wavenumber counts. A larger batch is
            faster on a GPU and costs memory; ``num_particles`` maps all
            particles at once.

        smc_population_weight:
            How far the HMC metric follows the particle population instead of
            the Laplace Hessian. The metric blends the annealed precision with
            the weighted particle covariance at a precision weight of
            ``smc_population_weight * beta``, capped at one. At the default of
            ``0.5`` the Hessian dominates and the population is a correction;
            at ``1`` the population takes over completely by ``beta = 1``. A
            single-point Hessian cannot describe a broad, curved degeneracy
            (the cloud/chemistry valley of a transmission fit is one), and the
            resulting metric leaves the particles unable to move along it, so
            ``1`` is the setting for a posterior that piles up on the mode.

        smc_refresh_steps:
            Random-walk Metropolis steps at ``beta = 1`` after the ladder
            finishes (default ``0``). The ladder returns particles that were
            resampled down to roughly ``smc_target_ess`` distinct points, each
            copied several times; the posterior looks like a handful of spikes
            even though its weights are healthy. The refresh resamples once and
            moves the copies at the target with a symmetric random walk whose
            proposal is half the Laplace covariance and half the particle
            covariance. One step costs one likelihood per particle (an HMC
            transition costs ``smc_hmc_steps + 1`` gradients), so twenty steps
            are about one HMC stage.

        smc_refresh_step:
            Multiplier on the random-walk proposal scale (default ``1``). The
            proposal is ``2.38 / sqrt(d)`` times the square root of the half
            Laplace, half particle covariance; a value of one is the Gaussian
            random-walk optimum, smaller values raise the acceptance and shorten
            the step.

        pilot_warmup:
            Warm-up steps of the short NUTS pilot that corrects the Laplace
            covariance (default 75). The pilot starts at the mode in the
            Laplace whitened coordinates. It is off while ``pilot_samples`` is
            zero. For ``smc`` it adds a NUTS compile, so it is a warm-cache or
            quality choice, not a first-cold-run one.

        pilot_samples:
            Number of NUTS draws in that pilot (default 0, disabled). The
            pilot covariance is blended with the Laplace one and used as the
            proposal and initial metric by ``smc``, and as the initial
            whitening of ``nuts``. A sample covariance from N draws in d
            dimensions is noisy and rank deficient when d >= N; the blend with
            the Laplace covariance is the shrinkage that keeps it positive
            definite.

        pilot_blend:
            Weight of the Laplace covariance in that blend, in [0, 1].``None``
            (default) uses ``d / (d + pilot_samples)``, clamped to [0.1, 0.9],
            so a short pilot in many dimensions leans on the Laplace metric.

        jitter:
            When True an extra nuisance coordinate is fitted: the per-bin
            errors become ``sqrt(error^2 + jitter^2)``. This is how a
            retrieval absorbs under-estimated error bars, and it is only
            tractable because the error bar is a traced argument of the
            likelihood.

        jitter_scale:
            Scale of the half-normal prior on the jitter, in the units of the
            observed spectrum. ``None`` uses the mean of the input error bars,
            which puts the prior at the right order of magnitude for a
            typical retrieval.

        kwargs:
            Extra keyword arguments are ignored, so an input file written for a
            sampling optimizer still loads.

        """
        super().__init__(
            "Jax", observed=observed, model=model, sigma_fraction=sigma_fraction
        )
        self.num_samples = int(num_samples)
        self.max_iterations = int(max_iterations)
        self.max_lbfgs_iterations = int(max_lbfgs_iterations)
        self.memory_size = int(memory_size)
        self.scale_init_precond = _as_bool(scale_init_precond)
        self.gradient_tolerance = float(gradient_tolerance)
        self.smc_fit_tolerance = float(smc_fit_tolerance)
        if self.smc_fit_tolerance <= 0.0:
            raise ValueError(
                "smc_fit_tolerance must be positive, "
                f"not {smc_fit_tolerance!r}"
            )
        self.smc_max_iterations = max(1, int(smc_max_iterations))
        self.prior_dominated_sigma = (
            None
            if prior_dominated_sigma is None or float(prior_dominated_sigma) <= 0.0
            else float(prior_dominated_sigma)
        )
        self.seed = seed
        self.device = None if device is None else jax.devices(device)[0]
        self.ignored_options = kwargs

        self.sampler = str(sampler).lower()
        if self.sampler not in ("laplace", "nuts", "smc"):
            raise ValueError(
                f"Unknown sampler {sampler!r}; use 'laplace', 'nuts' or 'smc'"
            )
        if self.sampler == "nuts":
            # numpyro is a required dependency of the nuts sampler. Failing here,
            # when the input file is read, keeps a missing install from wasting
            # the mode fit; the message is the unmissable banner.
            try:
                _numpyro_modules()
            except ImportError as error:
                self.warning("%s", error)
                raise
        self.n_starts = max(1, int(n_starts))
        self.n_scout = max(0, int(n_scout))
        self.start_scale = float(start_scale)
        self.smc_modes = max(1, int(smc_modes))
        self.smc_mode_merge = max(0.0, float(smc_mode_merge))
        if self.smc_modes > 1 and self.n_starts < 2:
            raise ValueError(
                "smc_modes > 1 needs n_starts > 1: the mixture is built from "
                "the modes the extra starts find"
            )
        self.num_warmup = int(num_warmup)
        self.num_chains = max(1, int(num_chains))
        self.max_num_doublings = int(max_num_doublings)
        self.dense_mass_matrix = _as_bool(dense_mass_matrix)
        self.nuts_progress = _as_bool(nuts_progress)
        self.nuts_target_accept = float(nuts_target_accept)
        if not 0.0 < self.nuts_target_accept < 1.0:
            raise ValueError(
                "nuts_target_accept must lie in (0, 1), "
                f"not {nuts_target_accept!r}"
            )
        self.nuts_find_step = _as_bool(nuts_find_step)
        self.nuts_chunk = max(0, int(nuts_chunk))
        self.nuts_early_stop = _as_bool(nuts_early_stop)
        self.nuts_min_draws = max(1, int(nuts_min_draws))
        self.num_particles = int(
            self.num_samples if num_particles is None else num_particles
        )
        if self.num_particles < 2:
            raise ValueError(
                "SMC needs at least two particles for the tempering to have an "
                "effective sample size to work with"
            )
        self.num_mcmc_steps = max(1, int(num_mcmc_steps))
        self.smc_hmc_steps = max(1, int(smc_hmc_steps))
        self.smc_start = str(smc_start).lower()
        if self.smc_start not in ("laplace", "prior"):
            raise ValueError(
                f"smc_start must be 'laplace' or 'prior', not {smc_start!r}"
            )
        self.smc_metric = str(smc_metric).strip().lower()
        if self.smc_metric not in ("auto", "hessian", "lbfgs"):
            raise ValueError(
                "smc_metric must be 'auto', 'hessian' or 'lbfgs', "
                f"not {smc_metric!r}"
            )
        self.smc_fit = str(smc_fit).strip().lower()
        if self.smc_fit not in ("lbfgs", "adam", "none"):
            raise ValueError(
                "smc_fit must be 'lbfgs', 'adam' or 'none', "
                f"not {smc_fit!r}"
            )
        if self.smc_fit == "none" and self.smc_start != "prior":
            raise ValueError(
                "smc_fit = none has no mode to propose from, so smc_start must "
                f"be 'prior', not {smc_start!r}"
            )
        self.smc_target_ess = float(smc_target_ess)
        if not 0.0 < self.smc_target_ess <= 1.0:
            raise ValueError(
                f"smc_target_ess must lie in (0, 1], not {smc_target_ess!r}"
            )
        self.smc_polish_ess = float(smc_polish_ess)
        if not 0.0 <= self.smc_polish_ess <= 1.0:
            raise ValueError(
                f"smc_polish_ess must lie in [0, 1], not {smc_polish_ess!r}"
            )
        self.smc_max_delta = float(smc_max_delta)
        if not 0.0 < self.smc_max_delta <= 1.0:
            raise ValueError(
                f"smc_max_delta must lie in (0, 1], not {smc_max_delta!r}"
            )
        self.smc_min_delta = float(smc_min_delta)
        if not 0.0 <= self.smc_min_delta <= self.smc_max_delta:
            raise ValueError(
                "smc_min_delta must lie in [0, smc_max_delta], "
                f"not {smc_min_delta!r}"
            )
        self.smc_max_steps = max(1, int(smc_max_steps))
        self.smc_step_size = float(smc_step_size)
        if self.smc_step_size <= 0.0:
            raise ValueError(
                f"smc_step_size must be positive, not {smc_step_size!r}"
            )
        self.smc_batch_size = None if smc_batch_size is None else int(smc_batch_size)
        if self.smc_batch_size is not None and self.smc_batch_size < 1:
            raise ValueError(
                f"smc_batch_size must be positive, not {smc_batch_size!r}"
            )
        self.smc_population_weight = float(smc_population_weight)
        if self.smc_population_weight < 0.0:
            raise ValueError(
                "smc_population_weight must be non-negative, "
                f"not {smc_population_weight!r}"
            )
        self.smc_refresh_steps = max(0, int(smc_refresh_steps))
        self.smc_refresh_step = float(smc_refresh_step)
        if self.smc_refresh_step <= 0.0:
            raise ValueError(
                f"smc_refresh_step must be positive, not {smc_refresh_step!r}"
            )
        self.pilot_warmup = max(1, int(pilot_warmup))
        self.pilot_samples = max(0, int(pilot_samples))
        if self.pilot_samples == 1:
            raise ValueError(
                "pilot_samples must be 0 or at least 2, because a covariance "
                "needs more than one draw"
            )
        self.pilot_blend = None if pilot_blend is None else float(pilot_blend)
        if self.pilot_blend is not None and not 0.0 <= self.pilot_blend <= 1.0:
            raise ValueError(
                f"pilot_blend must lie in [0, 1], not {pilot_blend!r}"
            )
        self.jitter = _as_bool(jitter)
        self.jitter_scale = None if jitter_scale is None else float(jitter_scale)

        self.atmosphere: t.Optional[Atmosphere] = None
        self.transforms: t.List[PriorTransform] = []
        self._samples: t.Optional[npt.NDArray[np.float64]] = None
        self._map: t.Optional[npt.NDArray[np.float64]] = None
        self._median: t.Optional[npt.NDArray[np.float64]] = None
        self._covariance: t.Optional[npt.NDArray[np.float64]] = None
        self._u_covariance: t.Optional[npt.NDArray[np.float64]] = None
        self._log_posterior: t.Optional[float] = None
        self._log_likelihood: t.Optional[float] = None
        self._fisher: t.Optional[npt.NDArray[np.float64]] = None
        self._jitter_map: t.Optional[float] = None
        self._n_physical: int = 0
        self._weights: t.Optional[npt.NDArray[np.float64]] = None
        self._log_evidence: t.Optional[float] = None
        self._log_evidence_error: t.Optional[float] = None
        self._smc_parameters: t.Optional[t.Dict[str, t.Any]] = None
        # The prior scout's draws and scores, kept so the SMC proposal can use
        # their positions and spread as broad components. ``None`` disables
        # that path (no scout, or a scout with no finite draw).
        self._scout_points: t.Optional[npt.NDArray[np.float64]] = None
        self._scout_scores: t.Optional[npt.NDArray[np.float64]] = None
        # Every finite prior draw, not only the smooth ones the mode fit keeps.
        # The SMC proposal is an importance sampler: it needs coverage of the
        # posterior mass, so a kink is a perfectly good proposal centre. The
        # smooth subset exists for the gradient fit, where a kink is useless.
        self._scout_proposal_points: t.Optional[npt.NDArray[np.float64]] = None
        self._scout_proposal_scores: t.Optional[npt.NDArray[np.float64]] = None
        # The scout proposal components are data dependent, so the sharded SMC
        # must use one rank's copy: XLA reductions can differ in the last bit
        # between ranks, and the resulting proposal would no longer be the same
        # on every rank. ``None`` means "build them locally".
        self._scout_components: t.Optional[t.Tuple] = None
        self._scout_components_shared = False
        self._nuts_parameters: t.Dict[str, t.Any] = {}
        self._pilot_parameters: t.Optional[t.Dict[str, t.Any]] = None

        self.iterations: t.Optional[int] = None
        self.function_evaluations: t.Optional[int] = None
        self.gradient_evaluations: t.Optional[int] = None
        self.compile_time: t.Optional[float] = None
        self.fit_time: t.Optional[float] = None
        self.laplace_time: t.Optional[float] = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def compute_fit(self) -> None:  # noqa: C901
        """Maximise the posterior and describe it around the mode.

        A quasi-Newton fit locates the mode; what happens next depends on
        :attr:`sampler`. ``laplace`` describes the posterior with the Gaussian
        the Hessian implies, ``nuts`` draws exact samples from it with the
        Laplace covariance as the initial mass matrix.

        Under MPI each node is one rank with all of its cores. The
        quasi-Newton chain is serial, so ``laplace`` fits on the root and
        broadcasts, ``smc`` shards its particles and ``nuts`` its chains over
        the ranks (each rank still fits the same mode on its own node, in
        parallel). That is what makes a second node halve the sampling wall
        time instead of idling.
        """
        from taurex.mpi import broadcast
        from taurex.mpi import get_rank
        from taurex.mpi import nprocs

        import logging

        # The input-file driver leaves the root logger at CRITICAL so the numpy
        # model does not flood the log. Raising this optimizer's own logger is
        # what makes the mode fit, the NUTS trajectory length and the SMC stages
        # visible; on a multi-hour run it is the only progress reported, and a
        # silent sampler is indistinguishable from a hung one.
        self._logger.setLevel(logging.INFO)
        # Which copy of the package is running. A retrieval on a cluster is
        # usually installed from a wheel or a copy of ``src``; printing the file
        # is the one line that says whether a reinstall took effect.
        self.info(
            "JAX optimizer [%s] loaded from %s", _OPTIMIZER_REVISION, __file__
        )

        rank = get_rank()
        size = nprocs()
        # SMC is the one sampler that shards: a particle's likelihood and
        # gradient are independent of every other particle, so the expensive
        # part of a stage can run on different MPI ranks. Each L-BFGS chain is
        # sequential, but the multi-start chains are independent, so each rank
        # fits one start and the results are combined (see ``distributed_starts``
        # below).
        mpi_smc = self.sampler == "smc" and size > 1
        mpi_nuts = self.sampler == "nuts" and size > 1
        if mpi_nuts and self.num_chains < size:
            raise ValueError(
                f"nuts needs at least one chain per MPI rank: num_chains="
                f"{self.num_chains} over {size} ranks. Raise num_chains or "
                "lower the node count."
            )
        fit_on_this_rank = not (mpi_smc and rank != 0)
        if size > 1 and rank != 0 and not (mpi_smc or mpi_nuts):
            self._receive_fit()
            return
        if size > 1 and not (mpi_smc or mpi_nuts):
            # A pipeline that allocates a whole node per rank still gets a
            # correct answer, but only this rank does the fit and the others
            # sit in the broadcast, so the job is slower than one rank with
            # the node to itself. Saying so is cheaper than a walltime limit
            # spent wondering why many ranks did not help.
            self.warning(
                "Fitting on 1 of %d MPI ranks: the L-BFGS chain runs inside "
                "one JAX process, and XLA spreads each step over that "
                "process's threads or device; the other ranks wait for the "
                "broadcast. Launch the JAX optimizer with one task per node "
                "and all of the node's cores per task.",
                nprocs(),
            )
        elif mpi_smc:
            self.info(
                "SMC: %d MPI ranks share the particle axis; the mode fit is "
                "distributed over the ranks when there is more than one "
                "start, and the mixture is built on rank 0",
                size,
            )
        elif mpi_nuts:
            self.info(
                "NUTS: chains are split over %d MPI ranks, each with its "
                "node's cores; the mode fit is distributed the same way when "
                "there is more than one start",
                size,
            )

        # What XLA is actually working with. On a cluster this is the first
        # thing to check when a run ignores the cores it was given: os.cpu_count
        # is the node's CPU count, not necessarily the cgroup limit, and
        # jax.devices is what the process can see.
        self.info(
            "JAX: %d host CPUs, devices %s",
            os.cpu_count() or 0,
            [f"{device.platform}:{device.id}" for device in jax.devices()],
        )

        fit_params = self.fitting_parameters
        if not fit_params:
            raise ValueError(
                "No fitting parameters were enabled, so there is nothing to "
                "fit. Add entries under [Fitting] in the input file."
            )

        # A uniform prior over many decades is the most common way to make a
        # differentiable retrieval ill-conditioned: the sigmoid saturates where
        # the parameter lives, so d theta / d u vanishes and the Hessian, the
        # Laplace metric and the HMC step size all describe the wrong scale.
        # ``mode = auto`` fixes it; this only points at the parameters that
        # would benefit, without changing the target behind the user's back.
        if rank == 0:
            for param in fit_params:
                if param.prior is not None or param.mode != "linear":
                    continue
                low, high = param.boundaries
                low, high = min(low, high), max(low, high)
                if low > 0.0 and high / low > 10.0**AUTO_LOG_DECADES:
                    self.warning(
                        "Parameter %s is fitted linearly over %.1f decades "
                        "(%.2e to %.2e); mode = auto (or log) would condition "
                        "the sampler better",
                        param.name,
                        float(np.log10(high / low)),
                        low,
                        high,
                    )

        # A second fit on the same object must not inherit the weights or the
        # evidence of the first one, which a different sampler may not set.
        self._weights = None
        self._log_evidence = None
        self._log_evidence_error = None
        self._smc_parameters = None
        self._pilot_parameters = None
        self._scout_components = None
        self._scout_components_shared = False
        self._scout_proposal_points = None
        self._scout_proposal_scores = None

        dtype = jnp.float64
        atmosphere = Atmosphere(
            self._model,
            self._observed,
            fit_params=fit_params,
            dtype=dtype,
        )
        self.atmosphere = atmosphere
        self._n_physical = len(fit_params)

        transforms = [
            PriorTransform(param.fit_prior, param.name, dtype) for param in fit_params
        ]
        self.transforms = transforms

        # The jitter prior is defined in the units of the data, so its default
        # scale is the mean input error: the size of a mistake the input file
        # would make if it under-reported its error bars.
        if self.jitter and self.jitter_scale is None:
            self.jitter_scale = float(
                np.mean(np.abs(np.asarray(atmosphere.errors, dtype=float)))
            )
        jitter = bool(self.jitter)

        def parameters_of(u: Array) -> Array:
            """Map the unconstrained vector onto the fitting parameters.

            Works for a single vector and for a batch of them: the parameters
            are always stacked along the last axis. When a jitter is fitted it
            is the last column, kept positive by an exponential.
            """
            cube = jax.nn.sigmoid(u)
            columns = [
                transform.forward(cube[..., index])
                for index, transform in enumerate(transforms)
            ]
            if jitter:
                columns.append(jnp.exp(u[..., len(transforms)]) * self.jitter_scale)
            return jnp.stack(columns, axis=-1)

        def negative_log_posterior(u: Array, data: Array, error: Array) -> Array:
            """Negative log posterior as a function of ``u``.

            The prior is treated as a density over the parameters themselves,
            so a flat prior contributes nothing and the mode is the chi-squared
            minimum. Writing the objective this way, rather than as the density
            of ``u``, is what keeps the mode and the covariance in the same
            space as the reported parameters.

            ``data`` and ``error`` are arguments rather than closed-over
            attributes so the objective is a pure function of the observation:
            a compiled program can be evaluated on a new dataset, a noise
            injection or a jittered error bar without retracing.
            """
            theta = parameters_of(u)
            log_prior = sum(
                transform.log_prior(theta[..., index])
                for index, transform in enumerate(transforms)
            )
            if jitter:
                size = theta[..., len(transforms)]
                # Half-normal prior on the jitter, up to an additive constant.
                log_prior = log_prior - 0.5 * (size / self.jitter_scale) ** 2
                error = jnp.sqrt(error**2 + size**2)
            physical = theta[..., : self._n_physical]
            value = (
                -atmosphere.log_likelihood(physical, data=data, error=error)
                - log_prior
            )
            return jnp.where(
                jnp.isfinite(value), value, _NON_FINITE_OBJECTIVE
            )

        data = atmosphere.observation
        error = atmosphere.errors

        def objective(u: Array) -> Array:
            """Negative log posterior at the fitted observation."""
            return negative_log_posterior(u, data, error)

        def log_transform_jacobian(u: Array) -> Array:
            """Log of ``|d theta / d u|`` summed over the fitted parameters."""
            cube = jax.nn.sigmoid(u)
            total = sum(
                transform.log_abs_derivative(cube[..., index])
                for index, transform in enumerate(transforms)
            )
            if jitter:
                # theta_jitter = scale * exp(u_jitter), so its derivative is the
                # jitter itself.
                total = total + u[..., len(transforms)] + jnp.log(self.jitter_scale)
            return total

        def nuts_objective(u: Array) -> Array:
            """Target density in unconstrained space, transform Jacobian included.

            The mode search uses :func:`objective`, which drops the Jacobian so
            that the optimum is the chi-squared minimum. A sampler cannot: the
            density of ``u`` is the density of the parameters times
            ``|d theta / d u|``, and leaving it out both biases the draws
            towards the bounds and removes the slope the tails need.
            """
            return objective(u) - log_transform_jacobian(u)

        # For the posterior samplers the mode is the maximum of the density
        # they target, so it includes the transform Jacobian. Without it the
        # optimum can sit exactly on a prior bound, where the covariance is the
        # Jacobian's curvature rather than the posterior's and the proposal is a
        # spike. The Laplace baseline keeps the chi-squared optimum it has always
        # reported; it is the cheap point estimate, not the sampler seed.
        mode_objective_raw = (
            nuts_objective if self.sampler in ("nuts", "smc") else objective
        )

        def mode_objective(u: Array) -> Array:
            """Mode objective with every non-finite value given a finite penalty."""
            value = mode_objective_raw(u)
            return jnp.where(
                jnp.isfinite(value), value, _NON_FINITE_OBJECTIVE
            )

        def log_likelihood_u(u: Array) -> Array:
            """Log likelihood at an unconstrained vector.

            Tempered SMC needs the likelihood on its own, because the tempering
            exponent multiplies it and leaves the prior alone; the concatenation
            of this and :func:`log_prior_u` is :func:`nuts_objective`.
            """
            theta = parameters_of(u)
            physical = theta[..., : self._n_physical]
            if jitter:
                size = theta[..., len(transforms)]
                error_here = jnp.sqrt(error**2 + size**2)
            else:
                error_here = error
            return atmosphere.log_likelihood(physical, data=data, error=error_here)

        def log_prior_u(u: Array) -> Array:
            """Log prior density in unconstrained space, Jacobian included.

            The density of ``u`` is the parameter prior times
            ``|d theta / d u|``, which is the distribution a tempered SMC
            starts from before any likelihood is applied. The dropped prior
            constants are restored here: a mode search is blind to them but
            the evidence is not.
            """
            theta = parameters_of(u)
            log_prior = sum(
                transform.log_prior(theta[..., index])
                + transform.log_normalisation()
                for index, transform in enumerate(transforms)
            )
            if jitter:
                size = theta[..., len(transforms)]
                # Half-normal prior on the jitter, normalised in u as well.
                log_prior = (
                    log_prior
                    - 0.5 * (size / self.jitter_scale) ** 2
                    + np.log(2.0)
                    - np.log(self.jitter_scale)
                    - 0.5 * np.log(2.0 * np.pi)
                )
            return log_prior + log_transform_jacobian(u)

        u = self._starting_point(transforms, dtype)
        if jitter:
            # A tenth of the prior scale: away from the jitter = 0 boundary the
            # exponential cannot reach, but small enough not to bias the fit.
            u = jnp.concatenate([u, jnp.array([np.log(0.1)], dtype=dtype)])

        # SMC's proposal needs a good mode, not a converged one, and a
        # retrieval objective that is still chasing a 1e-10 gradient can spend
        # most of the run doing it. The posterior comes from the particles, so
        # only SMC relaxes the stopping test.
        fit_tolerance = (
            self.smc_fit_tolerance
            if self.sampler == "smc"
            else self.gradient_tolerance
        )
        fit_iterations = (
            self.smc_max_iterations
            if self.sampler == "smc"
            else self.max_iterations
        )

        def run(u0: Array) -> t.Tuple[Array, Array, Array, Array, Array]:
            """Run the whole fit as one compiled program.

            The L-BFGS step, its line search and the stopping test all live
            inside the loop, so the optimiser costs a device round trip per
            step rather than a python callback per step.

            Parameters
            ----------
            u0:
                Unconstrained starting point

            Returns
            -------
            u_map:
                Unconstrained optimum

            gradient_norm:
                Infinity norm of the gradient at the last step it was checked

            steps:
                Number of optimiser steps taken

            line_search_steps:
                Number of trial points the line search evaluated while doing so

            """
            solver = optax.lbfgs(
                learning_rate=1.0,
                memory_size=self.memory_size,
                scale_init_precond=self.scale_init_precond,
                linesearch=optax.scale_by_zoom_linesearch(
                    max_linesearch_steps=self.max_lbfgs_iterations
                ),
            )
            # The line search asks only for the objective at each trial point
            # and gets the directional derivative by linearising it, so a trial
            # costs a forward pass rather than a forward and a backward one.
            # This reuses the value and gradient stored at the last accepted
            # point instead of recomputing them.
            value_and_grad = optax.value_and_grad_from_state(mode_objective)
            zero = jnp.zeros((), dtype=jnp.int32)

            def condition(carry):
                _, _, gradient_norm, steps, _, _, stale = carry
                return (
                    (gradient_norm > fit_tolerance)
                    & (steps < fit_iterations)
                    & (stale < _FIT_PLATEAU_STEPS)
                )

            def body(carry):
                (
                    u_current,
                    state,
                    gradient_norm,
                    steps,
                    trials,
                    previous_value,
                    stale,
                ) = carry
                value, gradient = value_and_grad(u_current, state=state)
                # A non-finite model evaluation can produce an enormous
                # gradient; clipping it keeps the line search from stepping
                # across the whole prior.
                gradient = jnp.clip(
                    gradient, -_GRADIENT_CLIP, _GRADIENT_CLIP
                )
                updates, new_state = solver.update(
                    gradient,
                    state,
                    u_current,
                    value=value,
                    grad=gradient,
                    value_fn=mode_objective,
                )
                u_next = optax.apply_updates(u_current, updates)
                taken = jnp.asarray(
                    optax.tree.get(state, "num_linesearch_steps"), dtype=jnp.int32
                )
                new_norm = jnp.linalg.norm(gradient, ord=jnp.inf)
                # A start that has already converged is frozen. Under vmap the
                # batched loop stops only once the slowest start is done, and
                # without this the extra steps would keep moving the starts that
                # finished first away from their own optimum.
                active = (gradient_norm > fit_tolerance) & (
                    steps < fit_iterations
                )
                u_next = jnp.where(active, u_next, u_current)
                new_state = jax.tree.map(
                    lambda new, old: (
                        jnp.where(active, new, old)
                        if isinstance(new, jax.Array)
                        else new
                    ),
                    new_state,
                    state,
                )
                # A plateau above the gradient tolerance is the usual ending of
                # a retrieval fit. Counting consecutive non-improving steps is
                # what stops it there instead of at the iteration limit, which
                # on a far starting point can be thousands of line-search
                # trials.
                improvement = previous_value - value
                threshold = _FIT_PLATEAU_REL_TOL * jnp.maximum(
                    1.0, jnp.abs(value)
                )
                stale_next = jnp.where(
                    active & (improvement <= threshold),
                    stale + 1,
                    jnp.zeros_like(stale),
                )
                return (
                    u_next,
                    new_state,
                    new_norm,
                    steps + 1,
                    trials + taken,
                    value,
                    stale_next,
                )

            # The initial gradient norm is infinite so that the fit always
            # takes at least one step, whatever the starting point. The initial
            # previous value is infinite so the first step is never a plateau.
            fitted = jax.lax.while_loop(
                condition,
                body,
                (
                    u0,
                    solver.init(u0),
                    jnp.array(jnp.inf, dtype=dtype),
                    zero,
                    zero,
                    jnp.array(jnp.inf, dtype=dtype),
                    zero,
                ),
            )
            return fitted[:5]

        def run_starts(starts: Array) -> t.Tuple[t.Any, ...]:
            """Fit every starting point and return all of them.

            :func:`jax.lax.map` runs the starts one after another inside the
            compiled program. A :func:`jax.vmap` would batch them, but a
            batched ``while_loop`` stops only when the slowest start has
            finished and its extra iterations are not worth the risk of moving
            a converged start off its optimum, so each start gets its own loop.

            Every start is returned rather than only the best one: the SMC
            mixture proposal needs the other modes, and picking the best in
            numpy afterwards costs nothing.
            """
            u_maps, states, gradient_norms, steps, trials = jax.lax.map(
                run, starts
            )
            scores = jax.lax.map(mode_objective, u_maps)
            return u_maps, states, gradient_norms, steps, trials, scores

        def run_starts_adam(
            starts: Array, iterations: int
        ) -> t.Tuple[t.Any, ...]:
            """Fit every starting point with Adam instead of L-BFGS.

            Adam needs no line search and keeps no curvature history, so the
            program that gets compiled is the model forward and backward plus
            elementwise updates, rather than a loop around a nested search that
            traces the model again. That nesting is what makes the L-BFGS
            program take a quarter of an hour to compile on a large atmosphere.

            Parameters
            ----------
            starts:
                Unconstrained starting points

            iterations:
                Adam steps per start. The mode search passes its full budget;
                the stall polish passes a small one because it runs serially on
                the fitting rank.

            Returns
            -------
            :obj:`tuple`
                Best point, ``None`` for the missing curvature state, its
                gradient norm, the steps taken, no line-search trials, and its
                objective
            """
            solver = optax.adam(_SMC_ADAM_STEP)

            def one_start(u0: Array) -> t.Tuple[Array, Array, Array]:
                def body(_: t.Any, carry: t.Any) -> t.Any:
                    point, state = carry
                    gradient = jnp.clip(
                        jax.grad(mode_objective)(point),
                        -_GRADIENT_CLIP,
                        _GRADIENT_CLIP,
                    )
                    updates, state = solver.update(gradient, state, point)
                    return optax.apply_updates(point, updates), state

                point, _ = jax.lax.fori_loop(
                    0, iterations, body, (u0, solver.init(u0))
                )
                gradient = jnp.clip(
                    jax.grad(mode_objective)(point),
                    -_GRADIENT_CLIP,
                    _GRADIENT_CLIP,
                )
                return (
                    point,
                    jnp.linalg.norm(gradient, ord=jnp.inf),
                    mode_objective(point),
                )

            u_maps, gradient_norms, scores = jax.lax.map(one_start, starts)
            return (
                u_maps,
                None,
                gradient_norms,
                jnp.full(
                    (starts.shape[0],), iterations, dtype=jnp.int32
                ),
                jnp.zeros((starts.shape[0],), dtype=jnp.int32),
                scores,
            )

        if self.n_starts > 1:
            key = jax.random.PRNGKey(0 if self.seed is None else int(self.seed))
            if self.n_scout > 0:
                starts = self._scout_starts(
                    key, u, log_prior_u, log_likelihood_u, mode_objective, dtype
                )
            else:
                noise = jax.random.normal(
                    key, (self.n_starts, u.shape[0]), dtype=dtype
                )
                # The first start is always the point the input file holds.
                noise = noise.at[0].set(0.0)
                starts = u[None, :] + self.start_scale * noise
        else:
            starts = u[None, :]

        hessian_function = (
            nuts_objective if self.sampler in ("nuts", "smc") else objective
        )
        hessian_of = jax.jit(jax.hessian(hessian_function), device=self.device)
        transform_of = jax.jit(parameters_of, device=self.device)
        jacobian_of = jax.jit(jax.jacobian(parameters_of), device=self.device)

        def log_like_of(theta: Array, obs: Array, err: Array) -> Array:
            """Log likelihood with the observation as an explicit argument."""
            return atmosphere.log_likelihood(theta, data=obs, error=err)

        log_likelihood_of = jax.jit(log_like_of, device=self.device)
        solve = jax.jit(
            run_starts
            if self.smc_fit == "lbfgs"
            else (lambda values: run_starts_adam(values, fit_iterations)),
            device=self.device,
        )

        # ``solve`` runs the starts one after another, so a four-start fit is
        # four times the wall time of one start. On the cluster layout every
        # rank already owns a slice of the nodes, so each rank fits one start
        # and the results are combined: four starts on four ranks cost one
        # start, not four. The merge is a plain concatenation in rank order and
        # every rank builds the same global arrays, so the NUTS ranks (which
        # all fit) and the SMC root rank (which owns the mixture) agree without
        # another broadcast. With n_starts == 1 the old path is unchanged.
        distributed_starts = (
            size > 1
            and self.n_starts > 1
            and self.smc_fit != "none"
            and (mpi_smc or mpi_nuts)
        )
        distributed_fit_time = 0.0
        if distributed_starts:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
            # Start i goes to rank i modulo the rank count, in increasing
            # order on each rank. With four starts on eight ranks the last four
            # ranks contribute nothing but still join the gather.
            my_starts = np.flatnonzero(
                np.arange(self.n_starts) % size == rank
            )
            shard_started = time.perf_counter()
            if my_starts.size:
                (
                    shard_maps,
                    shard_states,
                    shard_norms,
                    shard_steps,
                    shard_trials,
                    shard_scores,
                ) = jax.block_until_ready(
                    solve(starts[jnp.asarray(my_starts)])
                )
                payload = (
                    my_starts,
                    np.asarray(shard_maps, dtype=float),
                    None
                    if shard_states is None
                    else jax.tree.map(np.asarray, shard_states),
                    np.asarray(shard_norms, dtype=float),
                    np.asarray(shard_steps, dtype=np.int64),
                    np.asarray(shard_trials, dtype=np.int64),
                    np.asarray(shard_scores, dtype=float),
                )
            else:
                payload = (
                    my_starts,
                    np.empty((0, u.shape[0]), dtype=float),
                    None,
                    np.empty(0, dtype=float),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=float),
                )
            shards = comm.allgather(payload)
            # The gather is what waits for the slowest start, so the wall time
            # of the distributed fit is measured after it.
            distributed_fit_time = time.perf_counter() - shard_started
            (
                distributed_maps,
                distributed_states,
                distributed_norms,
                distributed_steps,
                distributed_trials,
                distributed_scores,
            ) = _merge_start_shards(shards, u.shape[0])
            if rank == 0:
                self.info(
                    "Mode fit: the %d starts are split over %d rank(s); each "
                    "rank fits one and the results are combined",
                    self.n_starts,
                    sum(
                        1
                        for shard in shards
                        if np.asarray(shard[0]).size > 0
                    ),
                )

        u_map: t.Optional[Array] = None
        lbfgs_state: t.Any = None
        # Every start is kept so the SMC mixture can be built from the modes
        # they found; only the best one is used by the other samplers.
        start_maps: t.Optional[npt.NDArray[np.float64]] = None
        start_scores: t.Optional[npt.NDArray[np.float64]] = None
        modes: t.Optional[t.Dict[str, t.Any]] = None
        # infinite until the fit runs, so the proposal falls back to the
        # Laplace Hessian on any rank that did not fit
        fit_gradient_norm = float("inf")
        # ``smc_fit = none`` has nothing to fit: the run tempers from the prior,
        # so the mode search, its gradient and the program that compiles it are
        # all skipped and the input file's point is reported as the map.
        no_fit = self.sampler == "smc" and self.smc_fit == "none"
        if fit_on_this_rank and no_fit:
            started = time.perf_counter()
            transform_of.lower(u).compile()
            log_likelihood_of.lower(u[: self._n_physical], data, error).compile()
            self.compile_time = time.perf_counter() - started
            self.iterations = 0
            self.function_evaluations = 0
            self.gradient_evaluations = 0
            self.fit_time = 0.0
            u_map = u
            theta_full = transform_of(u)
            self._map = np.asarray(theta_full[: self._n_physical]).copy()
            if jitter:
                self._jitter_map = float(theta_full[self._n_physical])
                error_effective = np.sqrt(
                    np.asarray(error) ** 2 + self._jitter_map**2
                )
            else:
                self._jitter_map = None
                error_effective = error
            self._log_likelihood = float(
                log_likelihood_of(
                    theta_full[: self._n_physical], data, error_effective
                )
            )
            self._log_posterior = -float(objective(u))
            self.info(
                "SMC: no mode fit (smc_fit = none): the run tempers from the "
                "prior and the reported map is the input file's point at "
                "log L %.2f",
                self._log_likelihood,
            )
        elif fit_on_this_rank:
            # Tracing and compiling is a one off cost that no eager
            # implementation pays, so it is measured separately and reported:
            # it is paid once per fit here and once per process if the
            # compiled functions stayed alive. Every shape the fit will use is
            # compiled now, so that the times below are execution times rather
            # than hidden compilation.
            draws = jnp.zeros((self.num_samples, u.shape[0]), dtype=dtype)
            started = time.perf_counter()
            if not distributed_starts:
                solve.lower(starts).compile()
            transform_of.lower(u).compile()
            transform_of.lower(draws).compile()
            log_likelihood_of.lower(u[: self._n_physical], data, error).compile()
            if self.sampler == "laplace":
                # These two are only used by the Laplace covariance and its
                # push forward to parameter space. Every other sampler builds
                # its own Hessian from the objective with the transform
                # Jacobian, so compiling these programs here would be paid for
                # nothing.
                hessian_of.lower(u).compile()
                jacobian_of.lower(u).compile()
            self.compile_time = time.perf_counter() - started

            if distributed_starts:
                # Every rank already holds the same merged start arrays; the
                # solve and its compile are in ``distributed_fit_time``.
                (
                    u_maps_all,
                    states_all,
                    gradient_norms_all,
                    steps_all,
                    trials_all,
                    scores_all,
                ) = (
                    jnp.asarray(distributed_maps),
                    distributed_states,
                    jnp.asarray(distributed_norms),
                    jnp.asarray(distributed_steps),
                    jnp.asarray(distributed_trials),
                    jnp.asarray(distributed_scores),
                )
                self.fit_time = distributed_fit_time
            else:
                started = time.perf_counter()
                # JAX dispatches asynchronously, so the result is waited on
                # here: the optimiser loop runs on the device and the wall
                # clock only measures it once something asks for the value.
                (
                    u_maps_all,
                    states_all,
                    gradient_norms_all,
                    steps_all,
                    trials_all,
                    scores_all,
                ) = jax.block_until_ready(solve(starts))
                self.fit_time = time.perf_counter() - started

            # A quasi-Newton fit on the cloud boundary can stall at a kink of
            # the piecewise-linear layer window: the line search keeps returning
            # the same point and the gradient stays large. Adam needs no line
            # search, so it is run once from each stalled L-BFGS point and the
            # better of the two is kept. Only the stalled starts pay for it.
            gradient_norms_np = np.asarray(gradient_norms_all)
            use_adam = np.zeros(gradient_norms_np.shape, dtype=bool)
            fallback_threshold = max(1e-3, 100.0 * fit_tolerance)
            stalled_mask = gradient_norms_np > fallback_threshold
            stalled_norm = float(np.max(gradient_norms_np))
            stalled_total = int(np.count_nonzero(stalled_mask))
            if self.smc_fit == "lbfgs" and stalled_mask.any():
                stalled_idx = np.flatnonzero(stalled_mask)
                # The polish is serial on this rank; every other rank waits at
                # the broadcast. Only the best-scoring stalled starts can win
                # the selection or seed a mode, so the rest are not polished.
                stalled_idx = stalled_idx[
                    np.argsort(np.asarray(scores_all)[stalled_idx])
                ][:_ADAM_POLISH_STARTS]
                adam_started = time.perf_counter()
                adam_solve = jax.jit(run_starts_adam, device=self.device)
                (
                    adam_maps,
                    _,
                    adam_gradient_norms,
                    adam_steps,
                    adam_trials,
                    adam_scores,
                ) = jax.block_until_ready(
                    adam_solve(
                        u_maps_all[jnp.asarray(stalled_idx)],
                        _ADAM_POLISH_STEPS,
                    )
                )
                self.fit_time += time.perf_counter() - adam_started
                # Take the Adam point only when it both lowers the objective and
                # does not leave a worse gradient. An Adam point that merely
                # wanders to a lower value with a larger gradient has no usable
                # curvature for the proposal.
                take = (np.asarray(adam_scores) < np.asarray(scores_all)[stalled_idx]) & (
                    np.asarray(adam_gradient_norms)
                    <= np.maximum(gradient_norms_np[stalled_idx], 1.0)
                )
                accepted = stalled_idx[take]
                if accepted.size:
                    picked = jnp.asarray(take)
                    places = jnp.asarray(accepted)
                    u_maps_all = u_maps_all.at[places].set(adam_maps[picked])
                    gradient_norms_all = gradient_norms_all.at[places].set(
                        adam_gradient_norms[picked]
                    )
                    steps_all = steps_all.at[places].set(adam_steps[picked])
                    trials_all = trials_all.at[places].set(adam_trials[picked])
                    scores_all = scores_all.at[places].set(adam_scores[picked])
                    use_adam[accepted] = True
                self.info(
                    "Mode fit: L-BFGS stalled at gradient %.2e; Adam polish "
                    "improved %d of %d stalled starts (the %d best-scoring)",
                    stalled_norm,
                    int(accepted.size),
                    stalled_total,
                    int(stalled_idx.size),
                )

            # The launcher is a pure function, so choosing the best start on the
            # host costs one gather instead of a second compiled reduction.
            scores_np = np.asarray(scores_all)
            # A start that ended with its gradient at the clip is sitting on a
            # kink, not a mode; it can still have the lowest objective and be
            # chosen as the proposal centre, which is how a stalled start can
            # win over the converged one. Such starts are only used when every
            # start is clipped.
            norms_np = np.asarray(gradient_norms_all, dtype=float)
            unclipped = norms_np < 0.99 * _GRADIENT_CLIP
            candidates = np.flatnonzero(unclipped)
            if candidates.size == 0:
                candidates = np.arange(scores_np.size)
            best = int(candidates[np.argmin(scores_np[candidates])])
            u_map = u_maps_all[best]
            if states_all is None or bool(use_adam[best]):
                # The L-BFGS history belongs to the L-BFGS point; an Adam point
                # has no curvature state of its own, so the Hessian is used.
                lbfgs_state = None
            else:
                lbfgs_state = jax.tree.map(lambda leaf: leaf[best], states_all)
            gradient_norm = gradient_norms_all[best]
            steps = steps_all[best]
            trials = trials_all[best]
            score = scores_all[best]
            if self.n_starts > 1:
                start_maps = np.asarray(u_maps_all, dtype=float)
                start_scores = scores_np

            self.iterations = int(steps)
            self.function_evaluations = int(steps + trials)
            self.gradient_evaluations = int(steps)
            fit_gradient_norm = float(gradient_norm)
            # Compiling the fit graph is the longest single compile of the run
            # and XLA warns on it; saying what it cost, on which rank, and
            # whether the fit then converged separates "slow compiler" from
            # "slow model" and shows whether more than one rank is fitting.
            self.info(
                "Mode fit on rank %d: %d steps in %.0f s after %.0f s of "
                "compilation, gradient %.2e (%s)",
                rank,
                self.iterations,
                self.fit_time,
                self.compile_time,
                fit_gradient_norm,
                "converged"
                if fit_gradient_norm <= fit_tolerance
                else (
                    "stopped at the step limit"
                    if self.iterations >= fit_iterations
                    else "stopped on a plateau"
                ),
            )
            if self.iterations >= fit_iterations and (
                float(gradient_norm) > fit_tolerance
            ):
                # The objective of a retrieval is flat enough that most fits
                # stop here rather than on the gradient tolerance. Saying so is
                # the difference between "this is the mode" and "this is as far
                # as the fit got"; the point returned is the best one it found.
                # The worst component names the parameter that is not settling,
                # which on a cloud retrieval is usually a piecewise-linear cloud
                # boundary rather than a smooth curvature direction.
                gradient_at_map = np.asarray(
                    jax.jit(jax.grad(mode_objective), device=self.device)(u_map)
                )
                worst = int(np.argmax(np.abs(gradient_at_map)))
                self.warning(
                    "The quasi-Newton fit reached its iteration limit after %d "
                    "steps with gradient norm %.3e, above the tolerance %.3e "
                    "(largest component %s = %.3e)",
                    self.iterations,
                    float(gradient_norm),
                    fit_tolerance,
                    self.fit_names[worst],
                    float(gradient_at_map[worst]),
                )

            theta_full = transform_of(u_map)
            self._map = np.asarray(theta_full[: self._n_physical]).copy()
            if jitter:
                self._jitter_map = float(theta_full[self._n_physical])
                # Host arithmetic: four operations on a vector of the length of
                # the data, which are cheaper to compute than to dispatch.
                error_effective = np.sqrt(
                    np.asarray(error) ** 2 + self._jitter_map**2
                )
            else:
                self._jitter_map = None
                error_effective = error
            self._log_likelihood = float(
                log_likelihood_of(
                    theta_full[: self._n_physical], data, error_effective
                )
            )
            # The compiled fit already returned the negative log posterior at
            # the point it kept, so it does not have to be evaluated again:
            # calling ``objective`` here would run the whole atmosphere
            # eagerly, which costs a small compilation per operation rather
            # than a dispatch.
            self._log_posterior = -float(score)

        started = time.perf_counter()
        if self.sampler == "smc":
            if fit_on_this_rank:
                # The mode and its covariance are the proposal for the
                # particles, so a covariance is needed even when the run ends in
                # the importance-sampling shortcut and never takes a gradient.
                # The Hessian costs one model gradient per fitted parameter -
                # the most expensive step of the setup - and a converged fit
                # already carries an inverse-Hessian approximation from its own
                # updates, so that one is used first and the Hessian is only
                # computed when the fit did not converge or its history is
                # unusable. The proposal ESS in the log says whether the
                # approximation held.
                covariance_u = None
                lbfgs_covariance = None
                if self.smc_metric != "hessian" and lbfgs_state is not None:
                    candidate = self._lbfgs_covariance(lbfgs_state, u.shape[0])
                    if candidate is not None and (
                        self.smc_metric == "lbfgs"
                        or (
                            fit_gradient_norm <= fit_tolerance
                            and self._is_usable_covariance(candidate)
                        )
                    ):
                        covariance_u = candidate
                        lbfgs_covariance = candidate
                        self.info(
                            "SMC: proposal and metric from the L-BFGS inverse "
                            "Hessian (fit gradient norm %.2e, tolerance %.2e), "
                            "so the Laplace Hessian is not computed",
                            fit_gradient_norm,
                            fit_tolerance,
                        )
                if covariance_u is None and self.smc_fit in ("adam", "none"):
                    # No Hessian and no L-BFGS history: the proposal starts from
                    # the prior scale in unconstrained space, where it is the
                    # unit matrix, and the particles carry the metric from
                    # stage to stage.
                    covariance_u = np.eye(u.shape[0])
                    self.info(
                        "SMC: no curvature from the mode fit, so the proposal "
                        "and the first stages use the prior scale and the HMC "
                        "metric follows the particles"
                    )
                full_hessian = None
                if covariance_u is None:
                    full_hessian = np.asarray(hessian_of(u_map))
                    covariance, variance_scale = self._covariance_from_hessian(
                        full_hessian
                    )
                    covariance_u = covariance * variance_scale
                    if not self._is_usable_covariance(covariance_u):
                        if lbfgs_state is not None:
                            lbfgs_covariance = self._lbfgs_covariance(
                                lbfgs_state, u.shape[0]
                            )
                if self.prior_dominated_sigma and covariance_u is not None:
                    # The data curvature is the full Hessian minus its prior and
                    # Jacobian part; a direction it does not constrain has the
                    # prior as its posterior, and the prior's variance is the
                    # right whitening there.
                    if full_hessian is None:
                        full_hessian = np.asarray(hessian_of(u_map))
                    prior_hessian = np.asarray(
                        jax.jit(jax.hessian(log_prior_u), device=self.device)(u_map)
                    )
                    covariance_u = self._adjust_for_prior_dominated(
                        full_hessian, prior_hessian, np.asarray(covariance_u)
                    )
                # The multi-start fits that landed in different basins become
                # the components of the SMC proposal. Building it before the
                # pilot lets the pilot be skipped: a mixture already carries the
                # multi-modality that a single NUTS pilot cannot describe.
                if (
                    self.smc_modes > 1
                    and start_maps is not None
                    and start_scores is not None
                    and start_maps.shape[0] > 1
                ):
                    modes = self._mode_mixture_from_starts(
                        start_maps,
                        start_scores,
                        nuts_objective,
                        log_prior_u,
                    )
                # The pilot is a short NUTS run whose sample covariance replaces
                # the local Hessian. It runs on the fitting rank only, so a
                # multi-node SMC gets the same proposal as a single-node run.
                if (
                    modes is None
                    and self.pilot_samples > 0
                    and covariance_u is not None
                    and self._is_usable_covariance(covariance_u)
                ):
                    pilot_covariance, pilot_info = self._pilot_covariance(
                        nuts_objective, u_map, np.asarray(covariance_u)
                    )
                    if pilot_covariance is not None:
                        covariance_u = pilot_covariance
                        self._pilot_parameters = pilot_info
                self._u_covariance = covariance_u
            else:
                covariance_u = None
                lbfgs_covariance = None
            if mpi_smc:
                # The proposal, the metric and every result of the mode fit are
                # small; send them once and let every rank run the same
                # particle state with a shard of the likelihood and gradients.
                setup = None
                if rank == 0:
                    setup = {
                        "u_map": np.asarray(u_map),
                        "covariance_u": np.asarray(covariance_u),
                        "lbfgs_covariance": lbfgs_covariance,
                        "modes": modes,
                        "scout_components": self._scout_proposal_components(
                            np.asarray(covariance_u)
                        ),
                        "map": self._map,
                        "log_likelihood": self._log_likelihood,
                        "log_posterior": self._log_posterior,
                        "jitter_map": self._jitter_map,
                        "iterations": self.iterations,
                        "function_evaluations": self.function_evaluations,
                        "gradient_evaluations": self.gradient_evaluations,
                        "compile_time": self.compile_time,
                        "fit_time": self.fit_time,
                    }
                setup = broadcast(setup)
                u_map = jnp.asarray(setup["u_map"], dtype=dtype)
                covariance_u = jnp.asarray(setup["covariance_u"], dtype=dtype)
                lbfgs_covariance = setup["lbfgs_covariance"]
                modes = setup["modes"]
                self._scout_components = setup["scout_components"]
                self._scout_components_shared = True
                self._u_covariance = covariance_u
                self._map = setup["map"]
                self._log_likelihood = setup["log_likelihood"]
                self._log_posterior = setup["log_posterior"]
                self._jitter_map = setup["jitter_map"]
                self.iterations = setup["iterations"]
                self.function_evaluations = setup["function_evaluations"]
                self.gradient_evaluations = setup["gradient_evaluations"]
                self.compile_time = setup["compile_time"]
                self.fit_time = setup["fit_time"]
            self._samples, self._weights = self._run_smc(
                log_prior_u,
                log_likelihood_u,
                transform_of,
                u_map,
                covariance_u,
                lbfgs_covariance,
                modes,
            )
            self._median = np.array(
                [
                    quantile_corner(
                        self._samples[:, index], [0.5], weights=self._weights
                    )[0]
                    for index in range(self._n_physical)
                ]
            )
            if np.count_nonzero(self._weights) > 1:
                self._covariance = np.atleast_2d(
                    np.cov(self._samples, rowvar=False, aweights=self._weights)
                )
            else:
                self._covariance = np.zeros(
                    (self._n_physical, self._n_physical), dtype=float
                )
        else:
            if self.sampler == "nuts":
                # The mass matrix has to describe the same density the sampler
                # targets, so the Hessian here includes the transform Jacobian.
                full_hessian = np.asarray(hessian_of(u_map))
                covariance, variance_scale = self._covariance_from_hessian(
                    full_hessian
                )
                if self.prior_dominated_sigma and variance_scale > 0.0:
                    prior_hessian = np.asarray(
                        jax.jit(jax.hessian(log_prior_u), device=self.device)(u_map)
                    )
                    covariance_u = self._adjust_for_prior_dominated(
                        full_hessian,
                        prior_hessian,
                        np.asarray(covariance) * variance_scale,
                    )
                    covariance = covariance_u / variance_scale
            else:
                covariance, variance_scale = self._laplace_covariance(
                    hessian_of, u_map
                )
            self._u_covariance = np.asarray(covariance) * variance_scale
            if self.sampler == "nuts" and self.pilot_samples > 0:
                scale = float(variance_scale)
                if scale > 0.0:
                    pilot_covariance, pilot_info = self._pilot_covariance(
                        nuts_objective,
                        u_map,
                        np.asarray(covariance) * scale,
                    )
                    if pilot_covariance is not None:
                        covariance = pilot_covariance / scale
                        self._u_covariance = pilot_covariance
                        self._pilot_parameters = pilot_info
            if self.sampler == "nuts":
                self._samples = self._run_nuts(
                    nuts_objective,
                    u_map,
                    covariance,
                    variance_scale,
                    transform_of,
                )
                # NUTS draws from the posterior itself, so its draws carry
                # equal weight.
                self._median = np.median(self._samples, axis=0)
                if self._samples.shape[0] > 1:
                    self._covariance = np.atleast_2d(
                        np.cov(self._samples, rowvar=False)
                    )
                else:
                    self._covariance = np.zeros(
                        (self._n_physical, self._n_physical), dtype=float
                    )
            else:
                draws_full = self._draw_samples(
                    u_map, covariance, variance_scale, transform_of
                )
                draws_full = np.asarray(draws_full)
                self._samples = draws_full[:, : self._n_physical].copy()
                self._weights = None
                self._median = np.median(self._samples, axis=0)
                full_covariance = self._parameter_covariance(
                    covariance, variance_scale, jacobian_of, u_map
                )
                self._covariance = np.asarray(full_covariance)[
                    : self._n_physical, : self._n_physical
                ].copy()
        self.laplace_time = time.perf_counter() - started

        if nprocs() > 1:
            self._broadcast_fit()

    def _broadcast_fit(self) -> None:
        """Send the fitted posterior from the root rank to the other ranks.

        The payload is the posterior itself - mode, draws, covariance and the
        fitted nuisance values - plus the counters that describe the fit. It
        is a few thousand floats, so broadcasting it costs far less than a
        second copy of the atmosphere or a second compilation.
        """
        from taurex.mpi import broadcast

        broadcast({name: getattr(self, name) for name in _BROADCAST_FIT_FIELDS})

    def _receive_fit(self) -> None:
        """Take the fitted posterior broadcast by the root rank."""
        from taurex.mpi import broadcast

        payload = broadcast(None)
        for name, value in payload.items():
            setattr(self, name, value)

    def _mode_mixture_from_starts(
        self,
        start_maps: npt.NDArray[np.float64],
        start_scores: npt.NDArray[np.float64],
        nuts_objective: t.Callable[[Array], Array],
        log_prior_fn: t.Callable[[Array], Array],
    ) -> t.Optional[t.Dict[str, t.Any]]:
        """Build a mixture proposal from the distinct modes of a multi-start fit.

        A single Student-t around one mode is the wrong proposal for a
        posterior split between a cloudy and a clear solution: it puts almost
        no mass in the second basin, the importance weights collapse onto one
        particle, and SMC falls back to a tempering ladder that costs many
        times a nested run. The extra starts of a multi-start already found
        the other basins, so this turns them into a Gaussian-mixture proposal
        whose components are weighted by the posterior density at each mode.

        The modes are the fitted starts, not fresh searches; the only extra
        computation is one Hessian per start, which is ``nparams`` model
        gradients and small next to the likelihood sweeps of a single SMC
        stage. A start that converged to an already kept basin is merged by
        ``smc_mode_merge``, so repeated starts do not split the proposal.

        Parameters
        ----------
        start_maps:
            Fitted unconstrained points, shape ``(n_starts, dimension)``

        start_scores:
            Objective at those points (negative log posterior without the
            transform Jacobian), shape ``(n_starts,)``

        nuts_objective:
            Negative log posterior density with the transform Jacobian

        log_prior_fn:
            Log prior density in ``u``, for the prior-dominated adjustment

        Returns
        -------
        :obj:`dict` or None
            ``u``, ``cov`` and ``weights`` of the mixture, or ``None`` when
            fewer than two distinct usable modes were found and the caller
            should keep the single-mode proposal.
        """
        import scipy.special as scipy_special

        u_maps = np.asarray(start_maps, dtype=float)
        scores = np.asarray(start_scores, dtype=float)
        if u_maps.ndim != 2 or u_maps.shape[0] < 2:
            return None
        # A start that stalled far from the optimum is not another basin even if
        # its clipped Hessian is broad; ignore anything this many nats worse at
        # its own point than the best start.
        score_window = float(np.min(scores)) + 30.0

        hessian_of = jax.jit(jax.hessian(nuts_objective), device=self.device)
        posterior_of = jax.jit(nuts_objective, device=self.device)
        prior_hessian_of = (
            jax.jit(jax.hessian(log_prior_fn), device=self.device)
            if self.prior_dominated_sigma
            else None
        )

        log_masses: t.List[float] = []
        covariances: t.List[t.Optional[npt.NDArray[np.float64]]] = []
        for point in u_maps:
            hessian = np.asarray(hessian_of(jnp.asarray(point)))
            covariance, variance_scale = self._covariance_from_hessian(hessian)
            covariance = np.asarray(covariance, dtype=float) * variance_scale
            if self.prior_dominated_sigma and prior_hessian_of is not None:
                covariance = self._adjust_for_prior_dominated(
                    hessian,
                    np.asarray(prior_hessian_of(jnp.asarray(point))),
                    covariance,
                )
            covariance = 0.5 * (covariance + covariance.T)
            if not self._is_usable_covariance(covariance):
                covariances.append(None)
                log_masses.append(float("-inf"))
                continue
            # The component weight is the posterior height at the mode. The
            # Gaussian volume is deliberately left out: a start that has not
            # converged can have a broad clipped covariance whose volume would
            # dominate the genuine modes. Any positive weights keep the
            # importance estimate exact; the heights only make it efficient.
            covariances.append(covariance)
            log_masses.append(-float(posterior_of(jnp.asarray(point))))

        masses = np.asarray(log_masses, dtype=float)
        order = np.argsort(-masses)
        chosen: t.List[int] = []
        for index in order:
            if covariances[index] is None or scores[index] > score_window:
                continue
            if all(
                np.linalg.norm(u_maps[index] - u_maps[kept])
                > self.smc_mode_merge
                for kept in chosen
            ):
                chosen.append(int(index))
            if len(chosen) >= self.smc_modes:
                break

        if len(chosen) < 2:
            self.info(
                "SMC: the %d starts found only one distinct mode; keeping the "
                "single-mode proposal",
                u_maps.shape[0],
            )
            return None

        log_weights = masses[chosen]
        log_weights = log_weights - scipy_special.logsumexp(log_weights)
        weights = np.exp(log_weights)
        # A start that has not fully converged reports a lower posterior height
        # than the basin it sits in, so a genuine second basin can end up with
        # one particle in a thousand. These are proposal weights, not the answer
        # (SMC reweights against the true target), so each distinct mode is
        # floored at a fraction of an equal share. That keeps the proposal
        # covering every basin the search found without hiding it behind a
        # height that the fit could not reach.
        weights = np.maximum(weights, _SMC_MODE_WEIGHT_FLOOR / len(weights))
        weights = weights / weights.sum()
        self.info(
            "SMC: %d-start search found %d distinct modes for the mixture; "
            "normalised weights %s",
            u_maps.shape[0],
            len(chosen),
            np.array2string(weights, precision=3),
        )
        return {
            "u": u_maps[chosen],
            "cov": np.asarray([covariances[index] for index in chosen]),
            "weights": weights,
            "log_mass": log_weights,
        }

    def _run_smc(
        self,
        log_prior_fn: t.Callable[[Array], Array],
        log_likelihood_fn: t.Callable[[Array], Array],
        transform_of: t.Callable[[Array], Array],
        u_map: Array,
        covariance_u: Array,
        lbfgs_covariance: t.Optional[npt.NDArray[np.float64]] = None,
        modes: t.Optional[t.Dict[str, t.Any]] = None,
    ) -> t.Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Draw posterior samples and the evidence with tempered SMC.

        Sequential Monte Carlo samples

        .. math::

            \\pi_\\beta(u) \\propto p(u) \\, L(u)^\\beta

        and raises :math:`\\beta` from its starting value to one. A tempering
        stage chooses the largest increase of :math:`\\beta` that leaves
        ``smc_target_ess`` of the particles effective, reweights them by the
        likelihood increment, resamples, and moves every particle with the HMC
        kernel. The product of the stage normalising constants is the evidence.

        The starting point is what makes this affordable. With
        ``smc_start='laplace'`` the particles come from a Student-t centred on
        the mode with the Laplace covariance, and the initial weights are
        ``p(u) L(u)^\\beta / q(u)``. The effective sample size of those weights
        decides how much work is left: when the proposal already describes the
        posterior, the weights are the answer and the run spends no gradient
        at all; when it does not, the run starts at the largest
        :math:`\\beta` whose weights are still effective and corrects the rest
        with HMC. Those weights are themselves an importance estimate of the
        evidence, and SMC makes it exact where the proposal fails.

        ``smc_start='prior'`` instead draws from the prior and tempers from
        zero. It reaches modes the proposal cannot, at the price of far more
        stages.

        Parameters
        ----------
        log_prior_fn:
            Log prior density in unconstrained space, Jacobian included

        log_likelihood_fn:
            Log likelihood of one unconstrained vector

        transform_of:
            Compiled map from ``u`` to the parameters

        u_map:
            Location of the mode, the centre of the proposal

        covariance_u:
            Covariance of the unconstrained posterior, the proposal's scale
            and the HMC metric

        modes:
            Optional mixture built from the distinct modes of a multi-start
            fit (``u``, ``cov`` and ``weights``). When present, the proposal
            is a weighted mixture of their Student-t approximations instead of
            the single Gaussian at ``u_map``; ``covariance_u`` still sets the
            HMC metric.

        Returns
        -------
        samples, weights:
            Posterior draws in parameter space with shape
            ``(num_particles, nparams)`` and their normalised weights

        """
        from blackjax.mcmc import hmc as hmc_kernel
        from blackjax.smc import base as smc_base
        from blackjax.smc import ess as smc_ess
        from blackjax.smc import solver as smc_solver
        from blackjax.smc import tempered as smc_tempered
        from blackjax.smc.resampling import systematic
        from scipy import special as scipy_special

        dtype = jnp.float64
        from taurex.mpi import get_rank, nprocs

        rank = get_rank()
        size = nprocs()
        mpi = size > 1
        particles_count = self.num_particles
        dimension = u_map.shape[0]
        if mpi:
            # The particle axis is split into equal contiguous chunks, so the
            # allgather concatenates back into the global order. A count that
            # does not divide is rounded up rather than leaving a rank with an
            # empty shard and a shape of its own to compile.
            if particles_count % size:
                adjusted = ((particles_count + size - 1) // size) * size
                self.info(
                    "SMC: %d particles rounded up to %d so the %d MPI ranks "
                    "split them evenly",
                    particles_count,
                    adjusted,
                    size,
                )
                particles_count = adjusted
            if particles_count < size:
                raise ValueError(
                    f"SMC with {size} MPI ranks needs at least {size} "
                    f"particles, not {particles_count}; raise num_particles"
                )
        chunk = particles_count // size if mpi else particles_count
        local_slice = slice(rank * chunk, (rank + 1) * chunk)

        # Batching the particle axis keeps the working set bounded. The budget
        # has to be generous: one particle holds several ``(nlayers, nwn)``
        # arrays, and a batch of one serialises the whole sampler.
        atmosphere = self.atmosphere
        per_particle = (
            atmosphere.wngrid.dtype.itemsize
            * atmosphere.model.nLayers
            * atmosphere.wngrid.shape[0]
            * _SMC_ARRAYS_PER_PARTICLE
        )
        if self.smc_batch_size is None:
            batch = max(1, _SMC_BATCH_BYTES // max(per_particle, 1))
        else:
            batch = self.smc_batch_size
        batch = min(batch, chunk)
        # ``lax.map(batch_size=batch)`` chunks the particle axis, so the batch
        # has to divide it; with two ranks the shard is half the particles and a
        # batch of 32 divides it, but an odd shard (three ranks) would not.
        while batch > 1 and chunk % batch:
            batch -= 1
        # ``batch_size=0`` asks blackjax for a single vmap over the local
        # chunk, which is the fastest option whenever the memory estimate
        # allows it. A small shard is the case where it does not: the vmap
        # keeps one model working set per particle live at once, and on one
        # core it saves no time, so those shards are evaluated particle by
        # particle.
        if chunk <= _SMC_MAX_VMAP_PARTICLES:
            vectorised_batch = 1
        else:
            vectorised_batch = 0 if batch >= chunk else batch
        def log_likelihood_safe(u: Array) -> Array:
            """Log likelihood with every non-finite value reported as -inf.

            A point the model cannot evaluate has zero density, and ``-inf`` is
            how the weights, the ESS solver and the evidence express that. A
            ``nan`` would instead travel through ``logsumexp`` and set the ESS
            and the evidence of the whole run to ``nan``.
            """
            value = log_likelihood_fn(u)
            return jnp.where(jnp.isfinite(value), value, -jnp.inf)

        batched_likelihood = smc_base.map_fn(
            log_likelihood_safe, vectorised_batch
        )
        if mpi:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD

            # The first call to the likelihood map is a collective, so every
            # rank would compile it at the same instant. Compiling one copy of
            # the model graph is minutes. The ranks can either compile in
            # parallel (they each get their node's cores) or serialise behind
            # rank 0 and rely on the persistent cache. The cache does not
            # always serialise a CPU executable, in which case serialising is
            # pure loss: rank 0 compiles alone and every other rank compiles
            # anyway afterwards. It is therefore opt-in through
            # ``JAX_SMC_WARM_CACHE``, not automatic.
            if jax.config.jax_compilation_cache_dir and os.environ.get(
                "JAX_SMC_WARM_CACHE"
            ):
                if rank == 0:
                    warm_started = time.perf_counter()
                    jax.block_until_ready(
                        batched_likelihood(
                            jnp.zeros((chunk, dimension), dtype=dtype)
                        )
                    )
                    self.info(
                        "SMC: compiled the likelihood map once on rank 0 in "
                        "%.0f s; the other %d rank(s) read it from %s",
                        time.perf_counter() - warm_started,
                        size - 1,
                        jax.config.jax_compilation_cache_dir,
                    )
                comm.Barrier()

            def likelihood_of(
                positions: npt.NDArray[np.float64],
            ) -> npt.NDArray[np.float64]:
                """Log likelihood of the global particles, one shard per rank."""
                local = np.asarray(
                    jax.block_until_ready(
                        batched_likelihood(jnp.asarray(positions[local_slice]))
                    )
                )
                pieces = comm.allgather(np.ascontiguousarray(local))
                return np.concatenate(pieces, axis=0)

        else:
            comm = None

            def likelihood_of(
                positions: npt.NDArray[np.float64],
            ) -> npt.NDArray[np.float64]:
                """Log likelihood of a batch of unconstrained vectors."""
                return np.asarray(
                    jax.block_until_ready(
                        batched_likelihood(jnp.asarray(positions))
                    )
                )

        self.info(
            "SMC: %d particles on %d rank(s), %d per rank, estimated %.0f MB "
            "per particle, batches of %s, HMC %d leapfrogs x %d transition(s)",
            particles_count,
            size,
            chunk,
            per_particle / 1e6,
            "all" if vectorised_batch == 0 else str(vectorised_batch),
            self.smc_hmc_steps,
            self.num_mcmc_steps,
        )
        self.info(
            "SMC: running on %s; the particle axis is the only parallel one, "
            "the leapfrog steps and tempering stages are sequential",
            "JAX's default device" if self.device is None else str(self.device),
        )

        def log_ess(values: npt.NDArray[np.float64]) -> float:
            """Effective sample size of an array of unnormalised log weights."""
            return float(
                np.exp(
                    2.0 * scipy_special.logsumexp(values)
                    - scipy_special.logsumexp(2.0 * values)
                )
            )

        # ``likelihood_of`` is defined above, inside the ``mpi`` branch: on a
        # sharded run it evaluates only this rank's slice and allgathers. It
        # must not be redefined here, or every rank would evaluate the whole
        # particle set during the proposal sweep and the sharding would be dead
        # weight.
        def prior_of(positions: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """Log prior density of a batch, Jacobian included."""
            return np.asarray(
                jax.block_until_ready(jax.vmap(log_prior_fn)(jnp.asarray(positions)))
            )

        key = jax.random.PRNGKey(0 if self.seed is None else int(self.seed))
        key, t_key, prior_key, chi_key, jitter_key, mix_key = jax.random.split(
            key, 6
        )

        covariance_np = np.asarray(covariance_u, dtype=float)
        covariance_np = 0.5 * (covariance_np + covariance_np.T)
        # A parameter pushed to a prior bound makes ``log|d theta / d u|``
        # diverge, and the Hessian then comes back non-finite; a flat
        # direction comes back with a zero scale. Either way the covariance
        # cannot be factored, and the proposal built from it would be garbage.
        # The prior start needs no proposal, so fall back to it with a
        # prior-scale metric instead of crashing in the factorisation.
        prior_variance = np.pi**2 / 3.0
        if np.all(np.isfinite(covariance_np)):
            smallest = float(np.min(np.linalg.eigvalsh(covariance_np)))
        else:
            smallest = float("-inf")
        usable_covariance = smallest > 0.0
        if not usable_covariance and lbfgs_covariance is not None:
            candidate = np.asarray(lbfgs_covariance, dtype=float)
            if self._is_usable_covariance(candidate):
                self.warning(
                    "SMC: the Laplace Hessian is not positive definite "
                    "(smallest eigenvalue %s); using the L-BFGS "
                    "inverse-Hessian approximation for the proposal and the "
                    "metric",
                    smallest,
                )
                covariance_np = candidate
                usable_covariance = True
        if modes is not None and len(modes.get("weights", ())) > 1:
            # The mixture carries its own covariance for every component, so a
            # bad best-mode covariance no longer blocks the proposal.
            usable_covariance = True

        # The proposal is only as good as this covariance: too narrow and the
        # importance weights collapse to one particle (ESS 1), too broad and
        # they are flat. Printing its spectrum is what separates a bad mode fit
        # from a bad covariance when the proposal ESS is low.
        if np.all(np.isfinite(covariance_np)):
            spectrum = np.linalg.eigvalsh(0.5 * (covariance_np + covariance_np.T))
            self.info(
                "SMC: proposal covariance spans %.2e to %.2e in u (ratio %.1e)",
                float(spectrum[0]),
                float(spectrum[-1]),
                float(spectrum[-1] / max(spectrum[0], np.finfo(float).tiny)),
            )

        if not usable_covariance:
            self.warning(
                "SMC: the Laplace covariance is not positive definite "
                "(smallest eigenvalue %s), so no proposal can be built from "
                "it; tempering from the prior with a prior-scale metric",
                smallest,
            )
            covariance_np = prior_variance * np.eye(dimension)
        u_map_np = np.asarray(u_map, dtype=float)

        def prior_positions_of(draw_key: Array) -> npt.NDArray[np.float64]:
            """Draw particles from the prior in unconstrained space.

            A uniform cube pushed through the prior transform is a prior draw
            for every prior type the transforms support; for the jitter the
            prior is half normal on the size, so a normal magnitude is exact.
            The cube is kept just inside its edges because the logit is
            infinite there.
            """
            cube = jax.random.uniform(
                draw_key,
                (particles_count, dimension),
                dtype=dtype,
                minval=1e-6,
                maxval=1.0 - 1e-6,
            )
            positions = np.array(
                np.asarray(jax.scipy.special.logit(cube)), dtype=float, copy=True
            )
            if self.jitter:
                magnitude = np.asarray(
                    jnp.abs(
                        jax.random.normal(
                            jitter_key, (particles_count,), dtype=dtype
                        )
                    )
                )
                positions[:, dimension - 1] = np.log(
                    np.clip(magnitude, 1e-6, None)
                )
            return positions

        start = "prior"
        beta0 = 0.0
        polish = False
        proposal_ess = float(particles_count)
        proposal_scale = 1.0
        k_hat = float("nan")
        log_weights = np.zeros(particles_count, dtype=float)
        log_evidence = 0.0
        log_evidence_variance = 0.0
        log_like: t.Optional[npt.NDArray[np.float64]] = None
        if self.smc_start == "laplace" and usable_covariance:
            # A Student-t with four degrees of freedom has twice the variance
            # of the Gaussian it is centred on and polynomial tails. A pure
            # Gaussian proposal would leave the importance weights unbounded
            # in the tails, and a pure t is still unbounded against a logistic
            # prior; adding a defensive prior share makes the density at least
            # ``_SMC_PRIOR_MIX`` times the prior, so no weight can exceed
            # ``1 / _SMC_PRIOR_MIX`` and the evidence no longer hinges on a
            # few tail draws.
            normal = np.asarray(
                jax.random.normal(
                    t_key, (particles_count, dimension), dtype=dtype
                )
            )
            chi = np.asarray(
                jax.random.chisquare(
                    chi_key, _SMC_PROPOSAL_DOF, (particles_count,), dtype=dtype
                )
            )
            t_whitened = normal * np.sqrt(_SMC_PROPOSAL_DOF / chi)[:, None]
            prior_positions = prior_positions_of(prior_key)

            # The components are the prior and one Student-t per distinct mode.
            # Without a multi-start mixture there is a single mode at ``u_map``,
            # which is the one-Gaussian proposal earlier revisions built; with
            # one, the same code weights the modes by their Laplace mass. One
            # uniform draw fixes each particle's component, so widening the
            # covariance in the ESS search moves only the scale, not the mode.
            if modes is not None:
                mode_u = np.asarray(modes["u"], dtype=float)
                mode_cov = np.asarray(modes["cov"], dtype=float)
                mode_weights = np.asarray(modes["weights"], dtype=float)
                mode_weights = mode_weights / mode_weights.sum()
            else:
                mode_u = u_map_np[None, :]
                mode_cov = covariance_np[None, :, :]
                mode_weights = np.ones(1, dtype=float)
            n_modes = mode_u.shape[0]
            # The HMC metric is the mass-weighted covariance of the real modes;
            # the broad defensive component below is a proposal device and must
            # not widen the metric used to move the particles.
            if n_modes > 1:
                metric_cov = np.einsum("k,kij->ij", mode_weights, mode_cov)
                metric_cov = 0.5 * (metric_cov + metric_cov.T)
                if not self._is_usable_covariance(metric_cov):
                    metric_cov = np.asarray(mode_cov[0], dtype=float)
            else:
                metric_cov = covariance_np
            # The fitted modes are local descriptions of one basin each. The
            # scout has already seen the whole posterior region, so its best
            # draws become broad components as well; on the 50k fit the local
            # mixture alone still left an importance ESS of one particle.
            n_scout_components = 0
            scout_components = self._scout_components
            if scout_components is None and not self._scout_components_shared:
                # Single-rank SMC builds them here; the sharded path received
                # rank 0's copy so every rank uses the same proposal.
                scout_components = self._scout_proposal_components(covariance_np)
            if scout_components is not None:
                scout_u, scout_cov, scout_weights = scout_components
                n_scout_components = scout_u.shape[0]
                mode_weights = mode_weights * (1.0 - _SMC_SCOUT_MIX)
                mode_u = np.vstack([mode_u, scout_u])
                mode_cov = np.concatenate(
                    [
                        mode_cov,
                        np.repeat(
                            scout_cov[None, :, :], n_scout_components, axis=0
                        ),
                    ],
                    axis=0,
                )
                mode_weights = np.concatenate(
                    [mode_weights, _SMC_SCOUT_MIX * scout_weights]
                )
                mode_weights = mode_weights / mode_weights.sum()
            # A prior-scale Student-t at the best mode. The prior share alone is
            # spread over the whole prior volume and rarely lands near a narrow
            # posterior; this component is broad enough to cover a sloppy ridge
            # while still centred where the modes are.
            broad_mix = _SMC_BROAD_MIX
            mode_u = np.vstack([mode_u, u_map_np[None, :]])
            mode_cov = np.concatenate(
                [mode_cov, (prior_variance * np.eye(dimension))[None]], axis=0
            )
            mode_weights = np.concatenate(
                [mode_weights * (1.0 - broad_mix), [broad_mix]]
            )
            mode_weights = mode_weights / mode_weights.sum()
            mode_count = mode_u.shape[0]
            mode_factors = np.linalg.cholesky(mode_cov)
            mode_log_det = np.sum(
                np.log(np.diagonal(mode_factors, axis1=1, axis2=2)), axis=1
            )
            log_prior_weight = np.log(_SMC_PRIOR_MIX)
            log_mode_share = np.log1p(-_SMC_PRIOR_MIX) + np.log(mode_weights)
            component_draw = np.asarray(
                jax.random.uniform(mix_key, (particles_count,), dtype=dtype)
            )
            cumulative = np.cumsum(
                np.concatenate(
                    [[_SMC_PRIOR_MIX], (1.0 - _SMC_PRIOR_MIX) * mode_weights]
                )
            )
            component = np.searchsorted(cumulative, component_draw)
            from_prior = component == 0
            chosen = np.clip(component - 1, 0, mode_count - 1)
            target_count = self.smc_target_ess * particles_count
            polish_count = self.smc_polish_ess * particles_count
            if n_modes > 1 or n_scout_components:
                self.info(
                    "SMC: mixture proposal over %d fitted modes and %d scout "
                    "components (weights %s) plus a prior-scale component "
                    "(%.2f); the prior share stays %.2f",
                    n_modes,
                    n_scout_components,
                    np.array2string(mode_weights[:-1], precision=3),
                    mode_weights[-1],
                    _SMC_PRIOR_MIX,
                )

            _t_normaliser = (
                scipy_special.gammaln(0.5 * (_SMC_PROPOSAL_DOF + dimension))
                - scipy_special.gammaln(0.5 * _SMC_PROPOSAL_DOF)
                - 0.5 * dimension * np.log(_SMC_PROPOSAL_DOF * np.pi)
            )

            def proposal_at(scale: float) -> t.Tuple:
                """Evaluate the mixture proposal with the t scale multiplied.

                ``scale`` inflates every mode's covariance, which is what
                rescues a proposal whose Gaussian is narrower than a curved
                posterior: the heavy tails of the t then cover the region the
                local Hessian missed. One evaluation costs one likelihood
                sweep, against the dozens of tempering stages a rejected
                proposal would otherwise need.
                """
                offsets = np.einsum(
                    "ni,nij->nj", t_whitened * scale, mode_factors[chosen]
                )
                t_positions = mode_u[chosen] + offsets
                positions_s = np.where(
                    from_prior[:, None], prior_positions, t_positions
                )
                log_t = np.empty((positions_s.shape[0], mode_count))
                for index in range(mode_count):
                    whitened = (
                        np.linalg.solve(
                            mode_factors[index],
                            (positions_s - mode_u[index]).T,
                        ).T
                        / scale
                    )
                    quadratic = np.sum(whitened**2, axis=1)
                    log_t[:, index] = (
                        _t_normaliser
                        - 0.5
                        * (_SMC_PROPOSAL_DOF + dimension)
                        * np.log1p(quadratic / _SMC_PROPOSAL_DOF)
                        - mode_log_det[index]
                        - dimension * np.log(scale)
                    )
                log_prior_s = prior_of(positions_s)
                log_proposal_s = scipy_special.logsumexp(
                    np.concatenate(
                        [
                            (log_prior_weight + log_prior_s)[:, None],
                            log_mode_share[None, :] + log_t,
                        ],
                        axis=1,
                    ),
                    axis=1,
                )
                log_like_s = _sanitise_log_likelihood(
                    likelihood_of(positions_s),
                    positions_s,
                    transform_of,
                    f"the proposal start at scale {scale:g}",
                    self.warning,
                )
                log_full_s = log_prior_s + log_like_s - log_proposal_s
                return (
                    positions_s,
                    log_prior_s,
                    log_proposal_s,
                    log_like_s,
                    log_full_s,
                    log_ess(log_full_s),
                    _pareto_khat(log_full_s),
                )

            # A proposal narrower than the posterior collapses the weights onto
            # one particle and hands the run a ladder of tempering stages. A few
            # likelihood sweeps spent widening it are the cheapest way back to
            # the one-stage shortcut, so the scale is chosen by ESS rather than
            # guessed.
            best: t.Optional[t.Tuple] = None
            for scale in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
                candidate = proposal_at(scale)
                if best is None or candidate[5] > best[5]:
                    best, proposal_scale = candidate, scale
                if candidate[5] >= target_count:
                    break
            (
                positions,
                log_prior,
                log_proposal,
                log_like,
                log_full,
                proposal_ess,
                k_hat,
            ) = best
            if n_modes > 1:
                covariance_np = metric_cov
            if proposal_scale != 1.0:
                self.info(
                    "SMC: widened the proposal covariance by %.0f to reach "
                    "ESS %.0f/%d at beta=1",
                    proposal_scale,
                    proposal_ess,
                    particles_count,
                )
            if proposal_ess < polish_count:
                self.warning(
                    "SMC: the proposal was rejected at every covariance scale "
                    "(best ESS %.0f/%d), so the posterior is outside the "
                    "Gaussian's basin - it is multimodal or far more curved "
                    "than the Hessian. The run tempers from the prior and will "
                    "be slow; a nested sampler is the case for this posterior",
                    proposal_ess,
                    particles_count,
                )
            self.info(
                "SMC: mixture proposal ESS %.0f/%d at beta=1 (%.0f needed to "
                "skip the gradient stages), weight tail index k-hat %.2f",
                proposal_ess,
                particles_count,
                target_count,
                k_hat,
            )
            if proposal_ess >= target_count and k_hat <= _SMC_MAX_KHAT:
                log_evidence = float(
                    scipy_special.logsumexp(log_full) - np.log(particles_count)
                )
                log_evidence_variance = (
                    max(particles_count / proposal_ess - 1.0, 0.0) / particles_count
                )
                self._log_evidence = log_evidence
                self._log_evidence_error = float(np.sqrt(log_evidence_variance))
                self._smc_parameters = {
                    "start": "laplace",
                    "beta0": 1.0,
                    "proposal_ess": proposal_ess,
                    "proposal_scale": proposal_scale,
                    "k_hat": k_hat,
                    "stages": 0,
                    "gradient_evaluations": 0,
                    "batch_size": batch,
                    "hmc_steps": self.smc_hmc_steps,
                    "polish": False,
                    "ranks": size,
                    "particles": particles_count,
                }
                weights = np.exp(
                    log_full - scipy_special.logsumexp(log_full)
                )
                self.info(
                    "SMC: the Laplace/prior mixture keeps ESS %.0f/%d, so its "
                    "weighted particles are the posterior and the evidence; "
                    "no tempering or gradient is spent",
                    proposal_ess,
                    particles_count,
                )
                theta = transform_of(jnp.asarray(positions, dtype=dtype))
                return np.asarray(theta[:, : self._n_physical]).copy(), weights
            if proposal_ess >= target_count and k_hat > _SMC_MAX_KHAT:
                # The weights are numerous enough but their tail decides the
                # answer. Tempering costs gradients and does not depend on the
                # tail, so it is the honest choice here.
                self.warning(
                    "SMC: the proposal weights keep ESS %.0f/%d but their "
                    "tail index is k-hat %.2f, above the trust limit %.2f; "
                    "their evidence and quantiles would be set by a few "
                    "particles, so the run tempers instead",
                    proposal_ess,
                    particles_count,
                    k_hat,
                    _SMC_MAX_KHAT,
                )
            polish = proposal_ess >= polish_count
            if polish:
                # The weights are not good enough to use as they are, but they
                # are good enough that resampling them and moving the particles
                # once at beta = 1 is far cheaper than a ladder of stages. HMC
                # at beta = 1 leaves the posterior invariant, so the draws stay
                # exact; only the evidence keeps the weight variance, which is
                # reported.
                start = "laplace"
                beta0 = 1.0
                log_weights = log_full
                log_evidence = float(
                    scipy_special.logsumexp(log_full) - np.log(particles_count)
                )
                log_evidence_variance = (
                    max(particles_count / proposal_ess - 1.0, 0.0)
                    / particles_count
                )
                self.info(
                    "SMC: proposal ESS %.0f/%d is below the shortcut target; "
                    "resampling and polishing with one HMC transition at "
                    "beta=1",
                    proposal_ess,
                    particles_count,
                )
            else:
                # The proposal is not good enough to skip HMC. Start tempering
                # at the furthest point where the weights still have a usable
                # effective sample; HMC moves what survives, and the initial
                # ESS is carried in the evidence error rather than hidden.
                grid = np.linspace(0.0, 1.0, 21)[:-1]
                ess_grid = np.array(
                    [
                        log_ess(
                            log_prior
                            + _tempered_log_weights(beta, log_like)
                            - log_proposal
                        )
                        for beta in grid
                    ]
                )
                usable = max(2.0, 0.25 * target_count)
                qualifying = grid[ess_grid >= usable]
                beta0 = float(qualifying.max()) if qualifying.size else 0.0
                if beta0 > 0.0:
                    start = "laplace"
                    log_weights = (
                        log_prior
                        + _tempered_log_weights(beta0, log_like)
                        - log_proposal
                    )
                    log_evidence = float(
                        scipy_special.logsumexp(log_weights)
                        - np.log(particles_count)
                    )
                    ess0 = log_ess(log_weights)
                    log_evidence_variance = (
                        max(particles_count / ess0 - 1.0, 0.0) / particles_count
                    )

        if start == "prior":
            positions = prior_positions_of(prior_key)
            # This is also the fallback from a rejected Laplace proposal, whose
            # likelihoods were evaluated at the proposal draws. The sharded
            # path chooses its first tempering increment from ``log_like``, so
            # it has to be the likelihood of these particles and not the stale
            # one of the draws that were discarded.
            log_like = _sanitise_log_likelihood(
                likelihood_of(positions),
                positions,
                transform_of,
                "the prior start",
                self.warning,
            )
            # Prior draws already carry their likelihood, so the ladder does not
            # have to start at zero: the same grid search the proposal start
            # uses finds the furthest temperature whose weights are still
            # effective, here with the prior cancelling against the proposal.
            # That is one likelihood sweep against the many stages a ladder from
            # zero would otherwise spend crawling upwards.
            grid = np.linspace(0.0, 1.0, 21)[:-1]
            with np.errstate(invalid="ignore", over="ignore"):
                ess_grid = np.array(
                    [
                        log_ess(_tempered_log_weights(beta, log_like))
                        for beta in grid
                    ]
                )
            usable = max(2.0, 0.25 * self.smc_target_ess * particles_count)
            qualifying = grid[ess_grid >= usable]
            beta0 = float(qualifying.max()) if qualifying.size else 0.0
            with np.errstate(invalid="ignore", over="ignore"):
                log_weights = _tempered_log_weights(beta0, log_like)
            log_evidence = float(
                scipy_special.logsumexp(log_weights) - np.log(particles_count)
            )
            ess0 = log_ess(log_weights)
            log_evidence_variance = (
                max(particles_count / ess0 - 1.0, 0.0) / particles_count
                if ess0 > 0.0
                else 0.0
            )
            # ``proposal_ess`` is kept as it was computed: when a Laplace
            # proposal was tried and rejected, its ESS is the diagnostic that
            # says why, and overwriting it with the particle count would hide it.
            if beta0 > 0.0:
                self.info(
                    "SMC: the prior draws keep ESS %.0f/%d at tempering %.2f, "
                    "so the ladder starts there instead of at zero",
                    log_ess(log_weights),
                    particles_count,
                    beta0,
                )

        self.info(
            "SMC: starting at tempering %.3f with ESS %.0f/%d (%s start)",
            beta0,
            log_ess(log_weights),
            particles_count,
            start,
        )

        if mpi:
            return self._run_smc_sharded(
                log_prior_fn=log_prior_fn,
                log_likelihood_fn=log_likelihood_safe,
                transform_of=transform_of,
                positions=positions,
                log_weights=log_weights,
                log_like=log_like,
                beta0=beta0,
                log_evidence=log_evidence,
                log_evidence_variance=log_evidence_variance,
                polish=polish,
                covariance_np=covariance_np,
                batched_likelihood=batched_likelihood,
                local_slice=local_slice,
                particles_count=particles_count,
                start=start,
                proposal_ess=proposal_ess,
                k_hat=k_hat,
            )

        # The HMC metric is the Laplace covariance, so the posterior is about
        # isotropic in the metric and a step of order one works. The trajectory
        # is a fixed number of leapfrogs: a NUTS trajectory adapts to the local
        # geometry but its worst case is thousands of gradients per draw.
        raw_hmc = hmc_kernel.build_kernel()

        def mcmc_step_fn(
            stage_key: Array,
            state: t.Any,
            logdensity_fn: t.Callable[[Array], Array],
            step_size: Array,
            metric: Array,
        ) -> t.Tuple[t.Any, t.Any]:
            """One fixed-length HMC transition.

            The inverse mass matrix arrives through the kernel's MCMC parameters,
            not as a closure: the metric follows the particles from stage to
            stage, and a closed over one would be traced into the program and
            force a compilation every time it changed.

            Returns
            -------
            :obj:`tuple`
                The new HMC state and the HMC transition information

            """
            return raw_hmc(
                stage_key,
                state,
                logdensity_fn,
                step_size,
                metric,
                self.smc_hmc_steps,
            )

        smc_kernel = smc_tempered.build_kernel(
            log_prior_fn,
            log_likelihood_safe,
            mcmc_step_fn,
            hmc_kernel.init,
            systematic,
            batch_size=vectorised_batch,
        )
        # ``ess_solver`` multiplies this by the particle count, so it is the
        # fraction of the particles that must stay effective, not a count.
        target_ess = self.smc_target_ess
        metric_np = _annealed_metric(beta0, covariance_np)

        def one_stage(
            stage_key: Array,
            state: t.Any,
            step_size: Array,
            remaining: Array,
            metric: Array,
        ) -> t.Tuple[t.Any, t.Any]:
            """Advance the particles by one adaptive tempering stage."""
            delta = smc_ess.ess_solver(
                batched_likelihood,
                state.particles,
                target_ess,
                remaining,
                smc_solver.dichotomy,
            )
            lower = jnp.minimum(
                jnp.asarray(self.smc_min_delta, dtype=dtype), remaining
            )
            delta = jnp.clip(delta, lower, remaining)
            return smc_kernel(
                stage_key,
                state,
                self.num_mcmc_steps,
                state.tempering_param + delta,
                {
                    "step_size": step_size,
                    "metric": metric[None],
                },
            )

        one_stage = jax.jit(one_stage, device=self.device)

        weights = np.exp(log_weights - scipy_special.logsumexp(log_weights))
        state = smc_tempered.TemperedSMCState(
            jnp.asarray(positions, dtype=dtype),
            jnp.asarray(weights, dtype=dtype),
            jnp.asarray(beta0, dtype=dtype),
        )
        # A bounded multiplicative controller, not Stan's dual averaging: the
        # ladder has a handful of stages and the target changes at every one.
        log_step = np.log(self.smc_step_size)

        beta = beta0
        stage = 0
        accepted = 0.0
        ess_value = log_ess(log_weights)
        started = time.perf_counter()
        if polish:
            # The particles were resampled from the proposal weights, so they
            # approximate the posterior; one HMC transition at beta = 1
            # decorrelates the duplicates without changing the target. The
            # tempered kernel with a zero increment does exactly that.
            key, stage_key = jax.random.split(key)
            # The move is at beta = 1, so the metric is the posterior one even
            # when the ladder started lower.
            metric_np = _annealed_metric(1.0, covariance_np)
            step_size = jnp.asarray([np.exp(log_step)], dtype=dtype)
            state, info = one_stage(
                stage_key,
                state,
                step_size,
                jnp.asarray(0.0, dtype=dtype),
                jnp.asarray(metric_np, dtype=dtype),
            )
            state, info = jax.block_until_ready((state, info))
            stage = 1
            ess_value = 1.0 / float(jnp.sum(state.weights**2))
            accepted = float(jnp.mean(info.update_info.acceptance_rate))
            self.info(
                "SMC: polished the resampled proposal with one HMC transition "
                "at beta=1 (acceptance %.2f)",
                accepted,
            )
        while beta < 1.0 and stage < self.smc_max_steps:
            stage += 1
            key, stage_key = jax.random.split(key)
            # The ESS solver is allowed to ask for at most this much of the
            # remaining temperature range. Capping the increment is what keeps
            # a weak likelihood from jumping straight to beta = 1 after one
            # round of transitions.
            remaining = jnp.asarray(
                min(self.smc_max_delta, 1.0 - beta), dtype=dtype
            )
            step_size = jnp.asarray([np.exp(log_step)], dtype=dtype)
            state, info = one_stage(
                stage_key,
                state,
                step_size,
                remaining,
                jnp.asarray(metric_np, dtype=dtype),
            )
            # Waiting here makes the timings meaningful and the numbers below
            # readable; the state is needed by the next stage anyway.
            state, info = jax.block_until_ready((state, info))

            beta = float(state.tempering_param)
            increment = float(info.log_likelihood_increment)
            if not np.isfinite(increment):
                stage_positions = np.asarray(state.particles)
                _sanitise_log_likelihood(
                    likelihood_of(stage_positions),
                    stage_positions,
                    transform_of,
                    f"stage {stage}",
                    self.warning,
                )
                raise ValueError(
                    f"stage {stage} produced a non-finite log evidence "
                    f"increment {increment!r} at tempering {beta:.4f} although "
                    "no particle reaches a non-finite log likelihood"
                )
            log_evidence += increment

            # The normalising constant of a stage is estimated from N weighted
            # particles, so its relative variance is (N / ESS - 1) / N. The
            # stage estimates multiply, which adds their log variances.
            ess_value = 1.0 / float(jnp.sum(state.weights**2))
            # The metric must match the target the next stage moves on. The
            # annealed precision carries the likelihood curvature from the
            # first non-zero beta, which the particle covariance cannot see;
            # the particle term is blended in precision space so it can refine
            # the soft directions without erasing the stiff ones. Its weight
            # grows with beta: at low beta the particles are still prior-wide
            # and their covariance is a noisy, prior-scale matrix that rotates
            # the stiff direction away from the target, which is what drove the
            # acceptance to 0.001 on the 4 Dec run. The annealed term alone is
            # the exact quadratic target there, so the population only takes
            # over as it actually concentrates near beta = 1.
            annealed = _annealed_metric(beta, covariance_np)
            population = self._particle_metric(
                np.asarray(state.particles),
                np.asarray(state.weights),
                annealed,
            )
            metric_np = _blend_metric_precision(
                annealed,
                population,
                min(1.0, self.smc_population_weight * beta),
            )
            log_evidence_variance += max(
                particles_count / max(ess_value, 1.0) - 1.0, 0.0
            ) / particles_count

            acceptance = info.update_info.acceptance_rate
            accepted = float(jnp.mean(acceptance))

            log_step = float(
                np.log(_smc_step_update(float(np.exp(log_step)), accepted))
            )

            self.info(
                "SMC: stage %d, tempering %.4f, ESS %.0f/%d, acceptance %.2f, "
                "step size %.3g, log Z %.3f, %.0f s elapsed",
                stage,
                beta,
                ess_value,
                particles_count,
                accepted,
                float(np.exp(log_step)),
                log_evidence,
                time.perf_counter() - started,
            )

        if ess_value < 0.1 * particles_count:
            self.warning(
                "SMC: the final effective sample size is %.0f of %d particles, "
                "so the weighted quantiles and error bars carry the "
                "information of about %.0f independent draws; raise "
                "num_particles or smc_target_ess",
                ess_value,
                particles_count,
                ess_value,
            )

        if beta < 1.0:
            self.warning(
                "SMC stopped after %d stages with the tempering parameter at "
                "%.4f instead of 1, so these particles and log Z %.3f "
                "describe the tempered target, not the posterior. Raise "
                "smc_max_steps or the particle count",
                stage,
                beta,
                log_evidence,
            )

        refresh_steps_done = 0
        refresh_accept = float("nan")
        if beta >= 1.0 and not polish and self.smc_refresh_steps:
            positions_np = np.asarray(state.particles)
            weights_np = np.asarray(state.weights, dtype=float)
            weights_np = weights_np / weights_np.sum()
            resample_rng = np.random.default_rng(
                0 if self.seed is None else int(self.seed) + 7907
            )
            points = (
                resample_rng.random() + np.arange(particles_count)
            ) / particles_count
            cumulative = np.cumsum(weights_np)
            cumulative[-1] = 1.0
            indices = np.minimum(
                np.searchsorted(cumulative, points), particles_count - 1
            )
            positions_np = positions_np[indices]
            positions_np, refresh_accept = self._refresh_particles(
                positions=positions_np,
                covariance=covariance_np,
                log_prior_fn=log_prior_fn,
                local_likelihood=lambda values: np.asarray(
                    jax.block_until_ready(
                        batched_likelihood(jnp.asarray(values))
                    )
                ),
                local_slice=slice(0, particles_count),
                gather=lambda refreshed: refreshed,
            )
            refresh_steps_done = self.smc_refresh_steps
            state = smc_tempered.TemperedSMCState(
                jnp.asarray(positions_np, dtype=dtype),
                jnp.full(
                    particles_count, 1.0 / particles_count, dtype=dtype
                ),
                jnp.asarray(1.0, dtype=dtype),
            )
            self.info(
                "SMC: refreshed %d particles with %d random-walk steps at "
                "beta=1 (mean acceptance %.2f); the ladder ESS was %.0f/%d",
                particles_count,
                self.smc_refresh_steps,
                refresh_accept,
                ess_value,
                particles_count,
            )

        self._log_evidence = log_evidence
        self._log_evidence_error = float(np.sqrt(log_evidence_variance))
        weights = np.asarray(state.weights, dtype=float)
        weights = weights / weights.sum()
        # One trajectory per particle per stage: the gradient that initialises
        # it plus the leapfrogs, times the transitions the kernel applies.
        gradient_evaluations = (
            (stage + refresh_steps_done)
            * self.num_mcmc_steps
            * particles_count
            * (self.smc_hmc_steps + 1)
        )
        self._smc_parameters = {
            "start": start,
            "beta0": beta0,
            "proposal_ess": proposal_ess,
            "proposal_scale": proposal_scale,
            "k_hat": k_hat,
            "stages": stage,
            "gradient_evaluations": gradient_evaluations,
            "batch_size": batch,
            "hmc_steps": self.smc_hmc_steps,
            "polish": polish,
            "refresh_steps": refresh_steps_done,
            "refresh_acceptance": refresh_accept,
            "ranks": size,
            "particles": particles_count,
        }

        # The particles carry the final weights; the transform is applied to
        # all of them in one call, and the weights are returned alongside them
        # rather than resampling away the information the SMC already has.
        theta = transform_of(state.particles)
        samples = np.asarray(theta[:, : self._n_physical]).copy()
        self.info(
            "SMC: finished after %d stages in %.0f s, %d model gradients, "
            "log Z = %.3f +/- %.3f, final ESS %.0f/%d (%.1f%%)",
            stage,
            time.perf_counter() - started,
            gradient_evaluations,
            log_evidence,
            self._log_evidence_error,
            ess_value,
            particles_count,
            100.0 * ess_value / particles_count,
        )
        return samples, weights

    def _run_smc_sharded(
        self,
        log_prior_fn: t.Callable[[Array], Array],
        log_likelihood_fn: t.Callable[[Array], Array],
        transform_of: t.Callable[[Array], Array],
        positions: npt.NDArray[np.float64],
        log_weights: npt.NDArray[np.float64],
        log_like: t.Optional[npt.NDArray[np.float64]],
        beta0: float,
        log_evidence: float,
        log_evidence_variance: float,
        polish: bool,
        covariance_np: npt.NDArray[np.float64],
        batched_likelihood: t.Callable[[Array], Array],
        local_slice: slice,
        particles_count: int,
        start: str,
        proposal_ess: float,
        k_hat: float,
    ) -> t.Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Run the SMC stages with the particle axis split over MPI ranks.

        The particle state itself is small (a few thousand floats), so it is
        replicated on every rank and only the expensive part is sharded: each
        rank evaluates the likelihood and the HMC gradients of its contiguous
        chunk, then an allgather reconstructs the global likelihood and
        position arrays. Weights, the effective sample size, the tempering
        increment, the resampling indices and the evidence are therefore
        identical on every rank, and the stage decisions need no collective of
        their own.

        The mode fit is not sharded: its L-BFGS chain is sequential. Rank 0
        runs it and broadcasts the mode and covariance before this method is
        called.

        Parameters
        ----------
        log_prior_fn:
            Log prior density of one unconstrained vector

        log_likelihood_fn:
            Log likelihood of one unconstrained vector

        transform_of:
            Compiled map from ``u`` to the parameters

        positions:
            Global particle positions, shape ``(particles, dimension)``

        log_weights:
            Global unnormalised log weights of the proposal

        log_like:
            Global log likelihood at ``positions``, or None when it still has
            to be evaluated (the prior start)

        beta0:
            Starting tempering parameter

        log_evidence, log_evidence_variance:
            Evidence estimate and variance accumulated before the stages

        polish:
            Whether the run only resamples and moves once at ``beta = 1``

        covariance_np:
            HMC metric

        batched_likelihood:
            Local-chunk likelihood map

        local_slice:
            This rank's contiguous slice of the global particle axis

        particles_count:
            Global number of particles, divisible by the rank count

        start:
            Proposal description for the diagnostics

        proposal_ess:
            Proposal effective sample size for the diagnostics

        Returns
        -------
        samples, weights:
            Global posterior draws and their normalised weights

        """
        from blackjax.mcmc import hmc as hmc_kernel
        from mpi4py import MPI
        from scipy import special as scipy_special

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        chunk = particles_count // size
        dtype = jnp.float64

        def gather(local: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """Allgather equal contiguous shards back into global order."""
            pieces = comm.allgather(np.ascontiguousarray(local))
            return np.concatenate(pieces, axis=0)

        def log_ess(values: npt.NDArray[np.float64]) -> float:
            """Effective sample size of an array of unnormalised log weights."""
            return _effective_sample_size(values)

        def likelihood_of(
            global_positions: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """Log likelihood of the global particles, one shard per rank."""
            local = np.asarray(
                jax.block_until_ready(
                    batched_likelihood(
                        jnp.asarray(global_positions[local_slice])
                    )
                )
            )
            return gather(local)

        def resample_indices(
            weights: npt.NDArray[np.float64], seed_offset: int
        ) -> npt.NDArray[np.int64]:
            """Systematic resampling, computed once by rank 0 and shared."""
            if rank == 0:
                rng = np.random.default_rng(
                    (0 if self.seed is None else int(self.seed)) + seed_offset
                )
                points = (
                    rng.random() + np.arange(particles_count)
                ) / particles_count
                cumulative = np.cumsum(weights)
                cumulative[-1] = 1.0
                indices = np.searchsorted(cumulative, points)
                indices = np.minimum(indices, particles_count - 1)
            else:
                indices = None
            return comm.bcast(indices, root=0)

        def choose_delta(
            log_likelihood: npt.NDArray[np.float64],
            target: float,
            max_delta: float,
        ) -> float:
            """Tempering increment that keeps ``target`` of the particles effective.

            ``target`` is a *fraction*, not a count; the solver compares the
            tempered ESS with ``target * N`` in log space.
            """
            return _tempering_increment(log_likelihood, target, max_delta)

        raw_hmc = hmc_kernel.build_kernel()
        # The metric is the annealed precision of the target at ``beta0``, built
        # from the Laplace covariance. A particle covariance cannot carry the
        # likelihood curvature at all (the population is prior-wide), and that
        # is what collapsed the HMC step after the first stage on the 50k run.
        metric_np = _annealed_metric(beta0, covariance_np)

        def local_transition(
            key: Array,
            local_positions: Array,
            beta: Array,
            step_size: Array,
            metric: Array,
        ) -> t.Tuple[Array, Array]:
            """Move this rank's shard with fixed-length HMC transitions."""

            def one(particle: Array, particle_key: Array) -> t.Tuple[Array, Array]:
                def logdensity(u: Array) -> Array:
                    return log_prior_fn(u) + beta * log_likelihood_fn(u)

                state = hmc_kernel.init(particle, logdensity)

                def step(carry: t.Any, subkey: Array) -> t.Tuple[t.Any, Array]:
                    return raw_hmc(
                        subkey,
                        carry,
                        logdensity,
                        step_size,
                        metric,
                        self.smc_hmc_steps,
                    )

                state, infos = jax.lax.scan(
                    step,
                    state,
                    jax.random.split(particle_key, self.num_mcmc_steps),
                )
                return state.position, jnp.mean(infos.acceptance_rate)

            keys = jax.random.split(key, local_positions.shape[0])
            # The shard is a whole node's share of the particles, so it is
            # evaluated in bounded batches: a full ``vmap`` over a few hundred
            # particles would keep one model working set per particle live and
            # exhaust the node. On a one- or two-particle shard this is the same
            # sequential map as before.
            local_batch = max(
                1,
                min(
                    self.smc_batch_size or local_positions.shape[0],
                    local_positions.shape[0],
                ),
            )
            while local_batch > 1 and local_positions.shape[0] % local_batch:
                local_batch -= 1
            return jax.lax.map(
                lambda pair: one(pair[0], pair[1]),
                (local_positions, keys),
                batch_size=local_batch,
            )

        local_transition = jax.jit(local_transition, device=self.device)

        # Every rank compiles the same likelihood map and HMC kernel. With a
        # persistent cache one compile can serve the whole job, but only when
        # the ranks serialise behind rank 0 and the cache actually accepts the
        # executable. A CPU executable often fails to serialise, and then the
        # wait is pure loss: rank 0 compiles alone and every other rank
        # compiles again afterwards. Parallel compiles are therefore the
        # default and the serialised warm-up is opt-in through
        # ``JAX_SMC_WARM_CACHE``.
        cache_dir = jax.config.jax_compilation_cache_dir
        if cache_dir and os.environ.get("JAX_SMC_WARM_CACHE"):
            if rank == 0:
                compile_started = time.perf_counter()
                jax.block_until_ready(
                    batched_likelihood(jnp.asarray(positions[local_slice]))
                )
                jax.block_until_ready(
                    local_transition(
                        jax.random.PRNGKey(0),
                        jnp.asarray(positions[local_slice]),
                        jnp.asarray(beta0, dtype=dtype),
                        jnp.asarray(self.smc_step_size),
                        jnp.asarray(metric_np, dtype=dtype),
                    )
                )
                self.info(
                    "SMC: compiled the likelihood and HMC programs once on "
                    "rank 0 in %.0f s; the other %d rank(s) read them from %s",
                    time.perf_counter() - compile_started,
                    size - 1,
                    cache_dir,
                )
            comm.Barrier()

        weights = np.exp(log_weights - scipy_special.logsumexp(log_weights))
        if log_like is None:
            log_like = likelihood_of(positions)
        log_like = _sanitise_log_likelihood(
            log_like,
            positions,
            transform_of,
            "the starting particles",
            self.warning,
        )
        beta = float(beta0)
        log_z = float(log_evidence)
        log_z_variance = float(log_evidence_variance)
        stage = 0
        accepted = 0.0
        warned_accept = False
        ess_value = log_ess(log_weights)
        # Same bounded multiplicative controller as the single-rank path.
        log_step = np.log(self.smc_step_size)
        key = jax.random.PRNGKey(0 if self.seed is None else int(self.seed))
        started = time.perf_counter()

        if polish:
            indices = resample_indices(weights, 1)
            positions = positions[indices]
            key, stage_key = jax.random.split(key)
            stage_key = jax.random.fold_in(stage_key, rank)
            # The polish moves at beta = 1, so its metric is the posterior one.
            metric_np = _annealed_metric(1.0, covariance_np)
            step_size = jnp.asarray(np.exp(log_step))
            local_new, local_acceptance = local_transition(
                stage_key,
                jnp.asarray(positions[local_slice]),
                jnp.asarray(1.0, dtype=dtype),
                step_size,
                jnp.asarray(metric_np, dtype=dtype),
            )
            positions = gather(np.asarray(local_new))
            weights = np.full(particles_count, 1.0 / particles_count)
            ess_value = float(particles_count)
            stage = 1
            accepted = float(
                comm.allreduce(
                    float(jnp.mean(local_acceptance)) * chunk, op=MPI.SUM
                )
            ) / particles_count
            if rank == 0:
                self.info(
                    "SMC: polished the resampled proposal with one HMC "
                    "transition at beta=1 across %d ranks (acceptance %.2f)",
                    size,
                    accepted,
                )

        while beta < 1.0 and stage < self.smc_max_steps:
            stage += 1
            indices = resample_indices(weights, 104729 * stage)
            positions = positions[indices]
            key, stage_key = jax.random.split(key)
            stage_key = jax.random.fold_in(stage_key, rank)
            step_size = jnp.asarray(np.exp(log_step))
            local_new, local_acceptance = local_transition(
                stage_key,
                jnp.asarray(positions[local_slice]),
                jnp.asarray(beta, dtype=dtype),
                step_size,
                jnp.asarray(metric_np, dtype=dtype),
            )
            positions = gather(np.asarray(local_new))
            log_like = likelihood_of(positions)
            log_like = _sanitise_log_likelihood(
                log_like,
                positions,
                transform_of,
                f"stage {stage}",
                self.warning,
            )
            # Choose the increment from the likelihood of the particles that
            # will actually be reweighted, after the move. The increment used
            # to be chosen before it; an accepted move that changed the
            # likelihood then made the predicted ESS wrong and could collapse
            # the population in a single stage.
            remaining = min(self.smc_max_delta, 1.0 - beta)
            delta = choose_delta(log_like, self.smc_target_ess, remaining)
            if self.smc_min_delta > 0.0:
                delta = max(delta, min(self.smc_min_delta, remaining))
            log_increment = _tempered_log_weights(delta, log_like)
            log_z += float(
                scipy_special.logsumexp(log_increment)
                - np.log(particles_count)
            )
            weights = np.exp(
                log_increment - scipy_special.logsumexp(log_increment)
            )
            ess_value = 1.0 / float(np.sum(weights**2))
            log_z_variance += (
                max(particles_count / max(ess_value, 1.0) - 1.0, 0.0)
                / particles_count
            )
            accepted = float(
                comm.allreduce(
                    float(jnp.mean(local_acceptance)) * chunk, op=MPI.SUM
                )
            ) / particles_count
            if not warned_accept and accepted < 0.01 and rank == 0:
                warned_accept = True
                self.warning(
                    "SMC: stage %d moved almost none of the particles "
                    "(acceptance %.3f at step size %.3g); the HMC metric does "
                    "not match the tempered target, so the population is not "
                    "being rejuvenated",
                    stage,
                    accepted,
                    float(np.exp(log_step)),
                )

            log_step = float(
                np.log(_smc_step_update(float(np.exp(log_step)), accepted))
            )
            beta += delta
            # The next stage moves at the new beta. The annealed precision is
            # exact to first order there; the particle covariance is blended in
            # precision space with a weight that grows with beta, so the
            # prior-wide, noisy early population cannot rotate the stiff
            # direction away from the target (that is what froze the 4 Dec
            # ladder at acceptance 0.001).
            annealed = _annealed_metric(beta, covariance_np)
            population = self._particle_metric(positions, weights, annealed)
            metric_np = _blend_metric_precision(
                annealed, population, min(1.0, self.smc_population_weight * beta)
            )
            if rank == 0:
                self.info(
                    "SMC: stage %d, tempering %.4f, ESS %.0f/%d, acceptance "
                    "%.2f, step size %.3g, log Z %.3f, %.0f s elapsed "
                    "(%d ranks)",
                    stage,
                    beta,
                    ess_value,
                    particles_count,
                    accepted,
                    float(np.exp(log_step)),
                    log_z,
                    time.perf_counter() - started,
                    size,
                )

        if ess_value < 0.1 * particles_count and rank == 0:
            self.warning(
                "SMC: the final effective sample size is %.0f of %d particles, "
                "so the weighted quantiles and error bars carry the "
                "information of about %.0f independent draws; raise "
                "num_particles or smc_target_ess",
                ess_value,
                particles_count,
                ess_value,
            )

        if beta < 1.0 and rank == 0:
            self.warning(
                "SMC stopped after %d stages with the tempering parameter at "
                "%.4f instead of 1, so these particles and log Z %.3f "
                "describe the tempered target, not the posterior. Raise "
                "smc_max_steps or the particle count",
                stage,
                beta,
                log_z,
            )

        refresh_steps_done = 0
        refresh_accept = float("nan")
        if beta >= 1.0 and not polish and self.smc_refresh_steps:
            # The ladder returns particles that were resampled down to about
            # ``smc_target_ess`` distinct points, each copied several times, and
            # one HMC transition per stage does not separate the copies (the
            # whitened step is a few thousandths of a posterior sigma). Resample
            # the final weights once and de-duplicate the copies with a cheap
            # random walk at beta = 1; see ``_refresh_particles``.
            indices = resample_indices(weights, 7907)
            positions = positions[indices]
            positions, refresh_accept = self._refresh_particles(
                positions=positions,
                covariance=covariance_np,
                log_prior_fn=log_prior_fn,
                local_likelihood=lambda values: np.asarray(
                    jax.block_until_ready(
                        batched_likelihood(jnp.asarray(values))
                    )
                ),
                local_slice=local_slice,
                gather=gather,
                seed_offset=rank,
            )
            refresh_steps_done = self.smc_refresh_steps
            weights = np.full(particles_count, 1.0 / particles_count)
            if rank == 0:
                self.info(
                    "SMC: refreshed %d particles with %d random-walk steps at "
                    "beta=1 (mean acceptance %.2f); the ladder ESS was %.0f/%d",
                    particles_count,
                    self.smc_refresh_steps,
                    refresh_accept,
                    ess_value,
                    particles_count,
                )

        self._log_evidence = log_z
        self._log_evidence_error = float(np.sqrt(log_z_variance))
        weights = weights / weights.sum()
        # One trajectory per particle per stage: the gradient that initialises
        # it plus the leapfrogs, times the transitions the kernel applies.
        gradient_evaluations = (
            (stage + refresh_steps_done)
            * self.num_mcmc_steps
            * particles_count
            * (self.smc_hmc_steps + 1)
        )
        self._smc_parameters = {
            "start": start,
            "beta0": beta0,
            "proposal_ess": proposal_ess,
            "k_hat": k_hat,
            "stages": stage,
            "gradient_evaluations": gradient_evaluations,
            "batch_size": chunk,
            "hmc_steps": self.smc_hmc_steps,
            "polish": polish,
            "refresh_steps": refresh_steps_done,
            "refresh_acceptance": refresh_accept,
            "ranks": size,
            "particles": particles_count,
        }
        theta = transform_of(jnp.asarray(positions))
        samples = np.asarray(theta[:, : self._n_physical]).copy()
        if rank == 0:
            self.info(
                "SMC: finished after %d stages in %.0f s on %d ranks, %d "
                "model gradients (%d per rank), log Z = %.3f +/- %.3f, final "
                "ESS %.0f/%d (%.1f%%)",
                stage,
                time.perf_counter() - started,
                size,
                gradient_evaluations,
                gradient_evaluations // size,
                log_z,
                self._log_evidence_error,
                ess_value,
                particles_count,
                100.0 * ess_value / particles_count,
            )
        return samples, weights

    def _pilot_covariance(
        self,
        objective: t.Callable[[Array], Array],
        u_map: Array,
        covariance_u: npt.NDArray[np.float64],
    ) -> t.Tuple[t.Optional[npt.NDArray[np.float64]], t.Dict[str, t.Any]]:
        """Correct a local Laplace covariance with a short NUTS pilot.

        The Laplace Hessian describes the posterior at one point, in a
        Gaussian approximation. Opacity interpolation, chemistry edges and
        cloud-deck boundaries make the actual posterior bend away from it, and
        a warm-up that starts from a wrong metric spends gradients learning
        the geometry. This runs ``pilot_warmup`` adaptation steps and
        ``pilot_samples`` NUTS draws in the Laplace-whitened coordinates,
        takes the sample covariance, and blends it with the Laplace
        covariance.

        The blend is a shrinkage, not a replacement. A sample covariance from
        N draws in d dimensions is noisy and rank deficient when d >= N; the
        Laplace term keeps the metric positive definite and sets the scale of
        the directions the pilot did not visit. In the whitened space the
        blend is ``(1 - lambda) * C_pilot + lambda * I``, with lambda the
        Laplace weight; in ``u`` space it is that matrix pushed through the
        Cholesky factor of the Laplace covariance.

        Parameters
        ----------
        objective:
            Negative log posterior of one unconstrained vector, including the
            transform Jacobian

        u_map:
            Location of the mode, the centre of the whitening

        covariance_u:
            Laplace covariance in unconstrained space

        Returns
        -------
        covariance, info:
            The blended covariance, and the pilot diagnostics. ``None`` and an
            empty dict when the pilot is unusable, in which case the caller
            keeps the Laplace covariance.
        """
        _, _, _, MCMC, NUTS = _numpyro_modules()

        dimension = int(np.asarray(u_map).shape[0])
        covariance_np = np.asarray(covariance_u, dtype=float)
        covariance_np = 0.5 * (covariance_np + covariance_np.T)
        if covariance_np.shape != (dimension, dimension):
            raise ValueError(
                f"pilot covariance must be {dimension}x{dimension}, not "
                f"{covariance_np.shape}"
            )
        if not self._is_usable_covariance(covariance_np):
            return None, {}

        factor = np.linalg.cholesky(covariance_np)
        factor_j = jnp.asarray(factor, dtype=jnp.float64)
        u_map_j = jnp.asarray(u_map, dtype=jnp.float64)
        model = _numpyro_model(objective, u_map_j, factor_j)

        doublings = min(self.max_num_doublings, 6)
        key = jax.random.PRNGKey(
            0 if self.seed is None else int(self.seed) + 1
        )
        self.info(
            "Pilot: %d NUTS draws after %d warm-up steps from the mode, at "
            "most %d leapfrog doublings",
            self.pilot_samples,
            self.pilot_warmup,
            doublings,
        )
        sampler = MCMC(
            NUTS(model, max_tree_depth=doublings),
            num_warmup=self.pilot_warmup,
            num_samples=self.pilot_samples,
            num_chains=1,
            chain_method="sequential",
            progress_bar=False,
        )
        sampler.run(
            key,
            init_params={
                "v": jnp.zeros(dimension, dtype=jnp.float64)
            },
        )
        positions_v = np.asarray(
            jax.block_until_ready(
                sampler.get_samples(group_by_chain=True)["v"]
            )
        ).reshape(self.pilot_samples, dimension)
        if not np.all(np.isfinite(positions_v)):
            self.warning(
                "Pilot: %d of %d draws are not finite; keeping the Laplace "
                "covariance",
                int(np.count_nonzero(~np.isfinite(positions_v))),
                positions_v.size,
            )
            return None, {}
        pilot_cov_v = np.atleast_2d(np.cov(positions_v, rowvar=False))
        pilot_cov_v = 0.5 * (pilot_cov_v + pilot_cov_v.T)
        if not np.all(np.isfinite(pilot_cov_v)) or np.trace(pilot_cov_v) <= 0.0:
            self.warning(
                "Pilot: the draws have no usable spread; keeping the Laplace "
                "covariance"
            )
            return None, {}

        if self.pilot_blend is not None:
            blend = float(self.pilot_blend)
        else:
            blend = float(
                np.clip(
                    dimension / (dimension + self.pilot_samples),
                    0.1,
                    0.9,
                )
            )
        blended_v = (1.0 - blend) * pilot_cov_v + blend * np.eye(dimension)
        blended_u = factor @ blended_v @ factor.T
        blended_u = 0.5 * (blended_u + blended_u.T)
        if not self._is_usable_covariance(blended_u):
            self.warning(
                "Pilot: the blended covariance is not positive definite; "
                "keeping the Laplace covariance"
            )
            return None, {}
        trace = float(np.trace(covariance_np))
        info = {
            "warmup": self.pilot_warmup,
            "samples": self.pilot_samples,
            "blend": blend,
            "trace_ratio": (
                float(np.trace(blended_u) / trace) if trace > 0.0 else float("nan")
            ),
        }
        self.info(
            "Pilot: blended the %d-draw covariance with the Laplace one, "
            "Laplace weight %.2f, trace ratio %.2f",
            self.pilot_samples,
            blend,
            info["trace_ratio"],
        )
        return blended_u, info

    def _nuts_pooled(
        self,
        v_chains: Array,
        u_map: Array,
        factor: Array,
        transform_of: t.Callable[[Array], Array],
        divergences: int,
    ) -> t.Tuple[npt.NDArray[np.float64], t.Dict[str, t.Any]]:
        """Pool every rank's chains and run the convergence diagnostics.

        The collective is symmetric, so every rank must call it; the chunked
        loop relies on that to decide to stop, and the final report uses the
        same code so the two cannot disagree.
        """
        from taurex.mpi import allgather

        positions_chains = u_map[None, None, :] + v_chains @ factor.T
        theta_chains = np.asarray(transform_of(positions_chains))
        local_chains = theta_chains[..., : self._n_physical]
        pieces = allgather(local_chains)
        all_chains = (
            np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
        )
        gathered = allgather(np.asarray([divergences], dtype=np.int64))
        total_divergences = int(sum(int(value[0]) for value in gathered))
        diagnostics = _nuts_diagnostics(
            all_chains,
            self.fit_names[: self._n_physical],
            total_divergences,
        )
        return all_chains, diagnostics

    def _nuts_finish(
        self,
        v_chains: Array,
        u_map: Array,
        factor: Array,
        transform_of: t.Callable[[Array], Array],
        divergences: int,
    ) -> npt.NDArray[np.float64]:
        """Turn whitened chains into parameter draws and report convergence."""
        from taurex.mpi import get_rank

        all_chains, diagnostics = self._nuts_pooled(
            v_chains, u_map, factor, transform_of, divergences
        )
        self._nuts_parameters["diagnostics"] = diagnostics
        rank = get_rank()
        if rank == 0:
            self.info(
                "NUTS: convergence over %d chains x %d draws: max R-hat "
                "%.3f, min bulk ESS %.0f, min tail ESS %.0f, %d divergent",
                diagnostics["num_chains"],
                diagnostics["num_draws"],
                diagnostics["max_rhat"],
                diagnostics["min_ess_bulk"],
                diagnostics["min_ess_tail"],
                diagnostics["divergences"],
            )
        if not diagnostics["passed"] and rank == 0:
            self.warning(
                "NUTS: convergence not established (%s); the draws "
                "should not be read as a converged posterior",
                ", ".join(diagnostics["failing_parameters"])
                if diagnostics["failing_parameters"]
                else "few chains, low ESS, or divergent transitions",
            )
        return all_chains.reshape(-1, self._n_physical)

    def _nuts_plan(self, steps_per_chain: int) -> t.Tuple[int, int]:
        """Chunk length and count for a chain of ``steps_per_chain`` draws.

        Every chunk has the same length, so the compiled scan is built once and
        reused; the total is padded up by less than one chunk when the length
        does not divide. A short chain is left as a single call, which is the
        behaviour the unit tests and small fits expect.
        """
        requested = self.nuts_chunk
        if requested <= 0:
            if steps_per_chain < _NUTS_AUTO_CHUNK_MIN:
                return steps_per_chain, 1
            requested = _NUTS_CHUNK_DRAWS
        requested = max(1, min(requested, steps_per_chain))
        n_chunks = -(-steps_per_chain // requested)
        chunk = -(-steps_per_chain // n_chunks)
        return chunk, -(-steps_per_chain // chunk)

    @staticmethod
    def _nuts_metric_summary(
        adapt: t.Any, chains: int, dimension: int, dense: bool
    ) -> t.Dict[str, float]:
        """Step size and inverse-mass condition number from the warm-up.

        The inverse mass is what NUTS measured the posterior to be, in the
        whitened coordinates. If the Laplace whitening was right it is close to
        the identity, of order one; a condition number far from one says that
        the warm-up had to undo a wrong metric, which is the usual reason a
        trajectory becomes long.

        The stored metric has no metadata that says whether it is diagonal or
        dense, and a single dense matrix and a batch of diagonal ones can have
        the same array shape; the layout the sampler was built with is passed
        in explicitly rather than guessed.
        """
        summary: t.Dict[str, float] = {}
        if adapt is None:
            return summary
        step = np.asarray(getattr(adapt, "step_size", np.nan), dtype=float)
        if step.size and np.any(np.isfinite(step)):
            summary["warmup_step_size"] = float(np.nanmean(step))
        metric = getattr(adapt, "inverse_mass_matrix", None)
        if isinstance(metric, dict):
            metric = next(iter(metric.values()), None)
        if metric is None:
            return summary
        values = np.asarray(metric, dtype=float)
        chains = max(1, int(chains))
        dimension = max(1, int(dimension))
        try:
            if dense:
                values = values.reshape(chains, dimension, dimension)
                eigenvalues = np.linalg.eigvalsh(values)
            else:
                eigenvalues = values.reshape(chains, dimension)
        except ValueError:
            # An unexpected layout is a diagnostic, not a reason to fail the
            # run: the sampler itself owns the metric.
            return summary
        eigenvalues = np.abs(eigenvalues)
        smallest = np.maximum(eigenvalues.min(axis=-1), 1e-300)
        ratio = eigenvalues.max(axis=-1) / smallest
        if np.any(np.isfinite(ratio)):
            summary["metric_condition"] = float(np.nanmedian(ratio))
        summary["metric_mean"] = float(np.nanmean(eigenvalues))
        return summary

    def _run_nuts(
        self,
        objective: t.Callable[[Array], Array],
        u_map: Array,
        covariance: Array,
        variance_scale: float,
        transform_of: t.Callable[[Array], Array],
    ) -> npt.NDArray[np.float64]:
        """Draw posterior samples with NumPyro's NUTS.

        The chains sample the whitened target ``u = u_map + factor @ v``, whose
        covariance is the Laplace one, so each trajectory is short. ``MCMC``
        vectorises the chains on a rank, so the window adaptation adapts all of
        them at once, and each rank draws its own shard of the chains.

        The run is split into equal chunks after a visible warm-up. A single
        compiled call says nothing until it ends, so a slow job cannot be told
        from a hung one, and a chain that converged in 400 draws still pays for
        the whole budget. Each chunk reports its leapfrogs, divergences and
        elapsed time, and with ``nuts_early_stop`` the pooled diagnostics are
        checked at every boundary so every rank stops together once they pass.
        """
        _, _, _, MCMC, NUTS = _numpyro_modules()

        from taurex.mpi import get_rank
        from taurex.mpi import nprocs

        ranks = nprocs()
        rank = get_rank()
        dimension = u_map.shape[0]
        covariance_u = covariance * variance_scale
        eigenvalues = np.linalg.eigvalsh(np.asarray(covariance_u, dtype=float))
        self.info(
            "NUTS: Laplace whitening spans %.2e to %.2e in u",
            float(eigenvalues[0]),
            float(eigenvalues[-1]),
        )
        factor = jnp.linalg.cholesky(covariance_u)
        map_j = jnp.asarray(u_map)
        model = _numpyro_model(objective, map_j, factor)

        steps_per_chain = max(1, self.num_samples // self.num_chains)
        chunk, n_chunks = self._nuts_plan(steps_per_chain)
        total_steps = chunk * n_chunks
        counts = [
            self.num_chains // ranks + (1 if r < self.num_chains % ranks else 0)
            for r in range(ranks)
        ]
        chains_here = counts[rank]
        chain_offset = sum(counts[:rank])
        key = jax.random.PRNGKey(0 if self.seed is None else int(self.seed))
        key, run_key = jax.random.split(key)
        run_key = jax.random.fold_in(run_key, rank)
        warmup_keys = jax.random.split(key, self.num_chains)[
            chain_offset : chain_offset + chains_here
        ]
        starts = jax.vmap(
            lambda k: jax.random.normal(
                k, (dimension,), dtype=covariance_u.dtype
            )
        )(warmup_keys) * _NUTS_INIT_SCALE
        if chain_offset == 0:
            starts = starts.at[0].set(0.0)
        # A single chain must be handed to NumPyro without a leading chain axis
        # and cannot use the vectorised method: it would treat the axis as an
        # event dimension and fail the matrix product inside the model.
        if chains_here == 1:
            init_params = {"v": starts[0]}
            chain_method = "sequential"
        else:
            init_params = {"v": starts}
            chain_method = "vectorized"
        self.info(
            "NUTS: %d chains x %d draws on this rank (%d chunks of %d), %d "
            "warm-up steps each, max tree depth %d",
            chains_here,
            total_steps,
            n_chunks,
            chunk,
            self.num_warmup,
            self.max_num_doublings,
        )
        # The run is one compiled call with no output of its own, so state the
        # budget up front: at the trajectory cap this is the difference between
        # minutes and hours.
        self.info(
            "NUTS: at the cap, %d warm-up + %d draws x %d leapfrogs = %d "
            "trajectory steps per chain; about %dx fewer if trajectories turn "
            "around in 8",
            self.num_warmup,
            total_steps,
            2**self.max_num_doublings,
            (self.num_warmup + total_steps) * 2**self.max_num_doublings,
            max(1, 2**self.max_num_doublings // 8),
        )
        sampler = MCMC(
            NUTS(
                model,
                max_tree_depth=self.max_num_doublings,
                dense_mass=bool(self.dense_mass_matrix),
                target_accept_prob=self.nuts_target_accept,
                find_heuristic_step_size=bool(self.nuts_find_step),
            ),
            num_warmup=self.num_warmup,
            # NumPyro rejects zero samples, and the warm-up is run on its own so
            # its metric can be reported before the draws start.
            num_samples=1,
            num_chains=chains_here,
            chain_method=chain_method,
            # One bar, on rank 0, and only when the draws are one chunk: with
            # several chunks the per-chunk log lines are the progress report,
            # and interleaved carriage-return bars would be unreadable.
            progress_bar=bool(
                self.nuts_progress and rank == 0 and n_chunks == 1
            ),
        )
        started = time.perf_counter()
        sampler.warmup(run_key, init_params=init_params)
        warmup_state = sampler.last_state
        # NumPyro dispatches asynchronously, and reading ``last_state`` is lazy:
        # without waiting here the line below would report dispatch time and the
        # gradients would hide inside the first chunk. On the 50k run that hid
        # about 1.5 h of warm-up.
        jax.block_until_ready(warmup_state)
        warmup_elapsed = time.perf_counter() - started
        metric = self._nuts_metric_summary(
            getattr(warmup_state, "adapt_state", None),
            chains_here,
            dimension,
            bool(self.dense_mass_matrix),
        )
        self._nuts_parameters = {
            "max_num_doublings": self.max_num_doublings,
            "num_warmup": self.num_warmup,
            "num_chains": self.num_chains,
            "num_draws_per_chain": total_steps,
            "num_chunks": n_chunks,
            "chunk_draws": chunk,
            "stopped_early": False,
            "target_accept_prob": self.nuts_target_accept,
            **metric,
        }
        if rank == 0:
            warmup_leapfrogs = float(
                np.mean(np.asarray(warmup_state.num_steps, dtype=float))
            )
            self.info(
                "NUTS: warm-up finished in %.0f s; last trajectory %.0f "
                "leapfrogs, step size %.3g, inverse-mass condition %.2f",
                warmup_elapsed,
                warmup_leapfrogs,
                metric.get("warmup_step_size", float("nan")),
                metric.get("metric_condition", float("nan")),
            )
            if metric.get("metric_condition", 1.0) > 1e2:
                self.warning(
                    "NUTS: the warm-up inverse mass has condition number "
                    "%.0f, far from the identity: the Laplace covariance "
                    "does not describe the posterior and the trajectories "
                    "will be long. A better mode (more starts) or a "
                    "fractional-covariance correction is the fix, not a "
                    "longer warm-up.",
                    metric["metric_condition"],
                )

        sample_chunks: t.List[npt.NDArray[np.float64]] = []
        divergence_chunks: t.List[npt.NDArray[np.float64]] = []
        step_chunks: t.List[npt.NDArray[np.float64]] = []
        accept_chunks: t.List[npt.NDArray[np.float64]] = []
        stopped = False
        for index in range(n_chunks):
            if n_chunks > 1:
                # Every chunk starts where the previous one stopped, with a new
                # key: the chain continues, only the reporting boundary is new.
                sampler.post_warmup_state = sampler.last_state
            sampler.num_samples = chunk
            chunk_started = time.perf_counter()
            sampler.run(
                jax.random.fold_in(run_key, index + 1),
                extra_fields=("diverging", "num_steps", "accept_prob"),
            )
            samples = np.asarray(
                jax.block_until_ready(
                    sampler.get_samples(group_by_chain=True)["v"]
                )
            )
            # ``get_samples(group_by_chain=True)`` gains a singleton chain axis
            # for a single chain; reshape to the contract every branch expects.
            samples = samples.reshape(chains_here, chunk, dimension)
            extra = sampler.get_extra_fields(group_by_chain=True)
            sample_chunks.append(samples)
            divergence_chunks.append(np.asarray(extra["diverging"]))
            step_chunks.append(np.asarray(extra["num_steps"]))
            accept_chunks.append(np.asarray(extra["accept_prob"]))
            elapsed = time.perf_counter() - chunk_started
            draws_per_chain = chunk * (index + 1)
            if rank == 0:
                remaining = n_chunks - index - 1
                self.info(
                    "NUTS: chunk %d/%d, %d draws/chain, mean %.0f "
                    "leapfrogs/draw, %d divergent, mean acceptance %.2f, "
                    "%.0f s (%.0f s left at this rate)",
                    index + 1,
                    n_chunks,
                    draws_per_chain,
                    float(np.mean(step_chunks[-1])),
                    int(np.sum(divergence_chunks[-1])),
                    float(np.mean(accept_chunks[-1])),
                    elapsed,
                    elapsed * remaining,
                )
            if not self.nuts_early_stop or draws_per_chain < self.nuts_min_draws:
                continue
            # The collective is called by every rank at the same chunk, so the
            # decision below is identical everywhere and the ranks leave the
            # loop together.
            _, diagnostics = self._nuts_pooled(
                jnp.asarray(np.concatenate(sample_chunks, axis=1)),
                map_j,
                factor,
                transform_of,
                int(np.sum(divergence_chunks)),
            )
            if rank == 0:
                self.info(
                    "NUTS: chunk %d/%d convergence: max R-hat %.3f, min "
                    "bulk ESS %.0f, %d divergent",
                    index + 1,
                    n_chunks,
                    diagnostics["max_rhat"],
                    diagnostics["min_ess_bulk"],
                    diagnostics["divergences"],
                )
            if diagnostics["passed"]:
                stopped = True
                break
        # A single chunk went through the same loop as several, so all the
        # samples, divergences and integration lengths are here together.
        v_chains = jnp.asarray(np.concatenate(sample_chunks, axis=1))
        divergence_values = np.concatenate(divergence_chunks)
        step_values = np.concatenate(step_chunks)
        accept_values = np.concatenate(accept_chunks)
        divergences = int(np.sum(divergence_values))
        accept = float(np.mean(accept_values))
        integration = float(np.mean(step_values))
        draws_per_chain = int(v_chains.shape[1])
        self._nuts_parameters.update(
            {
                "accept_prob": accept,
                "integration_steps": integration,
                "num_draws_per_chain": draws_per_chain,
                "stopped_early": bool(stopped),
            }
        )
        if rank == 0:
            self.info(
                "NUTS: finished in %.0f s on this rank (%d of %d chunks, %d "
                "draws/chain), mean acceptance %.2f, mean %.0f integration "
                "steps per draw",
                time.perf_counter() - started,
                int(np.ceil(draws_per_chain / chunk)),
                n_chunks,
                draws_per_chain,
                accept,
                integration,
            )
        if rank == 0 and integration > 0.75 * 2**self.max_num_doublings:
            self.warning(
                "NUTS: mean trajectory %.0f leapfrogs is close to the %d cap; "
                "raise max_num_doublings or fix the metric before trusting "
                "the draws",
                integration,
                2**self.max_num_doublings,
            )
        return self._nuts_finish(
            v_chains,
            map_j,
            factor,
            transform_of,
            divergences,
        )

    def generate_profiles(
        self,
        solution: int,
        binning: npt.NDArray[np.float64],
    ) -> t.Tuple[
        t.Dict[str, npt.NDArray[np.float64]],
        t.Dict[str, npt.NDArray[np.float64]],
    ]:
        """Profile and spectrum uncertainties from the posterior draws.

        The base implementation walks the samples through the numpy model and
        accumulates an online variance, which the report identified as the
        dominant cost of a run. The draws are already a batch, so they are
        evaluated in one :func:`jax.vmap`'d, compiled call over the
        differentiable model instead, and the variances come straight out of
        the batch.

        Parameters
        ----------
        solution:
            Solution index, only 0 exists

        binning:
            Binning wavenumber grid; kept for interface compatibility, the
            binning operator is already built into the atmosphere

        Returns
        -------
        t.Tuple
            Profile and spectrum error dictionaries

        """
        from taurex import mpi

        if self._samples is None:
            return super().generate_profiles(solution, binning)

        if self.atmosphere is None:
            # A rank that did not run the fit has no compiled atmosphere, so
            # it takes the bands the fitting rank computed. These are a few
            # vectors the length of the profile and spectrum grids, which is
            # cheaper to send than to re-evaluate the draws here.
            return mpi.broadcast(None)
        if mpi.nprocs() > 1 and mpi.get_rank() != 0:
            # Every rank used to evaluate every draw and then keep rank 0's
            # copy. The bands are a full pass over the draws with a bounded
            # batch, so that was N times the same work and N times the batch
            # working set on the node for one answer. Only the fitting rank
            # computes them; the others wait for the broadcast.
            return mpi.broadcast(None)

        atmosphere = self.atmosphere
        # The draws are evaluated inside the compiled program, in a batch
        # bounded by a fixed budget. One vmapped call would put every draw's
        # working set in memory at once - several ``(nlayers, nwn)`` arrays
        # each - which is gigabytes for a few thousand draws of a normal
        # atmosphere, all of it for four small variance vectors.
        # :func:`jax.lax.map` loops instead, so only a batch is resident, and
        # sizing the batch from the model rather than fixing a count keeps the
        # working set bounded whatever the atmosphere looks like. The loop
        # stays inside the compiled program, which a python loop over batches
        # does not.
        per_draw = (
            atmosphere.wngrid.dtype.itemsize
            * atmosphere.model.nLayers
            * atmosphere.wngrid.shape[0]
            * _PROFILE_ARRAYS_PER_DRAW
        )
        batch = max(1, _PROFILE_BATCH_BYTES // max(per_draw, 1))

        def profile_of(draws: Array) -> t.Tuple[Array, Array, Array, Array]:
            return jax.lax.map(atmosphere.profile_state, draws, batch_size=batch)

        theta = jnp.asarray(self._samples, dtype=jnp.float64)
        temperature, active, inactive, depth = jax.block_until_ready(
            jax.jit(profile_of, device=self.device)(theta)
        )
        # ``ForwardModel.compute_error`` clips the native spectrum at 1e-20
        # after ``nan_to_num``. A Laplace posterior that is prior-wide in a
        # weakly constrained direction can reach a draw with a numerically
        # negative depth in a saturated band, and without the same clip the
        # JAX and numpy bands disagree in that bin. Match the reference.
        native_depth = jnp.maximum(jnp.nan_to_num(depth), 1e-20)

        # The SMC particles carry weights, so the band is the weighted
        # standard deviation of the same draws; for equal weights this is the
        # population standard deviation the chain samplers already used.
        weights = jnp.asarray(self.get_weights(0), dtype=jnp.float64)

        def weight_of(values: Array) -> Array:
            """Reshape the weights so they broadcast over the draw axis."""
            return weights.reshape((-1,) + (1,) * (values.ndim - 1))

        def weighted_std(values: Array) -> Array:
            """Standard deviation of the draws along the draw axis."""
            w = weight_of(values)
            mean = jnp.sum(w * values, axis=0)
            variance = jnp.sum(w * (values - mean) ** 2, axis=0)
            return jnp.sqrt(variance)

        profile_dict = {
            "temp_profile_std": np.asarray(weighted_std(temperature)),
            "active_mix_profile_std": np.asarray(weighted_std(active)),
            "inactive_mix_profile_std": np.asarray(weighted_std(inactive)),
        }
        spectrum_dict = {"native_std": np.asarray(weighted_std(native_depth))}
        if atmosphere.binning_matrix is not None:
            # One batched product instead of a vmap over the draws: the
            # operator is a plain matrix so there is nothing to map.
            binned = jnp.matmul(depth, atmosphere.binning_matrix.T)
            # Same clip as ``compute_error``, applied after the binning the way
            # the numpy reference applies it.
            binned = jnp.maximum(jnp.nan_to_num(binned), 1e-20)
            spectrum_dict["binned_std"] = np.asarray(weighted_std(binned))
        result = (profile_dict, spectrum_dict)
        if mpi.nprocs() > 1:
            mpi.broadcast(result)
        return result

    def fisher_information(
        self,
        theta: t.Optional[npt.NDArray[np.float64]] = None,
        data: t.Optional[Array] = None,
        error: t.Optional[Array] = None,
    ) -> npt.NDArray[np.float64]:
        """Fisher information matrix in parameter space.

        ``J^T W J`` with ``J`` the jacobian of the binned spectrum and ``W``
        the inverse variance. Its inverse is the Cramer-Rao bound, so it says
        how well each parameter can ever be measured with this observation, and
        its eigenvectors expose the degenerate directions a retrieval will
        struggle with. Both jacobians are one compiled call, so the diagnostic
        is essentially free once a fit has run.

        Parameters
        ----------
        theta:
            Parameter values to evaluate at; the MAP when None

        data:
            Observation to evaluate against; the fitted one when None

        error:
            Per-bin uncertainty; the fitted one when None

        Returns
        -------
        :obj:`numpy.ndarray`
            Matrix of shape ``(nparams, nparams)``

        """
        if self.atmosphere is None:
            raise ValueError(
                "compute_fit must be run before asking for the Fisher information"
            )
        atmosphere = self.atmosphere
        if theta is None:
            theta = self._map
        if data is None:
            data = atmosphere.observation
        if error is None:
            error = atmosphere.errors

        jacobian_of = jax.jit(jax.jacobian(atmosphere.spectrum), device=self.device)
        jacobian = np.asarray(jacobian_of(jnp.asarray(theta, dtype=jnp.float64)))
        scaled = jacobian / np.asarray(error, dtype=float)[:, None]
        self._fisher = scaled.T @ scaled
        return self._fisher

    @property
    def jitter_map(self) -> t.Optional[float]:
        """Fitted jitter at the mode, or None when no jitter was fitted."""
        return self._jitter_map

    @property
    def nuts_parameters(self) -> t.Optional[t.Dict[str, t.Any]]:
        """Acceptance, integration steps, chains and the convergence report."""
        return self._nuts_parameters

    @property
    def smc_parameters(self) -> t.Optional[t.Dict[str, t.Any]]:
        """How the SMC run spent its budget: start, beta0, stages, gradients."""
        return self._smc_parameters

    @property
    def pilot_parameters(self) -> t.Optional[t.Dict[str, t.Any]]:
        """How the pilot covariance was built, or None when it was off."""
        return self._pilot_parameters

    @property
    def fisher(self) -> t.Optional[npt.NDArray[np.float64]]:
        """Cached Fisher information, filled in by :meth:`fisher_information`."""
        return self._fisher

    def _scout_proposal_components(
        self, laplace_covariance: npt.NDArray[np.float64]
    ) -> t.Optional[
        t.Tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
    ]:
        """Broad proposal components centred on the best scout draws.

        The fitted modes describe one basin each. On the 50k fit the posterior
        is bimodal in the radius and the two solutions lie many local standard
        deviations apart, so a mixture of local Gaussians still had an
        importance ESS of one particle even after widening every component by
        64: the proposal had the wrong support, not merely the wrong width.

        The prior scout already evaluated a few hundred prior draws. The best
        of them are spread across the posterior itself, so their positions are
        a better set of component centres than the fitted modes, and their
        weighted covariance is a better width. One common kernel covariance is
        used for all of them (a KDE): the weighted covariance of those draws,
        plus the Laplace covariance so the directions the draws do not span
        keep the local stiff scale instead of the prior's.

        Parameters
        ----------
        laplace_covariance:
            Posterior covariance at the fitted mode, used to keep the kernel
            positive definite and to set the scale of the directions the few
            scout draws cannot resolve

        Returns
        -------
        ``(centres, covariance, weights)`` or ``None`` when there is no usable
        scout. The weights sum to one over the centres.
        """
        if self._scout_points is None or self._scout_scores is None:
            return None
        # The proposal wants coverage, not smoothness. The smooth screen keeps
        # only the handful of kink-free draws for the gradient fit; building the
        # mixture from those four points left an importance ESS of one particle
        # on the 4 Dec run because they were isolated, terrible-likelihood
        # draws. All finite scout draws are used here instead.
        points_source = self._scout_proposal_points
        scores_source = self._scout_proposal_scores
        if points_source is None or scores_source is None:
            points_source = self._scout_points
            scores_source = self._scout_scores
        points = np.asarray(points_source, dtype=float)
        scores = np.asarray(scores_source, dtype=float)
        finite = np.isfinite(scores)
        points = points[finite]
        scores = scores[finite]
        if points.shape[0] < 2:
            return None

        order = np.argsort(scores)[::-1]
        # The same spacing the starts use: two draws that close would spend two
        # components on the same place. It is much smaller than the separation
        # of the two radius solutions, so both survive.
        spacing = 0.5 * max(self.start_scale, 0.1)
        centres: t.List[npt.NDArray[np.float64]] = []
        heights: t.List[float] = []
        for index in order:
            candidate = points[index]
            if any(
                float(np.linalg.norm(candidate - kept)) < spacing
                for kept in centres
            ):
                continue
            centres.append(candidate)
            heights.append(float(scores[index]))
            if len(centres) >= _SMC_SCOUT_COMPONENTS:
                break
        if len(centres) < 2:
            return None
        centre_array = np.asarray(centres, dtype=float)
        height_array = np.asarray(heights, dtype=float)
        weights = np.exp(height_array - np.max(height_array))
        weights = weights / weights.sum()
        # Half the mass uniform: the score of a sparse prior draw is noisy and
        # one lucky draw should not own the whole scout share.
        weights = 0.5 * weights + 0.5 / weights.size
        weights = weights / weights.sum()

        mean = np.average(centre_array, axis=0, weights=weights)
        centred = centre_array - mean
        covariance = (centred * weights[:, None]).T @ centred
        covariance = 0.5 * (covariance + covariance.T)
        laplace = np.asarray(laplace_covariance, dtype=float)
        covariance = covariance + 0.5 * (laplace + laplace.T)
        ridge = 1e-12 * max(float(np.trace(covariance)), 1.0)
        covariance = covariance + ridge * np.eye(covariance.shape[0])
        if not _is_positive_definite(covariance):
            return None
        self.info(
            "SMC: the scout supplies %d broad proposal components from %d "
            "finite prior draws, spanning %.0f nats of posterior and %.1f in u "
            "across their centres",
            centre_array.shape[0],
            points.shape[0],
            float(height_array.max() - height_array.min()),
            float(
                np.max(
                    np.linalg.norm(centre_array - mean, axis=1)
                )
            ),
        )
        return centre_array, covariance, weights

    @staticmethod
    def _particle_metric(
        positions: t.Any,
        weights: t.Any,
        previous: np.ndarray,
    ) -> np.ndarray:
        """Inverse mass matrix from the weighted particle population.

        A population metric describes where the next stage has to move rather
        than the curvature at one point: it narrows as tempering narrows the
        target, and it needs neither a Hessian nor an L-BFGS history, which is
        what lets ``smc_fit = adam`` stand in for the quasi-Newton fit. A
        degenerate population leaves the previous metric in place.

        Parameters
        ----------
        positions:
            Particles in unconstrained space, one row each

        weights:
            Normalised weights of those particles, or ``None`` for the
            unweighted spread (used at a prior start, where the particles
            describe the target before any likelihood has been applied)

        previous:
            Metric to keep when the population has no spread

        Returns
        -------
        :obj:`numpy.ndarray`
            Positive definite inverse mass matrix
        """
        population = np.asarray(positions, dtype=float)
        count = population.shape[0]
        if count < 2:
            return previous
        average = None
        if weights is not None:
            weight = np.asarray(weights, dtype=float)
            total = float(np.sum(weight))
            if not np.isfinite(total) or total <= 0.0:
                return previous
            # A collapsed stage puts almost all of the weight on a handful of
            # particles, and the weighted covariance then shrinks to a point.
            # Keeping half the mass uniform preserves the spread the moved
            # particles do have, so the next stage does not inherit a metric
            # that freezes the HMC move.
            average = 0.5 * (weight / total) + 0.5 / count
        covariance = np.atleast_2d(
            np.cov(population, rowvar=False, aweights=average)
        )
        covariance = 0.5 * (covariance + covariance.T)
        covariance = covariance + 1e-6 * np.eye(covariance.shape[0])
        if not LaplaceOptimizer._is_usable_covariance(covariance):
            return previous
        # A population that collapsed to a near point still gives a positive
        # definite matrix, but one whose scale is orders of magnitude below the
        # previous metric; adopting it would cut the step size to nothing. Keep
        # the previous metric in that case.
        previous_trace = float(np.trace(np.asarray(previous, dtype=float)))
        if previous_trace > 0.0 and float(np.trace(covariance)) < 1e-4 * previous_trace:
            return previous
        return covariance

    def _refresh_particles(
        self,
        positions: npt.NDArray[np.float64],
        covariance: npt.NDArray[np.float64],
        log_prior_fn: t.Callable[[Array], Array],
        local_likelihood: t.Callable[
            [npt.NDArray[np.float64]], npt.NDArray[np.float64]
        ],
        local_slice: slice,
        gather: t.Callable[
            [npt.NDArray[np.float64]], npt.NDArray[np.float64]
        ],
        seed_offset: int = 0,
    ) -> t.Tuple[npt.NDArray[np.float64], float]:
        """De-duplicate the resampled particles with random-walk Metropolis.

        The ladder returns particles that were resampled down to roughly
        ``smc_target_ess`` distinct points, each copied several times, and one
        HMC transition per stage does not separate the copies: the whitened
        step is a few thousandths of a posterior standard deviation because the
        kink-dominated Hessian forces it small. The posterior then looks like a
        handful of spikes even though its weights are healthy.

        A random walk is the cheap kernel that can fix that. Each proposal
        costs one likelihood, not the ``smc_hmc_steps + 1`` gradients of an HMC
        transition, so twenty steps cost about one HMC stage. The proposal
        covariance is half the Laplace covariance and half the particle
        covariance: the first carries the prior-scale width of the flat
        directions the data leave free, the second the spread the particles
        actually have, so the walk moves along the valley rather than across
        it. The proposal is symmetric in ``u``, so the Metropolis ratio is the
        target ratio and the kernel leaves the posterior invariant.

        Parameters
        ----------
        positions:
            Global particles in unconstrained space, after resampling

        covariance:
            Laplace covariance in ``u``, used as the stiff part of the proposal

        log_prior_fn:
            Log prior density in ``u``, Jacobian included

        local_likelihood:
            Log likelihood of this rank's particle slice

        local_slice:
            This rank's contiguous slice of the global particle axis

        gather:
            Rebuild the global particle array from the local slices

        seed_offset:
            Distinguishes the random streams of different MPI ranks

        Returns
        -------
        positions, acceptance:
            Refreshed global particles and the mean acceptance rate
        """
        dimension = positions.shape[1]
        population = self._particle_metric(positions, None, covariance)
        proposal = 0.5 * (np.asarray(covariance, dtype=float) + population)
        proposal = 0.5 * (proposal + proposal.T)
        # 2.38/sqrt(d) is the Gaussian random-walk optimum; the user scale
        # multiplies it so a run can trade acceptance for step length.
        scale = self.smc_refresh_step * 2.38 / np.sqrt(dimension)
        ridge = max(float(np.trace(proposal)) / dimension, 1.0) * 1e-10
        try:
            factor = np.linalg.cholesky(proposal + ridge * np.eye(dimension))
        except np.linalg.LinAlgError:
            factor = np.linalg.cholesky(np.asarray(covariance, dtype=float))
        factor = factor * scale

        local = np.array(positions[local_slice], dtype=float, copy=True)

        def target_of(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """Log posterior density of a local batch at beta = 1."""
            prior = np.asarray(
                jax.block_until_ready(
                    jax.vmap(log_prior_fn)(jnp.asarray(values))
                )
            )
            return prior + np.asarray(local_likelihood(values), dtype=float)

        target = target_of(local)
        base = 0 if self.seed is None else int(self.seed)
        accepted = 0.0
        for step in range(self.smc_refresh_steps):
            rng = np.random.default_rng(
                base + seed_offset + 1009 * (step + 1)
            )
            proposal_pos = local + rng.standard_normal(local.shape) @ factor.T
            target_p = target_of(proposal_pos)
            log_alpha = target_p - target
            log_alpha = np.where(np.isfinite(log_alpha), log_alpha, -np.inf)
            accept = np.log(rng.random(local.shape[0])) < log_alpha
            local = np.where(accept[:, None], proposal_pos, local)
            target = np.where(accept, target_p, target)
            accepted += float(np.mean(accept))
        return gather(local), accepted / max(self.smc_refresh_steps, 1)

    @staticmethod
    def _is_usable_covariance(covariance: t.Any) -> bool:
        """Whether a matrix can serve as a covariance and HMC metric.

        Parameters
        ----------
        covariance:
            Candidate matrix

        Returns
        -------
        bool
            True when it is finite, symmetric and positive definite

        """
        matrix = np.asarray(covariance, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            return False
        if not np.all(np.isfinite(matrix)):
            return False
        matrix = 0.5 * (matrix + matrix.T)
        return float(np.min(np.linalg.eigvalsh(matrix))) > 0.0

    @staticmethod
    def _lbfgs_covariance(state: t.Any, dimension: int) -> t.Optional[np.ndarray]:
        """Inverse-Hessian approximation from an optax L-BFGS state.

        A parameter pinned to a prior bound makes the likelihood Hessian of the
        constrained vector non-finite, and the Laplace proposal then cannot be
        built. The L-BFGS history is already there from the mode fit: its
        curvature pairs are finite even at a bound, and running the two-loop
        recursion on them gives a positive definite inverse Hessian without a
        single extra model evaluation. It describes the objective without the
        transform Jacobian, so it is broader than the posterior; for a proposal
        that is the safe direction.

        Parameters
        ----------
        state:
            State returned by the compiled L-BFGS solve

        dimension:
            Number of unconstrained coordinates

        Returns
        -------
        :obj:`numpy.ndarray` or None
            Positive definite approximation, or None when the history is empty

        """
        curvature = state[0]
        count = int(np.asarray(curvature.count))
        memory = int(curvature.diff_params_memory.shape[0])
        pairs = min(count, memory)
        if pairs <= 0:
            return None

        def ordered(values: np.ndarray) -> np.ndarray:
            order = [int((count - 1 - j) % memory) for j in range(pairs)]
            return np.asarray(values, dtype=float)[order]

        steps = ordered(curvature.diff_params_memory)
        gradients = ordered(curvature.diff_updates_memory)
        weights = ordered(curvature.weights_memory)

        curvature_products = np.sum(steps * gradients, axis=1)
        gradient_norms = np.sum(gradients * gradients, axis=1)
        positive = curvature_products > 0.0
        if not np.any(positive):
            return None
        steps = steps[positive]
        gradients = gradients[positive]
        weights = weights[positive]
        gradient_norms = gradient_norms[positive]
        pairs = steps.shape[0]
        if gradient_norms[0] <= 0.0:
            return None
        gamma = float(curvature_products[positive][0] / gradient_norms[0])

        inverse = np.empty((dimension, dimension), dtype=float)
        for column in range(dimension):
            vector = np.zeros(dimension, dtype=float)
            vector[column] = 1.0
            alpha = np.empty(pairs, dtype=float)
            for index in range(pairs):
                alpha[index] = weights[index] * float(steps[index] @ vector)
                vector = vector - alpha[index] * gradients[index]
            result = gamma * vector
            for index in range(pairs - 1, -1, -1):
                beta = weights[index] * float(gradients[index] @ result)
                result = result + steps[index] * (alpha[index] - beta)
            inverse[:, column] = result

        inverse = 0.5 * (inverse + inverse.T)
        if not np.all(np.isfinite(inverse)):
            return None
        eigenvalues, eigenvectors = np.linalg.eigh(inverse)
        floor = max(float(np.max(eigenvalues)) * 1e-10, 1e-12)
        clipped = np.clip(eigenvalues, floor, None)
        return (eigenvectors * clipped) @ eigenvectors.T

    def _laplace_covariance(
        self,
        hessian_of: t.Callable[[Array], Array],
        u_map: Array,
    ) -> t.Tuple[Array, float]:
        """Gaussian approximation of the posterior, in unconstrained space.

        The Hessian is taken in the unconstrained space because that is where
        the posterior is well conditioned: the sigmoid saturation that makes
        the parameter space awkward is exactly what keeps ``u`` of order one.

        A retrieval Hessian still spans many orders of magnitude across its
        eigenvalues, and its numerically null directions are what break a plain
        inversion. Everything is therefore divided by the largest entry of the
        Hessian, which bounds the matrix, and the precision of every direction
        is clipped from below at the prior's own precision. A posterior cannot
        be wider than its prior, so that clip caps those variances at the prior
        variance instead of letting them go undefined; directions with real
        curvature sit orders of magnitude above it and are unaffected.

        The Hessian itself is taken with :func:`jax.hessian`, which is
        forward-over-reverse: one reverse pass per parameter, rather than the
        reverse-over-reverse nesting a jacobian of a gradient would cost.

        Parameters
        ----------
        hessian_of:
            Compiled Hessian of the negative log posterior

        u_map:
            Location of the optimum

        Returns
        -------
        covariance:
            Covariance of the scaled Hessian's inverse

        variance_scale:
            Factor that turns that covariance into the covariance of ``u``

        Notes
        -----
        Only the Hessian itself is a device computation. The matrix it
        produces is ``nparams`` by ``nparams``, so the scaling, the ridge and
        the inversion are done in numpy on the host: each operation of a few
        hundred entries costs more to dispatch on the device than to compute,
        and leaving them in JAX compiles one small program per operation.

        """
        return self._covariance_from_hessian(np.asarray(hessian_of(u_map)))

    def _covariance_from_hessian(
        self, hessian: npt.NDArray[np.float64]
    ) -> t.Tuple[npt.NDArray[np.float64], float]:
        """Inverse of a symmetric Hessian with its spectrum clipped.

        Parameters
        ----------
        hessian:
            Hessian of the negative log posterior in ``u``

        Returns
        -------
        covariance:
            Covariance in the scaled space

        variance_scale:
            Factor that turns it into the covariance of ``u``

        """
        hessian = np.asarray(hessian, dtype=float)
        hessian = 0.5 * (hessian + hessian.T)

        largest = float(np.max(np.abs(hessian)))
        if largest == 0.0 or not np.isfinite(largest):
            # A flat posterior is not an error: there is simply nothing for the
            # data to constrain, so every sample is the optimum itself.
            size = hessian.shape[0]
            return np.eye(size, dtype=hessian.dtype), 0.0

        scaled = hessian / largest
        # The directions the data does not constrain show up as eigenvalues far
        # below the curvature scale, or as small negative ones from numerical
        # noise at the optimum. Inverting them needs a lower bound on the
        # precision, and the bound that the model itself implies is the prior's:
        # a posterior cannot be wider than its prior. The u-space prior is the
        # logistic/standard-normal one, whose variance is ``pi**2 / 3``, so its
        # precision is ``3 / pi**2``; in the units of ``scaled`` that is
        # ``3 / (pi**2 * largest)``. Clipping there caps every covariance
        # eigenvalue at ``pi**2 / 3``.
        #
        # The floor used to be ``eigenvalue_floor`` times the largest eigenvalue.
        # That is fine for a well conditioned Hessian, but a retrieval Hessian
        # with several weakly constrained combinations spans more than three
        # decades, and the relative floor then becomes an enormous absolute
        # precision: on the 11-parameter WFC3 fit it pinned every soft direction
        # to a variance of 1e-3. The SMC proposal was then ~100x too narrow
        # (importance weights collapsed to 2/1024 and the run fell back to the
        # prior) and the HMC metric forced a step size of 1e-3, which froze the
        # particles. The prior cap is the bound the model actually implies.
        eigenvalues, eigenvectors = np.linalg.eigh(scaled)
        prior_precision = 3.0 / np.pi**2
        floor = max(prior_precision / largest, np.finfo(float).tiny)
        clipped = (eigenvectors * np.clip(eigenvalues, floor, None)) @ eigenvectors.T

        covariance = np.linalg.inv(clipped)
        covariance = 0.5 * (covariance + covariance.T)
        return covariance, 1.0 / largest

    def _adjust_for_prior_dominated(
        self,
        full_hessian: npt.NDArray[np.float64],
        prior_hessian: npt.NDArray[np.float64],
        covariance_u: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Reset the prior-dominated *directions* of a covariance.

        The flat part of a retrieval posterior is a degeneracy: a combination
        of parameters the data leave unconstrained, not one coordinate at a
        time. Testing coordinates individually misses it, because every
        coordinate of the combination looks constrained, and it can flag a
        coordinate the data does constrain. The data curvature
        ``full - prior`` is therefore diagonalised, and a direction whose data
        error bar is ``sigma`` prior standard deviations wide is given the
        prior's own variance along that direction.

        Parameters
        ----------
        full_hessian:
            Hessian of the negative log posterior in ``u``, Jacobian included

        prior_hessian:
            Hessian of its prior-and-Jacobian part

        covariance_u:
            Covariance or metric in ``u`` space

        Returns
        -------
        :obj:`numpy.ndarray`
            The covariance, with the prior-dominated directions at the prior
            scale
        """
        if not self.prior_dominated_sigma:
            return covariance_u
        full = np.asarray(full_hessian, dtype=float)
        prior = np.asarray(prior_hessian, dtype=float)
        covariance = np.asarray(covariance_u, dtype=float)
        n_physical = self._n_physical
        data = full - prior
        data = 0.5 * (data + data.T)
        # The jitter's prior is not the logistic one, so it is not part of the
        # subspace and its coordinate is left untouched.
        block = data[:n_physical, :n_physical]
        block = 0.5 * (block + block.T)
        values, vectors = np.linalg.eigh(block)
        # ``1 / sqrt(value)`` is the data error bar along that eigenvector, and
        # the prior's is ``pi / sqrt(3)`` along every direction. The data adds
        # less than ``1 / sigma**2`` of the prior precision when
        # ``value < 3 / (sigma**2 * pi**2)``.
        threshold = 3.0 / (self.prior_dominated_sigma**2 * np.pi**2)
        flat = (values <= 0.0) | (values < threshold)
        count = int(np.count_nonzero(flat))
        if count == 0:
            return covariance
        basis = vectors[:, flat]
        # ``P`` projects onto the flat subspace in the full ``u`` space; the
        # flat block of the covariance is replaced by the prior's variance and
        # the data-constrained block and the cross terms are left alone.
        projector = np.zeros(covariance.shape, dtype=float)
        projector[:n_physical, :n_physical] = basis @ basis.T
        adjusted = (
            covariance
            - projector @ covariance @ projector
            + (np.pi**2 / 3.0) * projector
        )
        adjusted = 0.5 * (adjusted + adjusted.T)
        if not self._is_usable_covariance(adjusted):
            return covariance
        loading = np.sum(basis**2, axis=1)
        named = np.argsort(-loading)[: max(1, min(count, 3))]
        self.info(
            "Sampler: %d of %d directions are prior dominated (%s carry them), "
            "so their whitening uses the prior scale; the data adds under %.2g "
            "of the prior precision there; effective dimension %d",
            count,
            n_physical,
            ", ".join(self.fit_names[index] for index in named),
            1.0 / self.prior_dominated_sigma**2,
            n_physical - count,
        )
        return adjusted

    def _parameter_covariance(
        self,
        covariance: Array,
        variance_scale: float,
        jacobian_of: t.Callable[[Array], Array],
        u_map: Array,
    ) -> npt.NDArray[np.float64]:
        """Carry the unconstrained covariance back to parameter space.

        Parameters
        ----------
        covariance:
            Covariance in the scaled unconstrained space

        variance_scale:
            Factor that turns it into the covariance of ``u``

        jacobian_of:
            Compiled jacobian of the map from ``u`` to the parameters

        u_map:
            Location of the optimum

        Returns
        -------
        :obj:`numpy.ndarray`
            Covariance in parameter space

        """
        jacobian = np.asarray(jacobian_of(u_map))
        full = jacobian @ (np.asarray(covariance) * variance_scale) @ jacobian.T
        full = 0.5 * (full + full.T)
        return np.asarray(full).copy()

    def _draw_samples(
        self,
        u_map: Array,
        covariance: Array,
        variance_scale: float,
        transform_of: t.Callable[[Array], Array],
    ) -> npt.NDArray[np.float64]:
        """Draw posterior samples from the Gaussian approximation.

        The draws are made in unconstrained space and pushed through the prior
        transforms, so every sample lands inside the support of its prior
        however wide the Gaussian is. The Cholesky factor is taken in the scaled
        space for conditioning and applied to the samples only at the end,
        which avoids ever forming the ill-conditioned covariance of ``u``
        itself.

        Parameters
        ----------
        u_map:
            Unconstrained vector at the optimum

        covariance:
            Covariance in the scaled unconstrained space

        variance_scale:
            Factor that turns it into the covariance of ``u``

        transform_of:
            Compiled map from ``u`` to the parameters

        Returns
        -------
        :obj:`numpy.ndarray`
            Samples with shape ``(num_samples, nparams)``

        """
        seed = 0 if self.seed is None else int(self.seed)
        # The draws are built on the host: a Gaussian with a handful of
        # columns costs more to dispatch on the device than to compute, and
        # the compiled transform below is the only part that needs to be a
        # program of its own. Drawing the deviates through
        # :func:`jax.random.normal` outside a compiled function compiles the
        # whole bit generator chain for two thousand by four numbers, which
        # costs about a second on the first call.
        factor = np.linalg.cholesky(np.asarray(covariance))
        normal = np.random.default_rng(seed).standard_normal(
            (self.num_samples, u_map.shape[0])
        )
        offset = normal @ factor.T * float(np.sqrt(variance_scale))
        draws = np.asarray(u_map)[None, :] + offset
        # One traced call for all the samples: the transform is a handful of
        # scalar operations per parameter, so a python loop over two thousand
        # draws would be pure dispatch overhead.
        theta = transform_of(jnp.asarray(draws))
        return np.asarray(theta).copy()

    def _scout_starts(
        self,
        key: Array,
        u0: Array,
        log_prior_fn: t.Callable[[Array], Array],
        log_likelihood_fn: t.Callable[[Array], Array],
        mode_objective: t.Callable[[Array], Array],
        dtype: jnp.dtype,
    ) -> Array:
        """Multi-start points from the best of a coarse prior draw.

        The u-space prior is the standard logistic whatever the parameter
        prior is: ``logit(uniform)`` is therefore an exact prior draw. Each
        point costs one forward pass and no gradient, and the local fits then
        refine the best basins. The candidates' gradients are then measured
        with the fit's own ``mode_objective``, which is the compiled gradient
        the local fit will use as well, so the screen adds no program.

        Parameters
        ----------
        key:
            Random key

        u0:
            Unconstrained vector of the point in the input file, kept as the
            first start

        log_prior_fn, log_likelihood_fn:
            Unconstrained log prior and log likelihood, summed into the
            posterior score the scout ranks by

        mode_objective:
            Negative log posterior the local fits minimise, used for the
            gradient screen

        dtype:
            Floating point dtype of the working arrays

        Returns
        -------
        :obj:`jax.Array`
            ``(n_starts, dimension)`` starting points
        """
        dimension = int(u0.shape[0])
        from taurex.mpi import allgather
        from taurex.mpi import get_rank
        from taurex.mpi import nprocs

        rank = get_rank()
        size = nprocs()
        # Only the sharded samplers bring every rank into this method; for the
        # others the non-root ranks have already returned to the fit broadcast,
        # so a collective here would deadlock. On the sharded samplers the scout
        # is split: every rank used to evaluate the same draws, which left the
        # cheap global phase doing 16x the necessary work while the node's
        # memory stayed mostly empty.
        distributed = size > 1 and self.sampler in ("smc", "nuts")
        # A second fit on the same object must not reuse the first scout's
        # draws; the proposal only uses them when this run produced them.
        self._scout_points = None
        self._scout_scores = None
        self._scout_proposal_points = None
        self._scout_proposal_scores = None
        key, draw_key = jax.random.split(key)
        cube = jax.random.uniform(
            draw_key,
            (self.n_scout, dimension),
            dtype=dtype,
            minval=1e-3,
            maxval=1.0 - 1e-3,
        )
        points = jax.scipy.special.logit(cube)
        if self.jitter:
            key, jitter_key = jax.random.split(key)
            magnitude = jnp.abs(
                jax.random.normal(jitter_key, (self.n_scout,), dtype=dtype)
            )
            points = points.at[:, dimension - 1].set(
                jnp.log(jnp.clip(magnitude, 1e-3, None))
            )
        # The input point is evaluated with the scout so the log can say whether
        # the scout actually found something better, without a second compiled
        # forward pass. It is excluded from the candidate selection below.
        points = jnp.concatenate([jnp.asarray(u0, dtype=dtype)[None, :], points])

        def score(point: Array) -> Array:
            total = log_prior_fn(point) + log_likelihood_fn(point)
            return jnp.where(jnp.isfinite(total), total, -jnp.inf)

        def score_all(values: Array) -> Array:
            # One point at a time on device: this reuses the single-point
            # likelihood program the fit already compiles, instead of building
            # a second batched one just for the scout.
            return jax.lax.map(score, values, batch_size=1)

        started = time.perf_counter()
        total = int(points.shape[0])
        if distributed:
            # Contiguous slices, in rank order: the gather reconstructs the
            # original order, so every rank derives the same selection.
            chunk = -(-total // size)
            start = rank * chunk
            stop = min(start + chunk, total)
            if stop > start:
                local = np.asarray(
                    jax.block_until_ready(
                        jax.jit(score_all, device=self.device)(
                            points[start:stop]
                        )
                    ),
                    dtype=float,
                )
            else:
                local = np.empty(0, dtype=float)
            scores = np.concatenate(allgather(local))
        else:
            scores = np.asarray(
                jax.block_until_ready(
                    jax.jit(score_all, device=self.device)(points)
                ),
                dtype=float,
            )
        points_np = np.asarray(points, dtype=float)
        input_score = float(scores[0])
        finite = np.flatnonzero(np.isfinite(scores))
        finite = finite[finite >= 1]
        self._scout_points = points_np[finite].copy()
        self._scout_scores = scores[finite].copy()
        # Kept separately for the SMC proposal: the smooth-only screen below
        # overwrites ``_scout_points`` with the few kink-free draws, which are
        # the right starts for a gradient fit but the wrong centres for an
        # importance proposal.
        self._scout_proposal_points = self._scout_points
        self._scout_proposal_scores = self._scout_scores
        if finite.size == 0:
            self.warning(
                "Mode fit: none of the %d scouted prior draws has a finite "
                "posterior; falling back to the input point and its jitter",
                self.n_scout,
            )
            noise = np.asarray(
                jax.random.normal(
                    key, (self.n_starts - 1, dimension), dtype=dtype
                )
            )
            starts_np = np.vstack(
                [
                    np.asarray(u0, dtype=float)[None, :],
                    np.asarray(u0, dtype=float)[None, :]
                    + self.start_scale * noise,
                ]
            )
            return jnp.asarray(starts_np, dtype=dtype)

        order = finite[np.argsort(scores[finite])[::-1]]
        slots = self.n_starts - 1
        # Screen the candidates by gradient before spending a rank on them: a
        # good score at a kink is a bad starting point, and one bad start holds
        # up the whole distributed fit because every rank waits at the gather.
        # The screen is wider than the start count because on the 50k fit the
        # entire top of the likelihood is a cloud-deck kink (0 of the first 128
        # smooth) and the smooth basins only appear further down the score
        # order. Screening only a window of 128 left the run with the same
        # kink starts and produced a bit-identical repeat of the collapse to a
        # spike, so the window now covers the whole scout. It follows
        # ``n_scout`` rather than a fixed 1024, so raising the scout also widens
        # the screen and the SMC proposal instead of only adding forward passes.
        candidate_count = min(int(order.size), max(16 * self.n_starts, self.n_scout))
        candidates = order[:candidate_count]

        def gradient_norm(point: Array) -> Array:
            gradient = jax.grad(mode_objective)(point)
            finite_gradient = jnp.all(jnp.isfinite(gradient))
            return jnp.where(
                finite_gradient,
                jnp.linalg.norm(gradient, ord=jnp.inf),
                jnp.inf,
            )

        def gradient_norms_of(values: Array) -> Array:
            return jax.lax.map(gradient_norm, values, batch_size=1)

        if distributed:
            # Same split, same reason: the screen is cheap but was also done in
            # full on every rank.
            count = int(candidates.size)
            grad_chunk = -(-count // size)
            grad_start = rank * grad_chunk
            grad_stop = min(grad_start + grad_chunk, count)
            if grad_stop > grad_start:
                local_gradients = np.asarray(
                    jax.block_until_ready(
                        jax.jit(gradient_norms_of, device=self.device)(
                            points[jnp.asarray(candidates[grad_start:grad_stop])]
                        )
                    ),
                    dtype=float,
                )
            else:
                local_gradients = np.empty(0, dtype=float)
            candidate_gradients = np.concatenate(
                allgather(local_gradients)
            )
        else:
            candidate_gradients = np.asarray(
                jax.block_until_ready(
                    jax.jit(gradient_norms_of, device=self.device)(
                        points[jnp.asarray(candidates)]
                    )
                ),
                dtype=float,
            )
        smooth = [
            int(candidate)
            for candidate, norm in zip(candidates, candidate_gradients)
            if np.isfinite(norm) and norm <= _SCOUT_GRADIENT_CAP
        ]
        finite_gradients = candidate_gradients[np.isfinite(candidate_gradients)]
        median_gradient = (
            float(np.median(finite_gradients))
            if finite_gradients.size
            else float("nan")
        )
        # Ranked starts must have a slope, not a kink. If the smooth candidates
        # are fewer than the ranks, the remaining starts are jittered copies of
        # the smooth ones rather than the high-scoring kinks: a kink has no
        # usable Hessian, and on the 4 Dec run letting one win produced a
        # Laplace metric that collapsed the SMC posterior to a spike.
        pad_smooth = False
        if len(smooth) >= 1:
            order = np.asarray(smooth, dtype=np.int64)
            pad_smooth = len(smooth) < slots
            self._scout_points = points_np[order].copy()
            self._scout_scores = scores[order].copy()
            self.info(
                "Mode fit: %d of %d scout candidates have a gradient below "
                "%.0f (median %.2g); keeping only the smooth ones",
                len(smooth),
                int(candidates.size),
                _SCOUT_GRADIENT_CAP,
                median_gradient,
            )
        else:
            # No smooth point in the screened window. Keep the score order but
            # say so: every start is a kink and the Hessian the sampler builds
            # from one is not a posterior covariance.
            self.warning(
                "Mode fit: none of the %d scout candidates has a gradient "
                "below %.0f (median %.2g); the high-likelihood region is "
                "kink-dominated and the starts are not modes",
                int(candidates.size),
                _SCOUT_GRADIENT_CAP,
                median_gradient,
            )
        spacing = 0.5 * max(self.start_scale, 0.1)
        chosen: t.List[npt.NDArray[np.float64]] = []
        for index in order:
            candidate = points_np[index]
            if any(
                float(np.linalg.norm(candidate - kept)) < spacing
                for kept in chosen
            ):
                continue
            chosen.append(candidate)
            if len(chosen) >= slots:
                break
        if len(chosen) < slots:
            if pad_smooth and chosen:
                # Jitter the smooth points instead of promoting a kink. The
                # jitter is a quarter of the start scale, small enough to stay
                # on the same side of a layer boundary.
                fill = slots - len(chosen)
                base = np.asarray(chosen, dtype=float)
                key, jitter_key = jax.random.split(key)
                noise = np.asarray(
                    jax.random.normal(
                        jitter_key, (fill, dimension), dtype=dtype
                    )
                ) * (0.25 * max(self.start_scale, 0.1))
                extra = base[np.arange(fill) % base.shape[0]] + noise
                chosen.extend(list(extra))
            else:
                # The prior draw was too clustered for the spacing; fill the
                # remaining ranks with the next best distinct points.
                for index in order:
                    if len(chosen) >= slots:
                        break
                    candidate = points_np[index]
                    if any(np.allclose(candidate, kept) for kept in chosen):
                        continue
                    chosen.append(candidate)
        if not chosen:
            chosen = [np.asarray(u0, dtype=float)]
        starts = np.vstack(
            [np.asarray(u0, dtype=float)[None, :], np.asarray(chosen, dtype=float)]
        )
        # The distributed fit indexes ``starts`` by start number, so the array
        # must have exactly ``n_starts`` rows even when the prior draw was
        # almost entirely non-finite.
        while starts.shape[0] < self.n_starts:
            starts = np.vstack([starts, starts[-1][None, :]])
        self.info(
            "Mode fit: scouted %d prior draws on %d rank(s) in %.0f s, %d "
            "with a finite posterior; the best scores %.2f against %.2f at "
            "the input point",
            self.n_scout,
            size if distributed else 1,
            time.perf_counter() - started,
            int(finite.size),
            float(np.max(scores[finite])),
            input_score,
        )
        return jnp.asarray(starts[: self.n_starts], dtype=dtype)

    def _starting_point(
        self, transforms: t.Sequence[PriorTransform], dtype: jnp.dtype
    ) -> Array:
        """Unconstrained vector that reproduces the current parameter values.

        Parameters
        ----------
        transforms:
            Prior transforms of the fitted parameters

        dtype:
            Floating point dtype to use

        Returns
        -------
        :obj:`jax.Array`
            Unconstrained vector

        """
        cube = []
        for param, transform in zip(self.fitting_parameters, transforms, strict=True):
            value = float(param.fit_value)
            cube.append(min(max(transform.inverse(value), 1e-6), 1.0 - 1e-6))
        cube_array = jnp.asarray(cube, dtype=dtype)
        return jax.scipy.special.logit(cube_array)

    # ------------------------------------------------------------------
    # Sampler interface
    # ------------------------------------------------------------------
    def get_solution(self):
        """Yield the MAP and median parameter vectors.

        Yields
        ------
        solution:
            Solution index

        map:
            Parameter values at the maximum a posteriori point

        median:
            Median of the Laplace samples

        extra:
            Samples, their weights and the per-parameter summaries taken from
            them, under the same keys :class:`~taurex.optimizer.multinest.
            MultiNestOptimizer` writes. The samplers here already hold the
            draws: the Laplace approximation makes ``num_samples`` of them
            from the fitted covariance, NUTS makes them from its chains, and
            SMC returns its weighted particles. Until now only the
            median of those draws was used and the draws themselves dropped,
            which left the output file with no ``fit_params``/``tracedata``/
            ``weights`` and made ``taurex-plot --plot-posteriors`` (and any
            comparison against a nested-sampling corner plot) impossible.
            Storing them costs one array of ``num_samples`` x ``nparams``
            floats, so no extra likelihood evaluations.

        """
        yield 0, self._map, self._median, [
            ("fit_params", self._fit_params()),
            ("tracedata", self.get_samples(0)),
            ("weights", self.get_weights(0)),
        ]

    def _fit_params(self) -> t.Dict[str, t.Dict[str, t.Any]]:
        """Summarise the samples of every fitted parameter.

        ``value``, ``sigma_m`` and ``sigma_p`` are the 16/50/84 weighted
        quantiles of the draws, computed with
        :func:`~taurex.util.quantile_corner` and read with the same keys
        ``multinest.get_solution`` writes, so the plotter and the parameter
        table need no branch per optimizer. ``laplace_sigma`` additionally
        carries the diagonal of the fitted covariance, which is the error bar
        the approximation itself quotes; comparing it with ``sigma_m`` and
        ``sigma_p`` shows where the prior transform has bent the draws away
        from the Gaussian.

        Returns
        -------
        :obj:`dict`
            Mapping of parameter name to its summary

        """
        samples = self.get_samples(0)
        weights = self.get_weights(0)
        covariance = self._covariance
        summary = {}
        for idx, param_name in enumerate(self.fit_names):
            trace = samples[:, idx]
            q_16, q_50, q_84 = quantile_corner(
                trace,
                [0.16, 0.5, 0.84],
                weights=weights,
            )
            summary[param_name] = {
                "value": q_50,
                "sigma_m": q_50 - q_16,
                "sigma_p": q_84 - q_50,
                "mean": np.average(trace, weights=weights),
                "laplace_sigma": (
                    float(np.sqrt(covariance[idx, idx]))
                    if covariance is not None
                    else float("nan")
                ),
                "trace": trace,
            }
        return summary

    def get_samples(self, solution_id: int) -> npt.NDArray[np.float64]:
        """Posterior draws of the fitted solution.

        The Laplace and NUTS paths return equally weighted draws; SMC returns
        weighted particles, whose weights are available from
        :meth:`get_weights`.

        Parameters
        ----------
        solution_id:
            Solution index, only 0 exists

        Returns
        -------
        :obj:`numpy.ndarray`
            Samples in the same parameter space as the MAP

        """
        if self._samples is None:
            raise ValueError("compute_fit must be run before asking for samples")
        return self._samples

    def get_weights(self, solution_id: int) -> npt.NDArray[np.float64]:
        """Weights of the posterior samples.

        The Laplace and NUTS draws are already samples from the posterior, so
        they carry equal weight. The SMC particles carry the
        weights the run ended with - the proposal weights when the shortcut
        applied, or the last stage's weights after tempering - and those are
        returned so the reported quantiles use them instead of pretending the
        particles are equally probable.

        Parameters
        ----------
        solution_id:
            Solution index, only 0 exists

        Returns
        -------
        :obj:`numpy.ndarray`
            Normalised weights

        """
        samples = self.get_samples(solution_id)
        if self._weights is not None:
            return self._weights
        return np.full(samples.shape[0], 1.0 / samples.shape[0])

    @property
    def covariance(self) -> t.Optional[npt.NDArray[np.float64]]:
        """Covariance of the Laplace approximation in parameter space."""
        return self._covariance

    @property
    def log_posterior(self) -> t.Optional[float]:
        """Log posterior at the maximum a posteriori point."""
        return self._log_posterior

    @property
    def log_evidence(self) -> t.Optional[float]:
        """Log Bayesian evidence, when the sampler estimates one.

        Only ``sampler='smc'`` returns this: the chain samplers normalise the
        posterior internally and drop the constant. ``None`` when no evidence
        was computed.
        """
        return self._log_evidence

    @property
    def log_evidence_error(self) -> t.Optional[float]:
        """Estimated standard error of :attr:`log_evidence`, or None.

        It is the quadrature sum of each SMC stage's relative variance of its
        normalising constant, which is what the particle weights of that stage
        can measure. It reports the Monte Carlo error of the evidence estimate
        and not the error of the model.
        """
        return self._log_evidence_error

    @property
    def log_likelihood_map(self) -> t.Optional[float]:
        """Log likelihood at the maximum a posteriori point."""
        return self._log_likelihood

    def generate_solution(
        self, output_size: OutputSize = OutputSize.heavy
    ) -> t.Dict[str, t.Any]:
        """Generate the solution dictionary, adding the evidence when SMC ran.

        The nested samplers write ``GlobalStats`` with their evidence, so the
        SMC evidence is placed under the same key and the output file has one
        shape whichever sampler produced it.
        """
        solution = super().generate_solution(output_size=output_size)
        if self._log_evidence is not None:
            solution["GlobalStats"] = {
                "global evidence": self._log_evidence,
                "global evidence error": self._log_evidence_error,
            }
        return solution

    def write_optimizer(self, output: t.Any) -> t.Any:
        """Write the sampler settings and the evidence to the output file."""
        opt = super().write_optimizer(output)
        opt.write_string("sampler", self.sampler)
        if self._log_evidence is not None:
            opt.write_scalar("log_evidence", self._log_evidence)
            opt.write_scalar("log_evidence_error", self._log_evidence_error)
        if self.sampler == "smc":
            opt.write_scalar("num_particles", self.num_particles)
            opt.write_scalar("num_mcmc_steps", self.num_mcmc_steps)
            opt.write_scalar("smc_target_ess", self.smc_target_ess)
            opt.write_scalar("smc_polish_ess", self.smc_polish_ess)
            opt.write_scalar("smc_max_delta", self.smc_max_delta)
            opt.write_scalar("smc_min_delta", self.smc_min_delta)
            opt.write_scalar("smc_hmc_steps", self.smc_hmc_steps)
            opt.write_scalar("smc_fit_tolerance", self.smc_fit_tolerance)
            opt.write_scalar("smc_max_iterations", self.smc_max_iterations)
            opt.write_string("smc_start", self.smc_start)
            if self._smc_parameters is not None:
                for name in ("beta0", "proposal_ess", "stages"):
                    opt.write_scalar(f"smc_{name}", self._smc_parameters[name])
                opt.write_scalar(
                    "smc_gradient_evaluations",
                    self._smc_parameters["gradient_evaluations"],
                )
        return opt

    @classmethod
    def input_keywords(cls) -> t.Tuple[str, ...]:
        """Return the input file keywords for this optimizer."""
        return ("jax", "jax_laplace", "laplace", "differentiable")
