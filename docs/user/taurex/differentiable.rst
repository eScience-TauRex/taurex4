.. _differentiable:

=========================
Differentiable retrievals
=========================

TauREx 4 adds a differentiable implementation of the transmission forward
model in ``taurex.differentiability``. It mirrors the numpy pipeline but
expresses every stage as ``jax.numpy`` operations, so one ``jax.grad`` returns
the gradient of the spectrum with respect to all fitting parameters and
``jax.jit`` compiles the forward pass into a single program.

The taurex objects remain the source of truth. Profiles, gases, contributions,
priors, bounds, and opacity tables come from the same object graph the input
file builds; only the arithmetic is re-expressed in JAX. A fit therefore uses
the same parameter file, priors, bounds, and HDF5 output as a nested-sampling
run.

Installation
------------

The differentiable backend needs the optional extra::

    pip install "taurex[differentiable]"

This installs JAX and ``blackjax``. ``numpyro`` and ``optax`` are required
dependencies of TauREx and are installed with the base package. The ``smc``
sampler needs ``blackjax >= 1.7``, which requires Python 3.11 or newer.
``laplace`` and ``nuts`` work on Python 3.10; on Python 3.10 the extra skips
``blackjax`` and ``smc`` is unavailable.

How the fit works
-----------------

1. The posterior is maximised over an unconstrained vector ``u`` that is mapped
   onto the fitting parameters through their own priors, so the bounds and
   priors in the input file hold by construction.
2. ``optax.lbfgs`` drives the model to the posterior mode. The L-BFGS step is
   used instead of ``jax.scipy.optimize.minimize`` because a retrieval
   objective easily violates a strict Wolfe line search, and optax keeps the
   best step it found rather than aborting the fit.
3. ``jax.hessian`` at the mode gives the Laplace covariance. Directions the
   data leave unconstrained are recognised and whitened with the prior
   variance, so a flat degeneracy does not stall a sampler.
4. The ``sampler`` option decides how the posterior is described.

Parameter-file usage
--------------------

Use the ``jax`` optimizer keyword and select a sampler:

.. code-block:: ini

    [Optimizer]
    optimizer = jax
    sampler = laplace
    num_samples = 2000
    max_iterations = 200
    n_starts = 4
    n_scout = 256
    seed = 0

The aliases ``jax_laplace``, ``laplace``, and ``differentiable`` select the
same optimizer. The ``[Fitting]`` section is unchanged.

Samplers
--------

.. list-table::
    :header-rows: 1

    * - ``sampler``
      - Description
      - Evidence
    * - ``laplace``
      - Gaussian at the mode, using the Hessian covariance. Fast and
        untuned, but cannot represent curvature or multimodality.
      - No
    * - ``nuts``
      - NumPyro's No-U-Turn Sampler started at the mode and whitened by the
        Laplace covariance. Exact, equally weighted draws.
      - No
    * - ``smc``
      - Adaptive tempered sequential Monte Carlo with a fixed-length HMC
        kernel. Returns the posterior and the Bayesian evidence.
      - Yes

``smc`` also accepts ``smc_start = prior`` to explore a second mode the mode
search may have missed, and ``smc_modes > 1`` with ``n_starts > 1`` to build a
mixture proposal from the distinct modes found by the multi-start.

Main options
------------

- ``num_samples``: posterior draws for ``laplace`` and ``nuts``.
- ``max_iterations``: maximum L-BFGS mode-search steps.
- ``n_starts``: independent starting points for the mode search.
- ``n_scout``: prior draws evaluated to choose those starting points. A
  retrieval likelihood is flat over most of the prior, so a few hundred
  forward passes are a cheap way to seed the local fits.
- ``start_scale``: perturbation of the extra starts in unconstrained space.
- ``prior_dominated_sigma``: directions whose data error bar exceeds this many
  prior standard deviations are treated as prior dominated (default ``3``).
  Set it to ``None`` to disable the test.
- ``device``: JAX platform, for example ``cpu``. By default JAX uses the GPU
  when one is visible.
- ``seed``: seed for the posterior draws.
- ``num_particles``: particle count for ``smc``. The default is ``128``; use a
  larger value for a posterior comparable to a nested-sampling run.
- ``num_warmup`` and ``num_chains``: NUTS warm-up steps per chain and the
  number of chains.
- ``smc_target_ess`` and ``smc_hmc_steps``: the SMC effective-sample target
  and the leapfrog count.

The full list of arguments and their meaning is in the
:class:`~taurex.differentiability.LaplaceOptimizer` API documentation.

Python interface
----------------

The optimizer can be driven directly from Python:

.. code-block:: python

    from taurex.differentiability import LaplaceOptimizer

    optimizer = LaplaceOptimizer(num_samples=2000, sampler="laplace")
    optimizer.set_model(model)
    optimizer.set_observed(observation)
    optimizer.enable_fit("planet_radius")
    optimizer.enable_fit("T")
    optimizer.update_model([0.82, 800.0])
    optimizer.compute_fit()

    samples = optimizer.get_samples(0)
    log_evidence = optimizer.log_evidence

The ``Atmosphere`` class exposes the differentiable forward pass itself:

.. code-block:: python

    from taurex.differentiability import Atmosphere

    atmosphere = Atmosphere(model, observation, fit_params=fit_params)
    spectrum = atmosphere.spectrum(theta)
    chi_squared = atmosphere.chi_squared(theta)

Output
------

The samplers expose ``get_solution``, ``get_samples``, and ``get_weights``, so
the output and post-processing code is the same as for the nested samplers.
``smc`` additionally fills ``log_evidence`` and ``log_evidence_error`` and
writes them under ``GlobalStats`` in the output file.

Current limitations
-------------------

The differentiable model implements the transmission geometry, not emission or
light-curve models. It supports:

- the ``Isothermal`` and ``NPoint`` temperature profiles;
- ``TaurexChemistry`` with ``ConstantGas`` mixing profiles;
- the ``Absorption``, ``Rayleigh``, ``CIA``, ``FlatMie``, and ``LeeMie``
  contributions;
- cross-section opacities (``opacity_method = xsec``), not k-tables;
- ``FluxBinner`` and ``NativeBinner``.

Anything outside this list raises ``NotImplementedError`` rather than silently
falling back to a different model. Use the numpy forward models and a nested
sampler for those cases.

Sampler references
------------------

If you use the differentiable samplers, cite the relevant papers for
``optax``/L-BFGS, NumPyro's NUTS, JAX, and blackjax in addition to the TauREx
framework papers. The citation page lists the framework and nested-sampler
references.
