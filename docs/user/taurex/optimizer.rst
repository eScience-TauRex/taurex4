.. _useroptimizer:

===============
``[Optimizer]``
===============

This section deals with the type of optimizer used. The ``optimizer`` keyword
selects it:

Nested samplers
---------------

- ``nestle``
    - Nestle sampler
    - Class :class:`~taurex.optimizer.nestle.NestleOptimizer`
- ``multinest``
    - MultiNest sampler
    - Class :class:`~taurex.optimizer.multinest.MultiNestOptimizer`
- ``polychord``
    - PolyChord optimizer
    - Class :class:`~taurex.optimizer.polychord.PolyChordOptimizer`
- ``dypolychord``
    - dyPolyChord optimizer
    - Class :class:`~taurex.optimizer.dypolychord.dyPolyChordOptimizer`

Differentiable samplers
-----------------------

- ``jax``
    - Gradient-based fit of the differentiable transmission model
    - Aliases: ``jax_laplace``, ``laplace``, ``differentiable``
    - Class :class:`~taurex.differentiability.LaplaceOptimizer`
    - Requires the ``differentiable`` extra for ``nuts`` and ``smc``

The ``jax`` optimizer first finds the posterior mode with L-BFGS, then uses the
``sampler`` option to describe the posterior:

- ``laplace`` (default): a Gaussian at the mode; fast, no tuning, no evidence.
- ``nuts``: NumPyro's No-U-Turn Sampler started at the mode and whitened by the
  Laplace covariance; exact, equally weighted draws.
- ``smc``: adaptive tempered sequential Monte Carlo; returns the posterior and
  the Bayesian evidence. It requires Python 3.11 or newer and
  ``blackjax >= 1.7``.

For the full description of the algorithm, the options, and the Python
interface, see :ref:`differentiable`.

Parameter-file example
----------------------

.. code-block:: ini

    [Optimizer]
    optimizer = jax
    sampler = smc
    num_particles = 1024
    n_starts = 4
    n_scout = 256
    seed = 0

Common differentiable options
-----------------------------

- ``sampler``: ``laplace``, ``nuts``, or ``smc``.
- ``num_samples``: posterior draws for ``laplace`` and ``nuts``.
- ``max_iterations``: maximum L-BFGS mode-search steps.
- ``n_starts``: independent starting points for the mode search.
- ``n_scout``: prior draws evaluated to choose those starting points.
- ``start_scale``: perturbation of the extra starts in unconstrained space.
- ``prior_dominated_sigma``: threshold for treating a posterior direction as
  prior dominated; ``None`` disables the test.
- ``device``: JAX platform, for example ``cpu``.
- ``seed``: seed for reproducible posterior draws.
- ``num_particles``: particle count for ``smc``.
- ``num_warmup`` and ``num_chains``: NUTS warm-up and chain count.

The ``smc`` sampler writes ``log_evidence`` and ``log_evidence_error`` under
``GlobalStats`` in the output file, using the same keys as the nested
samplers. All samplers expose ``get_solution``, ``get_samples``, and
``get_weights``, so post-processing is unchanged.
