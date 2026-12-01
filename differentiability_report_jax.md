# What taurex4 adds to TauREx3

Nothing in TauREx3 changes — numpy model, chemistry, contributions, priors and
output all stay. The addition is `taurex.differentiability`: the transmission
model re-expressed in `jax.numpy`, compiled and differentiable, and a new
optimizer that fits it by gradient. Input files, `[Fitting]`, priors, bounds and
the HDF5 layout are untouched.

|               | TauREx3                                                                                           | taurex4                                                                   |
| ------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| forward model | numpy, eager                                                                                      | JAX, traced and JIT-compiled, CPU or GPU                                  |
| optimizers    | `multinest`/`pymultinest`, `nestle`, `polychord`/`pypolychord`, `dypolychord`/`dynamic-polychord` | the same four, plus `laplace` (`jax`, `jax_laplace`, `differentiable`)     |
| posterior     | nested sampling, thousands of likelihood evaluations                                              | mode and Hessian, then `laplace`, `nuts` or `smc`                          |
| evidence      | yes                                                                                               | `smc` only: adaptive tempered sequential Monte Carlo returns `log Z`       |

## Package and packaging

`src/taurex/differentiability/` holds `physics.py` (profile, path matrix, opacity
interpolation, smoothing), `model.py` (`Atmosphere`), `optimizer.py`
(`LaplaceOptimizer`) and `__init__.py`. `pyproject.toml` gains the
`differentiable` extra (`jax`, `optax`, `blackjax`) and the entry point that
resolves `optimizer = laplace`.

```console
$ pip install -e . --no-deps
$ pip install -e .[differentiable]
```

## What the new optimizer adds

`optax.lbfgs` drives the model to the mode in an unconstrained coordinate mapped
through a sigmoid and each parameter's prior inverse CDF, so the priors and
bounds of the input file hold by construction; the likelihood convention is
TauREx3's. `jax.hessian` at the mode gives the covariance. The `sampler` option
picks what happens next, all of it off that one fit:

- `laplace` (default): `num_samples` draws from that Gaussian give the medians,
  the errors and the profile bands; `covariance` is the Hessian's. The Hessian is
  inverted after its eigenvalue spectrum is clipped at `eigenvalue_floor` of the
  largest, which keeps the matrix positive definite while a well conditioned but
  correlated Hessian keeps its exact inverse. Retrieval parameters are strongly
  correlated, so a diagonal ridge strong enough to force positive definiteness
  (the Gershgorin bound) would add the off-diagonal row to every diagonal entry
  and shrink every error bar by an order of magnitude; that is what an earlier
  revision did, and it is why its Laplace posteriors looked too narrow.
- `nuts`: blackjax NUTS from the mode, whitened by the Laplace covariance. Exact,
  equally weighted draws, one trajectory of gradients each. Its cost is
  `num_samples * leapfrogs_per_draw` gradients, so the Laplace covariance is what
  keeps the trajectories short. The run logs the leapfrogs per draw: tens is a
  healthy whitening, and a value near the `max_num_doublings` ceiling means the
  metric is wrong, not that the posterior is hard.
- `smc`: adaptive tempered sequential Monte Carlo. It draws a defensive
  mixture of a Student-t around the mode (Laplace covariance) and the prior,
  corrects the initial weights by the exact prior, and only tempers and runs
  fixed-length HMC for the part the proposal misses. With ``smc_modes > 1`` and
  ``n_starts > 1`` the Student-t is replaced by a weighted mixture of the
  distinct modes the multi-start found, which is what keeps the importance
  weights alive when the posterior splits between a cloudy and a clear
  solution. A further prior-scale Student-t at the best mode is always part of
  the defensive mixture: a local Gaussian can be too narrow by orders of
  magnitude along a sloppy ridge, and the covariance-scale search cannot fix a
  single direction. When the proposal carries the posterior the run spends no gradients
  at all; the sum of the stage normalising constants is the Bayesian evidence.
  The zero-gradient shortcut is
  taken only when the proposal weights pass the `k-hat <= 0.7` check as well as
  the ESS check; a heavy-tailed proposal is tempered instead. The posterior is
  the weighted particle population, so `num_particles` is also its resolution:
  the class default of 128 leaves about 75 effective draws, and 1024 are used
  for a posterior comparable to a nested run. `smc_start = prior` is the
  slower, multi-modal fallback; `smc_fit = lbfgs` leaves the inverse Hessian that
  the proposal and the metric start from. The posterior samplers fit the mode
  of the density they target, transform Jacobian included, so the mode is
  interior rather than on a prior bound where the covariance would describe
  the Jacobian and not the posterior.

The samplers report the sample covariance; `smc` reports the weighted one. All
three go through the usual `get_solution`, `get_samples` and `get_weights`, so
output and post-processing are unchanged. `smc` additionally fills
`log_evidence` and `log_evidence_error` and writes them under `GlobalStats` in
the output file, under the keys the nested samplers use. Extra diagnostics:
`n_starts`, a fitted `jitter`, `fisher_information()`, and the timing and
evaluation counters.

## Flat directions

A retrieval posterior can be nearly flat over a large part of the prior. Two
different things look like that, and they need different treatment.

- *Far from the posterior* the likelihood is almost constant and the gradient
  carries no direction. This is a volume problem, not a gradient problem: the
  posterior occupies a tiny fraction of the prior volume (`e^-H` for an
  information gain `H`, which is of order 100 nats in a high signal-to-noise
  transmission spectrum). It is why a tempering ladder from the prior is
  hopeless and why nested sampling, which shrinks the prior volume, stays
  competitive. The answer is not to follow the gradient across the flat region
  but to start at the mode and propose from the covariance; `smc_start =
  laplace` and `smc_fit = lbfgs` do that.
- *Inside the posterior*, some coordinates carry no data curvature at all. Their
  posterior is the prior, but the clipped Laplace covariance can still be far
  narrower than the prior there, which stretches the whitened target and turns
  a flat direction into trajectories of thousands of leapfrogs, or an SMC
  proposal whose weights collapse to one particle. The optimiser therefore
  computes the data curvature as the Hessian of the negative log posterior
  minus its prior-and-Jacobian part, and for a coordinate whose data error bar
  exceeds `prior_dominated_sigma` (default 3) prior standard deviations it uses
  the prior's own variance in `u` (the logistic `pi^2/3`) for the whitening and
  the SMC proposal. The target is unchanged, the effective dimension is logged,
  and `prior_dominated_sigma = None` turns the test off.

The proposal also has to survive a posterior that bends away from the local
Hessian or is multimodal. Before committing to a tempering ladder, SMC tries the
mixture proposal at covariance scales 1, 2, 4, 8, 16, 32 and 64, stops at the
first scale whose importance ESS clears the shortcut target, and otherwise keeps
the best one; each trial is one likelihood sweep, against the dozens of stages a
rejected proposal would need. The components of that mixture are the distinct
modes found by the multi-start (``n_starts``), weighted by their posterior
height and merged when two starts converge within ``smc_mode_merge``, plus the
prior-scale component above: a single Gaussian around one mode puts almost no
mass in a second basin, collapses the weights onto one particle, and is exactly
the case that used to spend hours on a ladder. If no scale clears the polish
threshold the run says the posterior is outside the Gaussian basin instead of
spending hours on a ladder that cannot reach it. For NUTS the same idea is the
pilot: a short NUTS run from the mode replaces the local Hessian with a sample
covariance before the sampling chain starts, which captures the global
correlations the local metric misses.

The flat cloud window is the continuous overlap of each layer with the deck,
clipped at zero, rather than a discrete layer mask. The old mask jumped the
spectrum whenever the fitted cloud top crossed a layer boundary, which stalled
the gradient fit and made NUTS trajectories long on that parameter; the overlap
has the same forward value and a continuous, piecewise-linear dependence on the
boundary. If the quasi-Newton line search still stalls at a kink, the fit is
polished with one Adam run from the same point and the better objective is
kept; Adam needs no line search and reaches a usable proposal mode even where
the gradient jumps.

The run logs the revision marker and the file the optimiser was imported from,
the covariance spectrum, the NUTS leapfrogs per draw and the SMC stages, so a
cluster run can be checked without guessing which build is installed.

## The supported subset

- temperature `Isothermal`, `NPoint`; chemistry `TaurexChemistry` with
  `ConstantGas`;
- contributions `Absorption`, `Rayleigh`, `CIA`, `FlatMie`, `LeeMie`;
- opacities: cross-section (`xsec`) tables only, not `ktables`;
- binning `FluxBinner`, `NativeBinner`.

Anything else raises `NotImplementedError` naming the class, rather than
silently falling back to a different implementation.

## Changes to the shared numpy path

The TauREx3 `#120` memory fixes are carried here: `_last_wngrid`, a warm-up on
the observed grid with `trim_memory()`, `store_contributions` reusing that grid,
and `h5py` datasets streamed into shared memory in 32 MB chunks. Consequence:
`Output/Spectra/native_*` and the per-contribution `native_*` arrays are written
on the clipped grid of the last evaluation; `binned_*` is unaffected.

## Cost and parallelism

One 6-core CPU, 80 layers, 4395 native points, 488 bins: forward 3.7 ms against
59.7 ms for numpy, gradient 24 ms, compile 6.2-7.0 s per `compute_fit` (half of a
fit; `JAX_COMPILATION_CACHE_DIR` persists it), retrieval 13-16 s, peak RSS
0.81 GB against 3.45 GB, native spectrum within `2.8e-16` relative of numpy.
Under MPI the mode fit runs on the root rank and is broadcast, because the
quasi-Newton chain is sequential. A JAX sampler therefore runs one task per
node with XLA spreading each compiled program over that node's cores, and the
sampler itself shards over the nodes: SMC splits the particle axis, NUTS splits
the chains (``num_chains`` must be at least the node count) and laplace only
fits and broadcasts. Two nodes therefore halve an SMC ladder or a NUTS run;
``submit.sh`` raises ``smc`` and ``nuts`` to two nodes unless
``JAX_MIN_NODES=1`` is exported, while ``laplace`` keeps the nodes it is given. ``poetry.lock`` has no `jax`, `optax` or `blackjax`: run `poetry lock`
first.

## Which sampler

`laplace` is the cheap baseline and the source of the mode, the Hessian and the
initial metric every other sampler uses; keep it for the MAP and for a first
look. Its error bars are only as good as the Gaussian, but with the clipped
inverse Hessian their width is right for a correlated, well conditioned fit.

`nuts` is the reference posterior *within one basin*: exact, equally weighted,
and with the Laplace whitening it costs tens of gradients per draw. A chain that
starts at one mode cannot cross to another one, so read it next to `smc` when
the posterior is multimodal. Its wall clock is
`num_samples * leapfrogs_per_draw`, so the two knobs that matter are the metric
(a dense mass matrix in a 300-step warm-up corrects what the Laplace whitening
missed; check the logged leapfrogs, and if they sit at the
`max_num_doublings` ceiling the metric is still wrong) and `num_samples` (800
draws is ample for an 11-parameter corner plot).

`smc` is the reference posterior when it is not a Gaussian, and the only
sampler that returns `log Z`. A stage costs
`num_mcmc_steps * num_particles * (smc_hmc_steps + 1)` gradients, plus one
likelihood sweep to choose the tempering increment and one to reweight, so its
cost is `stages * particles` and its posterior resolution is the particle count.
128 particles is cheap but coarse; 512-1024 is the range for a final run. Start
it from the modes (`smc_start = laplace`, `smc_fit = lbfgs`) and let the
multi-start feed `smc_modes`: a mixture that covers the second basin skips the
ladder entirely, while a prior ladder pays many more stages for the same
posterior.

These three are the whole set: `laplace`, `nuts` and `smc`. The `importance`
sampler that earlier revisions exposed is the zero-gradient branch of `smc`
without its fallback, and `mclmc` was only worth its `O(step^2)` bias when one
gradient was much cheaper than a NUTS trajectory; both are gone rather than
left as weaker duplicates.

`submit.sh` encodes that: `./submit.sh 2 128 50 jax smc` runs 1024 particles
from an 8-start mixture of up to 4 modes with an 8-leapfrog HMC kernel, and
`... jax nuts` runs 800 draws over 16 chains with a 300-step warm-up and a
dense mass matrix. Both run
one task per node (two nodes by default) and share the compiled programs
through `JAX_COMPILATION_CACHE_DIR`, so the second run of a configuration skips
the minutes of compilation.

Two parameterisation aids sit under the samplers. `mode = auto` picks a log
prior when a parameter's bounds are both positive and span more than two
decades, and a linear prior over more than two decades is reported as a warning
because the sigmoid-to-prior transform is then ill-conditioned. A short NUTS
pilot (`pilot_warmup`, `pilot_samples`) can replace the local Laplace
covariance with a blend of the pilot and Laplace metrics before a NUTS run, or
before a single-mode SMC run; a multi-mode SMC mixture already carries the
structure the pilot would recover, so it skips the extra NUTS compile.
`optimizer.pilot_parameters` reports the blend weight and the trace ratio.
The pilot is a warm-cache or quality choice: it adds a NUTS compile.
