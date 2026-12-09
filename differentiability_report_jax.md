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
(`LaplaceOptimizer`) and `__init__.py`. `pyproject.toml` adds `numpyro` to the
required dependencies (the `nuts` sampler is NumPyro's NUTS and has no
fallback), the `differentiable` extra (`jax`, `optax`, `blackjax`) and the entry
point that resolves `optimizer = laplace`.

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
  inverted after its precision spectrum is clipped from below at the prior's own
  precision (`3/pi^2` in `u`, so the variance of a direction the data leave
  free is capped at the prior variance `pi^2/3`). That is the bound the model
  implies: a posterior cannot be wider than its prior, and the cap keeps the
  matrix positive definite. A retrieval Hessian spans six or more decades, so a
  floor relative to its largest eigenvalue is a huge absolute precision; an
  earlier revision used one (`eigenvalue_floor = 1e-3`) and it pinned every
  weakly constrained direction to a variance of `1e-3`, which is what made the
  Laplace and SMC posteriors look like a narrow spike. Retrieval parameters are
  strongly correlated, so a diagonal ridge strong enough to force positive
  definiteness (the Gershgorin bound) would instead add the off-diagonal row to
  every diagonal entry and shrink every error bar by an order of magnitude;
  that is what an even earlier revision did.
- `nuts`: NumPyro's NUTS from the mode, whitened by the Laplace covariance.
  Exact, equally weighted draws, one trajectory of gradients each. NumPyro is a
  required dependency; there is no second NUTS implementation and no silent
  fallback. Its cost is
  `num_samples * leapfrogs_per_draw` gradients, so the Laplace covariance is what
  keeps the trajectories short. The run logs the leapfrogs per draw and the
  condition number of the adapted inverse mass: seven is a healthy whitening, a
  value near the `max_num_doublings` ceiling means the metric is wrong, not that
  the posterior is hard, and a condition number far from one says the same thing
  about the warm-up. The draws are split into equal chunks that print progress
  and can stop early once the pooled diagnostics pass.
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

The HMC metric is where the degeneracy actually bites. The annealed precision
interpolates the prior and the Laplace posterior, but a one-point Hessian cannot
describe a broad, curved valley: it can call a direction stiff that the
posterior leaves almost free, and the step then collapses until the particles no
longer move along it. The metric therefore blends in the weighted particle
covariance in precision space at a weight `min(1, smc_population_weight * beta)`. The
default `0.5` keeps the old Hessian-dominated behaviour; `1` hands the metric to
the population by `beta = 1`, and `2` from `beta = 0.5`. This is the setting that
lets the gradient sampler follow a flat degeneracy, which is the defining
feature of a retrieval posterior.

The ladder returns the particles it last moved at the stage before `beta = 1`,
with the final importance weights; resampling those weights duplicates them, and
the HMC refresh could not fix it. The measured ladder step at `beta = 1` is
about `0.006` (acceptance 0.58), so a 16-leapfrog trajectory moves only
`0.1` posterior sigma: the kink-dominated Hessian forces the step small, and
two HMC transitions at a larger step accept nothing at all (the 8 Dec run
logged acceptance 0.00).

`smc_refresh_steps` (40 in `submit.sh`) therefore uses a different kernel: a
symmetric random walk at `beta = 1`, with a proposal that is half the Laplace
covariance and half the particle covariance. A random-walk step costs one
likelihood per particle, not the `smc_hmc_steps + 1` gradients of an HMC
transition, so forty steps are about two HMC stages (~4 minutes on the 50k
fit). The Laplace half carries the prior-scale width of the flat directions the
data leave free; the particle half carries the spread the particles actually
have. The walk therefore moves along the cloud/chemistry valley and separates
the resampled copies instead of jittering them inside the same spike. The
proposal is symmetric in `u`, so the Metropolis ratio is the target ratio and
the kernel leaves the posterior invariant.

On the 8 Dec 50k run the random walk at the Gaussian-optimum scale (1.0) was
still rejected by every particle (mean acceptance 0.00): the posterior is a
curved ridge, so a step of order one whitened sigma leaves it and the likelihood
drops. The scale is now 0.1, which accepts, and 40 steps move the copies apart
without leaving the ridge. The refresh is nevertheless a cosmetic fix. The
number that matters is how many **distinct** particles the ladder keeps: the
0.2 target gave 688 distinct rows out of 1024, and the cloud/chemistry sector
was 2-3x narrower than MultiNest (`log_CO`, `log_CO2`, `log_H2O` standard
deviations were 0.35-0.55 of the Laplace one). That is finite-particle
resampling diversity, not the kernel, and the lever is `smc_target_ess`: 0.5
keeps about twice as many distinct ancestors per stage and costs about 1.5x the
stages. With six leapfrogs the full run took 31 minutes (job 30421839, 12
stages, log Z 226.37 +/- 0.10, final ESS 1013/1024), so it is the first thing to
try before more particles or a different kernel. The measured step at
`beta = 1` is `0.0061` in whitened units, i.e. a six-leapfrog trajectory of only
~`0.04` posterior sigma; the bounded step controller raises the step when there
are fewer leapfrogs, so the trajectory length stays close and the leapfrog count
is almost pure cost. `submit.sh` therefore defaults to **4 leapfrogs** (expect
~25 minutes); the saved six-leapfrog output `output_50k_2n8r16c_jax_smc.hdf5` is
the control to compare the posterior and log Z against, and
`JAX_SMC_HMC_STEPS=3` is the next step if 4 matches.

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
- *Inside the posterior*, some directions carry no data curvature at all.
  Their posterior is the prior, but the clipped Laplace covariance can still be
  far narrower than the prior there, which stretches the whitened target and
  turns a flat direction into trajectories of thousands of leapfrogs, or an SMC
  proposal whose weights collapse to one particle. The inversion cap above
  already enforces the bound; on top of it, the flatness is a *degeneracy*, a
  combination of parameters the data leave free, so testing one coordinate at a
  time misses it (each coordinate of the combination looks constrained) and can
  flag a coordinate the data does constrain. The optimiser therefore also
  diagonalises the data curvature, the Hessian of the negative log posterior
  minus its prior-and-Jacobian part, and any direction whose data error bar
  exceeds `prior_dominated_sigma` (default 3) prior standard deviations is given
  the prior's own variance in `u` (the logistic `pi^2/3`) for the whitening and
  the SMC proposal. The target is unchanged, the number of flat directions and
  the effective dimension are logged, and `prior_dominated_sigma = None` turns
  the test off.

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
spending hours on a ladder that cannot reach it. During the ladder the
population metric above takes over; after it, the `beta = 1` random-walk refresh
decorrelates the resampled copies with the same half-Laplace, half-population
geometry. For NUTS the same idea is the pilot: a short NUTS run from the mode replaces the local Hessian with a
sample covariance before the sampling chain starts, which captures the global
correlations the local metric misses.

The flat cloud window is the continuous overlap of each layer with the deck,
clipped at zero and normalised by the largest overlap, rather than a discrete
layer mask. The old mask jumped the spectrum whenever the fitted cloud top
crossed a layer boundary. The overlap agrees with numpy to round-off, which is
the invariant the retrieval depends on; the dependence on the boundary is
piecewise linear, so its slope jumps at every layer boundary. That kink is a
property of the model, and smoothing it was measured to change the depth by up
to 3.5% for the thick deck this retrieval uses, so it is deliberately **not**
smoothed (see *Why the gradient samplers were slower than MultiNest*). If the
quasi-Newton line search stalls at a kink, the fit is polished with one Adam run
from the same point and the better objective is kept; Adam needs no line search
and reaches a usable proposal mode even where the gradient jumps. The Adam point
is only kept when it does not leave a worse gradient, and the mode objective
gives a finite penalty to a non-evaluable model point and clips the gradient, so
a single ``nan`` cannot throw the optimiser across the prior.

The tempering schedule uses ``0 * -inf = 0`` for the likelihood exponent. A
particle the model cannot evaluate has ``log L = -inf``; replacing that with a
large finite number before the ESS calculation overflows in the doubled log
weights and made the solver choose an increment that collapsed a whole stage to
a handful of particles. With the correct convention the ESS target is met and
the ladder either reaches ``beta = 1`` with a healthy population or stops at
``smc_max_steps`` and says so.

The sharded ladder computes its increment in numpy rather than through
blackjax, because the particles are distributed over MPI ranks. That solver
compares the log ESS with ``log(target * N)``, so its target is the *fraction*
``smc_target_ess`` of the particles, not a count. A regression there compared
the ESS itself (a count) with ``log(target * N)`` and therefore tuned every
stage to about ``log(N) ~ 5`` particles: the stage collapsed, resampling cloned
those five points, the HMC could no longer spread them (acceptance printed
``0.00``), and the final ``ESS`` of 1024 was 1024 identical copies. The solver
is now ``_tempering_increment``, is unit-tested against a wide log likelihood,
and warns once if a stage moves almost none of its particles.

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
Under MPI each quasi-Newton chain is sequential, but the multi-start chains are
independent: they run one per rank and are merged, so the fit costs one start
rather than `n_starts`, and `laplace` still fits on the root rank and
broadcasts. The cluster runs that motivated this measured
where the time actually goes: on a run whose node averaged `load1` of 10-19, a
single JAX process used less than a sixth of the 128 cores, and the node sat
idle. A single process does not parallelise a single model past a few threads,
and 128 threads on one spectrum mostly contend, so the samplers are laid out as
several MPI ranks per node (`JAX_MPI_RANKS`, default 8, each with 16 of the
node's cores): SMC splits the particle axis and NUTS splits the chains
(`num_chains` must be a multiple of `nodes * JAX_MPI_RANKS`, so every rank draws
the same number of chains; the default is two chains per rank, because NumPyro
vectorises them and one chain per rank walks the model sequentially), while
laplace only fits and
broadcasts. The measured single-process load was ~19 cores of 128, so four
ranks per node left about 40% of the node idle; eight ranks of 16 cores use it
all. Memory is not the limiting resource in the global phase: the mode fit and
the scout hold one model per rank rather than a particle batch, so the node's
memory use is lower there while its cores are busy. The scout was the one
genuinely redundant piece of that phase (every rank evaluated the same draws)
and is now sharded, which is what lets `n_scout = 2048` cost about 128 draws per
rank. The SMC stages themselves are core-bound, not memory-bound: a larger
particle batch would not add cores. Two nodes halve an SMC ladder or a NUTS
run;
``submit.sh`` raises ``smc`` and ``nuts`` to two nodes unless `JAX_MIN_NODES=1` is
exported, while ``laplace`` keeps the nodes it is given. ``poetry.lock`` has no
`numpyro`, `jax`, `optax` or `blackjax`: run `poetry lock` first.

The first 50k SMC run on the two-node layout measured where the budget goes, and
it was not memory. The node has 264 GB; peak use was 72 GB. Each of the four
ranks held 11.7 GB resident (the fourth, which runs the four-start mode fit,
14.6 GB), of which only the particle batch is controllable, and `load1` peaked
at 70 of 128 cores. So the batch of 8 was leaving cores idle, not protecting
memory: it is now 16, which is ~4.3 GB of batch per rank and ~17 GB per node.
The two other findings from the same profile: the mode fit cost 34% of the wall
time on rank 0 while the other seven ranks waited, and every rank used to
evaluate the full profile bands before rank 0's copy was broadcast. Both are
fixed. The bands are computed on the fitting rank only. The multi-start fit is
now distributed: `run_starts` is a sequential `lax.map` over the starts, so four
starts cost four times one start, and on the 2 x 128 layout each rank fits one
start when `n_starts` equals the rank count (the default), while every rank joins
the gather. The results are
merged with a plain concatenation (`_merge_start_shards`), and every rank builds
the same arrays, so the SMC root owns the mixture and a NUTS rank owns its
covariance without another broadcast. On the 50k run this turns the 418 s fit
into roughly one start's worth, ~110-150 s. The Adam polish for stalled starts
still runs on the root rank; it is the remaining serial tail of the fit. The
ladder
itself is compute-bound and uniform at ~98 s per stage, 1/6 of which is the
extra likelihood sweep that re-evaluates the moved particles to choose the next
tempering increment; recovering the final log density from the HMC state would
remove it.

The compiled programs are shared through `JAX_COMPILATION_CACHE_DIR`, but a CPU
executable does not always serialise, and then a rank-0 warm-up followed by a
barrier costs two compiles instead of one. The warm-up is therefore opt-in
(`JAX_SMC_WARM_CACHE=1`) and the ranks compile in parallel by default.

## Which sampler

`laplace` is the cheap baseline and the source of the mode, the Hessian and the
initial metric every other sampler uses; keep it for the MAP and for a first
look. Its error bars are only as good as the Gaussian, but with the clipped
inverse Hessian their width is right for a correlated, well conditioned fit.

`nuts` is the reference posterior *within one basin*: exact, equally weighted,
and with the Laplace whitening it costs a handful of gradients per draw. A chain
that starts at one mode cannot cross to another one, so it is the wrong tool
when the posterior is split between a cloudy and a clear solution: it will
report one branch as if it were the whole posterior. On this 11-parameter fit
the measured cost is decisive: 250 warm-up + 128 draws at the 64-leapfrog cap,
an inverse-mass condition near 900 and R-hat 2.8 after 88 minutes. The cap means
the metric is wrong, not that the chain is short, and the only free lever left
is a better metric that SMC already obtains from its population. NUTS stays as
the exact single-basin check, not as the production sampler for this posterior.
The cluster default is one
chain per MPI rank; when a rank holds several, NumPyro vectorises them and the
window adaptation adapts **every chain at once**. Each chain starts from its own
jittered point in the whitened space, with one chain kept at the mode as a safe
reference. All chains share one target while the shards adapt independently, so
the split-chain diagnostics measure real disagreement rather than copies of one
chain.

The run reports the convergence diagnostics exojax's NUTS benchmark uses, computed
in numpy so reading them does not depend on ArviZ: rank-normalised
split R-hat (worst of the positive and folded values), rank-normalised bulk ESS,
tail ESS at the 5%/95% indicators, and the number of divergent transitions. The
quality rules are `R-hat < 1.01`, bulk ESS at least 400, at least four chains and
zero divergences; a run that misses them logs `NUTS: convergence not established`
and names the failing parameters, and `optimizer.nuts_parameters["diagnostics"]`
carries the full per-parameter report. `num_warmup` and `num_samples` are the
knobs that matter; if the logged leapfrogs sit at the `2^max_num_doublings`
ceiling, the metric is still wrong and the draws are truncated.

`nuts` uses NumPyro's `MCMC(NUTS(chain_method="vectorized"))`: the model is an
improper uniform in the whitened `v` plus `numpyro.factor` of the existing log
density through `u = u_map + L v`, so no prior is applied twice and the target is
exactly the optimiser's objective. The warm-up is run on its own (`MCMC.warmup`)
so its adapted step size and inverse mass can be reported, and the draws then
resume from that state in equal chunks (`MCMC.post_warmup_state`). NumPyro is a
required dependency (it is in `pyproject.toml`, so `pip install .` brings it, and
`submit.sh` refuses an `nuts` run that cannot import it with an unmissable
banner). The optimiser also checks it when the input file is read, before the
mode fit, and raises the same banner instead of spending minutes on a fit it
cannot use; `laplace` and `smc` still work without it. `laplace` and `smc` do not import NumPyro at all.

The pilot runs on NumPyro too, so there is one NUTS implementation to trust; the
numpy diagnostics stay independent of ArviZ. The pilot stays off (it doubled the
sequential NUTS work before the real warm-up).

The first 50k NUTS run after the covariance fix was still unusable: it printed
nothing for hours and was cancelled. The log explains both halves. NumPyro runs
the whole warm-up and chain inside one compiled call, so there is no "draw 10 of
187" line and a slow run cannot be told from a hung one. The run is now split
into equal chunks after a visible warm-up: every chunk prints draws per chain,
mean leapfrogs, divergences, acceptance and elapsed time, and the log states the
warm-up step size and the condition number of the adapted inverse mass matrix.
All chunks have one length, so the compiled scan is built once, and a chain that
converges early stops instead of spending the full budget (`nuts_early_stop`,
with the pooled R-hat / bulk ESS / divergence test from the diagnostics below at
every boundary; every rank takes part in the same collective and stops together).
Every taurex log line now also starts with the wall-clock time and the elapsed
seconds (`TimestampFilter` in `taurex/log/logger.py`). The chunk and stage lines
carry their own durations; the prefix is what makes the gaps *between* them,
and the ones in post-processing, visible.

A condition number far above one in that line is the actual diagnosis: it means
the Laplace covariance does not describe the posterior and the warm-up had to
undo a wrong metric, which is what makes trajectories long. The cost at the
64-leapfrog cap is `(num_warmup + draws) x leapfrogs` gradient batches, so 487
steps at the cap is about `487 x 64 ~ 31000` model gradients per rank, which is
hours, while a trajectory that turns around in seven leapfrogs is ~20-30 minutes.
On the 11-parameter fit the whitened problem turns around in about seven.

The follow-up run (2 Dec) still took 9967 s: 300 warm-up + 192 draws per
chain, 63 of the 64 permitted leapfrogs on every draw, an inverse-mass
condition number of 716 and a final R-hat of 4.35. That condition number is
the diagnosis: the dense mass the warm-up measured was still 700x anisotropic
in the whitened coordinates, which happens when the mode is not the centre of
the posterior mass. The run had four starts, all launched by perturbing the
input point, and its best gradient was still 6.4.

`submit.sh` now attacks the mode directly. `n_starts` defaults to the rank
count, so every rank fits one start and the wall time is one start, and the
fit begins from a **prior scout** (`n_scout`): `n_scout` prior draws are scored
with forward passes only and the best points, spaced by `start_scale`, seed the
local fits. The scout is sharded over the ranks, so `n_scout = 2048` costs about
128 draws per rank; every rank used to evaluate the same 192 draws, which made
the one global phase 16 times more expensive than it needed to be. A retrieval
likelihood is flat over most of the prior, so
perturbing the input file explores only its neighbourhood; the scout is the
cheap global exploration a nested sampler gets for free. `n_scout = 0`
restores the old starts. The same run also had acceptance 0.90 with no
divergences, i.e. the step was too conservative, so `nuts_target_accept`
defaults to 0.7; raise it back if divergences appear.

The first scout run (4 Dec) showed why the mode mattered so much: with 192
prior draws the best score was **-436**, against **-9241** at the input point,
a difference of almost 9000 nats. The old fit was therefore being seeded from a
catastrophically poor point. That run then sat between the distributed-fit
merge line and the mode summary for more than twenty minutes. The distributed
L-BFGS had finished; what followed was the **Adam polish**, which ran the full
iteration budget serially on the fitting rank for *every* stalled start while
the other ranks waited at the broadcast. With four starts that was a minute;
with sixteen it is tens of minutes. The polish is now limited to the four
best-scoring stalled starts and sixty Adam steps, and it is only there to move
a kink off its edge. Two further bounds keep any fitting tail short: the scout
now evaluates the gradient of its top candidates and drops anything above
``_SCOUT_GRADIENT_CAP`` (a kink rather than a slope), and the L-BFGS line
search is capped at eight trials for the samplers. The fit also stops after ten
consecutive steps with a relative improvement below ``1e-6``: a plateau above
the gradient tolerance is the normal ending of a retrieval fit, so the
iteration limit is no longer the budget.

`dense_mass_matrix` is on by default: the diagonal metric can only rescale
each whitened coordinate, while a full 11 x 11 mass matrix measures and
removes whatever correlation the Laplace covariance got wrong. It is cheap at
this dimension and is the safety net for an imperfect whitening.
`nuts_target_accept` and `nuts_find_step` are passed through to NumPyro, so
the step size the warm-up starts from and the acceptance it aims for are
tunable without a code change.

`smc` is the reference posterior when it is not a Gaussian, and the only
sampler that returns `log Z`. A stage costs
`num_mcmc_steps * num_particles * (smc_hmc_steps + 1)` gradients, plus one
likelihood sweep to choose the tempering increment and one to reweight, so its
cost is `stages * particles` and its posterior resolution is the particle count.
128 particles is cheap but coarse; 512-1024 is the range for a final run, and
1024 is already more effective samples than MultiNest's 302 live points, so it
is not the lever for the shape of the posterior. Start
it from the modes (`smc_start = laplace`, `smc_fit = lbfgs`) and let the
multi-start feed `smc_modes`: a mixture that covers the second basin skips the
ladder entirely, while a prior ladder pays many more stages for the same
posterior. The mixture weights are the posterior heights, floored at a fraction
of an equal share, so a basin the fit did not fully converge on still receives
particles; the floor changes only the proposal and SMC reweights against the
true target. The mode search runs one start per rank for 250 steps (sixteen on
the usual layout): cutting it to 80 left the mode at the gradient clip with a
proposal the importance weights rejected (ESS 1/1024), and the first 80 steps
are the cheap ones. The starts are independent, so on the 2 x 128 layout they
are fitted one per rank and merged (see *Cost and parallelism*); the wall time
of the fit is then one start, not sixteen. A start whose gradient is still at
the
clip is a kink, not a mode, and is no longer allowed to win the best-start
selection over a converged one.

The 2 Dec SMC run exposed the real failure mode. Its proposal was rejected at
every covariance scale (best ESS 1/1024), so it tempered from the prior; the
first stage accepted 0.87, the second accepted 0.008 at the same step, and
from there the controller walked the step from 0.53 to 0.008 while acceptance
stayed at 0-0.29. The particles were never rejuvenated: the final cloud was
pure importance resampling of prior draws, which is why its posteriors were
spikes.

The cause is the metric, not the controller. The radius is constrained by the
transit depth with a curvature of about 1e6 in `u`, three orders of magnitude
above the prior's precision. A particle population drawn from the prior cannot
resolve that direction, so its empirical covariance has no stiff term. Even a
tempering parameter of 3e-4 makes the target stiff there, and an HMC step that
is stable in the stiff direction is microscopic in the soft ones. The metric
is now the **annealed precision** `[(1-beta) P_prior + beta P_posterior]^-1`,
which is the first-order precision of `p(u) L(u)^beta`: the prior at beta = 0,
the Laplace covariance at beta = 1, and the likelihood curvature present from
the first non-zero stage. The particle covariance is still blended in, but in
*precision* space; a covariance blend would let the population's missing stiff
term erase the very direction that caused the collapse. Both the single-rank
and the sharded ladders use it, and the polish at beta = 1 uses the posterior
metric.

The 4 Dec run confirmed the metric fix and exposed the remaining one. With the
annealed metric the ladder now rejuvenates: acceptance rose from 0.004 at stage
2 to 0.72 at stage 8, the final ESS was 949/1024 (92.7%) instead of 314/1024,
and the posteriors became broad and multi-peaked. But the proposal was still
rejected at ESS 1/1024, so the run still tempered from the prior, and its mode
weights differ from MultiNest's where the posterior is bimodal (the MAP radius
is 0.915, the median 0.855). A mixture of local Gaussians cannot cover two
solutions many local sigma apart, and widening every component by 64 does not
move the ESS off one: the proposal has the wrong support, not the wrong width.
The scout's draws already cover the posterior region, so the best of them now
become broad proposal components (`_scout_proposal_components`): their centres
are the draws themselves, their kernel covariance is their weighted spread plus
the Laplace covariance (which fills the directions a few draws cannot span at
the local stiff scale), and their weights are the draw heights with a uniform
floor. The fitted modes keep half the non-prior mass and the scout components
the other half. This changes only the proposal, so the importance estimate
stays exact; it either raises the ESS enough to skip the ladder or leaves the
run on the prior path it already had.

The next SMC run made the time target but lost the posterior, and the reason
is a property of the model, not of the sampler. With 1024 scout draws the best
score was **+166** instead of the previous -436, but **0 of the 32 screened
candidates had a smooth gradient**: the top of the likelihood is a cloud-deck
kink, not a mode. The fit stalled at gradient `1e4`, Adam improved none of the
stalled starts, and the Hessian built from that point poisoned the annealed
metric: the ladder still ran (final ESS 850/1024, 83%) but the posterior
collapsed to a narrow solution and the evidence moved from ~221 to 224.4 in
spite of a quoted error of 0.15, i.e. the run-to-run spread of a prior ladder
is several nats, not 0.15.

That is a discontinuous-likelihood hazard: a measure-zero kink can carry an
enormous likelihood, a gradient method will sit exactly on it, and the
posterior it implies is not the one a prior sampler sees. The first attempt
screened the top 128 candidates and found **0 smooth points**, then fell back to
the kinks and reproduced the same collapsed run bit for bit (same stage times,
same `log Z = 224.442`); the smooth basin simply sits below the kink band, whose
median gradient in that window was `1.8e5`. The screen now covers the whole
scout (up to the 1024 draws the submitter asks for; about 63 gradients per rank,
~10 s) with a cap of `1e4`, which still rejects the kink band. If there is at
least one smooth candidate it **uses only smooth ones**, and the remaining
starts are jittered copies of the smooth points, never promoted kinks. The
smooth scout draws are
also the ones kept for the proposal components, and the mode summary now prints
the gradient it ended on (`gradient 1.2e-02 (stopped on a plateau)`). If the
whole scout is kinks, the run says so; in that case the locally smooth part of
the posterior is not where the likelihood is highest, and a gradient sampler
cannot be trusted to build its metric there.

The step size of that kernel is adapted multiplicatively, with a bounded gain,
not with Stan's dual averaging. Dual averaging is designed for hundreds of
iterations on one fixed target; a tempering ladder has a handful of stages and
the target changes at every one. On the first 11-parameter WFC3 run it
multiplied the step from 0.5 to 5.64 after one high-acceptance stage, the next
stage rejected every particle, and four stages later the step was `1.3e-3`. At
that size a particle moves about 0.005 posterior standard deviations per stage,
so the population is never rejuvenated: every stage is pure importance
resampling, and the final weighted cloud is a handful of points on the
likelihood peak, which is exactly what a Laplace posterior looks like. The
replacement (`_smc_step_update`) reacts by at most `e^(+-1)` per stage and is
bounded to `[1e-4, 1]` in whitened units, where the metric makes the target unit
scale. Both the sharded and the single-rank ladders use it.

These three are the whole set: `laplace`, `nuts` and `smc`. The `importance`
sampler that earlier revisions exposed is the zero-gradient branch of `smc`
without its fallback, and `mclmc` was only worth its `O(step^2)` bias when one
gradient was much cheaper than a NUTS trajectory; both are gone rather than
left as weaker duplicates.

`submit.sh` encodes that: `./submit.sh 2 128 50 jax smc` runs 1024 particles
from a mixture of up to 8 fitted modes and 12 scout-seeded components with a
6-leapfrog HMC kernel over 8 ranks per node (16 ranks, all 128 cores of a
node), and
`... jax nuts` runs 2000 draws over two chains per rank (32 chains on sixteen
ranks), a 100-step warm-up, a dense mass matrix, 32-draw chunks, target
acceptance 0.7 and the early stop on. Eight ranks per node rather than four is
the utilisation fix: one model evaluation uses about 19 of the 128 cores, so
four ranks left ~40% of the node idle, while eight ranks of 16 cores each use
all of it at the same or lower wall time per gradient.

The NUTS chain layout is the other measured fix. With one chain per rank NumPyro
takes its `sequential` path, and a trajectory step costs about 0.22 s on the
R50k model; the SMC kernel, which batches 16 particles on the same rank, does a
model gradient in about 0.016 s. Two chains per rank let NumPyro vectorise them
(`chain_method = "vectorized"`) and amortise that walk, so the warm-up and the
draws cost far less wall time for the same number of leapfrogs. Two, not four, is
the memory-safe multiplier on this fit: four chains would roughly double the
node's peak again. The warm-up is 100 steps rather than 250 because the Laplace
whitening already sets the geometry and the old 250 steps at the 64-leapfrog cap
took 58 minutes on their own. The 800-draw default of earlier revisions gave 50
draws per chain, which cannot reach the bulk ESS of 400 the convergence report
requires; the current budget can, and the early stop means a converged run does
not pay for the rest of it.

## Why the gradient samplers were slower than MultiNest

The 4 December 50k run made the cause measurable rather than speculative.
`flat_topP` is a fitted cloud-deck boundary, and the differentiable `FlatMie`
plan builds the deck as the piecewise-linear overlap of each layer with
`[top, bottom]`, normalised by the largest overlap. That overlap is linear in the
deck top inside a layer and flat outside it, so the spectrum is piecewise linear
in `flat_topP` with a slope jump at every layer boundary. Almost every prior
draw puts the top between two layers, so the gradient screen found only 4 of
1011 draws below `1e4`, with a median gradient of `2.2e6`. The four smooth
points were isolated low-likelihood draws; the mixture built from them had an
importance ESS of 1/1024, so SMC fell back to tempering from the prior and spent
eight stages there.

Smoothing the deck is not the fix. A sigmoid midpoint rule was tried and it did
remove the slope jumps, but it is a different quadrature from numpy's overlap:
measured against the numpy model it moved the depth by up to 3.5% for the thick
deck this retrieval uses, while the exact overlap agrees to round-off. That is
far above the `1e-4` errors, so it changes the likelihood and moves the
posterior away from MultiNest's. It is reverted; the plan is again the exact
overlap, and `test_flat_mie_matches_numpy_model` now checks thicknesses from
`1e-30` to `1.0` at `1e-10` relative so a future "smoothing" cannot silently
change the model.

The measured failure was in the HMC metric, not in the forward model itself. On
the smoothed run, and on the exact run before it, the ladder still collapsed at
low `beta`: stage 2 reported acceptance `0.001` at step size `0.555`, and the
step shrank to `0.025` while acceptance stayed near zero. The metric there was
`_annealed_metric(beta, covariance)` blended 50/50 in precision space with the
particle covariance. At low `beta` the particles are still prior-wide and their
covariance is a noisy, prior-scale matrix; mixing half of its precision into the
exact annealed precision rotates the stiff direction away from the target. That
is why acceptance recovered only when `beta` grew large enough for the annealed
term to dominate. The blend weight now grows with `beta` (`0.5 * beta`), so the
annealed precision, which is the exact quadratic target to first order, is used
on its own at low `beta` and the population only takes over as it concentrates.

The SMC proposal also changed. The scout is an importance-sampling device: it
needs coverage of the posterior mass, so a low-gradient draw is not a better
centre than a high-score one. The smooth-only subset is still what seeds the
gradient fits, but `_scout_proposal_components` now builds its 12 broad
components from every finite scout draw, ranked by posterior score. Building
them from the four smooth draws was what made the proposal span 815024 nats and
keep an ESS of one particle; the 2048-draw scout now spans 408 nats and the
gradient screen follows `n_scout` instead of a fixed window.

Two parameterisation aids sit under the samplers. `mode = auto` picks a log
prior when a parameter's bounds are both positive and span more than two
decades, and a linear prior over more than two decades is reported as a warning
because the sigmoid-to-prior transform is then ill-conditioned. A short NUTS
pilot (`pilot_warmup`, `pilot_samples`) can replace the local Laplace
covariance with a blend of the pilot and Laplace metrics before a NUTS run, or
before a single-mode SMC run; a multi-mode SMC mixture already carries the
structure the pilot would recover, so it skips the extra NUTS compile.
`optimizer.pilot_parameters` reports the blend weight and the trace ratio. It is
off by default (`pilot_samples = 0`): on the cluster it ran 100 warm-up steps
plus 200 draws before the real NUTS warm-up, doubling the sequential work that
had already stopped the run from finishing, and the warm-up adapts the same
geometry anyway.

## What was taken from exojax

[exojax](https://github.com/HajimeKawahara/exojax) no longer ships its own
sampler; its HMC-NUTS is NumPyro's NUTS (vectorised chains) with a strict
diagnostic report. The parts worth adopting were the ones that make a NUTS run
*checkable* and its chains independent:

- the chains are drawn and warmed up together (`numpyro.infer.MCMC`
  vectorises them), instead of adapting one chain and copying it;
- each chain starts from its own point, so split-chain R-hat is meaningful;
- rank-normalised split R-hat, bulk and tail ESS, and divergences are reported
  against the thresholds `R-hat < 1.01`, `ESS >= 400`, `>= 4` chains and zero
divergences, and a failing run says so;
- the `num_steps`/`accept_prob`-style diagnostics are logged rather than left to
  the user to infer from a corner plot.

The diagnostics are implemented in numpy (`_nuts_diagnostics` and helpers), so
ArviZ is not needed. The
hand-specified inverse mass matrix from exojax's older scripts is not needed
because the Laplace whitening derives it. Their nested-sampling alternative
(JAXNS) is not adopted: nested sampling was ruled out for this work.
The pilot is a warm-cache or quality choice: it adds a NUTS compile.
