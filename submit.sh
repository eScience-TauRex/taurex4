#!/bin/bash
#
# One submitter for the retrievals in this directory.
#
#   ./submit.sh <nodes> <ranks-per-node> <resolution-k> [branch] [solver]
#
#   nodes             nodes to allocate
#   ranks-per-node    cores per node for a jax sampler, split over JAX_MPI_RANKS
#                     ranks, or MPI ranks per node for multinest
#   resolution-k      cross-section resolution in k: 1, 15, 50, 100
#   branch            jax (taurex4, .venv_jax, default) | original (taurex3, .venv)
#   solver            multinest [default] | laplace | nuts | smc
#
# laplace|nuts|smc select the differentiability plugin's optimizer: it fits the
# mode and draws with that sampler (smc also returns log Z). nuts is NumPyro's
# NUTS and requires numpyro (pip install numpyro); there is no other backend.
# Nuts and smc shard over MPI ranks, JAX_MPI_RANKS per node: smc splits the
# particle axis and nuts splits the chains (num_chains must be a multiple of the
# total rank count). laplace only fits on rank 0 and broadcasts. multinest runs
# taurex3 under mpirun.
#
# A sharded jax sampler (nuts, smc) is raised to JAX_MIN_NODES (default 2)
# when fewer nodes are requested. laplace does not shard, so it keeps the nodes
# it is given. Export JAX_MIN_NODES=1 to disable the raise.
#
# The hyperparameters below are set for one final posterior on the 11-parameter
# WFC3 fit. The measured bottleneck of the first smc/nuts runs was that a single
# JAX process uses only about 15-20 of a node's 128 cores (mean load1 ~19), so
# the node sat idle. Both samplers therefore run several MPI ranks per node, each
# with a slice of the work and of the cores; the smc batch is kept small because
# one particle needs roughly 2 GB while it is being evaluated.
#
# Environment overrides:
#   JAX_MIN_NODES=2         minimum nodes for a jax sampler
#   JAX_NUM_SAMPLES=2000    nuts draws in total, num_samples/num_chains per
#                           chain. 3000 was the old budget; at ~7 leapfrogs per
#                           draw a pooled ESS of 400 is reached well before it,
#                           and nuts_early_stop stops the run there anyway
#   JAX_NUM_CHAINS=2*ranks  nuts chains, two per MPI rank. NumPyro vectorises
#                           the chains on a rank, so two chains share one walk
#                           over the model instead of two sequential ones; that
#                           is the measured difference between nuts at 0.22 s
#                           per gradient (one chain) and smc at 0.016 s
#                           (16 particles per batch). Two is the memory-safe
#                           multiplier: four chains per rank would double the
#                           node's peak again
#   JAX_NUM_WARMUP=100      nuts warm-up steps per chain. The Laplace
#                           whitening already sets the geometry, so the warm-up
#                           only refines the step size and dense mass matrix.
#                           At the 64-leapfrog cap the old 250 steps cost 58 min
#                           on their own; 100 keeps the adaptation and fits the
#                           node budget
#   JAX_MAX_NUM_DOUBLINGS=6 nuts trajectory cap, at most 2**6 leapfrogs
#   JAX_DENSE_MASS=1        nuts: adapt a dense mass matrix. The diagonal form
#                           cannot undo a Laplace covariance that got the
#                           correlations wrong; with 11 parameters the dense
#                           adaptation is cheap and is the safety net for an
#                           imperfect whitening
#   JAX_NUTS_PROGRESS=0     nuts: NumPyro's progress bar. It is off because the
#                           draws are chunked: the log already prints one line
#                           per chunk, and interleaved bars would be unreadable
#   JAX_NUTS_CHUNK=32       nuts draws per chunk. Equal chunks reuse one
#                           compiled scan and print draws, leapfrogs,
#                           divergences and ETA as the run goes
#   JAX_NUTS_EARLY_STOP=1   nuts: stop drawing as soon as the pooled R-hat,
#                           bulk ESS and divergences pass at a chunk boundary
#   JAX_NUTS_MIN_DRAWS=32  nuts draws per chain before the early stop may fire.
#                           2000 draws over 32 chains is 62 per chain, so 32
#                           lets the 62-draw boundary report R-hat and ESS
#                           (a 64 threshold would skip the report entirely)
#   JAX_NUTS_TARGET_ACCEPT=0.7  nuts acceptance rate the warm-up aims for. The
#                           50k run ran at an acceptance of 0.90 with no
#                           divergences, i.e. the step was too conservative;
#                           0.7 trades some of that margin for fewer leapfrogs
#   JAX_NUTS_FIND_STEP=1    nuts: let NumPyro choose its initial step size with
#                           its heuristic instead of starting at one
#   JAX_MPI_RANKS=8         jax samplers: MPI ranks per node, each with 16 of
#                           the node's cores. 4 ranks/node left ~40% of the
#                           128 cores idle (a model evaluation uses about 19);
#                           8 ranks fill the node, and they also spread the
#                           memory across more processes
#   JAX_N_STARTS=<ranks>    mode-search starts, defaulting to one per MPI rank.
#                           The starts are fitted one per rank, so this is one
#                           start's wall time; smc keeps the distinct basins as
#                           its mixture and nuts uses the best one
#   JAX_N_SCOUT=2048        prior draws evaluated with a forward pass to choose
#                           where the fits start and to build the SMC proposal.
#                           The scout is sharded over the ranks, so 2048 draws
#                           cost about 128 per rank and roughly a minute; the
#                           gradient screen covers the whole scout too. A
#                           retrieval likelihood is flat over most of the prior,
#                           so the scout is the cheap global exploration a
#                           nested sampler gets for free. More draws give the
#                           SMC mixture centres closer to the posterior, which
#                           is what lets the ladder start above beta=0. 0
#                           disables it
#   JAX_FIT_ITERATIONS=250  mode-fit steps for nuts/smc (laplace keeps 200).
#                           A sampler only needs the mode to seed its metric,
#                           not a converged MAP; 250 is plenty from a scout
#                           start, and the fit now also stops on a plateau
#   JAX_FIT_LINE_SEARCH=8   line-search trial points per mode-fit step (40 for
#                           a far start is what turned the first scout run into
#                           a 25+ minute fit; the scout now screens kinks too,
#                           and this caps the worst case)
#   JAX_SMC_FIT_ITERATIONS=250  smc mode-search steps (see above)
#   JAX_SMC_FIT=lbfgs       smc mode search: lbfgs or adam
#   JAX_NUM_PARTICLES=1024  smc particles. This is already more effective
#                           samples than MultiNest's 302 live points, so it is
#                           not the lever for posterior shape; raise it only if
#                           the shape is right and the tails are noisy
#   JAX_SMC_HMC_STEPS=16    smc leapfrogs per particle per stage. The 4 Dec
#                           working run used 16 with step 0.02: acceptance
#                           0.26-0.58, final ESS 87%, and no collapsed stage.
#                           Six is cheaper but was only measured with the old
#                           step-size collapse, so 16 is the safe default
#   JAX_SMC_MCMC_STEPS=1    smc HMC transitions per particle per stage. One is
#                           enough when the metric is right; raise to 2 if the
#                           acceptance is high but the posterior still looks
#                           like a set of duplicates, since every transition
#                           costs another smc_hmc_steps gradients
#   JAX_SMC_STEP_SIZE=0.02  smc initial HMC step, in whitened units. A step of
#                           0.5 is rejected by ~100% at the first finite beta,
#                           and the 3-4 stages spent shrinking it are stages in
#                           which the particles do not move. Starting at 0.02
#                           gave acceptance 0.92 at stage 2 and a healthy
#                           ladder; keep smc_hmc_steps at 16 so the trajectory
#                           is still long enough
#   JAX_SMC_POP_WEIGHT=1.0  smc: how far the HMC metric follows the particle
#                           population instead of the single-mode Hessian, as
#                           the precision weight min(1, w*beta). The default
#                           0.5 is the old Hessian-dominated metric; 1.0 hands
#                           the metric to the population by beta=1. A flat,
#                           curved degeneracy (the cloud/chemistry valley) is
#                           invisible to a one-point Hessian, which is why the
#                           particles could not spread along it; the population
#                           covariance sees it. 0 restores the pure Hessian
#   JAX_SMC_TARGET_ESS=0.2  smc: fraction of the particles that must stay
#                           effective after a stage. Resampling keeps about
#                           this many distinct ancestors, so it is the lever
#                           for posterior diversity: 0.2 leaves ~200 distinct
#                           points, which is why the cloud/chemistry sector is
#                           2-3x narrower than MultiNest. 0.5 leaves ~500 and
#                           costs ~1.5x the stages; 0.5 with 6 leapfrogs is
#                           still ~26 min
#   JAX_SMC_REFRESH_STEPS=40  smc: random-walk Metropolis steps at beta=1 after
#                           the ladder. The refresh resamples once and moves
#                           the copies with a symmetric random walk (half
#                           Laplace, half particle covariance). One step is one
#                           likelihood per particle, not 17 gradients, so 40
#                           steps cost ~2 min. 0 disables it
#   JAX_SMC_REFRESH_STEP=0.1  smc: multiplier on the random-walk proposal scale,
#                           which is 2.38/sqrt(d) times the proposal sigma. The
#                           full Gaussian-optimum step (1.0) is rejected by
#                           every particle on the curved cloud ridge; 0.1 is
#                           small enough to accept and still moves the
#                           duplicates apart over 40 steps
#   JAX_SMC_MAX_STEPS=20    smc stage cap; a ladder that hits it is reported
#   JAX_SMC_BATCH_SIZE=16   smc particles per vmapped batch; the measured memory
#                           (11.7 GB/rank at 8) leaves room for twice the batch
#                           and the extra independent work fills more cores
#   JAX_START_SCALE=1.0     spread of those starts in unconstrained space
#   JAX_SMC_MODES=8         distinct modes kept in the smc proposal. With
#                           one start per rank the fit has more basins to offer;
#                           the extra Hessians are already computed for every
#                           start, and the mixture weights are posterior
#                           heights, so a weak component costs little
#   JAX_SMC_MODE_MERGE=0.5  distance below which two starts are one mode
#   JAX_PILOT_SAMPLES=0     nuts: NUTS pilot draws blended into the covariance;
#                           0 disables the pilot (it doubles the sequential NUTS
#                           work before the real warm-up)
#   JAX_PILOT_WARMUP=50     nuts: pilot warm-up steps (only if the pilot runs)
#   JAX_PILOT_BLEND=0.5     nuts: Laplace weight in that blend
#   JAX_PRIOR_DOMINATED_SIGMA=3  sampler: data/prior error ratio above which a
#                           flat direction is whitened with the prior scale
#   JAX_CACHE_DIR=$PWD/.jax_cache   exported as JAX_COMPILATION_CACHE_DIR
#   LIGHT=1 EXCLUSIVE=1 PARTITION=rome TIME=04:00:00 SCRIPT_DIR=/tmp/taurex_submit

usage() {
    echo "usage: $0 <nodes> <ranks-per-node> <resolution-k> [jax|original] [multinest|laplace|nuts|smc]" >&2
    exit 2
}

[ $# -ge 3 ] || usage
NODES=$1 RANKS_PER_NODE=$2 RES_K=$3 BRANCH=${4:-jax} SOLVER=${5:-multinest}

case "$NODES$RANKS_PER_NODE" in ''|*[!0-9]*) usage;; esac
[ "$NODES" -ge 1 ] && [ "$RANKS_PER_NODE" -ge 1 ] || usage

case "$RES_K" in
    1|15|100) XSEC_PATH=../Inputs/xsec_R${RES_K}k ;;
    50)       XSEC_PATH=../Inputs/xsec_exomol_R50k ;;
    *) echo "unknown resolution k: $RES_K (known: 1, 15, 50, 100)" >&2; exit 2 ;;
esac

case "$BRANCH" in
    jax)      VENV=.venv_jax ;;
    original) VENV=.venv ;;
    *) echo "unknown branch: $BRANCH (known: jax, original)" >&2; exit 2 ;;
esac

# laplace|nuts|smc select the JAX optimizer with that sampler. There is no `jax`
# solver: `laplace` is the Gaussian one, and naming the sampler avoids the
# optimizer and the branch being spelled the same way.
case "$SOLVER" in
    laplace|nuts|smc) JAX_SAMPLER=$SOLVER; SOLVER=jax ;;
    multinest) ;;
    *) echo "unknown solver: $SOLVER (known: multinest, laplace, nuts, smc)" >&2; exit 2 ;;
esac
if [ "$SOLVER" = jax ] && [ "$BRANCH" != jax ]; then
    echo "solver $JAX_SAMPLER needs branch jax" >&2
    exit 2
fi

# A second node halves an smc ladder or a nuts run because both shard over the
# MPI ranks; both take two nodes unless the caller insists on one
# (JAX_MIN_NODES=1).
if [ "$SOLVER" = jax ] && [ "$JAX_SAMPLER" != laplace ]; then
    JAX_MIN_NODES=${JAX_MIN_NODES:-2}
    if [ "$NODES" -lt "$JAX_MIN_NODES" ]; then
        echo "jax $JAX_SAMPLER: raising ${NODES} node(s) to ${JAX_MIN_NODES}" \
            "(JAX_MIN_NODES=1 disables this)"
        NODES=$JAX_MIN_NODES
    fi
fi

# ---------------- sampler budget ----------------
JAX_NUM_SAMPLES=${JAX_NUM_SAMPLES:-2000}
JAX_NUM_CHAINS=${JAX_NUM_CHAINS:-}
JAX_NUM_WARMUP=${JAX_NUM_WARMUP:-100}
JAX_MAX_NUM_DOUBLINGS=${JAX_MAX_NUM_DOUBLINGS:-6}
JAX_DENSE_MASS=${JAX_DENSE_MASS:-1}
JAX_NUTS_PROGRESS=${JAX_NUTS_PROGRESS:-0}
JAX_NUTS_CHUNK=${JAX_NUTS_CHUNK:-32}
JAX_NUTS_EARLY_STOP=${JAX_NUTS_EARLY_STOP:-1}
JAX_NUTS_MIN_DRAWS=${JAX_NUTS_MIN_DRAWS:-32}
JAX_NUTS_TARGET_ACCEPT=${JAX_NUTS_TARGET_ACCEPT:-0.7}
JAX_NUTS_FIND_STEP=${JAX_NUTS_FIND_STEP:-1}
JAX_N_SCOUT=${JAX_N_SCOUT:-2048}
JAX_SMC_FIT=${JAX_SMC_FIT:-lbfgs}
JAX_SMC_FIT_ITERATIONS=${JAX_SMC_FIT_ITERATIONS:-250}
JAX_NUM_PARTICLES=${JAX_NUM_PARTICLES:-1024}
JAX_SMC_HMC_STEPS=${JAX_SMC_HMC_STEPS:-16}
JAX_SMC_MCMC_STEPS=${JAX_SMC_MCMC_STEPS:-1}
JAX_SMC_STEP_SIZE=${JAX_SMC_STEP_SIZE:-0.02}
JAX_SMC_MAX_STEPS=${JAX_SMC_MAX_STEPS:-20}
JAX_SMC_POP_WEIGHT=${JAX_SMC_POP_WEIGHT:-1.0}
JAX_SMC_TARGET_ESS=${JAX_SMC_TARGET_ESS:-0.2}
JAX_SMC_REFRESH_STEPS=${JAX_SMC_REFRESH_STEPS:-40}
JAX_SMC_REFRESH_STEP=${JAX_SMC_REFRESH_STEP:-0.1}
JAX_N_STARTS=${JAX_N_STARTS:-}
JAX_START_SCALE=${JAX_START_SCALE:-1.0}
JAX_SMC_MODES=${JAX_SMC_MODES:-8}
JAX_SMC_MODE_MERGE=${JAX_SMC_MODE_MERGE:-0.5}
JAX_PILOT_WARMUP=${JAX_PILOT_WARMUP:-50}
JAX_PILOT_SAMPLES=${JAX_PILOT_SAMPLES:-0}
JAX_PILOT_BLEND=${JAX_PILOT_BLEND:-0.5}
JAX_PRIOR_DOMINATED_SIGMA=${JAX_PRIOR_DOMINATED_SIGMA:-3}
JAX_MPI_RANKS=${JAX_MPI_RANKS:-8}

# nuts and smc shard over MPI ranks. The node logs show a single JAX process
# uses only about 15-20 of 128 cores: one spectrum is too small to feed the
# node, and 128 threads on it mainly contend. Several ranks per node, each with
# a slice of the work and a slice of the cores, is what fills the node. NUTS
# shards its chains and SMC its particles; laplace stays on rank 0.
MULTI_RANK=0
if [ "$SOLVER" = jax ] && [ "$JAX_SAMPLER" != laplace ] \
    && [ "$JAX_MPI_RANKS" -gt 1 ]; then
    if [ "$JAX_MPI_RANKS" -gt "$RANKS_PER_NODE" ] \
        || [ $((RANKS_PER_NODE % JAX_MPI_RANKS)) -ne 0 ]; then
        echo "JAX_MPI_RANKS must divide <ranks-per-node> (${RANKS_PER_NODE})" >&2
        exit 2
    fi
    MULTI_RANK=1
fi

# One particle is about 270 MB in flight at R50k, and the 50k SMC run peaked
# at 11.7 GB per rank with a batch of 8, on a node that used 72 of its 264 GB
# and whose load1 peaked at ~70 of 128 cores. The batch was what kept the cores
# idle, not the memory, so a shard runs 16 particles at a time: that is ~4.3 GB
# of batch per rank (~17 GB per node) and still leaves most of the node free.
if [ -z "$JAX_SMC_BATCH_SIZE" ]; then
    [ "$MULTI_RANK" = 1 ] && JAX_SMC_BATCH_SIZE=16 || JAX_SMC_BATCH_SIZE=32
fi

# Every rank samples chains_here = num_chains/total_ranks. Two chains per rank
# are vectorised together, which is what amortises the model walk; the chains
# must still divide over the ranks so every rank draws the same count. smc does
# not use this variable.
JAX_TOTAL_RANKS=$((NODES * JAX_MPI_RANKS))
JAX_NUM_CHAINS=${JAX_NUM_CHAINS:-$((2 * JAX_TOTAL_RANKS))}
JAX_N_STARTS=${JAX_N_STARTS:-$JAX_TOTAL_RANKS}
if [ "$SOLVER" = jax ] && [ "$JAX_SAMPLER" = nuts ] \
    && [ $((JAX_NUM_CHAINS % JAX_TOTAL_RANKS)) -ne 0 ]; then
    echo "nuts needs num_chains (${JAX_NUM_CHAINS}) to be a multiple of" \
        "${JAX_TOTAL_RANKS} rank(s) (NODES x JAX_MPI_RANKS)" >&2
    exit 2
fi

# The mode is the product only for laplace; for a sampler it just seeds the
# chain or the proposal, so it stops at a looser gradient and fewer steps.
case "$JAX_SAMPLER" in
    laplace) JAX_FIT_ITERATIONS=200; JAX_GRAD_TOL=1e-10; JAX_FIT_LINE_SEARCH=40 ;;
    *)       JAX_FIT_ITERATIONS=250; JAX_GRAD_TOL=1e-4; JAX_FIT_LINE_SEARCH=8 ;;
esac

JAX_BLOCK=
if [ "$SOLVER" = jax ]; then
    SOLVER_TAG=jax_${JAX_SAMPLER}
    JAX_BLOCK="optimizer = jax
sampler = ${JAX_SAMPLER}
num_samples = ${JAX_NUM_SAMPLES}
max_iterations = ${JAX_FIT_ITERATIONS}
max_lbfgs_iterations = ${JAX_FIT_LINE_SEARCH}
gradient_tolerance = ${JAX_GRAD_TOL}
prior_dominated_sigma = ${JAX_PRIOR_DOMINATED_SIGMA}"
    case "$JAX_SAMPLER" in
        nuts)
            # The mode seeds the whitening, so it has to be a real mode: with a
            # single start this fit stalled at gradient 6.4 and the Hessian
            # built from it left NUTS hitting the 64-leapfrog cap. The starts
            # are fitted one per rank, so n_starts equal to the rank count is
            # still one start's wall time; the best-converged one is chosen.
            JAX_BLOCK="${JAX_BLOCK}
num_chains = ${JAX_NUM_CHAINS}
num_warmup = ${JAX_NUM_WARMUP}
max_num_doublings = ${JAX_MAX_NUM_DOUBLINGS}
dense_mass_matrix = ${JAX_DENSE_MASS}
nuts_progress = ${JAX_NUTS_PROGRESS}
nuts_target_accept = ${JAX_NUTS_TARGET_ACCEPT}
nuts_find_step = ${JAX_NUTS_FIND_STEP}
nuts_chunk = ${JAX_NUTS_CHUNK}
nuts_early_stop = ${JAX_NUTS_EARLY_STOP}
nuts_min_draws = ${JAX_NUTS_MIN_DRAWS}
n_starts = ${JAX_N_STARTS}
n_scout = ${JAX_N_SCOUT}
start_scale = ${JAX_START_SCALE}
pilot_warmup = ${JAX_PILOT_WARMUP}
pilot_samples = ${JAX_PILOT_SAMPLES}
pilot_blend = ${JAX_PILOT_BLEND}" ;;
        smc)
            # The mode search is multi-start: smc keeps the distinct basins it
            # finds as a weighted mixture proposal, so the cloud/chemistry
            # degeneracy of this fit does not collapse the importance weights.
            # There is no NUTS pilot: the mixture and the covariance-scale
            # search already cover what a pilot would correct, and skipping it
            # saves a NUTS compile.
            JAX_BLOCK="${JAX_BLOCK}
num_particles = ${JAX_NUM_PARTICLES}
num_mcmc_steps = ${JAX_SMC_MCMC_STEPS}
smc_hmc_steps = ${JAX_SMC_HMC_STEPS}
smc_start = laplace
smc_metric = hessian
smc_fit = ${JAX_SMC_FIT}
smc_max_iterations = ${JAX_SMC_FIT_ITERATIONS}
n_starts = ${JAX_N_STARTS}
n_scout = ${JAX_N_SCOUT}
start_scale = ${JAX_START_SCALE}
smc_modes = ${JAX_SMC_MODES}
smc_mode_merge = ${JAX_SMC_MODE_MERGE}
smc_target_ess = ${JAX_SMC_TARGET_ESS}
smc_polish_ess = 0.15
smc_max_delta = 0.5
smc_max_steps = ${JAX_SMC_MAX_STEPS}
smc_step_size = ${JAX_SMC_STEP_SIZE}
smc_population_weight = ${JAX_SMC_POP_WEIGHT}
smc_refresh_steps = ${JAX_SMC_REFRESH_STEPS}
smc_refresh_step = ${JAX_SMC_REFRESH_STEP}
smc_batch_size = ${JAX_SMC_BATCH_SIZE}" ;;
    esac
    JAX_BLOCK="${JAX_BLOCK}
"
else
    SOLVER_TAG=${BRANCH}_multinest
fi

# the plugin and the sampler's library are needed after the mode fit, so a
# missing one would only show up at the end of a long job
if [ "$SOLVER" = jax ]; then
    [ -x "$VENV/bin/python" ] || { echo "$VENV/bin/python not found" >&2; exit 2; }
    MODS=taurex.differentiability
    case "$JAX_SAMPLER" in
        smc) MODS="$MODS blackjax.smc.tempered" ;;
        # numpyro is the required nuts sampler; there is no blackjax fallback.
        nuts) MODS="$MODS numpyro" ;;
    esac
    if [ "$NODES" -gt 1 ] || [ "$MULTI_RANK" = 1 ]; then
        MODS="$MODS mpi4py"
    fi
    for m in $MODS; do
        "$VENV/bin/python" -c "import $m" >/dev/null 2>&1 || {
            if [ "$m" = numpyro ]; then
                cat >&2 <<'BANNER'
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!  nuts requires numpyro, and this environment cannot import it.
!!
!!      .venv_jax/bin/python -m pip install numpyro
!!
!!  There is no blackjax fallback. Use `laplace` or `smc` without it.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
BANNER
            else
                echo "$VENV cannot import $m: install the jax deps" >&2
            fi
            exit 2
        }
    done
    if [ "$JAX_SAMPLER" = nuts ]; then
        echo "nuts     : numpyro $( "$VENV/bin/python" -c \
            'import numpyro; print(numpyro.__version__)' )"
    fi
fi

# ---------------- launch layout ----------------
# nuts and smc run one MPI rank per core slice, and laplace one task per node
# with <ranks-per-node> read as the cores of that task: XLA spreads every
# compiled program over those cores.
NTASKS_PER_NODE=128
TIME=${TIME:-04:00:00}
[ "$RANKS_PER_NODE" -le "$NTASKS_PER_NODE" ] || {
    echo "$RANKS_PER_NODE ranks/node does not fit in a node of $NTASKS_PER_NODE cores" >&2
    exit 2
}

[ -f parfile.par ] || { echo "parfile.par not found: run this from the experiment directory" >&2; exit 2; }
[ -d ../Inputs ] || { echo "../Inputs not found: run this from the experiment directory" >&2; exit 2; }

# the solver and the layout are part of the tag, so two runs never share a
# parfile, output or memory label
JAX_CACHE_DIR=${JAX_CACHE_DIR:-${PWD}/.jax_cache}
mkdir -p "$JAX_CACHE_DIR" || { echo "cannot create $JAX_CACHE_DIR" >&2; exit 2; }
LIGHT=${LIGHT:-1}
PARTITION=${PARTITION:-rome}
SCRIPT_DIR=${SCRIPT_DIR:-/tmp/taurex_submit}
mkdir -p "$SCRIPT_DIR"
LIGHT_FLAG=
[ "$LIGHT" = 1 ] && LIGHT_FLAG=--light

if [ "$MULTI_RANK" = 1 ]; then
    # Several MPI ranks per node, each with a slice of the cores. NUTS shards the
    # chain axis and SMC the particle axis, so the node's cores are used by
    # independent JAX processes rather than one process whose single-model
    # parallelism saturates after a few threads.
    RANKS_TOTAL=$((NODES * JAX_MPI_RANKS))
    CORES=$((RANKS_PER_NODE / JAX_MPI_RANKS))
    LAYOUT_TAG="${NODES}n${JAX_MPI_RANKS}r${CORES}c"
    LAYOUT_DESC="${NODES} node(s) x ${JAX_MPI_RANKS} ranks/node, ${CORES} cores/rank"
    SBATCH_LAYOUT="#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=${JAX_MPI_RANKS}
#SBATCH --cpus-per-task=${CORES}
#SBATCH --mem=0
#SBATCH --exclusive"
elif [ "$SOLVER" = jax ]; then
    # One task per node, all of the node's cores in that task; laplace only fits
    # on rank 0 and broadcasts.
    CORES=$RANKS_PER_NODE
    LAYOUT_TAG="${NODES}n${CORES}c"
    LAYOUT_DESC="${NODES} node(s), 1 task/node, ${CORES} cores/task"
    SBATCH_LAYOUT="#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=${CORES}
#SBATCH --mem=0
#SBATCH --exclusive"
else
    RANKS_TOTAL=$((NODES * RANKS_PER_NODE))
    LAYOUT_TAG="${NODES}n${RANKS_PER_NODE}r"
    LAYOUT_DESC="${NODES} node(s) x ${RANKS_PER_NODE} ranks/node = ${RANKS_TOTAL} ranks"
    SBATCH_LAYOUT="#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=${NTASKS_PER_NODE}"
fi

TAG="${RES_K}k_${LAYOUT_TAG}_${SOLVER_TAG}"
PARFILE="parfile_${TAG}.par"
OUTPUT="output_${TAG}.hdf5"
MULTI="multi_${TAG}"
LABEL="mem_${TAG}"
JOB_NAME="taurex-${RES_K}k-${LAYOUT_TAG}-${SOLVER_TAG}"

if [ "$MULTI_RANK" = 1 ]; then
    # srun gives each rank its own cpuset, the slice XLA sizes its pool from.
    LAUNCH="    srun --exclusive -N ${NODES} -n ${RANKS_TOTAL} --cpus-per-task=${CORES} --cpu-bind=cores \\
        taurex -i ${PARFILE} --retrieval -o ${OUTPUT} ${LIGHT_FLAG}"
elif [ "$SOLVER" = jax ]; then
    # --cpu-bind=none keeps Slurm from pinning the single task to one core, which
    # would leave XLA a pool of one
    if [ "$NODES" -eq 1 ]; then
        LAUNCH="    srun --exclusive -N1 -n1 --cpus-per-task=${CORES} --cpu-bind=none \\
        taurex -i ${PARFILE} --retrieval -o ${OUTPUT} ${LIGHT_FLAG}"
    else
        # --bind-to none is what lets each rank's JAX see all of its node's
        # cores; with the default core binding every rank would get one core.
        LAUNCH="    mpirun --map-by ppr:1:node -np ${NODES} --bind-to none \\
        taurex -i ${PARFILE} --retrieval -o ${OUTPUT} ${LIGHT_FLAG}"
    fi
else
    LAUNCH="    mpirun --map-by ppr:${RANKS_PER_NODE}:node -np ${RANKS_TOTAL} \\
        taurex -i ${PARFILE} --retrieval -o ${OUTPUT} ${LIGHT_FLAG}"
fi

SCRIPT="$SCRIPT_DIR/$(date +%Y-%m-%d_%H-%M-%S)_${JOB_NAME}.sh"
cat > "$SCRIPT" <<EOF
#!/bin/bash
# written by submit.sh on $(date -Is)
# ${LAYOUT_DESC}, R${RES_K}k, ${BRANCH} build
#SBATCH --job-name=${JOB_NAME}
${SBATCH_LAYOUT}
#SBATCH --time=${TIME}
#SBATCH --partition=${PARTITION}
$( [ -n "$EXCLUSIVE" ] && [ "$SOLVER" != jax ] && echo "#SBATCH --exclusive")

module purge
module load 2025
module load foss/2025b
module load Python/3.13.5-GCCcore-14.3.0

source ${VENV}/bin/activate
# TauREx looks for MultiNest under this path
export LD_LIBRARY_PATH=../MultiNest/lib:\$LD_LIBRARY_PATH
# the ranks share compiled programs through this cache
export JAX_COMPILATION_CACHE_DIR=${JAX_CACHE_DIR}

# this run's parfile: its own cross-sections, chain path and [Optimizer] section
sed -e "s|^xsec_path = .*|xsec_path = ${XSEC_PATH}|" \\
    -e "s|^multi_nest_path = .*|multi_nest_path = ${MULTI}|" \\
    parfile.par | awk -v block="${JAX_BLOCK}" '
        block == "" { print; next }
        /^\[Optimizer\]/ {
            print
            n = split(block, key, "\n")
            for (i = 1; i <= n; i++) print key[i]
            skip = 1
            next
        }
        skip && /^\[/ { skip = 0 }
        skip { next }
        { print }
    ' > ${PARFILE}

taurex-mem-run -l ${LABEL} -i 0.1 -t 8 -- \\
${LAUNCH}
EOF
chmod +x "$SCRIPT"
ln -sf "$(basename "$SCRIPT")" "$SCRIPT_DIR/${JOB_NAME}.sh"

echo "solver   : $SOLVER"
if [ "$SOLVER" = jax ]; then
    echo "sampler  : $JAX_SAMPLER"
    case "$JAX_SAMPLER" in
        smc) echo "smc      : ${JAX_NUM_PARTICLES} particles, ${JAX_SMC_HMC_STEPS} leapfrogs, batch ${JAX_SMC_BATCH_SIZE}, ${JAX_N_STARTS}-start mixture of up to ${JAX_SMC_MODES} modes, ${JAX_SMC_REFRESH_STEPS} refresh step(s) at beta=1" ;;
        laplace) echo "draws    : ${JAX_NUM_SAMPLES} from the Laplace Gaussian" ;;
        nuts) echo "nuts     : ${JAX_NUM_SAMPLES} draws over ${JAX_NUM_CHAINS} chains, ${JAX_NUM_WARMUP} warm-up, ${JAX_NUTS_CHUNK}/chunk, early stop $([ "$JAX_NUTS_EARLY_STOP" = 1 ] && echo on || echo off)" ;;
    esac
fi
echo "layout   : $LAYOUT_DESC"
echo "run tag  : $TAG"
echo "script   : $SCRIPT"

SUBMIT_OUT=$(sbatch "$SCRIPT")
echo "$SUBMIT_OUT"
sed -i "2i # $SUBMIT_OUT" "$SCRIPT"
