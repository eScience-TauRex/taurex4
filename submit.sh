#!/bin/bash
#
# One submitter for the retrievals in this directory.
#
#   ./submit.sh <nodes> <ranks-per-node> <resolution-k> [branch] [solver]
#
#   nodes             nodes to allocate
#   ranks-per-node    cores per jax task, or MPI ranks per node for multinest
#   resolution-k      cross-section resolution in k: 1, 15, 50, 100
#   branch            jax (taurex4, .venv_jax, default) | original (taurex3, .venv)
#   solver            multinest [default] | laplace | nuts | smc
#
# laplace|nuts|smc select the differentiability plugin's optimizer: it fits the
# mode and draws with that sampler (smc also returns log Z). The JAX samplers
# run one task per node and use all of that node's cores through XLA. With more
# than one node the tasks are MPI ranks: smc shards the particle axis, nuts
# shards the chains (num_chains must be at least the node count), and laplace
# fits on rank 0 and broadcasts. multinest runs taurex3 under mpirun.
#
# A sharded jax sampler (nuts, smc) is raised to JAX_MIN_NODES (default 2)
# when fewer nodes are requested, because the second node halves an smc ladder
# or a nuts run. laplace does not shard, so it keeps the nodes it is given.
# Export JAX_MIN_NODES=1 to disable the raise.
#
# The hyperparameters below are set for one final posterior on the 11-parameter
# WFC3 fit: a multi-start mode fit that also finds the second (cloud/chemistry)
# basin for the smc mixture, 800 NUTS draws, and 1024 SMC particles started
# from the modes so the proposal does the work. Compiled programs are cached in
# $JAX_CACHE_DIR, so only the first run pays the minutes of compilation.
#
# Environment overrides:
#   JAX_MIN_NODES=2         minimum nodes for a jax sampler
#   JAX_NUM_SAMPLES=800     nuts draws
#   JAX_NUM_CHAINS=16       nuts chains; must be at least the MPI node count
#   JAX_NUM_WARMUP=300      nuts warm-up steps, per chain
#   JAX_MAX_NUM_DOUBLINGS=8 nuts trajectory cap, at most 2**8 leapfrogs
#   JAX_DENSE_MASS=1        nuts: adapt a dense mass matrix in the warm-up
#   JAX_SMC_FIT=lbfgs       smc mode search: lbfgs or adam
#   JAX_NUM_PARTICLES=1024  smc particles; also its posterior resolution
#   JAX_SMC_HMC_STEPS=8     smc leapfrogs per particle per stage
#   JAX_SMC_MAX_STEPS=20    smc stage cap; a ladder that hits it is reported
#   JAX_SMC_BATCH_SIZE=32   smc particles per vmapped batch (memory knob)
#   JAX_N_STARTS=8          mode-search starts; smc uses them for its mixture
#   JAX_START_SCALE=1.0     spread of those starts in unconstrained space
#   JAX_SMC_MODES=4         distinct modes kept in the smc proposal
#   JAX_SMC_MODE_MERGE=0.5  distance below which two starts are one mode
#   JAX_PILOT_WARMUP=100    nuts: NUTS pilot warm-up before the sampling
#   JAX_PILOT_SAMPLES=200   nuts: pilot draws blended into the covariance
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

# One task per node is what lets each node's XLA use all of its cores, and a
# second node halves an smc ladder or a nuts run. Those two therefore take two
# nodes unless the caller insists on one (JAX_MIN_NODES=1).
if [ "$SOLVER" = jax ] && [ "$JAX_SAMPLER" != laplace ]; then
    JAX_MIN_NODES=${JAX_MIN_NODES:-2}
    if [ "$NODES" -lt "$JAX_MIN_NODES" ]; then
        echo "jax $JAX_SAMPLER: raising ${NODES} node(s) to ${JAX_MIN_NODES}" \
            "(JAX_MIN_NODES=1 disables this)"
        NODES=$JAX_MIN_NODES
    fi
fi

# ---------------- sampler budget ----------------
JAX_NUM_SAMPLES=${JAX_NUM_SAMPLES:-800}
JAX_NUM_CHAINS=${JAX_NUM_CHAINS:-16}
JAX_NUM_WARMUP=${JAX_NUM_WARMUP:-300}
JAX_MAX_NUM_DOUBLINGS=${JAX_MAX_NUM_DOUBLINGS:-8}
JAX_DENSE_MASS=${JAX_DENSE_MASS:-1}
JAX_SMC_FIT=${JAX_SMC_FIT:-lbfgs}
JAX_NUM_PARTICLES=${JAX_NUM_PARTICLES:-1024}
JAX_SMC_HMC_STEPS=${JAX_SMC_HMC_STEPS:-8}
JAX_SMC_MAX_STEPS=${JAX_SMC_MAX_STEPS:-20}
JAX_SMC_BATCH_SIZE=${JAX_SMC_BATCH_SIZE:-32}
JAX_N_STARTS=${JAX_N_STARTS:-8}
JAX_START_SCALE=${JAX_START_SCALE:-1.0}
JAX_SMC_MODES=${JAX_SMC_MODES:-4}
JAX_SMC_MODE_MERGE=${JAX_SMC_MODE_MERGE:-0.5}
JAX_PILOT_WARMUP=${JAX_PILOT_WARMUP:-100}
JAX_PILOT_SAMPLES=${JAX_PILOT_SAMPLES:-200}
JAX_PILOT_BLEND=${JAX_PILOT_BLEND:-0.5}
JAX_PRIOR_DOMINATED_SIGMA=${JAX_PRIOR_DOMINATED_SIGMA:-3}

if [ "$SOLVER" = jax ] && [ "$JAX_SAMPLER" = nuts ] \
    && [ "$JAX_NUM_CHAINS" -lt "$NODES" ]; then
    echo "nuts over ${NODES} nodes needs num_chains >= ${NODES}, not" \
        "${JAX_NUM_CHAINS}; raise JAX_NUM_CHAINS" >&2
    exit 2
fi

# The mode is the product only for laplace; for a sampler it just seeds the
# chain or the proposal, so it stops at a looser gradient and fewer steps.
case "$JAX_SAMPLER" in
    laplace) JAX_FIT_ITERATIONS=200; JAX_GRAD_TOL=1e-10 ;;
    *)       JAX_FIT_ITERATIONS=200; JAX_GRAD_TOL=1e-4 ;;
esac

JAX_BLOCK=
if [ "$SOLVER" = jax ]; then
    SOLVER_TAG=jax_${JAX_SAMPLER}
    JAX_BLOCK="optimizer = jax
sampler = ${JAX_SAMPLER}
num_samples = ${JAX_NUM_SAMPLES}
max_iterations = ${JAX_FIT_ITERATIONS}
gradient_tolerance = ${JAX_GRAD_TOL}
prior_dominated_sigma = ${JAX_PRIOR_DOMINATED_SIGMA}"
    case "$JAX_SAMPLER" in
        nuts)
            JAX_BLOCK="${JAX_BLOCK}
num_chains = ${JAX_NUM_CHAINS}
num_warmup = ${JAX_NUM_WARMUP}
max_num_doublings = ${JAX_MAX_NUM_DOUBLINGS}
dense_mass_matrix = ${JAX_DENSE_MASS}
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
num_mcmc_steps = 1
smc_hmc_steps = ${JAX_SMC_HMC_STEPS}
smc_start = laplace
smc_metric = hessian
smc_fit = ${JAX_SMC_FIT}
smc_max_iterations = ${JAX_FIT_ITERATIONS}
n_starts = ${JAX_N_STARTS}
start_scale = ${JAX_START_SCALE}
smc_modes = ${JAX_SMC_MODES}
smc_mode_merge = ${JAX_SMC_MODE_MERGE}
smc_target_ess = 0.2
smc_polish_ess = 0.15
smc_max_delta = 0.5
smc_max_steps = ${JAX_SMC_MAX_STEPS}
smc_step_size = 0.5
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
    [ "$JAX_SAMPLER" = smc ] && MODS="$MODS blackjax.smc.tempered" || MODS="$MODS blackjax"
    [ "$NODES" -gt 1 ] && MODS="$MODS mpi4py"
    for m in $MODS; do
        "$VENV/bin/python" -c "import $m" >/dev/null \
            || { echo "$VENV cannot import $m: install the jax deps" >&2; exit 2; }
    done
fi

# ---------------- launch layout ----------------
# A jax sampler is one task per node, with <ranks-per-node> read as the cores
# of each task: XLA spreads every compiled program over those cores. With more
# than one node the tasks are MPI ranks and the sampler shards over them.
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

if [ "$SOLVER" = jax ]; then
    # One task per node, all of the node's cores in that task. With more than
    # one node the tasks are MPI ranks: SMC shards its particles and NUTS its
    # chains over them, so <nodes> buys real wall time. A rank is never split
    # across nodes, which keeps each JAX process on one node's threads.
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

if [ "$SOLVER" = jax ]; then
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
        smc) echo "smc      : ${JAX_NUM_PARTICLES} particles, ${JAX_SMC_HMC_STEPS} leapfrogs, batch ${JAX_SMC_BATCH_SIZE}, ${JAX_N_STARTS}-start mixture of up to ${JAX_SMC_MODES} modes" ;;
        laplace) echo "draws    : ${JAX_NUM_SAMPLES} from the Laplace Gaussian" ;;
        *) echo "draws    : ${JAX_NUM_SAMPLES} over ${JAX_NUM_CHAINS} chains" ;;
    esac
fi
echo "layout   : $LAYOUT_DESC"
echo "run tag  : $TAG"
echo "script   : $SCRIPT"

SUBMIT_OUT=$(sbatch "$SCRIPT")
echo "$SUBMIT_OUT"
sed -i "2i # $SUBMIT_OUT" "$SCRIPT"
