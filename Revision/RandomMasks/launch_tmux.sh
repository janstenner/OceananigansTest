#!/usr/bin/env bash
# Starts the fixed-mask scan: one detached tmux session "rm_scheduler" runs
# run_queue.sh, which keeps up to --parallel worker sessions ("rmq_...") alive
# and starts the next GC/SC mask whenever a worker finishes.
#
#   bash Revision/RandomMasks/launch_tmux.sh                              # Varying Ra=1e4, 32 GC + 96 SC masks
#   bash Revision/RandomMasks/launch_tmux.sh --protocol "ra5e4 ra1e5"     # both Higher-Ra settings in one queue
#   bash Revision/RandomMasks/launch_tmux.sh --dry-run                    # print the plan only
#   bash Revision/RandomMasks/launch_tmux.sh --test                       # closed-loop tests of the trained masks
#   bash Revision/RandomMasks/launch_tmux.sh --architecture ippo          # dense IPPO-style apprentice, Ra=1e4
#
# Every job trains one single-group mask for exactly --updates updates (no
# target MSE, no early stopping). Relaunching skips jobs with a done marker,
# so failed or interrupted jobs are retried. With several protocols the jobs
# are queued one protocol after the other. With --test the scheduler runs in
# session "rm_test_scheduler", starts "rmt_..." sessions with test_fixed_mask.jl
# (eight held-out test episodes per mask, best-validation model), and keeps its
# logs and done markers in results/queue_test.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../.." && pwd)"

protocols="varying"
parallel=15
updates=100000
replicate=1
openblas_threads=3
omp_threads=1
groupings="gc sc"
scheduler_session="rm_scheduler"
dry_run=false
mode="train"
architecture="mat"

usage() {
    cat <<USAGE
Usage: bash Revision/RandomMasks/launch_tmux.sh [options]
  --protocol "P ..."         fixed|varying|ra5e4|ra1e5, several separated by spaces, default: ${protocols}
  --parallel N               concurrent workers, default: ${parallel}
  --updates N                exact updates per mask, default: ${updates}
  --replicate 1|2|3          seed replicate of the regularized study, default: ${replicate}
  --openblas-threads N       default: ${openblas_threads}
  --omp-threads N            default: ${omp_threads}
  --groupings "gc sc"        default: "${groupings}"
  --architecture mat|ippo    apprentice: MAT or parameter-matched dense IPPO-style network, default: ${architecture}
  --test                    run the closed-loop tests instead of training
  --dry-run                  print the plan without starting anything
USAGE
}

while (($# > 0)); do
    case "$1" in
        --protocol|--protocols) protocols="$2"; shift 2 ;;
        --parallel) parallel="$2"; shift 2 ;;
        --updates) updates="$2"; shift 2 ;;
        --replicate) replicate="$2"; shift 2 ;;
        --openblas-threads) openblas_threads="$2"; shift 2 ;;
        --omp-threads) omp_threads="$2"; shift 2 ;;
        --groupings) groupings="$2"; shift 2 ;;
        --architecture) architecture="$2"; shift 2 ;;
        --test) mode="test"; shift ;;
        --dry-run) dry_run=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "${protocols// /}" ]] || { echo "No protocol given." >&2; exit 2; }
case "$architecture" in
    mat) architecture_suffix="" ;;
    ippo) architecture_suffix="_ippo" ;;
    *) echo "Invalid architecture $architecture (mat or ippo)." >&2; exit 2 ;;
esac
for protocol in $protocols; do
    case "$protocol" in
        fixed|varying|ra5e4|ra1e5) ;;
        *) echo "Invalid protocol $protocol" >&2; exit 2 ;;
    esac
    if [[ "$mode" == "test" && "$protocol" == "fixed" ]]; then
        echo "Closed-loop tests exist for varying, ra5e4, and ra1e5 only." >&2; exit 2
    fi
done
for value in "$parallel" "$updates" "$replicate" "$openblas_threads" "$omp_threads"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got '$value'." >&2; exit 2; }
done
for grouping in $groupings; do
    [[ "$grouping" == "gc" || "$grouping" == "sc" ]] || { echo "Invalid grouping $grouping" >&2; exit 2; }
done

state_dir="${script_dir}/results/queue"
worker_prefix="rmq"
if [[ "$mode" == "test" ]]; then
    state_dir="${script_dir}/results/queue_test"
    scheduler_session="rm_test_scheduler"
    worker_prefix="rmt"
fi
masks_per_protocol=0
for grouping in $groupings; do
    [[ "$grouping" == "gc" ]] && masks_per_protocol=$((masks_per_protocol + 32)) || masks_per_protocol=$((masks_per_protocol + 96))
done
protocol_count=$(wc -w <<< "$protocols")
job_count=$((masks_per_protocol * protocol_count))

echo "Fixed-mask scan (${mode})"
echo "  protocols='${protocols}' architecture=${architecture} groupings='${groupings}' jobs=${job_count} (${masks_per_protocol} per protocol)"
if [[ "$mode" == "train" ]]; then
    echo "  updates=${updates} (exact) replicate=${replicate} parallel=${parallel}"
else
    echo "  closed-loop test: 8 test episodes per mask, best-validation model, replicate=${replicate} parallel=${parallel}"
fi
echo "  OPENBLAS_NUM_THREADS=${openblas_threads} OMP_NUM_THREADS=${omp_threads}"
echo "  logs/done markers: ${state_dir}"
echo "  scheduler session: ${scheduler_session}; worker sessions: ${worker_prefix}_<protocol>${architecture_suffix}_<grouping><index>_r$(printf '%02d' "$replicate")"
existing=0
for protocol in $protocols; do
    count=$(find "${state_dir}/done" -name "${protocol}${architecture_suffix}_[gs]c[0-9]*_r$(printf '%02d' "$replicate").done" 2>/dev/null | wc -l)
    existing=$((existing + count))
done
echo "  already complete (skipped): ${existing}"

if [[ "$dry_run" == true ]]; then
    echo "Dry run: nothing started."
    exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed." >&2; exit 1; }
if tmux has-session -t "=${scheduler_session}" 2>/dev/null; then
    echo "Scheduler session ${scheduler_session} is already running." >&2
    exit 1
fi

mkdir -p "${state_dir}/logs"
scheduler_log="${state_dir}/logs/scheduler_$(date '+%Y%m%dT%H%M%S').log"
printf -v scheduler_command 'bash %q %q %q %q %q %q %q %q %q %q %q %q 2>&1 | tee -a %q' \
    "${script_dir}/run_queue.sh" "$protocols" "$parallel" "$updates" "$replicate" \
    "$openblas_threads" "$omp_threads" "$groupings" "$project_root" "$state_dir" "$mode" "$architecture" "$scheduler_log"
tmux new-session -d -s "$scheduler_session" "$scheduler_command"
echo "Started. Follow with: tmux attach -t ${scheduler_session}   (log: ${scheduler_log})"
