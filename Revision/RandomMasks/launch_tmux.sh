#!/usr/bin/env bash
# Starts the fixed-mask scan: one detached tmux session "rm_scheduler" runs
# run_queue.sh, which keeps up to --parallel worker sessions ("rmq_...") alive
# and starts the next GC/SC mask whenever a worker finishes.
#
#   bash Revision/RandomMasks/launch_tmux.sh            # all 32 GC + 96 SC masks
#   bash Revision/RandomMasks/launch_tmux.sh --dry-run  # print the plan only
#   bash Revision/RandomMasks/launch_tmux.sh --test     # closed-loop tests of the trained masks
#
# Every job trains one single-group mask for exactly --updates updates (no
# target MSE, no early stopping). Relaunching skips jobs with a done marker,
# so failed or interrupted jobs are retried. With --test the scheduler runs in
# session "rm_test_scheduler", starts "rmt_..." sessions with test_fixed_mask.jl
# (eight held-out test episodes per mask, best-validation model), and keeps its
# logs and done markers in results/queue_test.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../.." && pwd)"

protocol="varying"
parallel=15
updates=100000
replicate=1
openblas_threads=3
omp_threads=1
groupings="gc sc"
scheduler_session="rm_scheduler"
dry_run=false
mode="train"

usage() {
    cat <<EOF
Usage: bash Revision/RandomMasks/launch_tmux.sh [options]
  --protocol fixed|varying   default: ${protocol}
  --parallel N               concurrent workers, default: ${parallel}
  --updates N                exact updates per mask, default: ${updates}
  --replicate 1|2|3          Package-7/8 seed replicate, default: ${replicate}
  --openblas-threads N       default: ${openblas_threads}
  --omp-threads N            default: ${omp_threads}
  --groupings "gc sc"        default: "${groupings}"
  --test                     run the closed-loop tests instead of training
  --dry-run                  print the plan without starting anything
EOF
}

while (($# > 0)); do
    case "$1" in
        --protocol) protocol="$2"; shift 2 ;;
        --parallel) parallel="$2"; shift 2 ;;
        --updates) updates="$2"; shift 2 ;;
        --replicate) replicate="$2"; shift 2 ;;
        --openblas-threads) openblas_threads="$2"; shift 2 ;;
        --omp-threads) omp_threads="$2"; shift 2 ;;
        --groupings) groupings="$2"; shift 2 ;;
        --test) mode="test"; shift ;;
        --dry-run) dry_run=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$protocol" == "fixed" || "$protocol" == "varying" ]] || { echo "Invalid protocol $protocol" >&2; exit 2; }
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
job_count=0
for grouping in $groupings; do
    [[ "$grouping" == "gc" ]] && job_count=$((job_count + 32)) || job_count=$((job_count + 96))
done

echo "Fixed-mask scan (${mode})"
echo "  protocol=${protocol} groupings='${groupings}' jobs=${job_count}"
if [[ "$mode" == "train" ]]; then
    echo "  updates=${updates} (exact) replicate=${replicate} parallel=${parallel}"
else
    echo "  closed-loop test: 8 Varying test episodes per mask, best-validation model, replicate=${replicate} parallel=${parallel}"
fi
echo "  OPENBLAS_NUM_THREADS=${openblas_threads} OMP_NUM_THREADS=${omp_threads}"
echo "  logs/done markers: ${state_dir}"
echo "  scheduler session: ${scheduler_session}; worker sessions: ${worker_prefix}_${protocol}_<grouping><index>_r$(printf '%02d' "$replicate")"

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
printf -v scheduler_command 'bash %q %q %q %q %q %q %q %q %q %q %q 2>&1 | tee -a %q' \
    "${script_dir}/run_queue.sh" "$protocol" "$parallel" "$updates" "$replicate" \
    "$openblas_threads" "$omp_threads" "$groupings" "$project_root" "$state_dir" "$mode" "$scheduler_log"
tmux new-session -d -s "$scheduler_session" "$scheduler_command"
echo "Started. Follow with: tmux attach -t ${scheduler_session}   (log: ${scheduler_log})"
