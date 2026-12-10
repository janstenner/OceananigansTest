# MAT stability experiment

This directory runs the paired MAT ablation from revision package 3. The
launcher creates one independent worker for every protocol, replicate, and MAT
configuration: 25 Fixed-IC and 25 Varying-IC workers in a complete launch.

The configurations form a cumulative ablation. Each one switches on one more
modification, in the order in which the paper introduces them:

| Configuration | Paper name | Separate value chain | Self-attention first | LayerNorm | Mean-token feedback |
|---|---|---:|---:|---:|---:|
| `python_like` | Non-modified | false | true | true | false |
| `modified_value_branch` | Modified 1 | true | true | true | false |
| `modified_attention_order` | Modified 2 | true | false | true | false |
| `modified_half` | Modified 3 | true | false | false | false |
| `modified_full` | Modified 4 | true | false | false | true |

`modified_half` and `modified_full` keep their original internal names, so
their result files and the MAT-IPPO comparison and masked-training imports stay
valid. Only `modified_full` (Modified 4) is the fully modified MAT. The two
intermediate configurations were added on 2026-12-10 for Reviewer 2 (Minor
Comment 2); the other 30 results date from 2026-08-17/18.

Dropout remains `0.0` in the underlying run files and is not an experimental
factor.

## Frozen experiment plan

`prepare_runs.jl` runs synchronously before tmux is touched. It atomically
creates `results/run_plan.jld2` and a launch-specific `jobs.tsv`. The immutable
plan contains the five run/IC seed pairs and the complete 4,000-episode
Varying-IC choice sequence for every replicate. Thus all separately running
configuration workers load the same initialization seed and exactly the same
ordered `(base_seed, mirror, offset)` choices.

The plan is checked against the deterministic seed generator, corpus,
replicate set, and episode budgets whenever a launch is prepared. Its stored
configuration list may be a subset of the current configurations, because the
configurations do not enter the seeds or IC traces. A worker refuses to run
without that persisted plan.

Existing complete result files with matching seeds, budgets, and configuration
are omitted from the manifest unless `--overwrite` is supplied. Every existing
complete result is also checked against the current run file and RL
`agent_mat.jl` hashes, including results of configurations that are not being
launched. A mismatch stops the preparation with an error instead of silently
retraining, so new runs are only started when they pair with the existing ones.
The experiment-runner hash is recorded but not compared. All existing results
were trained with RL commit `b48263c`; the RL checkout must be at this commit.

## Files

- `MATStabilityExperiment.jl` contains plan generation, exact-episode training,
  pairing metadata, per-result locking, and atomic JLD2 persistence.
- `prepare_runs.jl` freezes/verifies the plan and writes the worker manifest.
- `run_worker.jl` runs one protocol/replicate/configuration job.
- `launch_tmux.sh` starts up to 50 independent detached workers.
- `collect_results.jl` validates available results, including all paired-design
  invariants, and creates metrics and plots.

## Preflight

Preview the complete launch without writing the plan or starting tmux:

```bash
bash Revision/MAT_Stability/launch_tmux.sh --preview
```

Run all zero-episode construction checks in independent sessions:

```bash
bash Revision/MAT_Stability/launch_tmux.sh --dry-run-workers
```

A single worker can also be run directly after `prepare_runs.jl` has created a
plan:

```bash
julia --startup-file=no --project=. \
  Revision/MAT_Stability/run_worker.jl \
  --protocol fixed --replicate 1 --config python_like --dry-run
```

The collector rechecks that configurations in a replicate have identical
shared initial parameters, policy RNG probes, IC probes, and Varying-IC
sequences. It also checks that all configurations with a separate value chain
(Modified 1-4) start with
byte-identical complete networks and that separate value-chain arrays equal
the main chain initially without sharing storage.

## Server launch

Start all pending workers (all 50 on a fresh result tree):

```bash
bash Revision/MAT_Stability/launch_tmux.sh
```

Start only the workers of one protocol:

```bash
bash Revision/MAT_Stability/launch_tmux.sh --protocol fixed
bash Revision/MAT_Stability/launch_tmux.sh --protocol varying
```

Start only the two intermediate configurations (20 workers) next to the
existing 30 results:

```bash
bash Revision/MAT_Stability/launch_tmux.sh \
  --configs modified_value_branch,modified_attention_order
```

Use `--preview` first: it must list exactly these 20 jobs. If it stops with a
hash mismatch, check out RL commit `b48263c` before launching.

Fixed IC uses exactly 2,000 episodes per configuration; Varying IC uses exactly
4,000. Every tmux session executes only one configuration and closes when that
job finishes. Sessions are detached and survive an SSH disconnect.

Useful commands (the exact log directory is printed by the launcher):

```bash
tmux ls
tmux attach -t mat_fixed_01_python_like
tail -f Revision/MAT_Stability/results/launches/<launch-id>/fixed_01_python_like.log
```

Set `JULIA_BIN=/path/to/julia` if needed. Either set
`MAT_STABILITY_RESULTS_DIR=/path/to/results` or pass `--results-dir PATH` to
relocate the result tree. `--overwrite` schedules matching completed jobs
again.

Each result has its own `<result>.lock` directory, so unrelated configurations
can run concurrently. Remove such a lock only after confirming that no
corresponding process or tmux session is active.

## Results

Production files retain the original collector-compatible layout:

```text
results/
├── run_plan.jld2
├── launches/
│   └── <launch-id>/
│       ├── jobs.tsv
│       └── fixed_01_python_like.log
├── fixed/
│   └── replicate_01/
│       ├── python_like.jld2
│       ├── modified_value_branch.jld2
│       ├── modified_attention_order.jld2
│       ├── modified_half.jld2
│       └── modified_full.jld2
└── varying/
    └── replicate_01/
        ├── python_like.jld2
        ├── modified_value_branch.jld2
        ├── modified_attention_order.jld2
        ├── modified_half.jld2
        └── modified_full.jld2
```

Every configuration is saved atomically immediately after training. Failed
jobs retain their error and partial reward history and are eligible for a
later relaunch. Collect all currently complete results with:

```bash
julia --startup-file=no --project=. \
  Revision/MAT_Stability/collect_results.jl
```

Missing results are normal. The collector writes `metrics.csv`, `summary.jld2`,
and the currently possible plots below `results/collected`. Learning curves use
the MAT--IPPO comparison design: rolling-50 curves for individual runs, a solid
median curve with an interquartile-range ribbon, and a dashed arithmetic-mean
curve. The five individual replicates are drawn above the ribbon with solid
lines so that they remain distinguishable from the dashed mean curves. The
Fixed-IC and Varying-IC panels are combined into one learning-curve figure and
one final-performance figure. Each figure uses a single horizontal legend
centered below both panels. Their typography is sized for full-width use in the
paper.
