# RandomMasks — fixed-mask apprentice distillation

Response to Reviewer 2, Major Comment 1: compare the GO/GR masks with randomly
chosen and physically motivated single-group masks. This folder contains the
first step, a single-mask distillation run used to estimate the training budget
per mask.

## What a run does

`train_fixed_mask.jl` distills one MAT apprentice from the dense expert with a
fixed GC or SC group mask. The mask never changes and no regularizer or
proximal step is applied. Training corpus, batch size, learning rate,
validation corpus, validation batch size, and the validation metric
(autoregressive expert-action MSE, every 25 updates) are those of
Package 7 (Fixed IC), Package 8 (Varying IC, Ra=1e4), or the Higher-Ra GO/GR
study (protocols `ra5e4`, `ra1e5`). Initialization and batch order use the seed
plan of the chosen replicate of that study.

Stopping rule: with a target MSE, the run stops after
`ceil(1.5 * U)` updates, where `U` is the first validated update with
MSE <= target (`--extra-fraction` changes the 0.5). Without a target, or if the
target is never reached, the run stops at the Package-7/8 budget
(70,000 / 100,000 updates, `--max-updates` overrides).

## Group numbering

The groups are numbered exactly as in `get_row_groups`:

- GC (32 groups): `index = 1 + phase + 4 (row - 1)`
- SC (96 groups): `index = channel + 3 phase + 12 (row - 1)`

with channel 1 = temperature (including positional encoding), 2 = vertical
velocity, 3 = horizontal velocity, row 1-8 the vertical sensor index, and phase
0-3 selecting the window columns `8 + phase + 4k`. The worker asserts this
layout against `get_row_groups`.

## Example runs (budget estimate)

The two single-group Varying-IC masks with the lowest validation MSE per
grouping, with their frozen Package-8 validation MSE as target:

```bash
julia --project=. Revision/RandomMasks/train_fixed_mask.jl --protocol varying --selected go-gc
julia --project=. Revision/RandomMasks/train_fixed_mask.jl --protocol varying --selected gr-sc
julia --project=. Revision/RandomMasks/plot_loss_curves.jl
```

`go-gc` is GC group 15 (row 4, all channels, target `3.0601e-4`, replicate 1);
`gr-sc` is SC group 23 (row 2, vertical velocity, target `1.7644e-3`,
replicate 2). The Varying runs need the complete Varying distillation corpus
in `Expert_Apprentice_Distillation/worker_results/varying` (server).

Arbitrary masks: `--grouping gc|sc --group INDEX` (repeatable) with optional
`--target-mse`.

## Full single-group scan

All 32 GC and 96 SC single-group masks, Varying IC, replicate 1, exactly
100,000 updates each (no target, no early stopping), 15 parallel workers with
`OPENBLAS_NUM_THREADS=3` and `OMP_NUM_THREADS=1`:

```bash
bash Revision/RandomMasks/launch_tmux.sh --dry-run
bash Revision/RandomMasks/launch_tmux.sh
tmux attach -t rm_scheduler
```

`launch_tmux.sh` starts the tmux session `rm_scheduler`, which runs
`run_queue.sh`. The scheduler starts one tmux session `rmq_<protocol>_<grouping><index>_rXX`
per mask and starts the next mask whenever fewer than 15 `rmq_` sessions
remain. Worker logs and done markers are in `results/queue/logs` and
`results/queue/done`. Relaunching skips masks with a done marker and masks
whose session is still running, so failed or interrupted masks are retried
(an interrupted mask restarts from update 0). Options: `--parallel`,
`--updates`, `--replicate`, `--openblas-threads`, `--groupings`, `--protocol`
(one or several of `fixed varying ra5e4 ra1e5`, default `varying`).

After the training queue has finished (all its workers ended), the same
`rm_scheduler` session automatically runs the closed-loop tests of the
trained masks (see "Closed-loop tests"), so one command trains and tests.
`--test-parallel N` sets the number of test workers (default: `--parallel`),
`--no-test` trains only, and `--test` runs the tests only. Fixed IC has no
closed-loop test and is left out of the test phase. A mask whose training
failed has no model; its test fails quickly without a done marker, and a
relaunch retries both.

### Higher Rayleigh numbers (Ra=5e4, Ra=1e5)

The protocols `ra5e4` and `ra1e5` repeat the scan with the Higher-Ra study
inputs (`Higher_Ra_Study/GO_GR_Study/HigherRaGOStudy.jl`): its run file,
expert, and distillation shards (`Higher_Ra_Study/Distillation_Corpuses/<ra>`),
its batch sizes, learning rate, evaluation interval, and 100,000-update budget,
and its replicate seed plan. Both Rayleigh numbers fit into one queue:

```bash
bash Revision/RandomMasks/launch_tmux.sh --protocol "ra5e4 ra1e5" --dry-run
bash Revision/RandomMasks/launch_tmux.sh --protocol "ra5e4 ra1e5"          # training, then tests
bash Revision/RandomMasks/launch_tmux.sh --test --protocol "ra5e4 ra1e5"   # tests only (already trained)
julia --project=. Revision/RandomMasks/make_mask_loss_maps.jl --protocol ra5e4
julia --project=. Revision/RandomMasks/make_mask_loss_maps.jl --protocol ra1e5
```

The jobs run protocol by protocol (first all 128 `ra5e4` masks, then all
`ra1e5` masks). The worker limit counts all `rmq_` (or `rmt_`) sessions, so two
schedulers of the same mode never exceed `--parallel` together. The tests use
the Higher-Ra terminal-test episodes and seeds (`HR_MASTER_SEED + episode`) and
the baselines in `Higher_Ra_Study/Baselines/<ra>`. The maps outline the
sparsest validation-selected GO/GR candidate of `higher_ra_prod_01`.

### Dense IPPO-style apprentice (Ra=1e4)

`--architecture ippo` replaces the MAT apprentice by the parameter-sharing
dense apprentice of the dense-apprentice (Simple-NNA) study: the Varying-IC
IPPO actor layout `Dense(360,102) - Dense(102,102) - Dense(102,1)` with GELU,
47,432 parameters versus 47,698 for the MAT actor, applied independently to
every agent window. Mask, corpus, seeds (Package-8 replicate 1), batch sizes,
learning rate, 100,000 updates, validation, and tests are identical, so every
single-group mask is compared on the same footing for both architectures. The
dense validation MSE is its plain per-agent prediction error (it has no
autoregressive decoder), exactly as in the dense-apprentice study.

```bash
bash Revision/RandomMasks/launch_tmux.sh --architecture ippo --dry-run
bash Revision/RandomMasks/launch_tmux.sh --architecture ippo                # training, then tests
julia --project=. Revision/RandomMasks/make_mask_loss_maps.jl --architecture ippo
```

Results, done markers, and sessions carry the suffix `_ippo`
(`results/varying_ippo/`, `rmq_varying_ippo_sc007_r01`). The maps outline the
dense-apprentice study's validation-selected masks. With the MAT scan present,
the map script also prints a per-channel MAT-versus-dense comparison on
identical masks and writes `mat_vs_ippo_validation` and `mat_vs_ippo_test`.

Note: training and test queues count only their own `rmq_` or `rmt_`
workers. Running a training queue and a test queue at the same time therefore
uses up to the sum of both `--parallel` values. Two test queues at the same
time (for example the test phase of one launch and a separate `--test`
launch) share their limit.

Plateau check after the scan:

```bash
julia --project=. Revision/RandomMasks/analyze_plateau.jl --window 10000
```

(`--protocol` names the results subdirectory, e.g. `ra5e4` or `varying_ippo`.)

It reports, per mask, the relative drop of the running-best and of the
1,000-update rolling-mean validation MSE over the last 10,000 updates, writes
`results/<protocol>/plateau_rXX.csv`, and prints the maximum, the median, and
the number of masks above 1%.

## Output

`results/<protocol>/<label>/rXX/` contains `results.jld2` (mask, losses,
validation curve, hit/stop update, timings; saved every 1000 updates while
running), `models.jld2` (final and best-validation model), `validation.csv`,
and the plots written by `plot_loss_curves.jl`.

## Closed-loop tests

```bash
bash Revision/RandomMasks/launch_tmux.sh --test --dry-run
bash Revision/RandomMasks/launch_tmux.sh --test
tmux attach -t rm_test_scheduler
```

`test_fixed_mask.jl` tests the best-validation model of one trained mask on
the eight held-out Varying test episodes (2 test bases x 2 mirrors x offsets
0/20, 200 control steps) with the Package-8 terminal-test procedure and
records the full-state Nusselt number `state_Nu` after every step. The model
choice uses validation data only (`--model final` tests the final model
instead). The test needs no distillation corpus. Each episode is stored in
`<label>/rXX/test_best/episodes/`, so an interrupted test resumes; the summary
is `test_best/test_results.jld2`. The tests start automatically after a
training launch; `--test` starts them alone in session `rm_test_scheduler`.
Both start `rmt_...` worker sessions (15 parallel by default, OpenBLAS 3) and
keep logs and done markers in `results/queue_test`.

## Maps and summary

```bash
julia --project=. Revision/RandomMasks/make_mask_loss_maps.jl [--protocol varying|ra5e4|ra1e5] [--architecture mat|ippo]
```

Writes below `results/<protocol>/plots`:

- `mask_loss_map_gc/sc`: best validation MSE of every single-group mask on the
  4 x 8 agent-window grid (SC fields split into T/w/u, groups of the
  validation-selected GO/GR masks of the protocol outlined),
- once tests exist, `mask_test_map_gc/sc`: test mean Nusselt number in percent
  above the dense expert on the same eight episodes (colour range from expert
  to unactuated), and `validation_vs_test`: validation MSE versus test
  deviation per mask,

plus `results/<protocol>/scan_summary_rXX.csv` and a printed test summary
(deviation range, masks within 1/2/5% of the expert, Spearman correlation of
validation MSE and test Nusselt number, test result of each selected GO/GR
group on its own).
