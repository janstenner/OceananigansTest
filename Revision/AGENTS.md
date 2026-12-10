# AGENTS.md

## Purpose

This file documents the revision-specific implementation under `Revision/`.
The revision code supports the new experiments for the resubmission of the
Sparse Sensing paper.

## Directory Structure

- `Implementation_Plan.md`: Ordered implementation and experiment checklist for
  the paper revision.
- `package4.md`: Detailed agreed design for the dynamic, paired MAT-versus-IPPO
  experiment, Paket-3 import, validation, and result collection.
- `package6.md`: Detailed agreed workflow for the minimal GO sensitivity study
  on RBC teacher-rollout data.
- `package7_8.md`: Shared detailed workflow for the Fixed-IC and Varying-IC
  apprentice Pareto selection, threshold expansion, closed-loop validation,
  and final evaluation packages.
- `package10.md`: Frozen controller, channel-scale, white-noise, pairing,
  worker-ownership, persistence, and launch protocol for the Package-10 sensor-
  noise study.
- `Main Figure/make_assets.jl`: Explicit SVG-only asset builder for the paper's
  dense-to-sparse multi-agent schematic. Reads the saved two-plume checkpoint
  and a pinned, frozen Package-8 Varying-IC GO-GC mask, verifies all twelve
  local/global mask mappings, and exports temperature-only sensor views. Each
  point represents a complete T/w/u location under GC. Iteration 2 uses fixed
  purple colors for dense agents and magenta for sparse agents, ten selections
  of 1-12 windows in full-frame and bracket-only styles, actuator/controller
  fragments, and a filterable HTML gallery. Nonoverlapping windows may share
  a bracket lane; periodic fragments retain agent identity. Physical-state
  displays omit positional encoding. SHA-256 provenance and the README record
  sources and regeneration; iteration-1 assets remain under `iterations/01/`.
- `Main Figure/make_robot_export.jl`: Selected 12-agent bracket-only stacked
  SVG export, dense above sparse. Reuses the validated temperature/mask and
  bracket layers; embeds the supplied `robot.svg` as 24 recolored inline
  vector icons below the actuators. Omits panel headings, footers, bottom
  numbers and agent boxes, while retaining the upper bracket labels. Writes
  the composition and source/robot provenance under `Main Figure/exports/`.
- `Main Figure/make_bottom_temperature_plots.jl`: One deterministic evaluation
  of the Varying Dense Expert and selected GO-GC Apprentice at the illustrated
  two-plume state; exports separate `bottom_T` curves without a rollout.
- `Main Figure/make_setup_figures.jl`: Manuscript Figure 2 and Figure 3(b).
  Replays the deterministic 200-step Fixed-IC expert test episode from
  `RBmodel300.jld2` (checked against `Baselines/results/fixed/expert.jld2`) and
  exports ready-to-include SVG/PDF panels under `Main Figure/exports/setup/`:
  the uncontrolled and controlled temperature fields with the original
  `RBC_analyse/sensor_plot.jl` colors, the last-step actions with the resulting
  `bottom_T` profile, and the 47-column temperature-plus-positional-encoding
  window of agent 6. Panels target about 7.5 pt text at their LaTeX widths.
- `Run_Files/FixedIC_MAT.jl` and `Run_Files/FixedIC_IPPO.jl`: Standalone
  fixed-initial-condition entry points.
- `Run_Files/VaryingIC_MAT.jl` and `Run_Files/VaryingIC_IPPO.jl`: Standalone
  varying-initial-condition entry points backed by the corpus.
- `Run_Files/README.md`: Public run-file configuration and orchestration notes.
- `Baselines/`: Four compact, parallel terminal-test reference runs for the
  Fixed/Varying MAT experts and zero-action controllers. Each protocol uses
  the same 200-step test cases as the revision studies and stores one atomic
  JLD2 file per controller with rewards, full-state `state_Nu`, actions,
  aggregate scores, and expert/test-data provenance.
- `MAT_Stability/`: Paired package-3 MAT workers, detached tmux launcher,
  atomic JLD2 results, and strict result collector.
- `MAT_Stability/README.md`: Server launch, restart, result, and collection
  instructions for package 3.
- `MAT_IPPO_Comparison/`: Dynamic seed/IC planning, Package-3 import, paired
  MAT/IPPO workers, persistent tmux launch, deterministic validation, and
  incremental collection for package 4. Its collector additionally produces
  paper-ready combined Fixed/Varying learning, validation, and paired final-100
  figures with shared horizontal legends below the panels.
- `MAT_IPPO_Comparison/README.md`: Server workflow, restart, import,
  validation, storage, and collection instructions for package 4.
- `MAT_expert_training/`: Validation-ranked all-ten MAT continuation for
  Fixed and Varying IC, protocol-wide episode-boundary stop coordination,
  atomic resume/final and protocol-wide full plus compact agent-only
  best-so-far checkpoints, explicit best-so-far manual cutoff, persistent
  21-session tmux launch,
  selected-candidate-only test-set sensor-reward and full-state global-Nusselt
  evaluation, direct Package-4/threshold-candidate evaluation, and hybrid
  compact publication of the unchanged Fixed rank-1 agent plus the Varying
  threshold winner into the tracked Expert-Apprentice Distillation
  checkpoints.
- `MAT_expert_training/README.md` and `PLAN.md`: Launch, monitoring, Fixed
  deterministic `-sum(state_Nu) > -555.0` and Varying rolling-100 reward
  `> -610.0` rules, exact
  selected source candidates, resume semantics, and test-result layout.
- `MAT_expert_training/results/results_notes.md`: Final Fixed/Varying expert
  selection, threshold crossing, deterministic test metrics, and published
  checkpoint identities.
- `VaryingIC_Corpus/VaryingICCorpus.jl`: Persistent generation, visualization,
  and sampling of independently seeded Rayleigh--Bénard basis snapshots for
  varying-initial-condition experiments.
- `VaryingIC_Corpus/varying_ic_corpus.jld2`: Generated corpus data.
  This file is created only by explicit generation or save calls.
- `VaryingIC_Corpus/plots/`: Generated split overview images.
- `Expert_Apprentice_Distillation/Expert_Apprentice.jl`: Shared revision copy
  of the MAT expert-apprentice implementation used as the Package-6/7/8
  training starting point. Future Fixed and Varying apprentice regressions use
  learning rate `2e-4`; their default regularized budgets are 35,000 and 50,000
  updates respectively. Proximal pruning restores groups from the current step
  with the training RNG and keeps at least one active group by default.
- `Expert_Apprentice_Distillation/DistillationCorpus.jl`: Directly includable
  Fixed-/Varying-IC teacher-rollout shard generation, atomic persistence,
  expert discovery, in-memory split merge, and lossless global-to-local MAT
  observation reconstruction.
- `Expert_Apprentice_Distillation/run_corpus_worker.jl` and
  `launch_tmux.sh`: One-shard worker and persistent parallel launcher for the
  shared distillation corpus.
- `Expert_Apprentice_Distillation/README.md`: Corpus layout, expert resolution,
  worker counts, launch, restart, and storage notes.
- `GO_Sensitivity/run_fixed_pilot.jl`: Plain-Julia local Package-6 Fixed-IC GO
  pilot with strict corpus/expert provenance checks and a scoped Pareto
  archive. It requires neither Bash nor tmux.
- `GO_Sensitivity/run_strength_calibration_pilot.jl`: Plain-Julia Package-6
  one-seed calibration orchestrator across all 22 frozen Fixed/Varying and
  grouped/separate strength cases. Every strength runs in a fresh Julia
  process; Fixed uses 35,000 updates, Varying 50,000, and all runs use
  regression learning rate `2e-4`. Run identities include phase, learning
  rate, and budget.
- `GO_Sensitivity/launch_tmux.sh`: Server launcher that submits the same 22
  cases concurrently as one self-closing tmux session per strength, with
  independent logs, resumable workers, and systemd inhibition by default.
- `GO_Sensitivity/Package6Study.jl` and `Package6Analysis.jl`: Frozen SC-only
  Package-6 production grid, deterministic paired seed plan, short job paths,
  atomic status helpers, and pure stability/selection metrics.
- `GO_Sensitivity/run_study_worker.jl`: One resumable native-SC GO or GR
  production run with strict expert/corpus provenance, configuration
  fingerprint, initial apprentice hash, evaluation shards, and explicit
  running/complete/failed status.
- `GO_Sensitivity/launch_study_tmux.sh`: Production launcher for 36 training
  sessions plus two concurrent analysis/wait sessions. It writes per-launch
  logs and machine-readable manifests and supports protocol restriction,
  preview, analysis-only restarts, and result-root override.
- `GO_Sensitivity/analyze_study_worker.jl`, `run_study_test_worker.jl`, and
  `run_study_test_episode_worker.jl`: Per-protocol completion audit, full offline
  stability analysis, compact/static and interactive plots, immutable
  validation-only GO candidate freeze, selection-inert terminal test rollouts,
  optional process-isolated per-episode parallel execution, resumable episode
  caches/statuses, CSV/JLD2 metrics, and English report generation.
- `GO_Sensitivity/test_package6_*.jl`: Synthetic manifest, pairing, metric,
  wait-state, timeout, candidate-freeze, persistence, and plot smoke tests for
  the production pipeline.
- `GO_Sensitivity/inspect_strength_calibration_pilot.jl`: PlotlyJS inspector
  that accepts only complete homogeneous long-budget blocks and exports
  four strength-colored, point-only active-group versus
  autoregressive-validation-MSE plots and highlights each combination's pooled
  nondominated checkpoints. Its default mode then launches the closed-loop
  calibration-test workers; `closed_loop_test=false` keeps inspection strictly
  on validation data.
- `GO_Sensitivity/inspect_strength_calibration_test_worker.jl`: Internal fresh-
  process worker that evaluates every retained per-strength calibration Pareto
  candidate plus the MAT expert for one protocol/grouping combination. Fixed
  uses its one shared episode; Varying uses all eight predeclared test episodes.
  Relocated results fall back from an unavailable recorded server expert path
  to the protocol-specific local expert only after enforcing the recorded
  SHA-256 expert identity.
  Episode caches, reward-curve plots, return box plots, CSV, and aggregate JLD2
  results are explicitly marked as calibration test diagnostics that must not
  drive scientific candidate selection.
- `GO_Sensitivity/inspect_fixed_pilot.jl`: Lightweight result inspector that
  prints the native GO trajectory and archived Pareto points and exports CSV
  summaries plus a PlotlyJS active-groups/validation-MSE plot. Its default
  mode additionally performs or loads a cached deterministic 200-step
  Fixed-IC closed-loop expert/native-apprentice comparison, including reward,
  full-state global Nusselt number, and action histories. Model-free inspection
  remains available through `closed_loop=false`.
- `GO_Sensitivity/README.md`: Windows-local pilot invocation, fixed pilot
  configuration, restart behavior, result inspection, and result layout.
- `GO_Sensitivity/make_paper_figures.jl`: Paper-output typography uses enlarged
  axis, tick, panel-title, figure-title, and legend fonts with matching margins
  for full-width manuscript inclusion. Transparent or visually lightened
  evaluation clouds use separate opaque markers in the figure legends.
  Both GO evaluation-cloud variants use the same deterministic 16-bin log-MSE
  thinning as the other paper Pareto plots, separately by strength, replicate,
  and active-group count. The main cloud keeps the existing MSE <= 1 display
  cutoff. Both variants report original/displayed counts and export SVG/PDF.
- `Package7/make_paper_figures.jl`: Fixed-IC sparsity-study paper figures use
  the same enlarged typography. Its supplementary Pareto cloud is
  deterministically thinned in replicate-, threshold-, active-group-, and
  log-MSE-aware display bins, while Pareto construction and candidate selection
  continue to use the complete evaluation set. Threshold markers remain
  transparent in the panels but are fully opaque in the legend. Cloud markers
  are size 5 with 16 log-MSE bins, fronts are blue with width 3 and filled
  size-7 circles, and selected candidates are magenta size-14 stars with white
  outlines, matching GO Sensitivity. Package 8 and Simple-NNA use this style.
- `Package8/make_paper_figures.jl`: Varying-IC sparsity-study paper figures
  mirror the Package-7 typography, dimensions, margins, and legends. Its
  supplementary Pareto cloud uses the same deterministic display-only thinning,
  while the full evaluation set remains authoritative for fronts and selection;
  its threshold markers likewise use opaque legend-only representatives.
  It also writes the main-text 2x2 Varying-IC SC comparison
  `figure_2_varying_sc_pareto` (GO/GR above Group Lasso/GrOWL), whose cloud
  pools all mask thresholds into one light-blue "Candidates" series. Kaleido
  appends an empty second PDF page; copy only page 1 into the manuscript.
- `Simple_NNA_Study/`: Package-8-derived Varying-IC study for a shared dense
  IPPO-style apprentice. It retains only GO/GR under GC/SC, uses the unchanged
  Package-8 seeds, strengths, budgets, split isolation, mask thresholds, Pareto
  protocol, and terminal tests, but uses the stricter validation-quality
  threshold `0.02` plus a diagnostic Pareto test sweep only for `gr-sc`;
  it is launched in four configuration-specific calls sharing one experiment ID.
  Its paper generator also renders four native-mask channel-pruning panels for
  active local-window groups, with temperature, vertical velocity, and
  horizontal velocity shown in mask-figure colors across all strength/replicate
  runs, plus channel-wise medians, IQRs, and arithmetic means. A separate titled
  GR-SC channel-pruning artifact omits the arithmetic mean.
- `Noise_Study/NoiseStudy.jl` and `prepare_manifest.jl`: Package-10 constants,
  paired noise seeds, validation-only sparse-SC and Package-6 `C_match`
  resolution, exact protocol-specific physical-channel scales, frozen
  manifests, and restart-safe result paths.
- `Noise_Study/run_worker.jl` and `launch_tmux.sh`: One worker per protocol,
  controller, and noise level; clean baseline import; sequential complete-grid
  noisy rollouts; atomic per-episode persistence; and a filtered persistent
  60-session tmux launcher without an analysis worker.
- `Noise_Study/make_paper_figures.jl`: Standalone Package-10 paper-output builder
  that independently resolves the newest Fixed/Varying experiment IDs, warns
  but continues across mixed IDs, preserves incomplete cells as `NA`, and
  writes mean test-set `state_Nu` tables, one two-panel Fixed/Varying SVG/PDF
  noise-response figure with a shared legend, a combined supplementary Fixed/Varying `C_match`
  sensor-mask figure, and JLD2/provenance artifacts. Plot curves use the three
  MAT-stability main colors for expert, sparse apprentice, and `C_match`, and
  their horizontal positions are proportional to the physical `alpha` values.
  The mask figure reuses the Package-7/8 stripe geometry, typography, channel
  colors, and temperature/vertical-velocity/horizontal-velocity labels.
- `Noise_Study/results/results_notes.md`: Completed Package-10 protocol,
  channel-scale calculation, quantitative sensor-noise results, and bounded
  robustness--sparsity/Pareto interpretation.
- `Noise_Study/README.md`: Package-10 protocol, server commands, restart
  behavior, output layout, and validation commands.
- `Higher_Ra_Study/analyze_runs.jl`: Selects the best available Ra=5e4 and
  Ra=1e5 MAT checkpoints by rolling-100 episode reward, publishes compact
  agent-only experts by validating and copying existing matching publications
  when available, renders MAT-IPPO-style learning curves, and evaluates both
  experts on their protocol-specific test sets.
- `Higher_Ra_Study/compute_unactuated_baselines.jl`: Process-isolated Ra=5e4
  and Ra=1e5 zero-action evaluation on the same eight 200-step test cases as
  the expert baselines, with atomic local results, aggregate reward/`state_Nu`
  metrics, strict run-file/test-corpus provenance, and restart-safe reuse.
- `Higher_Ra_Study/HigherRaDistillationCorpus.jl`,
  `prepare_corpus_workers.jl`, `run_corpus_worker.jl`, and
  `execute_corpus_worker.jl`: Separate Ra=5e4/Ra=1e5 Varying-IC expert-rollout
  corpus plans, strict expert/run-file/state-corpus provenance, compact
  Package-8-compatible shards, and restart-safe single-shard execution.
- `Higher_Ra_Study/launch_tmux_ra5e4.sh` and
  `launch_tmux_ra1e5.sh`: Separate public launchers backed by shared tmux slot
  mechanics. Per Rayleigh number they launch 40 train, 2 validation, or 4 test
  shards and keep every result below `Higher_Ra_Study/Distillation_Corpuses`.
- `Higher_Ra_Study/GO_GR_Study/`: Package-8-style Higher-Ra GO/GR production
  study limited to GC/SC. Each Rayleigh number has four configurations, five
  frozen strengths, three paired replicates, 100,000 updates, and independent
  tmux launchers for 60 training plus four analysis workers. Each analyzer
  freezes and tests up to three unique sparsest Pareto candidates under
  validation-MSE thresholds `0.03/0.015/0.0075`. Its paper generator writes
  separate four-panel Pareto/mask figures and candidate tables per Rayleigh
  number; mask display selection uses the sparsest tested candidate no more
  than 5% above the expert mean test-set `state_Nu`. Tables remain unfiltered
  and report signed percent deviation from the matching Rayleigh-specific
  expert for every tested candidate and the unactuated baseline. Paper plots
  use enlarged typography and temperature/vertical-velocity/horizontal-
  velocity legend names. Their evaluation clouds are thinned only for display
  in replicate-, threshold-, active-group-, and log-MSE-aware bins; scientific
  fronts and selections retain every evaluation. Pareto evaluation markers
  match Package 7/8 with opacity `0.32` and the same blue/orange threshold
  palette, but use separate opaque legend-only markers. Their legend entries
  use the compact `τ=<value>` form without a `mask` prefix. All quality-threshold
  candidates use magenta size-14 stars with white outlines, matching GO
  Sensitivity. Quality lines/text retain their red gradient. Clouds use size 5
  and 16 log-MSE bins; fronts are blue with width 3 and filled size-7 circles.
- `RandomMasks/`: Second-review (Reviewer 2, Major Comment 1) fixed-mask
  baseline. `train_fixed_mask.jl` distills one MAT apprentice with a fixed
  GC/SC group mask, no regularizer, and the Package-7/8 corpus, batch sizes,
  learning rate, seeds, and autoregressive validation MSE every 25 updates.
  With a target MSE it stops at `ceil(1.5 U)` updates after the first hit `U`,
  otherwise at the Package-7/8 budget. `--selected CONFIG` rebuilds a frozen
  Package-7/8 mask (target = its validation MSE, seeds = its replicate);
  `--grouping gc|sc --group INDEX` takes any mask. `RandomMasks.jl` holds the
  environment-free group numbering (GC `1+phase+4(row-1)`, SC
  `channel+3phase+12(row-1)`), asserted against `get_row_groups`.
  `plot_loss_curves.jl` writes per-run and overview loss plots plus a timing
  table. Created 2026-12-05.
  Full scan: `launch_tmux.sh` starts session `rm_scheduler` running
  `run_queue.sh`, which keeps 15 worker sessions `rmq_<protocol>_<grouping><index>_rXX`
  alive (OpenBLAS 3, OMP 1) for all 32 GC + 96 SC masks, Varying IC,
  replicate 1, exactly 100,000 updates without target. Done markers in
  `results/queue/done` make relaunches skip complete masks. Workers stop the
  Kaleido Chromium that `using PlotlyJS` starts. `analyze_plateau.jl` reports
  the relative running-best and smoothed validation-MSE drop over the last
  10,000 updates. The two `--selected` budget runs (2026-12-05) were stopped
  early because they ran without thread limits.
  `make_mask_loss_maps.jl` draws the best validation MSE of every mask as an
  agent-window map (4 segment columns, offsets -2..+1, x 8 rows; SC fields
  split into T/w/u; Package-8 GO/GR masks outlined) and writes
  `scan_summary_rXX.csv`. The Varying replicate-1 scan finished on 2026-12-06
  (128/128, ~55 min per mask with 15 parallel). The masks have not reached a
  plateau (median running-best drop 6.3% over the last 10k updates), but the
  ranking is stable: Spearman 0.996 between best MSE at 50k and 100k.
  Closed-loop tests: `test_fixed_mask.jl` runs the best-validation model of one
  mask on the eight Varying test episodes with the Package-8 terminal-test
  procedure (no corpus load, per-episode resume files in `test_best/`).
  `launch_tmux.sh --test` schedules all masks in session `rm_test_scheduler`
  (`rmt_` workers, `results/queue_test`). `make_mask_loss_maps.jl` then also
  draws test maps (percent above the expert, colour range expert-unactuated),
  `validation_vs_test`, and prints the test summary.
  Ra=1e4 test results (2026-12-06, best-validation models): all 32 GC masks
  within 0.32% of the expert, SC 62/96 within 1% and 69/96 within 5%. The
  failures are T masks (only 6/32 within 1%; row 1 at the actuated wall
  +36..44%, mid-height +10..24%), w at row 1 (no information, +40.4%), and u
  at row 5 (+8..19%). No mask with validation MSE below 3.5e-3 deviates more
  than 0.35%; 23 masks below the Package-8 threshold 0.03 are >5% worse.
  Higher-Ra protocols (2026-12-06): `ra5e4` and `ra1e5` reuse the
  Higher-Ra GO/GR study inputs via `HigherRaGOStudy.jl` (run file, expert,
  shards, settings, replicate seeds, `HR_MASTER_SEED` test seeds, baselines).
  `launch_tmux.sh --protocol "ra5e4 ra1e5"` queues both settings in one
  scheduler; the worker limit counts all `rmq_`/`rmt_` sessions.
  `reference_groups` reads the frozen selections (Package 8, or the sparsest
  `higher_ra_prod_01` candidate per configuration) for the map outlines.
  Higher-Ra validation scans (finished 2026-12-07): all GC groups <= 0.015;
  SC-T is useless except row 1 (4/32 <= 0.03); u at row 2 is the best SC group
  at every Ra (6.7e-3 / 5.9e-3). Many single u groups beat the validation MSE
  of the 2-group GO/GR SC selections (1.1-1.5e-2); closed-loop tests decide.
  Dense apprentice (2026-12-08): `--architecture ippo` (train, test, launcher,
  maps) uses the Simple-NNA dense apprentice (`simple_nna`, 47,432 parameters)
  with identical masks, corpus, seeds, and budget. Results and tags carry the
  suffix `_ippo` (`results/varying_ippo`); maps outline the Simple-NNA study
  selections (`260908_164659`) and compare MAT and dense per mask
  (`mat_vs_ippo_validation/test`).
  Since 2026-12-08 a training launch runs the test queue automatically in
  the same `rm_scheduler` session once all training workers have ended
  (`--test-parallel`, `--no-test`; Fixed IC is left out of the test phase).
- `Higher_Ra_Study/Higher_Ra_Study.md`: Implemented expert extraction, local
  distillation corpora, unactuated baselines, and GO/GR production workflow.

## Revision Run Files

The four package-2 entry points initialize their environment, policy, and hook
when included. They never start training automatically; callers invoke
`train(...)` explicitly.

The run seed is read from `REVISION_RUN_SEED` when set; otherwise manual runs
draw a random seed from `0:99_999`, matching the source scripts. Output goes to
a run-specific directory under `Run_Files/outputs` unless
`REVISION_RUN_DIRECTORY` is set before inclusion.
The retained JLD2 `save` and `load` functions persist the agent and hook in the
same style as the source run files. Higher-level experiment files own extended
checkpoint schedules, training-curve export, runtime measurement, and metadata
aggregation.

Both IPPO entry points use one shared actor/critic pair across all actuator
columns. This is parameter-sharing IPPO, not one independently parameterized
policy per actuator.

The Varying-IC entry points include `VaryingICCorpus.jl` directly and must use
`sample_initial_condition` in `generate_random_init`. The hook-compatible
zero-argument call samples from the mutable `initial_condition_split`, which
defaults to `:train`. Higher-level experiment files may change that global or
pass an explicit split, RNG, basis seed, mirror choice, and offset.
`generate_random_init` returns
`(result, split, base_seed, mirror, offset)`; the hook adapter consumes only
`result`.
Run files must never generate or mutate corpus entries.

## MAT Stability Experiment

`MAT_Stability/prepare_runs.jl` freezes five deterministic run/IC seed pairs and
the complete Varying-IC selection sequence in `results/run_plan.jld2` before
launch. `MAT_Stability/run_worker.jl` owns one
protocol/replicate/configuration. The five configuration workers in a
replicate load the same policy seed and explicit IC sequence from that plan.
The fixed and varying budgets are exactly 2,000 and 4,000 completed episodes
per configuration, respectively.

The package must preserve the paired-design checks: every worker records the
initial hashes/probes and the collector verifies that common parameter arrays,
policy RNG probes, and IC probes are equal across all five configurations;
the complete initial networks of all value-branch configurations (Modified 1-4) are
byte-identical; Varying-IC selection traces are equal within a replicate.
Separate value-chain parameters must match the main chain initially without
sharing mutable arrays.

Each completed configuration is written atomically to a descriptive JLD2 path.
Per-result lock directories prevent duplicate workers, and matching complete
files are omitted from later manifests. Failed configurations retain their
error and partial histories. Production launch uses up to 25 detached tmux sessions
per selected protocol so workers survive SSH disconnects.

`MAT_Stability/launch_tmux.sh` must support selecting all workers, only Fixed
IC, or only Varying IC. `MAT_Stability/collect_results.jl` collects whichever
complete, valid files are present; missing protocols, replicates, and
configurations are normal. Present failed or invalid files are reported and
ignored, while pairing mismatches among collected files remain errors.
Its learning-curve plots follow the MAT--IPPO comparison design with
individual rolling-50 runs, the median and IQR, and a dashed arithmetic mean.
Individual replicate curves are drawn above the IQR ribbon. All individual
runs are solid, and only arithmetic-mean curves are dashed. Learning-curve and
final-performance outputs each combine Fixed IC and Varying IC into a two-panel
figure with one shared horizontal legend below both panels and paper-readable
typography.
Generated result trees are ignored by Git.

Since 2026-12-10 (Reviewer 2, Minor Comment 2) the ablation is cumulative with
five configurations: `python_like` (Non-modified), `modified_value_branch`
(Modified 1: separate value chain), `modified_attention_order` (Modified 2:
+ cross-attention first), `modified_half` (Modified 3: + LayerNorm off), and
`modified_full` (Modified 4: + mean tokens, the fully modified MAT). Paper
plots and artifacts use these names; `CONFIG_DISPLAY_NAMES` in
`MATStabilityExperiment.jl` holds them. `modified_half`/`modified_full` keep
their internal names so existing results and the MAT-IPPO/MaskedTraining
imports stay valid. The frozen plan may list a subset of the configurations.
Existing complete results are compared only by run-file and RL `agent_mat.jl`
hashes; a mismatch stops job preparation (no silent retraining). All 30
original results use RL `b48263c`. `launch_tmux.sh --configs
modified_value_branch,modified_attention_order` starts only the 20 new runs.

## Varying-IC Corpus Design

The corpus implementation is a directly included Julia file rather than a
module.
It is intended to be included by later revision runners:

```julia
include("Revision/VaryingIC_Corpus/VaryingICCorpus.jl")
```

Including the file defines its constants and functions directly in the
including namespace.
It loads `varying_ic_corpus.jld2` into the global mutable
`CORPUS` dictionary when the file exists, or initializes empty `:train`,
`:validation`, and `:test` dictionaries otherwise.
Including the file must never start a simulation or generate new data.

The default corpus targets are:

- 20 independently seeded training basis snapshots.
- 1 independently seeded validation basis snapshot.
- 2 independently seeded test basis snapshots.

`generate_default_corpus!` fills only missing entries and preserves existing
snapshots.
Snapshots are keyed by their generation seed within each split.
A seed must not be reused across splits.
`delete_basis_snapshot!` removes an unwanted entry, after which
`generate_default_corpus!` can refill the split with a newly drawn seed.

Corpus data and metadata must be persisted with JLD2.
Overview plots are image artifacts and are written as PNG files.

## Simulation Compatibility

The generator follows the configuration actually used by
`randomIC/randomIC_MAT.jl`:

- `Nx = 96`, `Nz = 64`
- `Lx = 2π`, `Lz = 2`
- periodic horizontal and bounded vertical topology
- `Ra = 1e4`, `Pr = 0.7`
- `UpwindBiasedFifthOrder` advection
- `RungeKutta3` time stepping
- scalar diffusivity with `ν = sqrt(Pr / Ra)` and
  `κ = 1 / sqrt(Pr * Ra)`
- uniform-grid inner time step `0.03`
- spin-up time `300`
- no-slip velocity walls
- fixed buoyancy/temperature values `2` at the bottom and `1` at the top
- independently seeded Gaussian initial perturbations with amplitude `0.2`

The older `RBtest/create_checkpoint.jl` uses `Pr = 0.71`.
Do not copy that value into revision experiments, because the trained
varying-IC environment uses `Pr = 0.7`.
The older checkpoint generator uses equal actuator actions, which reduce to the
same constant bottom value `2` used directly by the new corpus generator.

Each stored snapshot contains the interior `u`, `w`, and `b` fields as
`Float32` arrays, together with its seed, final simulation time, iteration,
creation time, and schema version.

## Initial-Condition Sampling

`sample_initial_condition` accepts a split identifier and an optional RNG,
mirror flag, and horizontal offset.
The RNG defaults to `Random.default_rng()` so callers can either use the global
RNG or pass a seeded RNG such as `StableRNG`.
Missing mirror and offset choices are drawn from the supplied RNG.
Basis seeds are sampled from a sorted key list so the same corpus and RNG state
produce the same selection.

The transformation order is horizontal reflection followed by periodic shift.
Under reflection, `b` and vertical velocity `w` are reversed along the
horizontal dimension.
Horizontal velocity `u` is face-centered on the staggered grid.
It is reversed, shifted periodically by one index to preserve face alignment,
and changes sign.
Offsets are normalized to `0:95`.

The returned named tuple contains transformed `u`, `w`, and `b` fields plus
the split, basis seed, mirror choice, and offset for reproducibility.

## Visualization

Generation functions refresh three overview images through
`plot_corpus_overviews`:

- one training overview,
- one validation overview,
- one test overview.

The default mini-plots show the `b` field.
At most five snapshots are placed in each row, so the default 20-snapshot
training overview uses a `4 × 5` layout.
All panels use common color limits for the selected field.

## Expert–Apprentice Distillation Corpus

The Package-6/7/8 distillation corpus is stored as independent atomic worker
JLD2 files. A Varying-IC worker owns exactly one
`(split, basis seed, mirror)` combination. Training workers evaluate all 96
horizontal offsets, while validation and test workers evaluate only offsets 0
and 20, always for 200 deterministic expert control steps. The default
training plan therefore has 40 workers. Validation has two workers/four
episodes and test has four workers/eight episodes. Fixed IC uses one worker and
one 200-step episode, exposed as the same in-memory training, validation, and
test dataset.

Worker files store the unique `3 × 48 × 8` global sensor tensor and `1 × 12`
expert action means as `Float32`. They do not persist the twelve overlapping
local MAT windows. `local_mat_observation` reconstructs the exact `360 × 12`
input and every production worker must pass the bit-exact reconstruction check
against the corresponding Revision MAT run file before writing data.

Including `DistillationCorpus.jl` normally scans all available complete worker
JLD2 files and merges them by protocol and split into
`DISTILLATION_CORPUS`. Generation workers explicitly disable this top-level
autoload so a new shard does not load the already generated multi-gigabyte
training set.

Production generation requires a persisted Fixed-IC or Varying-IC expert.
Every shard stores the checkpoint SHA-256 identifier, and the loader rejects
shards from different experts within one dataset. A freshly initialized MAT is
permitted only behind an explicit smoke-test flag.

## Sensor-Noise Study

Package 10 compares exactly the dense expert, the validation-only sparsest SC
Package-7/8 apprentice, and the Package-6 `C_match` apprentice. Across the four
frozen SC candidates, sparse selection first minimizes `active_inputs` and then
validation MSE among ties. This resolves to Fixed `go-sc` and Varying `gr-sc`.
Noise results must never change these selections.

The only noise model is zero-mean iid Gaussian measurement noise at levels
`0.0/0.01/0.05/0.10/0.20/0.30/0.40/0.50/0.70/1.00`. Nonzero levels use ten
paired replicates per test case. Fixed owns one case and Varying the existing
eight cases. The noise seed must not contain the controller identity.

Protocol-specific `b/w/u` scales are exact sample standard deviations from the
corresponding distillation training corpus. Position encoding is removed before
scale estimation, remains noiseless during rollouts, and is added only after
one unique physical `3 × 48 × 8` noise tensor has been generated. Local MAT
windows are reconstructed afterwards, and sparse masks are applied last.

Each worker owns one `(protocol, controller, noise level)` combination. Clean
workers import existing frozen baselines once; noisy workers run all ten
replicates and every protocol test case sequentially. Per-episode files and
worker status/results are atomic and restart-validated. The initial launcher
starts no analysis worker.

## Direct Masked RL Training (Package 11)

`MaskedTraining/launch_tmux.sh` launches 40 detached training sessions: ten existing
MAT-IPPO Comparison seed pairs for each Fixed/Varying x GC/SC combination.
`prepare_runs.jl` freezes the four masks from the Package-7/8 selected candidates,
minimizing active inputs and breaking ties by validation MSE. Current choices
are Fixed GO-GC/GO-SC and Varying GO-GC/GR-SC. No test metric enters selection.
The workers reuse the Comparison MAT initialization, 2000/4000 episode budgets,
and exact Varying training IC sequences. All runs require Ra=1e4 and use the
standard Revision run files, never Higher-Ra run files or corpora.

`MaskedTraining.jl` masks only agent observations, including PPO current/next
states and terminal callbacks. Full state is restored before every environment
step and hook callback, so rewards retain all sensors. Masks never change during
training. Atomic results preserve dense-reference provenance and training metrics;
completed runs are skipped, failed runs restart from seed. The 40 production
runs and aggregate learning curves are complete. Deterministic validation and
terminal test evaluation remain follow-up work; see `MaskedTraining/README.md`.
`MaskedTraining/make_paper_figures.jl` validates the ten paired Dense-MAT,
GC-mask, and SC-mask results per protocol and writes a combined two-panel
Fixed/Varying rolling-50 figure plus final-100 statistics below `results/paper`.
The plot design matches the MAT-IPPO comparison: individual runs above the IQR
ribbon, solid median, dashed arithmetic mean, and one shared horizontal legend
below both panels. Dense/GC/SC use the three MAT-Stability configuration colors
blue/orange/magenta.

## Simple Dense-NNA Varying-IC Study

`Simple_NNA_Study` is a code-level copy of the Package-8 workflow restricted to
`go-gc`, `go-sc`, `gr-gc`, and `gr-sc`. Its validation-quality threshold is
`0.02` instead of Package 8's `0.03`; the other inherited scientific settings
remain identical. The model change is a parameter-sharing dense apprentice
with the Varying-IC IPPO actor layout:
`Dense(360, h, gelu)`, `Dense(h, h, gelu)`, `Dense(h, 1)`.

The MAT apprentice actor has 47,698 trainable parameters after excluding the
separate critic encoder and value head. Because the IPPO width rule uses the
integer `h = floor(10*nna_scale)`, no exact match exists. The closest unchanged
IPPO architecture uses `h=102`, `nna_scale=10.2`, and 47,432 parameters including
the scalar `logσ` (266 fewer, 0.56%). Manifests and run configurations preserve
the target, actual count, and difference, and workers assert them before training.
The launcher requires one explicit configuration; four calls with one shared
experiment ID start 36 training workers and four analyzers in total. Production
runs have not started.

Only the `gr-sc` analyzer extends terminal testing beyond the `0.02` quality
selection. Starting at the sparsest qualifying pooled-front point, it tests
every subsequent pooled-Pareto candidate in ascending active-group order
through 17 groups inclusive. Analyzer and paper Pareto plots label the complete
tested sweep. The paper mask figure displays the 17-group candidate for GR-SC;
the other configurations retain their `0.02`-selected masks.

## Package 7/8 Baseline Strength Extension (2026-12-09)

Prepared for Reviewer 2, Comment 5. `P7_/P8_EXTENSION_GRIDS` extend Group
Lasso GC (P7, P8: `0.0005, 0.00125`), Group Lasso SC (P8: `0.001`), and GrOWL
GC (P7, P8: `0.00019, 0.00075`). The selected original candidates of these
configurations lay at the strongest grid strength; GrOWL GC already collapses at
`0.0003`, hence the intermediate value. `launch_tmux.sh --extension
--experiment-id <paper id>` trains only the new strengths (27 runs in total) and
writes the pooled analysis to `<config>/analysis_extended/` through the analysis
worker's new `--analysis-name` option, leaving the paper `analysis/` artifacts
and `make_paper_figures.jl` unchanged. GrOWL GC reuses its original custom
thresholds `0.02 0.04 0.08` (`P*_EXTENSION_THRESHOLDS`). The runs use the
current distillation code; the original runs date from 2026-08-30/31.
The paper GrOWL-GC runs were relaunched with these thresholds under separate
experiment IDs (P7 `260831_172907`, P8 `260831_172935`) and later copied into the
local 30 August folders; their stored `experiment_id` is the 31 August one. The
extension trained GrOWL GC in the 30 August experiments, so its pooled analysis
there is invalid. The analysis worker's `--extension-experiment-id` (launcher:
`--extension --analysis-only --config growl-gc --experiment-id <260831 id>
--extension-experiment-id <260830 id>`) loads the extension strengths from the
second experiment and writes `260831_*/growl-gc/analysis_extended/`.

## Maintenance Rules

- Keep `Implementation_Plan.md` synchronized with revision-scope decisions and
  newly completed implementation work.
- Keep generation explicit. Never add a top-level call that fills or mutates the
  corpus.
- Keep the corpus implementation directly includable without wrapping it in a
  Julia module or requiring a subsequent `using` statement.
- Preserve split isolation at the basis-seed level.
- Preserve seeded behavior by routing all random selection through caller
  supplied RNG objects.
- Preserve the one-worker-per-`(split, basis seed, mirror)` distillation
  ownership, all-96-offset production coverage, deterministic expert means,
  atomic worker paths, and strict expert-identity checks.
- Keep compact distillation observations losslessly reconstructable as the
  exact local MAT inputs; any featurization or positional-encoding change must
  update and re-run the reconstruction audit.
- Preserve the package-3 configuration names, flags, paired seed plan, exact
  episode budgets, atomic per-configuration saves, and restart-safe paths.
- Preserve Package-10 validation-only controller selection, the Fixed `go-sc`
  and Varying `gr-sc` sparse resolution unless upstream frozen validation
  artifacts legitimately change, Package-6 `C_match` provenance, controller-
  independent paired noise seeds, protocol-specific physical channel scales,
  noiseless position encoding, global-before-local noise injection, ten
  nonzero-level replicates, and one-worker-per-combination ownership.
- Do not treat offsets or reflections of one basis snapshot as independent
  basis snapshots.
- Keep the stored field orientation compatible with `set!(model, u=..., w=...,
  b=...)` in Oceananigans.
- Update this file when the corpus schema, physical configuration, split
  protocol, transformation rules, or public API changes.

## Pareto Figure Update (2026-09-30)

Updated the existing GO-Sensitivity, Package-7/8, Simple-NNA, and Higher-Ra
paper generators to align marker/front/candidate styling and use 16 display
bins for the larger markers. Thinned clouds use vector scatter traces so PDF
exports preserve the foreground order of fronts and candidate markers.
Full-data fronts, frozen candidates, and terminal
test results remain authoritative. No training or new candidate selection is
part of this figure refresh. The existing manuscript PDF cleanup and SC panel
composition scripts finish the exports.
Validation: Package-7 and Package-8 paper tests pass (23/23 each), and the
GO-Sensitivity self-test passes. All production figure generators complete.
The Simple-NNA synthetic test fixture lacks evaluations.jld2; the same error
occurs on the unchanged HEAD script. Selected-candidate CSVs are unchanged.

### Pareto style follow-up (2026-09-30)

GO Sensitivity omits attainment bands and curves from the plot and legend; C_sparse uses the violet star and C_match the open gray diamond. Other Pareto clouds use opaque size-6 markers with colors blended 45% toward white. Higher-Ra quality lines are gray and distinguished by dash pattern; their legends contain lines only, and candidate stars have no labels. The 16-bin thinning and scientific results are unchanged. Re-render only; no tests or manuscript prose edits requested.

### Pareto color alignment (2026-09-30)

The GO-Sensitivity main-cloud tints are each moved away from white to the same CIELAB distance 20 (`#D9D4EE`, `#B9DAE8`, `#FBD3CA`, `#EFCCD6`, `#FFEBCA`), and their legend markers use these same colors. Package-7/8, Simple-NNA, and Higher-Ra clouds are blended 72% toward white (mean CIELAB distance 22). Every Pareto cloud and the GO stability-diagnostic reset panels draw all replicates as circles. GO main-figure panels C/D keep their replicate symbols. The GO stability figure is a 2x2 layout (hitting times, reset rates) exported as SVG/PDF; the archive-convergence panels E/F are commented out in `make_supplement_figure`. Re-render only; scientific results and display thinning are unchanged.

### Paper figure readability (2026-09-30)

All manuscript data figures target about 7.5 pt ticks and axis titles at their LaTeX inclusion width, matching the MAT-stability, MAT-IPPO, and masked-training figures (26 px text, 30 px panel titles, 24 px legends at 1400-1500 px; Higher-Ra uses 30/34/28 px for its 0.85 text width). In-figure titles are removed because the captions carry them. Log MSE axes show decades only as powers of ten. Mask legends are single horizontal rows. GO Sensitivity uses one ordered viridis strength palette (light = weakest, dark = strongest) for its lines and, as pastel tints with rising intensity, for its clouds; strengths are labeled `Fixed / Varying` under one legend title, candidates as C<sub>match</sub>/C<sub>sparse</sub>, and panels as (a)-(d). Higher-Ra mask panels no longer carry threshold/group/deviation subtitles; the manuscript captions report them. Noise Study writes one combined two-panel robustness figure. MAT-stability, MAT-IPPO, and masked-training y axes read `Reward (50-episode rolling mean)`, and the collectors also export the combined paper figures as PDF.
