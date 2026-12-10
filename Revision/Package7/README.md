# Package 7 — Fixed-IC Apprentice comparison

Package 7 trains GO, GR, Group Lasso and GrOWL with grouped-channel (GC) and
separate-channel (SC) grouping. Every configuration uses three strengths and
three paired seeds (nine training workers).
It is independent of Package 6.

## Server commands

Preview the default matrix:

```bash
bash Revision/Package7/launch_tmux.sh --preview
```

Start all eight configured strength grids (72 training and eight analysis tmux
sessions):

```bash
bash Revision/Package7/launch_tmux.sh
```

Start one configuration at its configured three-strength grid (nine training
workers and one analyzer):

```bash
bash Revision/Package7/launch_tmux.sh --config go-sc
```

Repeated `--strength` replaces the configured grid for one launch:

```bash
bash Revision/Package7/launch_tmux.sh --config go-sc --strength 0.01

bash Revision/Package7/launch_tmux.sh \
  --config go-sc \
  --strength 0.006 \
  --strength 0.015 \
  --strength 0.0375
```

Repeated `--threshold` replaces the three positive mask thresholds for one
selected configuration. The native `0.0` point remains automatic:

```bash
bash Revision/Package7/launch_tmux.sh \
  --config growl-gc \
  --threshold 0.02 \
  --threshold 0.04 \
  --threshold 0.08
```

This still uses the package's unchanged three paired Replicate seeds. Custom
thresholds are stored in every run configuration and the launch manifest; the
analyzer and paper plots recover their values directly from the evaluations.

Each new launch automatically receives a short UTC timestamp ID such as
`260830_120000`. Use that ID to resume or rerun only the analyzer:

```bash
bash Revision/Package7/launch_tmux.sh \
  --config go-sc \
  --experiment-id 260830_120000 \
  --analysis-only
```

Use `--retry-failed` to resume failed runs and `--results-dir PATH` to override
the result root.
The launcher uses no `systemd-inhibit` wrapper.

The editable grids live only in `P7_STRENGTH_GRIDS` in `Package7Study.jl`.
Every grid uses a factor of 2.5 between adjacent strengths.

## Baseline strength extension (revision)

For Reviewer 2, Comment 5 (Group Lasso/GrOWL candidates at the edge of their
grids), `P7_EXTENSION_GRIDS` adds strengths for the affected baselines:
Group Lasso GC `0.0005, 0.00125` and GrOWL GC `0.00019, 0.00075`.
`--extension` trains only these strengths (three replicates each, same seeds)
inside the existing experiment and starts one analysis worker per configuration
that pools the original and the new strengths into
`<config>/analysis_extended/` (Pareto front, frozen candidate, closed-loop
test). The paper `<config>/analysis/` directories are not touched. GrOWL-GC
reuses the custom mask thresholds `0.02 0.04 0.08` of its original launch
(`P7_EXTENSION_THRESHOLDS`). The original runs must be present in the
result directory.

```bash
bash Revision/Package7/launch_tmux.sh --extension --experiment-id 260830_173924 --preview
bash Revision/Package7/launch_tmux.sh --extension --experiment-id 260830_173924
```

The paper GrOWL-GC runs (custom thresholds) live in the separate experiment
`260831_172907`, while the extension trained its GrOWL-GC strengths in `260830_173924`.
Pool both with an analysis-only launch; the result is written to
`260831_172907/growl-gc/analysis_extended/`, and `260830_173924/growl-gc/analysis_extended/`
is obsolete:

```bash
bash Revision/Package7/launch_tmux.sh --extension --analysis-only --config growl-gc \
  --experiment-id 260831_172907 --extension-experiment-id 260830_173924
```

## Result layout

Each run is stored below:

```text
results/<timestamp>/<configuration>/<strength-tag>/r01..r03/
```

After each run, atomic evaluation shards are consolidated into
`evaluations.jld2`. One analyzer waits for all nine runs of a configuration and
writes their pooled analysis to:

```text
results/<timestamp>/<configuration>/analysis/
  pareto_all_points.svg
  pareto_all_points.pdf
  evaluations.csv
  pooled_pareto_front.csv
  selected_test_candidate.jld2
  test/
    test_results.jld2
    test_episode.csv
    test_curves.svg
```

The analysis plot contains every 25-update evaluation from all three strengths
and all three seeds, with four threshold colors and the pooled Pareto front.
The paper plot deterministically retains one representative per replicate,
active-group count, threshold, and log-MSE display bin to remove visually
overlapping points and keep the SVG/PDF compact. Pareto construction and
candidate selection continue to use every evaluation. The hover data identify
the strength; the x-axis shows active groups on a linear scale.
`evaluations.csv` contains the native point from every checkpoint plus only
those hard-threshold points that reduce the active-group count. Hard thresholds
without a group-count reduction are skipped before validation. In contrast,
`pooled_pareto_front.csv` contains only the pooled non-dominated points and
marks whether each point satisfies the Fixed-IC quality criterion
`validation_matching <= 0.01`. The same threshold is drawn as a dashed line in
the Pareto plot. No duplicate JLD2 analysis product is written.

After freezing the pooled validation results, the analyzer selects the point
with the fewest `active_inputs` among those satisfying
`validation_matching <= 0.01`. Ties use active groups, validation MSE, update,
run ID and candidate ID. The selected checkpoint is evaluated once on the
Fixed test episode with its stored input mask. `test_results.jld2` contains the
200 actions, environment rewards and direct per-step `state_Nu` values plus
their aggregate scores. Test data never influence the selection.

## Paper artifacts

After all eight analyzers have completed, build the paper inputs with the
experiment directory name:

```bash
julia --startup-file=no --project=. Revision/Package7/make_paper_figures.jl \
  --experiment-id 260830_155658
```

When `--experiment-id` is omitted, the newest direct experiment directory in
`Revision/Package7/results` is selected automatically:

```bash
julia --startup-file=no --project=. Revision/Package7/make_paper_figures.jl
```

From a Julia REPL, the equivalent call is:

```julia
include("Revision/Package7/make_paper_figures.jl")
main(["--experiment-id", "260830_155658"])
```

The script only reads frozen analysis, test, and Fixed baseline artifacts. It
writes the complete `figure_1_selected_sensor_masks.{svg,pdf}`, two additional
2×2 mask figures for GO/GR and Group-Lasso/GrOWL, the corresponding selected-
candidate table as CSV/Markdown, `figure_s1_pareto_comparison.{svg,pdf}`, a
compact `paper_metrics.jld2`, and a SHA-256 provenance manifest below
`results/<experiment-id>/paper/`. Use `--check-only` to validate all inputs
without exporting figures.
