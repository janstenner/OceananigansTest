# Agent-window maps and summary of the fixed-mask scan.
#
#   julia --project=. Revision/RandomMasks/make_mask_loss_maps.jl [--protocol varying] [--replicate 1]
#
# Each map shows the 4 x 8 spatial groups of one agent window: the four sensor
# columns of the agent's own actuator segment (window columns 6-9, i.e. offsets
# -2..+1 from the agent's centre column) times the eight sensor rows. Every
# group repeats with period 4 across the 15-column window. The GC map has one
# field per group; the SC map splits every field into temperature, vertical
# velocity, and horizontal velocity.
#
# Validation maps (always): best validation MSE within 100,000 updates.
# Test maps (once closed-loop tests exist, test_fixed_mask.jl): mean full-state
# Nusselt number on the eight test episodes of the protocol, as percent above
# the dense expert on the same episodes (Baselines/results/varying for Ra=1e4,
# Higher_Ra_Study/Baselines/<ra> for ra5e4/ra1e5). Missing tests stay empty. A
# scatter plot relates validation MSE and test deviation.
#
# Protocols: varying (Ra=1e4), ra5e4, ra1e5. The validation-selected GO/GR
# masks of the protocol (Package 8, or the sparsest frozen Higher-Ra candidate)
# are outlined for orientation.
#
# Outputs below results/<protocol>/plots: mask_loss_map_gc/sc,
# mask_test_map_gc/sc, validation_vs_test (.png/.pdf/.html), and
# results/<protocol>/scan_summary_rXX.csv.
using JLD2
using PlotlyJS
using Printf
using Statistics

include(joinpath(@__DIR__, "RandomMasks.jl"))
using .RandomMasks

const RAYLEIGH_LABEL = Dict("fixed" => "Fixed IC, Ra=1e4", "varying" => "Varying IC, Ra=1e4",
                            "ra5e4" => "Varying IC, Ra=5e4", "ra1e5" => "Varying IC, Ra=1e5")

function parse_arguments(arguments)
    values = Dict("protocol" => "varying", "replicate" => "1", "architecture" => "mat")
    for index in 1:2:length(arguments)
        key = replace(arguments[index], r"^--" => "")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    protocol = string(RandomMasks.normalize_protocol(values["protocol"]))
    architecture = normalize_architecture(values["architecture"])
    return (; protocol, architecture, replicate = parse(Int, values["replicate"]))
end

# --- MAT versus dense IPPO-style apprentice on identical masks ---------------

function comparison_figures(mat_rows, ippo_rows, setting, output)
    key(r) = (r.grouping, r.index)
    mat = Dict(key(r) => r for r in mat_rows)
    pairs_ = [(mat[key(r)], r) for r in ippo_rows if haskey(mat, key(r))]
    classes = (("GC", r -> r.grouping === :gc, "#555555"), ("SC: T", r -> r.channel == 1, "#277DA1"),
               ("SC: w", r -> r.channel == 2, "#F2A13A"), ("SC: u", r -> r.channel == 3, "#C0306A"))
    for (stem, field, axis_type, title) in (
            ("mat_vs_ippo_validation", :best_mse, "log", "Best validation MSE"),
            ("mat_vs_ippo_test", :test_deviation_percent, "linear", "Test mean Nu above expert (%)"))
        traces = AbstractTrace[]
        values = Float64[]
        for (name, predicate, color) in classes
            subset = [(m, d) for (m, d) in pairs_ if predicate(d) && isfinite(getfield(m, field)) && isfinite(getfield(d, field))]
            isempty(subset) && continue
            x = [getfield(m, field) for (m, _) in subset]
            y = [getfield(d, field) for (_, d) in subset]
            append!(values, x, y)
            push!(traces, scatter(x = x, y = y, mode = "markers", name = name, text = [d.label for (_, d) in subset],
                hoverinfo = "text+x+y", marker = attr(color = color, size = 9, opacity = 0.85)))
        end
        isempty(values) && continue
        low, high = extrema(values)
        push!(traces, scatter(x = [low, high], y = [low, high], mode = "lines", name = "equal",
                              line = attr(color = "black", dash = "dash")))
        layout = Layout(
            title = attr(text = "Identical single-group masks, MAT vs. dense apprentice<br><sub>$title, $setting</sub>",
                         font = attr(size = 16)),
            width = 900, height = 750, template = "plotly_white",
            xaxis = attr(title = "MAT apprentice: $title", type = axis_type, exponentformat = "power"),
            yaxis = attr(title = "Dense IPPO-style apprentice: $title", type = axis_type, exponentformat = "power"),
        )
        save_figure(plot(traces, layout), joinpath(output, stem), 900, 750)
    end
end

function print_comparison(mat_rows, ippo_rows)
    key(r) = (r.grouping, r.index)
    mat = Dict(key(r) => r for r in mat_rows)
    println("MAT versus dense IPPO-style apprentice on identical masks:")
    classes = (("GC", r -> r.grouping === :gc), ("SC", r -> r.grouping === :sc), ("SC: T", r -> r.channel == 1),
               ("SC: w", r -> r.channel == 2), ("SC: u", r -> r.channel == 3))
    for (name, predicate) in classes
        subset = [(mat[key(r)], r) for r in ippo_rows if predicate(r) && haskey(mat, key(r))]
        isempty(subset) && continue
        ratio = median([d.best_mse / m.best_mse for (m, d) in subset])
        @printf("  %-6s n=%2d  median MSE ratio dense/MAT %.2f", name, length(subset), ratio)
        tested = [(m, d) for (m, d) in subset if isfinite(m.test_deviation_percent) && isfinite(d.test_deviation_percent)]
        if !isempty(tested)
            within(rows, limit) = count(r -> r.test_deviation_percent <= limit, rows)
            mats = first.(tested)
            denses = last.(tested)
            @printf("  | within 1%%: MAT %2d, dense %2d  within 5%%: MAT %2d, dense %2d  | MAT<=1%% but dense>5%%: %d, dense<=1%% but MAT>5%%: %d",
                within(mats, 1), within(denses, 1), within(mats, 5), within(denses, 5),
                count(((m, d),) -> m.test_deviation_percent <= 1 && d.test_deviation_percent > 5, tested),
                count(((m, d),) -> d.test_deviation_percent <= 1 && m.test_deviation_percent > 5, tested))
        end
        println()
    end
end

# Spatial left-to-right order of the phases inside the actuator segment.
# Phase p addresses window columns 8 + p + 4k; within the own segment these
# are the offsets -2 (p=2), -1 (p=3), 0 (p=0), +1 (p=1).
const PHASE_ORDER = (2, 3, 0, 1)
const PHASE_OFFSET = Dict(2 => -2, 3 => -1, 0 => 0, 1 => 1)
const CHANNEL_SHORT = ("T", "w", "u")
# Groups of the validation-selected GO/GR masks of the protocol, for orientation
# only: (grouping, index) => "GO", "GR", or "GO/GR". Set in main().
const REFERENCES = Dict{Tuple{Symbol, Int}, String}()

function load_baseline(protocol, controller)
    sources = protocol_sources(protocol)
    data = JLD2.load(controller == "expert" ? sources.expert_baseline : sources.unactuated_baseline)
    data["status"] == "complete" || data["status"] === :complete || error("Incomplete $controller baseline.")
    episodes = data["episodes"]
    return (
        case_ids = [string(episode.case_id) for episode in episodes],
        mean_state_nusselt = mean(episode.mean_state_nusselt for episode in episodes),
    )
end

function load_test(path, expert)
    isfile(path) || return nothing
    test = JLD2.load(path)
    test["status"] === :complete || return nothing
    case_ids = [string(episode.case_id) for episode in test["episodes"]]
    sort(case_ids) == sort(expert.case_ids) || error("Test cases in $path differ from the expert baseline.")
    return (nusselt = Float64(test["mean_state_nusselt"]), model_update = Int(test["model_update"]))
end

function load_rows(root, replicate, expert)
    rows = NamedTuple[]
    for grouping in (:gc, :sc), index in 1:group_count(grouping)
        run_directory = joinpath(root, group_label(grouping, index), @sprintf("r%02d", replicate))
        path = joinpath(run_directory, "results.jld2")
        isfile(path) || error("Missing result: $path")
        result = JLD2.load(path)
        result["status"] === :complete || error("Incomplete result: $path")
        updates = result["validation_updates"]
        mse = result["validation_mse"]
        coordinates = group_coordinates(grouping, index)
        last_window = mse[updates .> last(updates) - 1000]
        best_at(update) = minimum(mse[updates .<= update])
        test = load_test(joinpath(run_directory, "test_best", "test_results.jld2"), expert)
        test_nusselt = isnothing(test) ? NaN : test.nusselt
        push!(rows, (
            grouping, index, row = coordinates.row, phase = coordinates.phase,
            channel = coordinates.channel, label = group_label(grouping, index),
            best_mse = result["best_validation_mse"], best_update = result["best_validation_update"],
            final_mse_mean_last_1000 = mean(last_window),
            best_drop_last_10000 = (best_at(last(updates) - 10_000) - result["best_validation_mse"]) /
                                   best_at(last(updates) - 10_000),
            max_mse_after_10000 = maximum(mse[updates .>= 10_000]),
            updates = length(result["training_loss"]),
            wall_minutes = (result["training_seconds"] + result["validation_seconds"]) / 60,
            test_nusselt,
            test_deviation_percent = 100 * (test_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt,
        ))
    end
    return rows
end

function write_summary(rows, path)
    open(path, "w") do io
        println(io, "grouping,index,label,row,phase,channel,best_mse,best_update,final_mse_mean_last_1000,best_drop_last_10000,max_mse_after_10000,updates,wall_minutes,test_mean_state_nusselt,test_deviation_from_expert_percent")
        for r in rows
            @printf(io, "%s,%d,%s,%d,%d,%s,%.6e,%d,%.6e,%.6f,%.6e,%d,%.2f,%s,%s\n", r.grouping, r.index, r.label, r.row, r.phase,
                isnothing(r.channel) ? "all" : CHANNEL_SHORT[r.channel], r.best_mse, r.best_update,
                r.final_mse_mean_last_1000, r.best_drop_last_10000, r.max_mse_after_10000, r.updates, r.wall_minutes,
                isnan(r.test_nusselt) ? "" : @sprintf("%.6f", r.test_nusselt),
                isnan(r.test_nusselt) ? "" : @sprintf("%.4f", r.test_deviation_percent))
        end
    end
end

short(value) = replace(@sprintf("%.1e", value), "e-0" => "e-", "e+0" => "e")

# Colour range: at least 2e-4 to 0.2 (the Ra=1e4 scan), widened to the data.
function validation_metric(rows)
    low = min(log10(2e-4), floor(2 * log10(minimum(r.best_mse for r in rows))) / 2)
    high = max(log10(0.2), ceil(2 * log10(maximum(r.best_mse for r in rows))) / 2)
    decades = ceil(Int, low):floor(Int, high)
    superscript = Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return (
        stem = "mask_loss_map",
        value = r -> log10(r.best_mse),
        text = r -> short(r.best_mse),
        zrange = (low, high),
        colorbar = attr(title = attr(text = "Best validation MSE", side = "right"),
                        tickvals = collect(decades),
                        ticktext = ["10" * map(c -> superscript[c], string(d)) for d in decades],
                        len = 0.9, thickness = 18),
        title_suffix = "best validation MSE",
    )
end

test_metric(unactuated_percent) = (
    stem = "mask_test_map",
    value = r -> r.test_deviation_percent,
    text = r -> isnan(r.test_nusselt) ? "–" : @sprintf("%+.1f%%", r.test_deviation_percent),
    zrange = (0.0, unactuated_percent),
    colorbar = attr(title = attr(text = @sprintf("Test Nu above expert (%%; unactuated = %.1f%%)", unactuated_percent),
                                 side = "right"), len = 0.9, thickness = 18),
    title_suffix = "closed-loop test, mean Nu relative to the expert",
)

function map_figure(rows, grouping, metric, setting)
    selected = filter(r -> r.grouping === grouping, rows)
    channels = grouping === :gc ? 1 : 3
    slots = channels + (grouping === :gc ? 0 : 1)          # one empty slot separates SC fields
    columns = 4 * slots
    z = fill(NaN, 8, columns)
    text = fill("", 8, columns)
    hover = fill("", 8, columns)
    annotations = []
    for r in selected
        field = findfirst(==(r.phase), PHASE_ORDER) - 1
        slot = grouping === :gc ? 1 : r.channel
        x = field * slots + slot
        z[r.row, x] = metric.value(r)
        text[r.row, x] = metric.text(r)
        hover[r.row, x] = @sprintf("group %d<br>row %d, offset %+d%s<br>best MSE %.3e (update %d)<br>test mean Nu %s",
            r.index, r.row, PHASE_OFFSET[r.phase], isnothing(r.channel) ? "" : ", " * CHANNEL_NAMES[r.channel],
            r.best_mse, r.best_update,
            isnan(r.test_nusselt) ? "missing" : @sprintf("%.4f (%+.2f%%)", r.test_nusselt, r.test_deviation_percent))
        reference = get(REFERENCES, (grouping, r.index), nothing)
        isnothing(reference) || push!(annotations, (x, r.row, reference))
    end
    heat = heatmap(
        x = 1:columns, y = 1:8, z = z,
        # Row vectors: PlotlyJS would transpose string matrices.
        text = [text[row, :] for row in 1:8], hovertext = [hover[row, :] for row in 1:8], hoverinfo = "text",
        texttemplate = "%{text}", textfont = attr(size = grouping === :gc ? 15 : 10, color = "black"),
        colorscale = "Viridis", reversescale = true, zmin = metric.zrange[1], zmax = metric.zrange[2],
        xgap = 2, ygap = 2, colorbar = metric.colorbar,
    )
    shapes = [rect(x0 = x - 0.5, x1 = x + 0.5, y0 = row - 0.5, y1 = row + 0.5,
                   line = attr(color = "#d4145a", width = 4), fillcolor = "rgba(0,0,0,0)")
              for (x, row, _) in annotations]
    labels = [attr(x = x, y = row + 0.36, text = "<b>$name</b>", showarrow = false,
                   font = attr(size = 11, color = "#d4145a"))
              for (x, row, name) in annotations]
    field_centres = [field * slots + (slots + 1) / 2 - (grouping === :gc ? 0 : 0.5) for field in 0:3]
    tick_text = ["offset $(PHASE_OFFSET[p] >= 0 ? "+" : "")$(PHASE_OFFSET[p])" for p in PHASE_ORDER]
    if grouping === :sc
        for field in 0:3, channel in 1:3
            push!(labels, attr(x = field * slots + channel, y = 8.75, text = CHANNEL_SHORT[channel],
                               showarrow = false, font = attr(size = 13)))
        end
    end
    title = (grouping === :gc ? "GC (36 global inputs per mask): " : "SC (12 global inputs per mask): ") *
            metric.title_suffix * " — " * setting
    layout = Layout(
        title = attr(text = title, font = attr(size = 16)),
        width = grouping === :gc ? 760 : 1250, height = 760,
        xaxis = attr(tickvals = field_centres, ticktext = tick_text, title = "Sensor column within the actuator segment (offset to the agent's centre column)",
                     showgrid = false, zeroline = false, range = [0.5, columns + 0.5]),
        yaxis = attr(tickvals = 1:8, title = "Sensor row (1 = bottom, heated/actuated wall)", showgrid = false,
                     zeroline = false, range = [0.5, grouping === :sc ? 9.1 : 8.5]),
        shapes = shapes, annotations = labels, plot_bgcolor = "white",
        margin = attr(l = 80, r = 40, t = 70, b = 80),
    )
    return plot(heat, layout)
end

function scatter_figure(rows, unactuated_percent, setting)
    tested = filter(r -> !isnan(r.test_nusselt), rows)
    traces = AbstractTrace[]
    groups = (("GC", r -> r.grouping === :gc, "#555555"), ("SC: T", r -> r.channel == 1, "#277DA1"),
              ("SC: w", r -> r.channel == 2, "#F2A13A"), ("SC: u", r -> r.channel == 3, "#C0306A"))
    for (name, predicate, color) in groups
        subset = filter(predicate, tested)
        isempty(subset) && continue
        push!(traces, scatter(
            x = [r.best_mse for r in subset], y = [r.test_deviation_percent for r in subset], mode = "markers",
            name = name, marker = attr(color = color, size = 9, opacity = 0.85),
            text = [r.label for r in subset], hoverinfo = "text+x+y",
        ))
    end
    references = filter(r -> haskey(REFERENCES, (r.grouping, r.index)), tested)
    push!(traces, scatter(
        x = [r.best_mse for r in references], y = [r.test_deviation_percent for r in references],
        mode = "markers+text", name = "Group of a selected GO/GR mask",
        text = [REFERENCES[(r.grouping, r.index)] * "-" * uppercase(string(r.grouping)) for r in references],
        textposition = "top center", marker = attr(symbol = "star", size = 16, color = "#d4145a",
        line = attr(color = "white", width = 1)),
    ))
    layout = Layout(
        title = "Validation MSE versus closed-loop test performance ($(length(tested)) masks, $setting)",
        width = 1000, height = 650, template = "plotly_white",
        xaxis = attr(title = "Best validation MSE", type = "log", exponentformat = "power"),
        yaxis = attr(title = "Test mean Nu above expert (%)"),
        shapes = [hline(0; line = attr(color = "black", dash = "dash")),
                  hline(unactuated_percent; line = attr(color = "gray", dash = "dot"))],
        annotations = [attr(x = 1, xref = "paper", y = unactuated_percent, text = "unactuated",
                            showarrow = false, xanchor = "right", yanchor = "bottom")],
    )
    return plot(traces, layout)
end

function save_figure(figure, stem, width, height)
    PlotlyJS.savefig(figure, stem * ".html")
    for extension in (".png", ".pdf")
        PlotlyJS.savefig(figure, stem * extension; width, height, scale = extension == ".png" ? 2 : 1)
    end
end

ranks(values) = (order = sortperm(values); result = similar(order, Float64); result[order] = 1:length(values); result)

function print_test_summary(rows, expert, unactuated)
    tested = filter(r -> !isnan(r.test_nusselt), rows)
    @printf("Closed-loop tests: %d / %d masks. Expert %.4f, unactuated %.4f (%+.1f%%)\n", length(tested), length(rows),
        expert.mean_state_nusselt, unactuated.mean_state_nusselt,
        100 * (unactuated.mean_state_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt)
    isempty(tested) && return
    for (name, subset) in (("GC", filter(r -> r.grouping === :gc, tested)), ("SC", filter(r -> r.grouping === :sc, tested)))
        isempty(subset) && continue
        deviations = [r.test_deviation_percent for r in subset]
        @printf("%s: deviation min %+.2f%% median %+.2f%% max %+.2f%% | within 1%%: %d, 2%%: %d, 5%%: %d of %d\n", name,
            minimum(deviations), median(deviations), maximum(deviations), count(<=(1), deviations),
            count(<=(2), deviations), count(<=(5), deviations), length(deviations))
        length(subset) > 2 && @printf("    Spearman(validation MSE, test Nu) = %.3f\n",
            cor(ranks([r.best_mse for r in subset]), ranks([r.test_nusselt for r in subset])))
    end
    for r in filter(r -> haskey(REFERENCES, (r.grouping, r.index)), tested)
        @printf("Selected %s-%s mask, group %d alone: test %+.2f%%\n", REFERENCES[(r.grouping, r.index)], uppercase(string(r.grouping)),
            r.index, r.test_deviation_percent)
    end
end

function main()
    options = parse_arguments(ARGS)
    setting = RAYLEIGH_LABEL[options.protocol] *
              (options.architecture === :ippo ? ", dense IPPO-style apprentice" : "")
    empty!(REFERENCES)
    for (key, methods) in reference_groups(options.protocol, options.architecture)
        REFERENCES[key] = join(sort(unique(methods)), "/")
    end
    root = joinpath(@__DIR__, "results", results_subdirectory(options.protocol, options.architecture))
    expert = load_baseline(options.protocol, "expert")
    unactuated = load_baseline(options.protocol, "unactuated")
    unactuated_percent = 100 * (unactuated.mean_state_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt
    rows = load_rows(root, options.replicate, expert)
    output = joinpath(root, "plots")
    mkpath(output)
    write_summary(rows, joinpath(root, @sprintf("scan_summary_r%02d.csv", options.replicate)))
    validation = validation_metric(rows)
    for (grouping, width) in ((:gc, 760), (:sc, 1250))
        save_figure(map_figure(rows, grouping, validation, setting),
            joinpath(output, "$(validation.stem)_$(grouping)"), width, 760)
    end
    if any(r -> !isnan(r.test_nusselt), rows)
        metric = test_metric(unactuated_percent)
        for (grouping, width) in ((:gc, 760), (:sc, 1250))
            save_figure(map_figure(rows, grouping, metric, setting), joinpath(output, "$(metric.stem)_$(grouping)"), width, 760)
        end
        save_figure(scatter_figure(rows, unactuated_percent, setting), joinpath(output, "validation_vs_test"), 1000, 650)
    end
    print_test_summary(rows, expert, unactuated)
    mat_root = joinpath(@__DIR__, "results", results_subdirectory(options.protocol, :mat))
    if options.architecture === :ippo && isdir(mat_root)
        mat_rows = load_rows(mat_root, options.replicate, expert)
        print_comparison(mat_rows, rows)
        comparison_figures(mat_rows, rows, RAYLEIGH_LABEL[options.protocol], output)
    end
    println("Wrote maps to $output")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
