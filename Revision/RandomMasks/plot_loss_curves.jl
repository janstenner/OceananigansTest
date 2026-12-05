# Plots the loss curves of completed or running fixed-mask apprentice runs.
#
#   julia --project=. Revision/RandomMasks/plot_loss_curves.jl [RESULTS_DIR]
#
# For every results.jld2 below RESULTS_DIR (default Revision/RandomMasks/results)
# it writes loss_curves.html/.png next to the file: the teacher-forced training
# loss (rolling mean over 100 updates) and the autoregressive validation MSE,
# with the target MSE, the first target hit, and the stop update marked.
# It also writes overview.html/.png with all validation curves and prints a
# timing summary.
using JLD2
using PlotlyJS
using Printf
using Statistics

const RM_RESULTS_ROOT = abspath(get(ARGS, 1, joinpath(@__DIR__, "results")))
const RM_ROLLING_WINDOW = 100

rolling_mean(values, window) = [mean(@view values[max(1, i - window + 1):i]) for i in eachindex(values)]

function result_files(root)
    files = String[]
    for (directory, _, names) in walkdir(root)
        "results.jld2" in names && push!(files, joinpath(directory, "results.jld2"))
    end
    return sort!(files)
end

function run_plot(result)
    loss = result["training_loss"]
    traces = AbstractTrace[
        scatter(x = 1:length(loss), y = rolling_mean(loss, RM_ROLLING_WINDOW), mode = "lines",
                name = "Training loss (teacher forced, rolling $RM_ROLLING_WINDOW)", line = attr(color = "#9aa5b1")),
        scatter(x = result["validation_updates"], y = result["validation_mse"], mode = "lines",
                name = "Validation MSE (autoregressive)", line = attr(color = "#1f5fbf", width = 2)),
    ]
    shapes = PlotlyJS.PlotlyBase.Shape[]
    target = result["target_mse"]
    if !isnothing(target)
        push!(shapes, hline(target; line = attr(color = "#c0392b", dash = "dash")))
    end
    for (update, color) in ((result["hit_update"], "#c0392b"), (result["stop_update"], "#333333"))
        isnothing(update) || push!(shapes, vline(update; line = attr(color = color, dash = "dot")))
    end
    title = @sprintf("%s  |  %s r%02d  |  target %s  |  hit %s  |  stop %d",
        result["label"], result["protocol"], result["replicate"],
        isnothing(target) ? "none" : @sprintf("%.3e", target),
        something(result["hit_update"], "no"), result["stop_update"])
    layout = Layout(title = title, xaxis_title = "Update", yaxis = attr(title = "MSE", type = "log"),
                    shapes = shapes, legend = attr(orientation = "h", y = -0.2), width = 1100, height = 600)
    return plot(traces, layout)
end

function save_plot(figure, stem)
    PlotlyJS.savefig(figure, stem * ".html")
    try
        PlotlyJS.savefig(figure, stem * ".png"; width = 1100, height = 600)
    catch exception
        @warn "PNG export failed; the HTML file is still available." stem exception
    end
end

function main()
    files = result_files(RM_RESULTS_ROOT)
    isempty(files) && error("No results.jld2 below $RM_RESULTS_ROOT.")
    overview = AbstractTrace[]
    println(rpad("run", 70), "status     hit    stop  updates  train[s]  valid[s]  s/1000upd  best MSE")
    for file in files
        result = JLD2.load(file)
        save_plot(run_plot(result), joinpath(dirname(file), "loss_curves"))
        name = "$(result["protocol"])/$(result["label"])/r$(lpad(result["replicate"], 2, '0'))"
        push!(overview, scatter(x = result["validation_updates"], y = result["validation_mse"], mode = "lines", name = name))
        updates = length(result["training_loss"])
        seconds = result["training_seconds"] + result["validation_seconds"]
        @printf("%-70s %-9s %6s %7d %8d %9.0f %9.0f %10.1f  %.3e\n", name, string(result["status"]),
            string(something(result["hit_update"], "-")), result["stop_update"], updates,
            result["training_seconds"], result["validation_seconds"],
            updates == 0 ? NaN : 1000 * seconds / updates, result["best_validation_mse"])
    end
    layout = Layout(title = "Validation MSE of fixed-mask apprentices", xaxis_title = "Update",
                    yaxis = attr(title = "Validation MSE (autoregressive)", type = "log"),
                    legend = attr(orientation = "h", y = -0.2), width = 1100, height = 650)
    save_plot(plot(overview, layout), joinpath(RM_RESULTS_ROOT, "overview"))
    println("Plots written below $RM_RESULTS_ROOT")
end

main()
