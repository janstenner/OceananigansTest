# Shared, environment-free helpers for the fixed-mask apprentice experiments.
#
# A "fixed mask" is a set of overlap-consistent input groups (the same groups
# that GO/GR prune) that is chosen before training and never changes. The
# apprentice is distilled from the dense expert with this mask and without any
# regularizer.
module RandomMasks

using JLD2
using Printf

include(joinpath(@__DIR__, "..", "Package7", "Package7Study.jl"))
include(joinpath(@__DIR__, "..", "Package8", "Package8Study.jl"))
include(joinpath(@__DIR__, "..", "Higher_Ra_Study", "GO_GR_Study", "HigherRaGOStudy.jl"))

export PROTOCOL_SETTINGS, CHANNEL_NAMES, WINDOW_SIZE, WINDOW_CENTER, AGENT_DELTA,
       VERTICAL_SENSORS, group_count, group_coordinates, group_index, group_local_indices,
       group_label, seed_plan, selected_candidate, reference_groups, protocol_sources,
       normalize_architecture, results_subdirectory, architecture_environment, atomic_save

const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DISTILLATION_DIRECTORY = joinpath(PROJECT_ROOT, "Revision", "Expert_Apprentice_Distillation")
# Production experiment of the Higher-Ra GO/GR study whose frozen selections are
# shown as references in the maps.
const HIGHER_RA_EXPERIMENT_ID = "higher_ra_prod_01"
# Dense-apprentice (Simple-NNA) study whose frozen selections are the references
# of the IPPO-style apprentice scan.
const SIMPLE_NNA_SELECTION_ROOT = joinpath(PROJECT_ROOT, "Revision", "Simple_NNA_Study", "results", "260908_164659")
const REFERENCE_CONFIGURATIONS = ("go-gc", "gr-gc", "go-sc", "gr-sc")

# Apprentice architectures. :mat is the MAT apprentice of Packages 7/8 and the
# Higher-Ra study. :ippo is the parameter-sharing dense apprentice with the
# Varying-IC IPPO actor layout of the Simple-NNA (dense-apprentice) study,
# parameter-matched to the MAT actor (Expert_Apprentice.jl, `simple_nna`).
function normalize_architecture(value)::Symbol
    architecture = Symbol(lowercase(strip(string(value))))
    architecture === :simple_nna && return :ippo
    architecture in (:mat, :ippo) || throw(ArgumentError("Architecture must be mat or ippo, got '$value'."))
    return architecture
end

# Value of DISTILLATION_APPRENTICE_ARCHITECTURE for Expert_Apprentice.jl.
architecture_environment(architecture) = normalize_architecture(architecture) === :mat ? "mat" : "simple_nna"

# results/<subdirectory>: the protocol name for MAT, "<protocol>_ippo" otherwise,
# so MAT results keep their original location.
function results_subdirectory(protocol, architecture = :mat)
    p = string(normalize_protocol(protocol))
    return normalize_architecture(architecture) === :mat ? p : p * "_ippo"
end

const CHANNEL_NAMES = ("temperature", "vertical_velocity", "horizontal_velocity")
const WINDOW_SIZE = 15
const WINDOW_CENTER = 8
const AGENT_DELTA = 4
const VERTICAL_SENSORS = 8

# Settings of the regularized runs that the fixed-mask runs mirror: Package 7
# (Fixed IC), Package 8 (Varying IC, Ra=1e4), and the Higher-Ra GO/GR study
# (Varying IC, Ra=5e4 and Ra=1e5). `max_updates` is the regularized budget.
# `distillation_protocol` is the corpus protocol of Expert_Apprentice.jl.
function higher_ra_settings(tag::Symbol)
    source = HigherRaGOStudy.study(tag)
    return (
        batch_size = HigherRaGOStudy.HR_BATCH_SIZE,
        validation_batch_size = HigherRaGOStudy.HR_VALIDATION_BATCH_SIZE,
        learning_rate = HigherRaGOStudy.HR_LEARNING_RATE,
        evaluation_interval = HigherRaGOStudy.HR_EVALUATION_INTERVAL,
        max_updates = HigherRaGOStudy.HR_UPDATES,
        selection_root = joinpath(HigherRaGOStudy.DEFAULT_RESULTS_ROOT, string(tag), HIGHER_RA_EXPERIMENT_ID),
        experiment = :higher_ra_go_gr_comparison,
        distillation_protocol = :varying,
        rayleigh = source.rayleigh,
    )
end

const PROTOCOL_SETTINGS = Dict(
    :fixed => (
        batch_size = Package7Study.P7_BATCH_SIZE,
        validation_batch_size = Package7Study.P7_VALIDATION_BATCH_SIZE,
        learning_rate = Package7Study.P7_LEARNING_RATE,
        evaluation_interval = Package7Study.P7_EVALUATION_INTERVAL,
        max_updates = Package7Study.P7_UPDATES,
        selection_root = joinpath(@__DIR__, "..", "Package7", "results", "260830_173924"),
        experiment = :package7_fixed_regularizer_comparison,
        distillation_protocol = :fixed,
        rayleigh = 1.0e4,
    ),
    :varying => (
        batch_size = Package8Study.P8_BATCH_SIZE,
        validation_batch_size = Package8Study.P8_VALIDATION_BATCH_SIZE,
        learning_rate = Package8Study.P8_LEARNING_RATE,
        evaluation_interval = Package8Study.P8_EVALUATION_INTERVAL,
        max_updates = Package8Study.P8_UPDATES,
        selection_root = joinpath(@__DIR__, "..", "Package8", "results", "260830_231109"),
        experiment = :package8_varying_regularizer_comparison,
        distillation_protocol = :varying,
        rayleigh = 1.0e4,
    ),
    :ra5e4 => higher_ra_settings(:ra5e4),
    :ra1e5 => higher_ra_settings(:ra1e5),
)

is_higher_ra(protocol) = normalize_protocol(protocol) in (:ra5e4, :ra1e5)

function normalize_protocol(value)::Symbol
    protocol = Symbol(lowercase(strip(string(value))))
    haskey(PROTOCOL_SETTINGS, protocol) || throw(ArgumentError(
        "Protocol must be fixed, varying, ra5e4, or ra1e5, got '$value'.",
    ))
    return protocol
end

# Files a worker needs: run file (nothing = default Ra=1e4 run file), expert
# checkpoint, distillation worker directory, terminal-test baselines, and the
# seed base of the eight terminal-test episodes (seed base + episode index, as
# in the Package-8 and Higher-Ra terminal tests).
function protocol_sources(protocol)
    p = normalize_protocol(protocol)
    if is_higher_ra(p)
        source = HigherRaGOStudy.study(p)
        return (
            run_file = source.run_file,
            expert = source.expert,
            worker_directory = joinpath(source.distillation_root, "varying"),
            expert_baseline = source.expert_baseline,
            unactuated_baseline = source.unactuated_baseline,
            evaluation_seed_base = HigherRaGOStudy.HR_MASTER_SEED,
        )
    end
    name = string(p)
    return (
        run_file = nothing,
        expert = joinpath(DISTILLATION_DIRECTORY, "experts", name, "agent.jld2"),
        worker_directory = joinpath(DISTILLATION_DIRECTORY, "worker_results", name),
        expert_baseline = joinpath(PROJECT_ROOT, "Revision", "Baselines", "results", name, "expert.jld2"),
        unactuated_baseline = joinpath(PROJECT_ROOT, "Revision", "Baselines", "results", name, "unactuated.jld2"),
        evaluation_seed_base = Package8Study.P8_MASTER_SEED,
    )
end

function normalize_grouping(value)::Symbol
    grouping = Symbol(lowercase(strip(string(value))))
    grouping in (:gc, :sc) || throw(ArgumentError("Grouping must be gc or sc, got '$value'."))
    return grouping
end

# Same apprentice-initialization and batch-order seeds as the regularized
# replicates (Package 7, Package 8, or Higher-Ra GO/GR study).
function seed_plan(protocol, replicate::Integer)
    p = normalize_protocol(protocol)
    p === :fixed && return Package7Study.seed_plan(replicate)
    p === :varying && return Package8Study.seed_plan(replicate)
    plan = HigherRaGOStudy.seed_plan(replicate)
    return (; replicate = plan.replicate, apprentice_seed = plan.apprentice_seed, batch_seed = plan.batch_seed)
end

group_count(grouping) = normalize_grouping(grouping) === :gc ?
    AGENT_DELTA * VERTICAL_SENSORS : length(CHANNEL_NAMES) * AGENT_DELTA * VERTICAL_SENSORS

# Group numbering follows `get_row_groups` in Expert_Apprentice.jl: the stencil is
# reshaped column-major as (channel, phase, row) for SC and (phase, row) for GC.
# `phase` in 0:3 selects the window columns WINDOW_CENTER + phase + 4k.
function group_coordinates(grouping, index::Integer)
    g = normalize_grouping(grouping)
    1 <= index <= group_count(g) || throw(ArgumentError("Group index $index is outside 1:$(group_count(g))."))
    zero_based = index - 1
    if g === :gc
        phase = zero_based % AGENT_DELTA
        row = zero_based ÷ AGENT_DELTA + 1
        return (channel = nothing, phase, row)
    end
    channel = zero_based % 3 + 1
    phase = (zero_based ÷ 3) % AGENT_DELTA
    row = zero_based ÷ (3 * AGENT_DELTA) + 1
    return (; channel, phase, row)
end

function group_index(grouping; channel = nothing, phase::Integer, row::Integer)
    g = normalize_grouping(grouping)
    0 <= phase < AGENT_DELTA || throw(ArgumentError("phase must be in 0:3."))
    1 <= row <= VERTICAL_SENSORS || throw(ArgumentError("row must be in 1:$VERTICAL_SENSORS."))
    g === :gc && return 1 + phase + AGENT_DELTA * (row - 1)
    channel isa Integer && 1 <= channel <= 3 || throw(ArgumentError("SC groups need channel in 1:3."))
    return channel + 3 * phase + 3 * AGENT_DELTA * (row - 1)
end

# Independent construction of the local (360-entry) input indices of one group.
# The worker asserts that this agrees with `get_row_groups`.
function group_local_indices(grouping, index::Integer)
    coordinates = group_coordinates(grouping, index)
    channels = isnothing(coordinates.channel) ? (1:3) : (coordinates.channel:coordinates.channel)
    columns = [column for column in 1:WINDOW_SIZE if mod(column - WINDOW_CENTER - coordinates.phase, AGENT_DELTA) == 0]
    linear = LinearIndices((3, WINDOW_SIZE, VERTICAL_SENSORS))
    return sort!([linear[channel, column, coordinates.row] for channel in channels for column in columns])
end

function group_label(grouping, index::Integer)
    c = group_coordinates(grouping, index)
    channel = isnothing(c.channel) ? "all_channels" : CHANNEL_NAMES[c.channel]
    return @sprintf("%s_g%02d_row%d_phase%d_%s", lowercase(string(normalize_grouping(grouping))), index, c.row, c.phase, channel)
end

# Reads the frozen, validation-selected candidate of a Package-7/8 configuration
# (for example "go-gc"). Only validation information is used: the returned
# target is the candidate's validation MSE.
function selected_candidate(protocol, configuration::AbstractString)
    is_higher_ra(protocol) && error("--selected is implemented for the Package-7/8 protocols only.")
    settings = PROTOCOL_SETTINGS[normalize_protocol(protocol)]
    path = abspath(joinpath(settings.selection_root, configuration, "analysis", "selected_test_candidate.jld2"))
    isfile(path) || error("Frozen selection is missing: $path")
    selection = JLD2.load(path)
    Bool(selection["frozen_before_test"]) || error("Selection was not frozen before testing: $path")
    Bool(get(selection, "selection_uses_test_data", false)) && error("Selection used test data: $path")
    Symbol(selection["experiment"]) === settings.experiment || error("Unexpected experiment in $path")
    candidate = selection["candidate"]
    string(candidate[:configuration]) == configuration || error("Configuration mismatch in $path")
    group_mask = Bool.(collect(candidate[:group_mask]))
    return (
        path,
        configuration,
        grouping = endswith(configuration, "-gc") ? :gc : :sc,
        groups = findall(group_mask),
        mask = Float32.(collect(candidate[:mask])),
        validation_mse = Float64(candidate[:validation_matching]),
        replicate = Int(candidate[:replicate]),
        update = Int(candidate[:update]),
        threshold_value = Float64(candidate[:threshold_value]),
        regularization_strength = Float64(candidate[:regularization_strength]),
        candidate_id = string(candidate[:candidate_id]),
    )
end

# Groups of the validation-selected GO/GR masks, for orientation in the maps:
# Dict((grouping, group index) => ["GO", ...]). Package 7/8 use the frozen
# selection of each configuration; the Higher-Ra and Simple-NNA studies freeze
# one or several candidates per configuration, of which the sparsest one (the
# standard validation-selected candidate) is used. For the IPPO-style dense
# apprentice the references come from the Simple-NNA (dense-apprentice) study.
function sparsest_frozen_groups(analysis_directory)
    plural = joinpath(analysis_directory, "selected_test_candidates.jld2")
    path = isfile(plural) ? plural : joinpath(analysis_directory, "selected_test_candidate.jld2")
    selection = JLD2.load(path)
    Bool(selection["frozen_before_test"]) && !Bool(get(selection, "selection_uses_test_data", false)) ||
        error("Selection in $path is not a validation-only frozen selection.")
    candidates = haskey(selection, "candidates") ?
        [entry[:candidate] for entry in selection["candidates"]] : [selection["candidate"]]
    sparsest = candidates[argmin([Int(candidate[:active_inputs]) for candidate in candidates])]
    return findall(Bool.(collect(sparsest[:group_mask])))
end

function reference_groups(protocol, architecture = :mat)
    p = normalize_protocol(protocol)
    a = normalize_architecture(architecture)
    references = Dict{Tuple{Symbol, Int}, Vector{String}}()
    for configuration in REFERENCE_CONFIGURATIONS
        method = uppercase(first(split(configuration, "-")))
        grouping = endswith(configuration, "-gc") ? :gc : :sc
        groups = try
            if a === :ippo
                p === :varying || error("Dense-apprentice references exist for Varying IC, Ra=1e4 only.")
                sparsest_frozen_groups(joinpath(SIMPLE_NNA_SELECTION_ROOT, configuration, "analysis"))
            elseif is_higher_ra(p)
                sparsest_frozen_groups(joinpath(PROTOCOL_SETTINGS[p].selection_root, configuration, "analysis"))
            else
                selected_candidate(p, configuration).groups
            end
        catch exception
            @warn "No reference selection for $p $configuration." exception
            Int[]
        end
        for group in groups
            push!(get!(references, (grouping, group), String[]), method)
        end
    end
    return references
end

function atomic_save(path::AbstractString; entries...)
    mkpath(dirname(path))
    temporary = path * ".tmp.$(getpid()).$(time_ns())"
    try
        JLD2.jldopen(temporary, "w") do file
            for (key, value) in pairs(entries)
                file[string(key)] = value
            end
        end
        mv(temporary, path; force = true)
    finally
        isfile(temporary) && rm(temporary; force = true)
    end
    return abspath(path)
end

end
