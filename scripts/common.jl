using EarthquakePredictionJapan
using JLD2
using Printf
using Random

const SEED = 42
const K = 10
const INTERVAL = 0.9
const METRICS = [MAE(), RMSE(), CRPS(), NLL(), Coverage(INTERVAL)]

# Cíl predikce se volí argumentem skriptu, např.
#   julia --project=scripts scripts/train_gp.jl time_to_next
# Bez argumentu se predikuje magnitudo.
const TARGETS = Dict(target_name(t) => t for t in (Magnitude(), TimeToNext()))

function parse_target(args)
    isempty(args) && return Magnitude()
    name = lowercase(first(args))
    name == "time" && return TimeToNext()
    haskey(TARGETS, name) ||
        error("Neznámý cíl \"$name\", možnosti: $(join(sort(collect(keys(TARGETS))), ", ")).")
    return TARGETS[name]
end

const TARGET = parse_target(ARGS)
const TARGET_LABEL = target_label(TARGET)

# Výstupy každého cíle mají vlastní podsložku, např. results/time_to_next/.
output_dir(kind) = normpath(joinpath(@__DIR__, "..", kind, target_name(TARGET)))
const MODELS_DIR = output_dir("models")
const FIGURES_DIR = output_dir("figures")
const RESULTS_DIR = output_dir("results")

println("Cíl predikce: $(target_name(TARGET)) ($TARGET_LABEL)")

function prepare_data(; k = K, target = TARGET)
    windows = make_windows(load_catalog(); k, target)
    parts = chronological_split(windows)
    train, val, test = parts.train, parts.val, parts.test
    println("Okna: train $(length(train)), val $(length(val)), test $(length(test))")
    return train, val, test
end

fmt(x::Real) = @sprintf("%.3f", x)
fmt(::Missing) = "–"

function results_table(predictions, y, title; metrics = METRICS, io = stdout)
    println(io, "\n", title)
    println(io, rpad("Model", 28), join(rpad.(string.(metrics), 14)))
    for (name, p) in predictions
        println(io, rpad(name, 28), join(rpad.([fmt(evaluate(m, p, y)) for m in metrics], 14)))
    end
end

function save_results(models, val, test, run_name)
    val_predictions = [name => predict(model, val) for (name, model) in models]
    test_predictions = [name => predict(model, test) for (name, model) in models]

    report(io) = begin
        results_table(val_predictions, val.y, "Validační data"; io)
        results_table(test_predictions, test.y, "Testovací data"; io)
    end
    report(stdout)

    mkpath(RESULTS_DIR)
    open(report, joinpath(RESULTS_DIR, "$run_name.txt"), "w")
    jldsave(joinpath(RESULTS_DIR, "$run_name.jld2");
        names = first.(models),
        val_predictions = Dict(val_predictions), test_predictions = Dict(test_predictions),
        val_y = val.y, test_y = test.y)
end

# Neuronové sítě se ukládají jen jako Flux.state a parametry škálování
# (viz model_state), ostatní modely celé.
saved_form(m::NetworkModel) = model_state(m)
saved_form(m::AbstractQuakeModel) = m

function save_models(run_name; models...)
    mkpath(MODELS_DIR)
    file = joinpath(MODELS_DIR, "$run_name.jld2")
    jldsave(file; k = K, target = target_name(TARGET), (name => saved_form(m) for (name, m) in models)...)
end
