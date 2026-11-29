include("common.jl")
include("plots.jl")

Random.seed!(SEED)

train, val, test = prepare_data()

forest_point = RandomForest(n_trees = 100)
forest_samples = RandomForest(head = SampleHead(), n_trees = 100)

models = [
    "Random Forest" => forest_point,
    "Random Forest + nejistota" => forest_samples,
]

for (name, model) in models
    println("Trénuji: $name")
    fit!(model, train; val)
end

save_results(models, val, test, "random_forest")
save_models("random_forest"; point_model = forest_point, sample_model = forest_samples)

fig = Figure(size = (1100, 450))
truth_vs_prediction_axis!(fig[1, 1], predict(forest_point, test), test.y;
    title = "Random Forest: testovací data", color = :steelblue)
interval_axis!(fig[1, 2], predict(forest_samples, test), test.y; color = :steelblue)
save_figure(fig, "random_forest.png")
