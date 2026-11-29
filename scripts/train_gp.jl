include("common.jl")
include("plots.jl")

Random.seed!(SEED)

train, val, test = prepare_data()

gp_point = GaussianProcessModel(head = PointHead())
gp_gauss = GaussianProcessModel(head = GaussianHead())

models = [
    "Gaussovský proces (GP)" => gp_point,
    "GP + nejistota" => gp_gauss,
]

for (name, model) in models
    println("Trénuji: $name")
    fit!(model, train; val)
end

save_results(models, val, test, "gp")
save_models("gp"; point_model = gp_point, gauss_model = gp_gauss)

fig = Figure(size = (1100, 450))
truth_vs_prediction_axis!(fig[1, 1], predict(gp_point, test), test.y;
    title = "Gaussovský proces: testovací data", color = :seagreen)
interval_axis!(fig[1, 2], predict(gp_gauss, test), test.y; color = :seagreen)
save_figure(fig, "gp.png")
