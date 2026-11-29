"""
    GaussianProcessModel(; head = GaussianHead(), ard = false, iterations = 50)

Gaussovský proces (GaussianProcesses.jl) nad flattened a standardizovanými okny.
Má konstantní střední hodnotu a squared exponential jádro. Střední hodnota,
délková škála, rozptyl signálu a rozptyl šumu se volí maximalizací marginální
věrohodnosti (nejvýš `iterations` kroků L-BFGS).

- `ard = false`: jedna délková škála pro všechny příznaky (`SEIso`),
  `ard = true`: vlastní délková škála pro každý příznak (`SEArd`),
- `head = PointHead()`: posteriorní střední hodnota ([`PointPrediction`](@ref)),
- `head = GaussianHead()`: prediktivní rozdělení včetně šumu ([`GaussianPrediction`](@ref)).

Přesný GP má složitost O(n³) v počtu trénovacích oken, na tomto katalogu
(~2 600 oken) to ještě jde.
"""
mutable struct GaussianProcessModel{H<:AbstractHead} <: AbstractQuakeModel
    head::H
    ard::Bool
    iterations::Int
    standardizer::Union{Nothing,Standardizer}
    gp::Union{Nothing,GaussianProcesses.GPE}
end

GaussianProcessModel(; head::AbstractHead = GaussianHead(), ard::Bool = false, iterations::Integer = 50) =
    GaussianProcessModel(head, ard, iterations, nothing, nothing)

gp_features(m::GaussianProcessModel, data::WindowedData) = flatten_windows(m.standardizer(data))

function gp_kernel(m::GaussianProcessModel, n_features::Integer, log_σ::Real)
    # Počáteční délková škála √d odpovídá typické vzdálenosti standardizovaných vstupů.
    log_ℓ = log(sqrt(n_features))
    return m.ard ? GaussianProcesses.SEArd(fill(log_ℓ, n_features), log_σ) :
                   GaussianProcesses.SEIso(log_ℓ, log_σ)
end

function fit!(m::GaussianProcessModel, train::WindowedData; val::Union{Nothing,WindowedData} = nothing)
    m.standardizer = fit_standardizer(train)
    X = gp_features(m, train)
    log_σ = log(std(train.y))
    m.gp = GaussianProcesses.GP(X, train.y, GaussianProcesses.MeanConst(mean(train.y)),
        gp_kernel(m, size(X, 1), log_σ), log_σ)
    GaussianProcesses.optimize!(m.gp; iterations = m.iterations)
    return m
end

function predict(m::GaussianProcessModel, data::WindowedData)
    m.gp === nothing && error("Model ještě není natrénovaný, zavolej nejdřív fit!(model, train).")
    μ, σ² = GaussianProcesses.predict_y(m.gp, gp_features(m, data))
    return gp_prediction(m.head, μ, σ²)
end

gp_prediction(::PointHead, μ, _) =PointPrediction(μ)
gp_prediction(::GaussianHead, μ, σ²) = GaussianPrediction(μ, sqrt.(σ²))

function Base.show(io::IO, m::GaussianProcessModel)
    state = m.gp === nothing ? "nenatrénovaný" : "natrénovaný"
    print(io, "GaussianProcessModel(", m.ard ? "SEArd" : "SEIso", ", ", nameof(typeof(m.head)), ", ", state, ")")
end
