"""
    MLP(; head = PointHead(), hidden = [64, 32], epochs = 30, batchsize = 256,
          learning_rate = 1e-3, weight_decay = 0, dropout = 0, seed = 42)

Vícevrstvý perceptron (Flux.jl) nad flattened a standardizovanými okny.

- `weight_decay`: L2 regularizace vah (AdamW), `dropout`: pravděpodobnost
  vynulování neuronu ve skrytých plně propojených vrstvách při tréninku,
- `head = PointHead()`: jeden výstup, trénink přes MSE ([`PointPrediction`](@ref)),
- `head = GaussianHead()`: dva výstupy μ a σ, trénink přes NLL ([`GaussianPrediction`](@ref)).
"""
struct MLP{H<:AbstractHead} <: NetworkModel
    head::H
    hidden::Vector{Int}
    epochs::Int
    batchsize::Int
    learning_rate::Float64
    weight_decay::Float64
    dropout::Float64
    seed::Int
    state::NetworkState
end

function MLP(;
    head::AbstractHead = PointHead(),
    hidden::AbstractVector{<:Integer} = [64, 32],
    epochs::Integer = 30,
    batchsize::Integer = 256,
    learning_rate::Real = 1e-3,
    weight_decay::Real = 0.0,
    dropout::Real = 0.0,
    seed::Integer = 42,
)
    return MLP(head, collect(Int, hidden), epochs, batchsize, learning_rate, weight_decay, dropout, seed, NetworkState())
end

function build_network(m::MLP, n_in::Integer, n_out::Integer, rng::AbstractRNG)
    init = Flux.glorot_uniform(rng)
    dims = [n_in; m.hidden]
    layers = Any[]
    for (a, b) in zip(dims[1:end-1], dims[2:end])
        push!(layers, Flux.Dense(a => b, Flux.relu; init))
        m.dropout > 0 && push!(layers, Flux.Dropout(m.dropout; rng))
    end
    push!(layers, Flux.Dense(dims[end] => n_out; init))
    return Flux.Chain(layers...)
end

network_inputs(m::MLP, data::WindowedData) = Float32.(flatten_windows(m.state.standardizer(data)))

Base.show(io::IO, m::MLP) =
    print(io, "MLP(", join(m.hidden, "→"), ", ", nameof(typeof(m.head)), ", ", network_state(m), ")")