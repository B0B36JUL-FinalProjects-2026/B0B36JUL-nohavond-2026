"""
    train_network!(network, head, train, val; epochs, batchsize, learning_rate,
                   weight_decay = 0, clip_norm = 1, rng)

Společná trénovací smyčka pro neuronové sítě. Optimalizátor je AdamW
(Adam s oddělenou L2 regularizací vah `weight_decay`, s nulou je to obyčejný
Adam), gradient se před krokem ořízne na normu `clip_norm`. Na konci se
obnoví váhy z epochy s nejnižší validační loss (early stopping).
"""
function train_network!(network, head::AbstractHead, train, val;
    epochs::Integer, batchsize::Integer, learning_rate::Real, rng::AbstractRNG,
    weight_decay::Real = 0, clip_norm::Real = 1)

    X, y = train
    rule = Flux.OptimiserChain(Flux.ClipNorm(clip_norm), Flux.AdamW(; eta = learning_rate, lambda = weight_decay))
    opt_state = Flux.setup(rule, network)
    loader = Flux.DataLoader((X, y); batchsize, shuffle = true, rng)

    history = Float64[]
    val_history = Float64[]
    best_loss = Inf
    best_state = deepcopy(Flux.state(network))

    for _ in 1:epochs
        for (xb, yb) in loader
            grads = Flux.gradient(m -> loss(head, m(xb), yb), network)
            Flux.update!(opt_state, network, grads[1])
        end

        push!(history, loss(head, network(X), y))
        if val !== nothing
            current = loss(head, network(val[1]), val[2])
            push!(val_history, current)
            if current < best_loss
                best_loss = current
                best_state = deepcopy(Flux.state(network))
            end
        end
    end

    val === nothing || Flux.loadmodel!(network, best_state)
    return history, val_history
end