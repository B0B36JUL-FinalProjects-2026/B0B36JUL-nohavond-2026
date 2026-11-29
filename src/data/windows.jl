const WINDOW_FEATURES = [:log_dt_days, :latitude, :longitude, :depth, :magnitude]

"""
    event_features(df) -> Matrix{Float64}

Příznaky každé události jako matice `5 × n`: `log1p` počtu dní od předchozí
události (u první 0), šířka, délka, hloubka a magnitude.
"""
function event_features(df::DataFrame)
    return permutedims(hcat(log_dt_days(df), df.latitude, df.longitude, df.depth, df.magnitude))
end

"""
    log_dt_days(df) -> Vector{Float64}

`log1p` počtu dní od předchozí události (u první události 0).
"""
function log_dt_days(df::DataFrame)
    ms = Dates.value.(df.time)
    return log1p.([0.0; diff(ms) ./ 86_400_000])
end

"""
    AbstractTarget

Co se z okna posledních `k` událostí predikuje. Hodnoty cíle vrací
[`target_values`](@ref), vybírá se podle typu cíle (multiple dispatch).

- [`Magnitude`](@ref): magnitudo následující události,
- [`TimeToNext`](@ref): čas do následující události.
"""
abstract type AbstractTarget end

"""
    Magnitude()

Cíl: magnitudo následující události.
"""
struct Magnitude <: AbstractTarget end

"""
    TimeToNext()

Cíl: `log1p` počtu dní mezi poslední událostí okna a následující událostí
(stejná transformace jako příznak `log_dt_days`). Kvůli shlukování dotřesů
(Omoriho zákon) na předchozích událostech závisí, na rozdíl od magnituda.
"""
struct TimeToNext <: AbstractTarget end

"""
    target_values(target, df, idx) -> Vector{Float64}

Hodnoty cíle pro události `idx` katalogu `df`.
"""
target_values(::Magnitude, df::DataFrame, idx) = df.magnitude[idx]
target_values(::TimeToNext, df::DataFrame, idx) = log_dt_days(df)[idx]

"""
    target_name(target) -> String

Krátký název cíle, používá se jako název složky s výsledky.
"""
target_name(::Magnitude) = "magnitude"
target_name(::TimeToNext) = "time_to_next"

"""
    target_label(target) -> String

Popisek cíle pro osy grafů.
"""
target_label(::Magnitude) = "Magnitudo"
target_label(::TimeToNext) = "log(1 + dny do další události)"

"""
    WindowedData

Okna posledních `k` událostí a cíl (viz [`AbstractTarget`](@ref)) pro
událost, která po nich následuje.

- `X`: příznaky ve tvaru `příznaky × k × počet oken` (tvar, který bere LSTM ve Flux.jl)
- `y`: hodnota cíle pro následující událost
- `time`, `latitude`, `longitude`: čas a poloha následující události (pro mapy)
"""
struct WindowedData
    X::Array{Float64,3}
    y::Vector{Float64}
    time::Vector{DateTime}
    latitude::Vector{Float64}
    longitude::Vector{Float64}
end

Base.length(w::WindowedData) = length(w.y)

"""
    make_windows(df; k = 10, target = Magnitude()) -> WindowedData

Z chronologicky seřazeného katalogu vytvoří klouzavá okna: z událostí
`i-k, …, i-1` se predikuje cíl `target` pro událost `i` (magnitudo, nebo
čas od události `i-1` do události `i`).

Volá se nad celým katalogem a okna se dělí až potom funkcí
[`chronological_split`](@ref).
"""
function make_windows(df::DataFrame; k::Integer = 10, target::AbstractTarget = Magnitude())
    n = nrow(df)
    n > k || throw(ArgumentError("Katalog má $n událostí, na okno délky $k je potřeba víc než $k."))

    F = event_features(df)
    targets = k+1:n
    X = Array{Float64,3}(undef, size(F, 1), k, length(targets))
    for (j, i) in enumerate(targets)
        X[:, :, j] = F[:, i-k:i-1]
    end

    return WindowedData(X, target_values(target, df, targets), df.time[targets], df.latitude[targets], df.longitude[targets])
end

"""
    flatten_windows(w::WindowedData) -> Matrix{Float64}

Zploští každé okno do jednoho sloupce (`5k × počet oken`) pro modely,
které neumí sekvence (Random Forest, MLP).
"""
flatten_windows(w::WindowedData) = reshape(w.X, :, length(w))