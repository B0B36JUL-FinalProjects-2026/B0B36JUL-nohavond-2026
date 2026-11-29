module EarthquakePredictionJapan

using CSV
using DataFrames
using Dates
using Random
using Statistics
using Distributions: Normal, cdf, pdf, logpdf
import DecisionTree
import GaussianProcesses
import Flux

export GeoBounds, JAPAN, load_catalog, clean_catalog
export DataSplit, chronological_split
export WINDOW_FEATURES, WindowedData, make_windows, flatten_windows
export AbstractTarget, Magnitude, TimeToNext, target_values, target_name, target_label
export Standardizer, fit_standardizer

export AbstractPrediction, ProbabilisticPrediction
export PointPrediction, SamplePrediction, GaussianPrediction, point, interval
export AbstractMetric, MAE, RMSE, CRPS, NLL, Coverage, evaluate

export AbstractQuakeModel, AbstractHead, PointHead, SampleHead, GaussianHead, fit!, predict
export NetworkState, model_state, load_state!
export MeanBaseline, RandomForest, GaussianProcessModel, NetworkModel, MLP, LSTMModel, TemporalAttention

include("data/load.jl")
include("data/windows.jl")
include("data/split.jl")
include("data/scaling.jl")

include("predictions.jl")
include("metrics.jl")

include("models/interface.jl")
include("losses.jl")
include("train_flux.jl")

include("models/baseline.jl")
include("models/forest.jl")
include("models/gp.jl")
include("models/network.jl")
include("models/mlp.jl")
include("models/attention.jl")
include("models/lstm.jl")

end