# Natrénuje všechny modely a udělá souhrnné srovnání pro zvolené cíle.
#
#   julia --project=scripts scripts/run_all.jl                 # oba cíle
#   julia --project=scripts scripts/run_all.jl time_to_next    # jen jeden cíl
#
# Každý skript běží v samostatném procesu Julie, protože definuje vlastní
# konstanty a v jedné session by se navzájem přepisovaly.

const SCRIPTS = ["train_baseline.jl", "train_forest.jl", "train_gp.jl",
    "train_mlp.jl", "train_lstm.jl", "compare.jl"]
const ALL_TARGETS = ["magnitude", "time_to_next"]

targets = isempty(ARGS) ? ALL_TARGETS : ARGS
julia = Base.julia_cmd()
project = @__DIR__

for target in targets, script in SCRIPTS
    println("\n=== $target: $script ===")
    run(`$julia --project=$project $(joinpath(@__DIR__, script)) $target`)
end
