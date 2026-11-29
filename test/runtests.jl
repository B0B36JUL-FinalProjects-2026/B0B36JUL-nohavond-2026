using EarthquakePredictionJapan
using Test
using Aqua
using Dates

@testset "EarthquakePredictionJapan" begin
    include("test_data.jl")
    include("test_models.jl")

    @testset "Aqua" begin
        # PDMats je v závislostech jen kvůli horní mezi verze: novější PDMats
        # definuje ldiv!, které je nejednoznačné s metodou v GaussianProcesses.jl.
        Aqua.test_all(EarthquakePredictionJapan; stale_deps = (ignore = [:PDMats],))
    end
end