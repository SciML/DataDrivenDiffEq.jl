using DataDrivenDiffEq
using DataDrivenSR
using Symbolics: @variables
using SymbolicRegression
using Test
using StableRNGs
using StatsAPI: r2, rss

rng = StableRNG(42)
X = rand(rng, 2, 50)

@testset "Simple" begin
    alg = DataDrivenSR.EQSearch(
        eq_options = SymbolicRegression.Options(
            operators = SymbolicRegression.OperatorEnum(1 => (sin, exp), 2 => (*,)),
            maxdepth = 2,
            seed = 42,
            verbosity = -1, progress = false
        )
    )
    f(x) = [sin(x[1]); exp(x[2])]
    Y = hcat(map(f, eachcol(X))...)
    prob = DirectDataDrivenProblem(X, Y)
    res = solve(prob, alg)
    @test r2(res) >= 0.95
    @test rss(res) <= 1.0e-5
end

@testset "Direct problem with unused basis parameter" begin
    @variables x a b
    X = reshape(collect(range(0.1, 1.0; length = 20)), 1, :)
    problem = DirectDataDrivenProblem(X, 2 .* X; p = [2.0])
    basis = Basis([a * x], [x]; parameters = [a, b])
    options = SymbolicRegression.Options(
        operators = SymbolicRegression.OperatorEnum(1 => (), 2 => (+, *)),
        deterministic = true, seed = 42, save_to_file = false,
        verbosity = 0, progress = false
    )
    result = solve(problem, basis, EQSearch(eq_options = options))
    @test DataDrivenDiffEq.is_converged(result)
    @test rss(result) <= 1.0e-12
    @test first(get_parameter_values(get_basis(result))) == 2.0
end

@testset "Univariate" begin
    alg = DataDrivenSR.EQSearch(
        eq_options = SymbolicRegression.Options(
            operators = SymbolicRegression.OperatorEnum(1 => (sin, exp), 2 => (*,)),
            maxdepth = 2,
            seed = 42,
            verbosity = -1, progress = false
        )
    )

    Y = sin.(X[1:1, :])
    prob = DirectDataDrivenProblem(X, Y)
    res = solve(prob, alg)
    @test r2(res) >= 0.95
    @test rss(res) <= 1.0e-5
end

@testset "Lifted" begin
    alg = DataDrivenSR.EQSearch(
        eq_options = SymbolicRegression.Options(
            operators = SymbolicRegression.OperatorEnum(1 => (sin, exp), 2 => (+,)),
            maxdepth = 2,
            seed = 42,
            verbosity = -1, progress = false
        )
    )

    f(x) = [sin(x[1] .^ 2); exp(x[2] * x[1])]
    Y = hcat(map(f, eachcol(X))...)

    @variables x y
    basis = Basis([x; y; x^2; y^2; x * y], [x; y])
    prob = DirectDataDrivenProblem(X, Y)
    res = solve(prob, basis, alg)
    @test r2(res) >= 0.95
    @test rss(res) <= 1.0e-5
end

@testset "Continuous problem with unused source parameters" begin
    @variables t x(t)
    X = reshape(collect(range(0.1, 1.0; length = 20)), 1, :)
    problem = ContinuousDataDrivenProblem(X, X; p = [2.0, 3.0])
    basis = Basis([x], [x]; iv = t)
    options = SymbolicRegression.Options(
        operators = SymbolicRegression.OperatorEnum(1 => (), 2 => (+, *)),
        deterministic = true, seed = 42, save_to_file = false,
        verbosity = 0, progress = false
    )
    result = solve(problem, basis, EQSearch(eq_options = options))
    @test DataDrivenDiffEq.is_converged(result)
    @test rss(result) <= 1.0e-12
end
