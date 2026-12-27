using DataDrivenDiffEq
using DataDrivenDiffEq: AbstractBasis, get_fit_targets
using DataDrivenDMD
using LinearAlgebra: I, eigen
using Symbolics: @variables
using Test

struct InterfaceKoopman <: DataDrivenDMD.AbstractKoopmanAlgorithm end

function (::InterfaceKoopman)(X::AbstractMatrix, Y::AbstractMatrix)
    return eigen(Y / X), zeros(eltype(X), size(Y, 1), 0)
end

struct OutOfPlaceBasis <: AbstractBasis end

Base.length(::OutOfPlaceBasis) = 1
DataDrivenDiffEq.is_controlled(::OutOfPlaceBasis) = false
(::OutOfPlaceBasis)(prob) = prob.X .^ 2 .* (1 .+ transpose(prob.t))
DataDrivenDiffEq.jacobian(::OutOfPlaceBasis) = (x, p, t) -> (2 * (1 + t)) .* x

@testset "Continuous Koopman fit targets" begin
    @variables x y c
    for T in (Float32, Float64, BigFloat)
        X = T[1 2 3 4; 5 6 7 8]
        DX = T[2 3 4 5; -1 -2 -3 -4]
        t = T[0, 1, 2, 3]
        U = T[2 3 1 4]
        xy = reshape(X[2, :] .* DX[1, :] .+ X[1, :] .* DX[2, :], 1, :)
        yy = reshape(2 .* X[2, :] .* DX[2, :], 1, :)
        cx = U .* DX[1:1, :]

        for controlled in (false, true)
            basis = controlled ?
                Basis([x * y, y^2, c * x], [x, y]; controls = [c]) :
                Basis([x * y, y^2], [x, y])
            prob = controlled ?
                ContinuousDataDrivenProblem(X, t, DX, U) :
                ContinuousDataDrivenProblem(X, t, DX)
            lifted, targets, differentials = get_fit_targets(DMDPINV(), prob, basis)
            @test lifted == basis(prob)
            @test targets ≈ (controlled ? [xy; yy; cx] : [xy; yy])
            @test eltype(targets) === T
            @test differentials === prob.DX
        end
    end

    prob = ContinuousDataDrivenProblem([2.0 3.0], [0.0, 1.0], [4.0 5.0])
    lifted, targets, differentials = get_fit_targets(DMDPINV(), prob, OutOfPlaceBasis())
    @test lifted == [4.0 18.0]
    @test targets == [16.0 60.0]
    @test differentials === prob.DX

    empty_prob = ContinuousDataDrivenProblem(zeros(1, 0), Float64[], zeros(1, 0))
    lifted, targets, differentials = get_fit_targets(DMDPINV(), empty_prob, OutOfPlaceBasis())
    @test size(lifted) == size(targets) == size(differentials) == (1, 0)

    bad_prob = ContinuousDataDrivenProblem([2.0 3.0], [0.0, 1.0], [4.0 5.0; 6.0 7.0])
    @test_throws AssertionError get_fit_targets(DMDPINV(), bad_prob, OutOfPlaceBasis())
end

function (::InterfaceKoopman)(
        X::AbstractMatrix, Y::AbstractMatrix, U::AbstractMatrix
    )
    return eigen(Y / X), zeros(eltype(X), size(Y, 1), size(U, 1))
end

@testset "Generic Koopman algorithm interface" begin
    X = Matrix{Float64}(I, 2, 2)
    Y = [2.0 0.0; 0.0 3.0]
    U = zeros(1, 2)
    B = zeros(2, 1)
    algorithm = InterfaceKoopman()

    K, B0 = algorithm(X, Y)
    @test Matrix(K) == Y
    @test isempty(B0)

    K, B1 = algorithm(X, Y, U)
    @test Matrix(K) == Y
    @test size(B1) == (2, 1)

    K, B2 = algorithm(X, Y, U, B)
    @test Matrix(K) == Y
    @test B2 === B

    K, B3 = algorithm(X, Y, U, nothing)
    @test Matrix(K) == Y
    @test size(B3) == (2, 1)
end
