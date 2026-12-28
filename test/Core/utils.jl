using DataDrivenDiffEq
using DataDrivenDiffEq: collocate_data
using DataInterpolations: CubicSpline, LinearInterpolation, QuadraticInterpolation
using LinearAlgebra

@testset "InterpolationMethod inference" begin
    t = collect(0.0:5.0)
    u = @. 1 + 2t
    linear = InterpolationMethod(LinearInterpolation)
    spline = InterpolationMethod(BSplineInterpolation, 3, :Average)

    @test linear isa InterpolationMethod{typeof(LinearInterpolation)}
    @test (@inferred linear(u, t))(2.5) ≈ 6.0
    @test (@inferred spline(u, t)).(t) ≈ u
end

@testset "DataInterpolations reexports" begin
    t = collect(0.0:1.0:5.0)
    model(t, p) = @. p[1] + p[2] * t
    u = model(t, [1.0, 2.0])

    curvefit = Curvefit(u, t, model, [0.5, 1.5])
    @test curvefit.(t) ≈ u

    interpolation = BSplineInterpolation(u, t, 3, :Average)
    approximation = BSplineApprox(u, t, 3, 4, :Average)
    @test interpolation.(t) ≈ u
    @test all(isfinite, approximation.(t))
end

@testset "Optimal Shrinkage" begin
    # Callers pass size(...) extents; Int32 must be accepted on every platform.
    @test DataDrivenDiffEq.optimal_svht(Int32(10), Int32(20)) isa Real
    t = collect(-2:0.01:2)
    U = [cos.(t) .* exp.(-t .^ 2) sin.(2 * t)]
    S = Diagonal([2.0; 3.0])
    V = [sin.(t) .* exp.(-t) cos.(t)]
    A = U * S * V'
    σ = 0.5
    Â = A + σ * randn(401, 401)
    n_1 = norm(A - Â)
    B = optimal_shrinkage(Â)
    optimal_shrinkage!(Â)
    @test norm(A - Â) < n_1
    @test norm(A - B) == norm(A - Â)
end

@testset "Collocation" begin
    x = 0:0.1:10.0
    y = permutedims(x)
    z = ones(1, length(x))
    # This list does not cover all kernels since some
    # are singular
    for m in [
            EpanechnikovKernel(),
            UniformKernel(),
            TriangularKernel(),
            GaussianKernel(),
            LogisticKernel(),
            SigmoidKernel(),
            SilvermanKernel(),
        ]
        ẑ, ŷ, x̂ = collocate_data(y, x, m)
        @test ẑ ≈ z atol = 1.0e-1 rtol = 1.0e-1
        @test ŷ ≈ y atol = 1.0e-1 rtol = 1.0e-1
        @test x̂ ≈ x atol = 1.0e-1 rtol = 1.0e-1
    end

    x = 0:0.1:10.0
    y = permutedims(sin.(x))
    z = permutedims(cos.(x))

    for m in InterpolationMethod.(
            [
                LinearInterpolation,
                QuadraticInterpolation,
                CubicSpline,
            ]
        )
        ẑ, ŷ, x̂ = collocate_data(y, x, m)
        @test ẑ ≈ z atol = 1.0e-1 rtol = 1.0e-1
        @test ŷ ≈ y atol = 1.0e-1 rtol = 1.0e-1
        @test x̂ ≈ x atol = 1.0e-1 rtol = 1.0e-1
    end
end

@testset "Multichannel kernel collocation" begin
    for T in (Float32, Float64)
        t = collect(range(zero(T), T(2); length = 101)) .^ 2 ./ 2
        u = permutedims(hcat(1 .+ 2 .* t, 3 .- t, t .^ 2))
        du = permutedims(hcat(fill(T(2), length(t)), fill(T(-1), length(t)), 2 .* t))

        for kernel in (GaussianKernel(), EpanechnikovKernel())
            du_est, u_est, t_est = collocate_data(u, t, kernel)
            @test du_est ≈ du
            @test u_est[1:2, :] ≈ u[1:2, :]
            @test t_est === t
        end
    end

    @test_throws BoundsError collocate_data(zeros(1, 0), Float64[], GaussianKernel())
    @test_throws SingularException collocate_data(ones(1, 3), [0.0, 1.0, 2.0], QuarticKernel())
end

@testset "Float16 kernel collocation" begin
    t = collect(range(Float16(0), Float16(2); length = 201))
    u = fill(Float16(1024), 1, 201)
    du_est, u_est, _ = collocate_data(u, t, GaussianKernel())
    @test all(isfinite, du_est)
    @test all(isfinite, u_est)
    @test u_est[1, 101] ≈ Float16(1024)
end

@testset "Near-square kernel collocation" begin
    t = collect(range(0.0, 2.0; length = 65))
    slopes = collect(range(-2.0, 2.0; length = 62))
    u = 1 .+ slopes .* transpose(t)
    du = repeat(slopes, 1, length(t))
    for kernel in (GaussianKernel(), EpanechnikovKernel())
        du_est, u_est, t_est = collocate_data(u, t, kernel)
        @test du_est ≈ du
        @test u_est ≈ u
        @test t_est === t
    end
end
