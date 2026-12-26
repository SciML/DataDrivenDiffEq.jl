using PrecompileTools: @compile_workload, @setup_workload

@setup_workload begin
    t = collect(range(0.0, 1.0; length = 10))
    X = permutedims(hcat(t, t .^ 2))
    u = [1.0, 2.0]
    p = Float64[]

    @compile_workload begin
        @variables x y
        vars = [x, y]
        basis = Basis(monomial_basis(vars, 2), vars)
        polynomial_basis(vars, 2)
        basis(u, p, 0.0)
        basis(DirectDataDrivenProblem(X, X))

        DiscreteDataDrivenProblem(X)
        ContinuousDataDrivenProblem(X, t)
        ContinuousDataDrivenProblem(X, t, GaussianKernel())
    end
end
