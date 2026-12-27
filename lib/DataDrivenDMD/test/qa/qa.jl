using SciMLTesting
using DataDrivenDiffEq
using DataDrivenDMD
using JET
using Test

run_qa(
    DataDrivenDMD;
    reexports_allow = (:solve,)
)

@testset "Lifted derivative workspace inference" begin
    @variables x c
    jac = jacobian(Basis([x^2, c * x], [x]; controls = [c]))
    X = [1.0 2.0]
    DX = [3.0 4.0]
    U = [5.0 6.0]
    t = [0.0, 1.0]
    J = DataDrivenDMD.JacobianWorkspace(zeros(2, 1), true)

    @test_opt target_modules = (DataDrivenDMD,) DataDrivenDMD._lift_derivatives_iip!(
        zeros(2, 2), J, jac, X, DX, Float64[], t, (U,)
    )
end
