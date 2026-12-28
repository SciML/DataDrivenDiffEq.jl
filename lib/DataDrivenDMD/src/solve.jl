# This will get called within init in DataDrivenDiffEq

function DataDrivenDiffEq.get_fit_targets(
        ::A, prob::ABSTRACT_CONT_PROB,
        basis::AbstractBasis
    ) where {
        A <:
        AbstractKoopmanAlgorithm,
    }
    @unpack DX, X, p, t, U = prob

    @assert size(DX, 1) == size(X, 1) "$(A) needs equal number of observed states and differentials for continuous problems!"

    Θ = basis(prob)
    Ỹ = similar(Θ)
    jac = jacobian(basis)
    controls = is_controlled(basis) ? (U,) : ()

    _lift_derivatives!(Ỹ, basis, jac, X, DX, p, t, controls)
    return Θ, Ỹ, DX
end

function _lift_derivatives!(Y, basis, jac, X, DX, p, t, controls)
    return _lift_derivatives_oop!(Y, jac, length(basis), X, DX, p, t, controls)
end

function _lift_derivatives!(
        Y::Matrix{T}, basis::Basis{false}, jac, X::Matrix{T}, DX::Matrix{T},
        p, t::AbstractVector{T}, controls::Union{Tuple{}, Tuple{Matrix{T}}}
    ) where {T <: Union{Float32, Float64}}
    n_x = size(X, 1)
    n_t = length(basis)
    if !isconcretetype(T) || n_x != length(DataDrivenDiffEq.states(basis))
        return _lift_derivatives_oop!(Y, jac, n_t, X, DX, p, t, controls)
    end
    J = JacobianWorkspace(Matrix{T}(undef, n_t, n_x), true)
    return _lift_derivatives_iip!(Y, J, jac, X, DX, p, t, controls)
end

function _lift_derivatives_oop!(Y, jac, n_t, X, DX, p, t, controls, indices = axes(DX, 2))
    for i in indices
        u = map(U -> U[:, i], controls)
        J = reshape(jac(X[:, i], p, t[i], u...), n_t, size(X, 1))
        Y[:, i] .= J * DX[:, i]
    end
    return Y
end

mutable struct JacobianWorkspace{T} <: AbstractVector{T}
    values::Matrix{T}
    compatible::Bool
end

Base.size(J::JacobianWorkspace) = (length(J.values),)
Base.getindex(J::JacobianWorkspace, i::Int) = J.values[i]

function Base.setindex!(J::JacobianWorkspace{T}, value, i::Int) where {T}
    if value isa Union{T, Int}
        J.values[i] = value
    else
        J.compatible = false
    end
    return J
end

function _lift_derivatives_iip!(Y, J, jac, X, DX, p, t, controls)
    x = similar(X, size(X, 1))
    u = map(U -> similar(U, size(U, 1)), controls)
    for i in axes(DX, 2)
        copyto!(x, view(X, :, i))
        for (buf, U) in zip(u, controls)
            copyto!(buf, view(U, :, i))
        end
        jac(J, x, p, t[i], u...)
        # Use the allocating Jacobian when its entries require different arithmetic.
        if !J.compatible
            return _lift_derivatives_oop!(
                Y, jac, size(J.values, 1), X, DX, p, t, controls, i:lastindex(DX, 2)
            )
        end
        mul!(view(Y, :, i), J.values, view(DX, :, i))
    end
    return Y
end

function DataDrivenDiffEq.get_fit_targets(
        ::A, prob::ABSTRACT_DISCRETE_PROB,
        basis::AbstractBasis
    ) where {
        A <:
        AbstractKoopmanAlgorithm,
    }
    # TODO Maybe we could, but this would require X[:, i+2] -> split in three here
    @assert !is_implicit(basis) "$(A) does not support implicit arguments in the basis for discrete problems!"

    @unpack X, p, t, U = prob
    # Lift
    Θ = basis(prob)
    n_b, m = size(Θ)
    Ỹ = zeros(eltype(Θ), n_b, m)

    if is_controlled(basis)
        foreach(1:m) do i
            Ỹ[:, i] .= basis(
                X[:, i + 1], p, t[i + 1],
                U[:, i + 1]
            )
        end
    else
        foreach(1:m) do i
            Ỹ[:, i] .= basis(X[:, i + 1], p, t[i + 1])
        end
    end
    return Θ, Ỹ, X[:, 2:end]
end

## Solve the Koopman
function CommonSolve.solve!(prob::InternalDataDrivenProblem{A}) where {
        A <:
        AbstractKoopmanAlgorithm,
    }
    @unpack alg, basis, testdata, traindata, control_idx, options, problem, kwargs = prob
    @unpack selector = options
    # Check for
    results = alg(prob; kwargs...)

    # Get the best result based on selector
    idx = argmin(map(selector, results))
    best_res = results[idx]
    # Convert to basis
    new_basis = convert_to_basis(best_res, basis, problem, options, control_idx)
    # Build DataDrivenResult
    return DataDrivenSolution(new_basis, problem, alg, results, prob, best_res.retcode)
end

function convert_to_basis(res::KoopmanResult, basis::Basis, prob, options, control_idx)
    @unpack c, k, b = res
    control_idx = map(any, eachrow(control_idx))
    # Build the Matrix
    Θ = zeros(eltype(k), size(c, 1), length(basis))

    if any(control_idx)
        Θ[:, .!control_idx] .= c * Matrix(k)
        Θ[:, control_idx] .= c * b
    else
        Θ .= c * Matrix(k)
    end

    return DataDrivenDiffEq.__construct_basis(Θ, basis, prob, options)
end

function (algorithm::AbstractKoopmanAlgorithm)(
        prob::InternalDataDrivenProblem;
        control_input = nothing, kwargs...
    )
    (; traindata, testdata, control_idx, options) = prob
    (; abstol) = options
    # Preprocess control idx, indicates if any control is active in a single basis atom
    control_idx = map(any, eachrow(control_idx))
    no_controls = .!control_idx

    X̃, _, Z̃ = testdata

    if any(control_idx) && !isempty(X̃)
        X̃, Ũ = X̃[no_controls, :], X̃[control_idx, :]
    else
        X̃, Ũ = X̃, _EMPTY_MATRIX
    end

    return map(traindata) do (X, Y, Z)
        if any(control_idx)
            X_, Y_, U_ = X[no_controls, :], Y[no_controls, :], X[control_idx, :]
        else
            X_, Y_, U_ = X, Y, _EMPTY_MATRIX
        end

        K, B = algorithm(X_, Y_, U_, control_input)
        Q = Y_ * X'
        P = X * X'
        C = Z / Y_
        KoopmanResult(K, B, C, Q, P, X_, Z, U_)
    end
end
