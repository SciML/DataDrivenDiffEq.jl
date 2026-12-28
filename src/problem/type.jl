function _promote(args...)
    _type = promote_type(map(eltype, args)...)
    return map(x -> convert.(_type, x), args)
end

## Utilities

"""
$(SIGNATURES)

Check if the problem has control inputs.
"""
is_autonomous(::AbstractDataDrivenProblem{N, U, C}) where {N, U, C} = U ? false : true

"""
$(SIGNATURES)

Check if the problem is time discrete.
"""
is_discrete(::AbstractDataDrivenProblem{N, U, C}) where {N, U, C} = C == DDProbType(2)

"""
$(SIGNATURES)

Check if the problem is direct.
"""
is_direct(::AbstractDataDrivenProblem{N, U, C}) where {N, U, C} = C == DDProbType(1)

"""
$(SIGNATURES)

Check if the problem is time continuous.
"""
is_continuous(::AbstractDataDrivenProblem{N, U, C}) where {N, U, C} = C == DDProbType(3)

"""
$(SIGNATURES)

Check if the problem is parameterized.
"""
function is_parametrized(x::AbstractDataDrivenProblem{N, U, C}) where {N, U, C}
    return hasfield(typeof(x), :p) && !isempty(x.p)
end

"""
$(SIGNATURES)

Check if the problem has associated measurement times.
"""
has_timepoints(x::AbstractDataDrivenProblem{N, U, C}) where {N, U, C} = !isempty(x.t)

## Concrete Type
"""
$(TYPEDEF)

The `DataDrivenProblem` defines a general estimation problem given measurements, inputs and (in the near future) observations.
Three construction methods are available:

  - `DirectDataDrivenProblem` for direct mappings
  - `DiscreteDataDrivenProblem` for time discrete systems
  - `ContinuousDataDrivenProblem` for systems continuous in time

where all are aliases for constructing a problem.

# Fields

$(FIELDS)

# Signatures

$(SIGNATURES)

# Example

```julia
X, DX, t = data...

# Define a discrete time problem
prob = DiscreteDataDrivenProblem(X)

# Define a continuous time problem without explicit time points
prob = ContinuousDataDrivenProblem(X, DX)

# Define a continuous time problem without explicit derivatives
prob = ContinuousDataDrivenProblem(X, t)

# Define a discrete time problem with an input function as a function
input_signal(u, p, t) = t^2
prob = DiscreteDataDrivenProblem(X, t, input_signal)
```
"""
struct DataDrivenProblem{dType, cType, probType} <:
    AbstractDataDrivenProblem{dType, cType, probType}

    # Data
    """State measurements"""
    X::AbstractMatrix{dType}
    """Time measurements (optional)"""
    t::AbstractVector{dType}

    """Differential state measurements (optional); Used for time continuous problems"""
    DX::AbstractMatrix{dType}
    """Output measurements (optional); Used for direct problems"""
    Y::AbstractMatrix{dType}
    """Input measurements (optional); Used for non-autonomous problems"""
    U::AbstractMatrix{dType}

    """Parameters associated with the problem (optional)"""
    p::AbstractVector{dType}

    """Name of the problem"""
    name::Symbol
end

Base.eltype(::AbstractDataDrivenProblem{T}) where {T} = T

# Internal constructor that is type-stable once cType and probType are known
# This function barrier ensures the inner construction is fully specialized
function _construct_datadrivenproblem(
        ::Val{cType}, ::Val{probType}, dType::Type{T}, X, t, DX, Y, U, p, name
    ) where {cType, probType, T}
    promoted = _promote(X, t, DX, Y, U, p)
    return DataDrivenProblem{T, cType, probType}(promoted..., name)
end

function DataDrivenProblem(
        probType, X, t, DX, Y, U, p; name = gensym(:DDProblem),
        kwargs...
    )
    dType = promote_type(map(eltype, (X, t, DX, Y, U, p))...)
    cType = !isempty(U)
    name = isa(name, Symbol) ? name : Symbol(name)
    # We assume a discrete Problem
    if isnothing(probType)
        probType = DDProbType(2)
        if (isempty(DX) && !isempty(Y))
            probType = DDProbType(1) # Direct problem
        elseif !isempty(DX)
            probType = DDProbType(3) # Continuous
        end
    end

    # Use function barrier with Val types for type stability
    return _construct_datadrivenproblem(
        Val(cType), Val(probType), dType, X, t, DX, Y, U, p, name
    )
end

"""
    remake_problem(problem; kwargs...) -> AbstractDataDrivenProblem

Construct a problem of the same causal kind with selected data replaced.

# Keywords

- `X`, `t`, `DX`, `Y`, `U`, `p`: replacement state, time, derivative, target, control,
  and parameter data. Each defaults to the corresponding data in `problem`.

# Returns

- `AbstractDataDrivenProblem`: a problem with the requested replacements.
"""
function remake_problem(
        d::DataDrivenProblem{<:Any, <:Any, probType};
        X = getfield(d, :X), t = getfield(d, :t), DX = getfield(d, :DX),
        Y = getfield(d, :Y), U = getfield(d, :U), p = getfield(d, :p),
        kwargs...
    ) where {probType}
    return DataDrivenProblem(probType, X, t, DX, Y, U, p; kwargs...)
end

function DataDrivenProblem(probtype, X, t, DX, Y, U::F, p; kwargs...) where {F <: Function}
    # Generate the input as a Matrix

    ts = isempty(t) ? zeros(eltype(X), size(X, 2)) : t

    u_ = hcat(map(i -> U(X[:, i], p, ts[i]), 1:size(X, 2))...)

    return DataDrivenProblem(probtype, _promote(X, t, DX, Y, u_, p)...; kwargs...)
end

function DataDrivenProblem(
        X::AbstractMatrix;
        t::AbstractVector = collect(one(eltype(X)):size(X, 2)),
        DX::AbstractMatrix = Array{eltype(X)}(undef, 0, 0),
        Y::AbstractMatrix = Array{eltype(X)}(undef, 0, 0),
        U::F = Array{eltype(X)}(undef, 0, 0),
        p = Array{eltype(X)}(undef, 0),
        probtype = nothing,
        kwargs...
    ) where {F <: Union{AbstractMatrix, Function}}
    _p = p
    if isdefined(SciMLBase, :unwrap_parameters)
        _p = getproperty(SciMLBase, :unwrap_parameters)(_p)
    end
    if SS.isscimlstructure(_p)
        _p, _, _ = SS.canonicalize(SS.Tunable(), _p)
    end
    return DataDrivenProblem(probtype, X, t, DX, Y, U, _p; kwargs...)
end

function Base.summary(io::IO, x::DataDrivenProblem{N, C, P}) where {N, C, P}
    print(io, "$P DataDrivenProblem{$N} $(x.name)")
    n, m = size(x.X)
    print(io, " in $n dimensions and $m samples")
    is_autonomous(x) ? nothing : print(io, " with controls")
    return
end

function Base.print(io::IO, x::AbstractDataDrivenProblem{N, C, P}) where {N, C, P}
    println(io, "$P DataDrivenProblem{$N} $(x.name)")
    println(io, "Summary")
    n, m = size(x.X)
    println(io, "$m measurements")
    println(io, "$n state(s)")
    n = size(x.DX, 1)
    isempty(x.DX) ? nothing : println("$n differential state(s)")
    n = size(x.Y, 1)
    isempty(x.Y) ? nothing : println("$n observed variable(s)")
    n = size(x.U, 1)
    return isempty(x.U) ? nothing : println(io, "$n control(s)")
end

Base.show(io::IO, x::DataDrivenProblem{N, C, P}) where {N, C, P} = summary(io, x)

## Discrete Constructors
"""
A time discrete `DataDrivenProblem` useable for problems of the form `f(x[i],p,t,u) ↦ x[i+1]`.

$(SIGNATURES)
"""
function DiscreteDataDrivenProblem(X::AbstractMatrix; kwargs...)
    return DataDrivenProblem(X; probtype = DDProbType(2), kwargs...)
end

function DiscreteDataDrivenProblem(X::AbstractMatrix, t::AbstractVector; kwargs...)
    return DataDrivenProblem(X; t = t, probtype = DDProbType(2), kwargs...)
end

function DiscreteDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector, U::AbstractMatrix;
        kwargs...
    )
    return DataDrivenProblem(X; t = t, U = U, probtype = DDProbType(2), kwargs...)
end

function DiscreteDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector, U::Function;
        kwargs...
    )
    return DataDrivenProblem(X; t = t, U = U, probtype = DDProbType(2), kwargs...)
end

## Continuous Constructors
"""
A time continuous `DataDrivenProblem` useable for problems of the form `f(x,p,t,u) ↦ dx/dt`.

$(SIGNATURES)

Automatically constructs derivatives via an additional collocation method, which can be either a collocation
or an interpolation from `DataInterpolations.jl` wrapped by an `InterpolationMethod`.
"""
function ContinuousDataDrivenProblem(X::AbstractMatrix, DX::AbstractMatrix; kwargs...)
    return DataDrivenProblem(X; DX = DX, probtype = DDProbType(3), kwargs...)
end

function ContinuousDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector,
        DX::AbstractMatrix; kwargs...
    )
    return DataDrivenProblem(X; t = t, DX = DX, probtype = DDProbType(3), kwargs...)
end

function ContinuousDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector,
        DX::AbstractMatrix, U::AbstractMatrix; kwargs...
    )
    return DataDrivenProblem(X; t = t, DX = DX, U = U, probtype = DDProbType(3), kwargs...)
end

function ContinuousDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector,
        DX::AbstractMatrix, U::F;
        kwargs...
    ) where {F <: Function}
    return DataDrivenProblem(X; t = t, DX = DX, U = U, probtype = DDProbType(3), kwargs...)
end

function ContinuousDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector,
        collocation = InterpolationMethod(); kwargs...
    )
    dx, x, t = collocate_data(X, t, collocation; kwargs...)
    return DataDrivenProblem(x; t = t, DX = dx, probtype = DDProbType(3), kwargs...)
end

function ContinuousDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector,
        U::AbstractMatrix, collocation; kwargs...
    )
    dx, x, t = collocate_data(X, t, collocation; kwargs...)
    return DataDrivenProblem(x; t = t, DX = dx, U = U, probtype = DDProbType(3), kwargs...)
end

## Direct Constructors
"""
A direct `DataDrivenProblem` useable for problems of the form `f(x,p,t,u) ↦ y`.

$(SIGNATURES)
"""
function DirectDataDrivenProblem(X::AbstractMatrix, Y::AbstractMatrix; kwargs...)
    return DataDrivenProblem(X; Y = Y, probtype = DDProbType(1), kwargs...)
end

function DirectDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector, Y::AbstractMatrix;
        kwargs...
    )
    return DataDrivenProblem(X; t = t, Y = Y, probtype = DDProbType(1), kwargs...)
end

function DirectDataDrivenProblem(
        X::AbstractMatrix, t::AbstractVector, Y::AbstractMatrix, U;
        kwargs...
    )
    return DataDrivenProblem(X; t = t, Y = Y, U = U, probtype = DDProbType(1), kwargs...)
end

Base.length(prob::AbstractDataDrivenProblem) = size(prob.X, 2)
# Special case of Discrete
Base.length(prob::ABSTRACT_DISCRETE_PROB) = size(prob.X, 2) - 1

Base.size(prob::AbstractDataDrivenProblem) = size(prob.X)
Base.size(prob::ABSTRACT_DISCRETE_PROB) = begin
    n, m = size(prob.X)
    return (n, m - 1)
end

"""
$(SIGNATURES)

Returns the name of the `problem`.
"""
get_name(p::AbstractDataDrivenProblem) = getfield(p, :name)

## Utils

"""
$(SIGNATURES)

Return state measurements from the data-driven problem.
"""
function states(p::AbstractDataDrivenProblem, i = :, j = :)
    x = getfield(p, :X)
    return isempty(x) ? x : getindex(x, i, j)
end

function ModelingToolkitBase.parameters(p::AbstractDataDrivenProblem, i = :)
    x = getfield(p, :p)
    return isempty(x) ? x : getindex(x, i)
end

function ModelingToolkitBase.independent_variable(p::AbstractDataDrivenProblem, i = :)
    x = getfield(p, :t)
    return isempty(x) ? x : getindex(x, i)
end

function ModelingToolkitBase.get_dvs(p::ABSTRACT_CONT_PROB, i = :, j = :)
    x = getfield(p, :DX)
    return isempty(x) ? x : getindex(x, i, j)
end

function ModelingToolkitBase.get_dvs(p::ABSTRACT_DIRECT_PROB, i = :, j = :)
    x = getfield(p, :Y)
    return isempty(x) ? x : getindex(x, i, j)
end

function ModelingToolkitBase.get_dvs(p::ABSTRACT_DISCRETE_PROB, i = :, j = :)
    return states(p, i, j)
end

function ModelingToolkitBase.observed(p::AbstractDataDrivenProblem, i = :, j = :)
    x = getfield(p, :Y)
    return isempty(x) ? x : getindex(x, i, j)
end

"""
$(SIGNATURES)

Return control measurements from the data-driven problem.
"""
function controls(p::AbstractDataDrivenProblem, i = :, j = :)
    x = getfield(p, :U)
    return isempty(x) ? x : getindex(x, i, j)
end

function Base.getindex(p::AbstractDataDrivenProblem, i = :, j = :)
    return (
        states(p, i, j),
        parameters(p),
        independent_variable(p, j),
        controls(p, i, j),
    )
end

function _basis_problem_args(b::Basis, p::AbstractDataDrivenProblem)
    X, ps, t, U = get_oop_args(p)
    required = get_f(b).required_parameters
    supplied = length(ps)
    supplied >= required || throw(
        DimensionMismatch(lazy"The basis requires $required parameter values, but the problem supplies $supplied. Pass the numeric values as `p` when constructing the problem.")
    )
    return X, ps, t, U
end

function (b::Basis{<:Any, <:Any})(p::AbstractDataDrivenProblem{<:Any, <:Any, <:Any})
    f = get_f(b)
    return _apply_vec_function(f, get_implicit_data(p), _basis_problem_args(b, p)...)
end

function (b::Basis{<:Any, <:Any})(
        res::AbstractMatrix,
        p::AbstractDataDrivenProblem{<:Any, <:Any, <:Any}
    )
    f = get_f(b)
    return _apply_vec_function!(f, res, get_implicit_data(p), _basis_problem_args(b, p)...)
end

# Check for nans, inf etc
function check_domain(x)
    return @assert all(.~isnan.(x))&&all(.~isinf.(x)) ("One or more measurements contain `NaN` or `Inf`.")
end
function check_lengths(args...)
    return @assert all(map(x -> size(x)[end], args) .== size(first(args))[end]) "One or more measurements are not sized equally."
end

"""
    get_implicit_data(problem)

Return the target matrix fitted by the default data-driven algorithm interface.

Direct problems return `Y`, discrete problems return the next-step states, and
continuous problems return `DX`.
"""
get_implicit_data(x::ABSTRACT_DIRECT_PROB{N, C}) where {N, C} = x.Y
get_implicit_data(x::ABSTRACT_DISCRETE_PROB{N, C}) where {N, C} = x.X[:, 2:end]
get_implicit_data(x::ABSTRACT_CONT_PROB{N, C}) where {N, C} = x.DX

"""
    get_oop_args(problem) -> (X, p, t, U)

Return the arguments used for out-of-place basis evaluation on `problem`.

Discrete problems omit the final sample so that inputs align with next-step targets.
"""
function get_oop_args(x::DataDrivenProblem)
    return map(f -> getfield(x, f), (:X, :p, :t, :U))
end

function get_oop_args(x::DataDrivenProblem{N, C, DDProbType(2)}) where {N, C}
    return (
        x.X[:, 1:(end - 1)],
        x.p,
        x.t[1:(end - 1)],
        x.U[:, 1:(end - 1)],
    )
end

"""
$(SIGNATURES)

Checks if a `DataDrivenProblem` is valid by checking if the data contains `NaN`, `Inf` and
if the number of measurements is consistent.

# Example

```julia
is_valid(problem)
```
"""
function is_valid(x::ABSTRACT_DIRECT_PROB{N, C}) where {N <: Number, C}
    map(check_domain, (x.X, x.Y, x.U, x.t, x.p))
    if C && !isempty(x.t)
        check_lengths(x.X, x.Y, x.U, x.t)
    elseif C
        check_lengths(x.X, x.Y, x.U)
    elseif !C && !isempty(x.t)
        check_lengths(x.X, x.Y, x.t)
    else
        check_lengths(x.X, x.Y)
    end
    return true
end

function is_valid(x::ABSTRACT_DISCRETE_PROB{N, C}) where {N <: Number, C}
    map(check_domain, (x.X, x.U, x.t, x.p))
    if C && !isempty(x.t)
        check_lengths(x.X, x.U, x.t)
    elseif C
        check_lengths(x.X, x.U)
    elseif !C && !isempty(x.t)
        check_lengths(x.X, x.t)
    else
        check_lengths(x.X)
    end
    return true
end

function is_valid(x::ABSTRACT_CONT_PROB{N, C}) where {N <: Number, C}
    map(check_domain, (x.X, x.DX, x.U, x.t, x.p))
    if C && !isempty(x.t)
        check_lengths(x.X, x.DX, x.U, x.t)
    elseif C
        check_lengths(x.X, x.DX, x.U)
    elseif !C && !isempty(x.t)
        check_lengths(x.X, x.DX, x.t)
    else
        check_lengths(x.X, x.DX)
    end
    return true
end

"""
$(SIGNATURES)

Asserts if the given combination of `problem` and `basis` - and optionally a target matrix `dx` for in place evaluation - is
valid in its dimensions. Should only be used for checking explicit evaluation. Can also be used as a shorthand to

```julia
@is_applicable problem # Checks if the problem is well posed in terms of dimensions
@is_applicable problem basis # Checks if the basis can be called with the problem out of place
@is_applicable problem basis dx # Checks if the basis can be called with the problem and matrix dx in place
```
"""
macro is_applicable(problem)
    return :(@assert is_valid($(esc(problem))))
end

macro is_applicable(problem, basis)
    return quote
        if isa($(esc(problem)), ABSTRACT_DIRECT_PROB)
            @assert length(states($(esc(basis)))) == size(observed($(esc(problem))), 1) "Problem and basis need to have same observed size"
        else
            @assert length(states($(esc(basis)))) == size(states($(esc(problem))), 1) "Problem and basis need to have same state size"
        end
        @assert length(controls($(esc(basis)))) == size(controls($(esc(problem))), 1) "Problem and basis need to have same control size"
        @assert length(parameters($(esc(basis)))) <= length(parameters($(esc(problem)))) "Problem and basis need to have consistent parameter size"
    end
end

macro is_applicable(problem, basis, dx)
    return quote
        @is_applicable $(esc(problem)) $(esc(basis))
        lp = length($(esc(problem)))
        n, m = size($(esc(dx)))
        lb = length($(esc(basis)))
        if isa($(esc(problem)), ABSTRACT_DISCRETE_PROB)
            @assert n == lb&&m == lp - 1 "Target array has to be of size ($lb, $lp)"
        else
            @assert n == lb&&m == lp "Target array has to be of size ($lb, $lp)"
        end
    end
end

## AbstractTimeseriesSolution dispatch (was DESolution in SciMLBase v2)

function DataDrivenProblem(
        sol::T; use_interpolation = false,
        kwargs...
    ) where {T <: SciMLBase.AbstractTimeseriesSolution}
    if !SciMLBase.successful_retcode(sol)
        throw(AssertionError("The solution is not successful. Abort."))
        return
    end

    X = Array(sol)
    t = sol.t
    p = sol.prob.p

    p = isa(p, SciMLBase.NullParameters) ? eltype(X)[] : p

    if isdiscrete(sol.alg)
        return DiscreteDataDrivenProblem(X, t; p = p, kwargs...)

    else
        if use_interpolation
            DX = Array(sol(sol.t, Val{1}))
        else
            DX = similar(X)
            if DiffEqBase.isinplace(sol.prob.f)
                foreach(enumerate(eachcol(X))) do (i, xi)
                    @views sol.prob.f(DX[:, i], xi, p, t[i])
                end
            else
                foreach(enumerate(eachcol(X))) do (i, xi)
                    DX[:, i] .= sol.prob.f(xi, p, t[i])
                end
            end
        end

        return ContinuousDataDrivenProblem(X, t; DX = DX, p = p, kwargs...)
    end
end
