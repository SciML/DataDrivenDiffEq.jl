module DataDrivenSR

import DataDrivenDiffEq
using DataDrivenDiffEq: AbstractDataDrivenAlgorithm, AbstractDataDrivenResult, Basis,
    DDReturnCode, DataDrivenCommonOptions, DataDrivenSolution, Difference,
    InternalDataDrivenProblem, get_parameter_values, implicit_variables, states

using CommonSolve: CommonSolve
using DocStringExtensions: FIELDS, TYPEDEF
import ModelingToolkitBase
using ModelingToolkitBase: equations, get_iv, parameters, setdefault, toparam
using Parameters: @unpack, @with_kw
using Statistics: mean
using StatsAPI: StatsAPI, r2
using Symbolics: Symbolics, Differential, Num, substitute

import SymbolicRegression
# Reexported so that `using DataDrivenSR` on its own is enough to configure `EQSearch`,
# the way the tutorials do (`eq_options = SymbolicRegression.Options(...)`). Approved via
# `reexports_allow` in test/qa/qa.jl; the rest of the SymbolicRegression surface stays
# behind `using SymbolicRegression`.
using SymbolicRegression: Options
export SymbolicRegression, Options

"""
$(TYPEDEF)
Options for using SymbolicRegression.jl within the `solve` function.
Automatically creates [`Options`](https://docs.sciml.ai/SymbolicRegression/stable/api/#Options) with the given specification.
Sorts the operators stored in `functions` into unary and binary operators on conversion.

# Keywords

- `weights`: optional observation weights with the shape of the target data.
- `numprocs`: number of worker processes created for multiprocessing.
- `procs`: already allocated worker process IDs.
- `addprocs_function`: replacement for `Distributed.addprocs` when workers are
  allocated by a scheduler.
- `parallelism`: `:serial`, `:multithreading`, or `:multiprocessing`.
- `runtests::Bool`: whether SymbolicRegression runs its environment checks first.
- `eq_options`: [`SymbolicRegression.Options`] used by equation search.

# Returns

Return an algorithm object usable with the common `solve` interface. The solver
returns a [`DataDrivenSolution`](@ref) containing the selected symbolic basis.

# Fields

$(FIELDS)

# Examples

```julia
using DataDrivenSR
using SymbolicRegression: OperatorEnum, Options

algorithm = EQSearch(
    eq_options = Options(operators = OperatorEnum(1 => (sin,), 2 => (+, *)))
)
```
"""
@with_kw struct EQSearch <: AbstractDataDrivenAlgorithm
    "Optionally weight the loss for each y by this value (same shape as y)"
    weights::Union{AbstractMatrix, AbstractVector, Nothing} = nothing
    "The number of processes to use, if you want `equation_search` to set this up automatically."
    numprocs = nothing
    "If you have set up a distributed run manually with procs = addprocs() and @everywhere, pass the procs to this keyword argument."
    procs::Union{Vector{Int}, Nothing} = nothing
    "If using multiprocessing (parallelism=:multithreading), and are not passing procs manually, then they will be allocated dynamically using addprocs. However, you may also pass a custom function to use instead of addprocs. This function should take a single positional argument, which is the number of processes to use, as well as the lazy keyword argument. For example, if set up on a slurm cluster, you could pass addprocs_function = addprocs_slurm, which will set up slurm processes."
    addprocs_function::Union{Function, Nothing} = nothing
    "What parallelism mode to use. The options are :multithreading, :multiprocessing, and :serial. Multithreading uses less memory, but multiprocessing can handle multi-node compute. If using :multithreading mode, the number of threads available to Julia are used. If using :multiprocessing, numprocs processes will be created dynamically if procs is unset. If you have already allocated processes, pass them to the procs argument, and they will be used. You may also pass a string instead of a symbol."
    parallelism::Union{String, Symbol} = :serial
    "Whether to run (quick) tests before starting the search, to see if there will be any problems during the equation search related to the host environment"
    runtests::Bool = true
    "Options for `equation_search`"
    eq_options::SymbolicRegression.Options = SymbolicRegression.Options(
        operators = SymbolicRegression.OperatorEnum(1 => (), 2 => ())
    )
end

struct SRResult{H, P, T} <: AbstractDataDrivenResult
    "The resulting basis"
    basis::Basis
    "The Hall of Fame"
    halloffame::H
    """The Paretofrontier"""
    paretofrontier::P
    # Statistical-model results
    """Residual sum of squares"""
    rss::T
    """Loglikelihood"""
    loglikelihood::T
    """Nullloglikelihood"""
    nullloglikelihood::T
    """Degrees of freedom"""
    dof::Int
    """Number of observations"""
    nobs::Int
    """Returncode"""
    retcode::DDReturnCode
end

function SRResult(prob, hof, paretos)
    @unpack basis, problem = prob
    bs = convert_to_basis(paretos, prob)
    ps = get_parameter_values(bs)
    problem = DataDrivenDiffEq.remake_problem(problem, p = ps)
    y = DataDrivenDiffEq.get_implicit_data(problem)
    rss = sum(abs2, y .- bs(problem))
    dof = length(ps)
    nobs = prod(size(y))
    ll = iszero(rss) ? convert(eltype(rss), Inf) : -nobs / 2 * log(rss / nobs)
    ll0 = -nobs / 2 * log.(sum(abs2, y .- mean(y, dims = 2)[:, 1]) / nobs)
    return SRResult(
        bs, hof, paretos,
        rss, ll, ll0, dof, nobs,
        DDReturnCode(1)
    )
end

is_success(k::SRResult) = getfield(k, :retcode) == DDReturnCode(1)

# StatsAPI interface
StatsAPI.coef(x::SRResult) = get_parameter_values(getfield(x, :basis))

StatsAPI.rss(x::SRResult) = getfield(x, :rss)

StatsAPI.dof(x::SRResult) = getfield(x, :dof)

StatsAPI.nobs(x::SRResult) = getfield(x, :nobs)

StatsAPI.loglikelihood(x::SRResult) = getfield(x, :loglikelihood)

StatsAPI.nullloglikelihood(x::SRResult) = getfield(x, :nullloglikelihood)

StatsAPI.r2(x::SRResult) = r2(x, :CoxSnell)

function collect_numerical_parameters(eq, options = DataDrivenCommonOptions())
    ps = Any[]
    eqs = map(eq) do eqi
        _collect_numerical_parameters!(ps, eqi, options)
    end
    return eqs, ps
end

function _collect_numerical_parameters!(ps::AbstractVector, eq, options)
    if Symbolics.iscall(eq)
        args_ = map(Symbolics.arguments(eq)) do (eqi)
            _collect_numerical_parameters!(ps, eqi, options)
        end
        return Symbolics.operation(eq)(args_...)
    elseif isa(eq, Number)
        pval = round(eq, options.roundingmode, digits = options.digits)
        # We do not collect zeros or ones
        iszero(pval) && return zero(eltype(pval))
        (abs(pval) ≈ 1) & return sign(pval) * one(eltype(pval))
        p_ = Symbolics.variable(:p, length(ps) + 1)
        p_ = setdefault(p_, pval)
        p_ = toparam(p_)
        push!(ps, p_)
        return p_
    else
        return eq
    end
end

function convert_to_basis(paretofrontier, prob)
    @unpack alg, basis, problem, options = prob
    @unpack eq_options = alg
    @unpack maxiters, eval_expresssion, generate_symbolic_parameters, digits,
        roundingmode = options

    eqs_ = map(paretofrontier) do dom
        SymbolicRegression.node_to_symbolic(dom[end].tree, eq_options)
    end

    # Substitute with the basis elements
    atoms = map(xi -> xi.rhs, equations(basis))

    subs = Dict(
        [
            Symbolics.variable(Symbol("x$(i)"); T = Number) => x
                for (i, x) in enumerate(atoms)
        ]...
    )

    eqs, ps = collect_numerical_parameters(eqs_)
    eqs = map(Base.Fix2(substitute, subs), eqs)

    # Get the lhs
    causality, dt = DataDrivenDiffEq.assert_lhs(problem)

    xs = states(basis)

    # Else just keep equations, since its a direct problem
    if causality == :continuous
        d = Differential(get_iv(basis))
        eqs = [d(xs[i]) ~ eq for (i, eq) in enumerate(eqs)]
    elseif causality == :discrete
        d = Difference(get_iv(basis), dt = dt)
        eqs = [d(xs[i]) ~ eq for (i, eq) in enumerate(eqs)]
    else
        phi = [Symbolics.variable(Symbol("φ"), i) for i in 1:length(eqs)]
        eqs = [phi[i] ~ eq for (i, eq) in enumerate(eqs)]
    end

    ps_ = parameters(basis)
    @unpack p = problem

    p_new = map(zip(ps_, p)) do (symbol, value)
        Num(setdefault(symbol, value))
    end

    return Basis(
        eqs, states(basis),
        parameters = [p_new; ps], iv = get_iv(basis),
        controls = DataDrivenDiffEq.controls(basis),
        observed = ModelingToolkitBase.observed(basis),
        implicits = implicit_variables(basis),
        name = gensym(:Basis),
        eval_expression = eval_expresssion
    )
end

# apply the algorithm on each dataset
function (x::EQSearch)(ps::InternalDataDrivenProblem{EQSearch}, X, Y)
    @unpack problem, testdata, options = ps
    @unpack maxiters, abstol = options
    @unpack weights, eq_options, numprocs, procs, parallelism, runtests = x

    hofs = SymbolicRegression.equation_search(
        X, Y;
        niterations = maxiters,
        weights = weights,
        options = eq_options,
        numprocs = numprocs,
        procs = procs, parallelism = parallelism,
        runtests = runtests
    )

    # We always want something which is a vector or tuple
    hofs = !isa(hofs, AbstractVector) ? [hofs] : hofs

    # Evaluate over the full training data
    paretos = map(enumerate(hofs)) do (i, hof)
        SymbolicRegression.calculate_pareto_frontier(hof)
    end

    return SRResult(ps, hofs, paretos)
end

function CommonSolve.solve!(ps::InternalDataDrivenProblem{EQSearch})
    @unpack alg, basis, testdata, traindata, kwargs = ps
    @unpack weights, numprocs, procs, addprocs_function, parallelism, runtests,
        eq_options = alg
    @unpack traindata, testdata, basis, options = ps
    @unpack maxiters, eval_expresssion, generate_symbolic_parameters,
        digits, roundingmode, selector = options
    @unpack problem = ps

    results = map(traindata) do (X, Y)
        alg(ps, X, Y)
    end

    idx = argmin(map(selector, results))
    best_res = results[idx]

    return DataDrivenSolution(best_res.basis, problem, alg, results, ps, best_res.retcode)
end

export EQSearch

end # module
