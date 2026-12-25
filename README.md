# Crumble.jl

I translated Williams’s R package [`crumble`](https://cran.r-project.org/package=crumble) to Julia. In `Crumble.jl` we can estimate natural, organic, randomized interventional and recanting-twin effects. In each case we estimate two functionals and subtract. For each functional we fit the outcome regressions and the Riesz representers in sequence and use a one-step estimator with cross-fitting.

## Status

I rebuilt this package on 2026-09-28. Please discard all estimates from earlier versions.
What did we get for the Riesz representers? Just random numbers. The outcome regressions
also ignored the shifts in treatment.

The current version is checked against the exact truth of an all-binary DGP with a
treatment-affected mediator-outcome confounder (the `medoutcon` vignette's), where
every functional can be computed by enumeration (`validation/`).

**The influence functions are correct.** With every nuisance replaced by its true
value (`validation/oracle.jl`), all estimands are unbiased and the IF standard error
matches the sampling sd: coverage 0.944-0.957 at n = 1000 (1000 replications) and
0.93-0.96 at n = 5000 (500). The cross-unit dependence created by the Z' permutation
is negligible.

**The nuisance fits decide the rest.** With nonparametric fits (`learners =
["saturated"]`, `riesz = :linear, riesz_basis = :saturated`) the estimator is
unbiased with coverage 0.94-0.955 at n = 1000, recanting-twin paths included:

| effect | n | truth | bias | sd | mean se | coverage |
|---|---|---|---|---|---|---|
| RT direct | 1000 | -0.0645 | -0.0002 | 0.0508 | 0.0508 | 0.940 |
| RT indirect | 1000 | -0.0252 | -0.0029 | 0.0317 | 0.0325 | 0.955 |
| RT ATE | 1000 | -0.0834 | -0.0009 | 0.0379 | 0.0381 | 0.945 |
| RT p2 (A->Z->Y) | 1000 | -0.0165 | 0.0008 | 0.0214 | 0.0229 | 0.950 |

**Network representers: the R defaults are not used.** R crumble's network uses
dropout 0.1 and weight decay 0.01. Both shrink the fitted representers toward zero:
on an n = 5000 sample their means were 0.81-0.87 where they must be 1, with a slope
of 0.66-0.89 on the true representer. The one-step correction is then only partly
applied, which left bias (the RT path p2 recovered half its value) and standard
errors up to 20% too small (coverage 0.88-0.95; `validation/results/*_Rdefaults.csv`).
The defaults here are dropout 0 and weight decay 0, which on the same sample give
means 1.005-1.013 and slopes 0.96-1.07, as good as the exact saturated fit
(`validation/alpha_quality.jl`). A Monte Carlo run of the estimator with these
defaults has not yet been completed; until it is, the nonparametric fits above are
the validated configuration for discrete data.

Four departures from the R package, each deliberate:

- **Mini-batch weights.** In the Riesz loss the R code multiplies the full-sample
  weight vector by a mini-batch of outputs, which broadcasts to an `n x batch`
  matrix and so weights every observation by the mean weight. Here each batch uses
  its own observations' weights.
- **Network regularisation.** Dropout 0 and weight decay 0 by default, for the
  reason above; `sequential_module(dropout = 0.1)` and
  `crumble_control(weight_decay = 0.01)` restore R's settings.
- **Default shifts.** With a single 0/1 treatment, omitted `d0`/`d1` default to
  setting it to 0 and 1. (In R an omitted shift leaves the treatment unchanged and
  every effect is zero.)
- **Learners.** One outcome learner is fitted, `"glm"` (the R default) or
  `"saturated"` (cell means, nonparametric for discrete regressors); there is no
  super learner.

It adds a closed-form Riesz option (`riesz = :linear`, with `riesz_basis = :saturated`
the exact empirical representer for discrete data) and a representer bound
(`alpha_cap`), for which see the next section.

## Weak overlap

Say we shift treatment and need the representer at a covariate pattern we never observed in the training fold. We get rewarded for increasing its value there. Where do we pay a penalty? Only at the observed patterns. So the loss has no minimizer and we can get arbitrarily large fitted values. In the validation example with n = 1000 we expect about two observations per training fold in the cell where the true fourth-stage representer for the interventional direct effect reaches 45. Without a bound we got several thousand. Using the network settings in R we missed the truth by more than 0.3 in 107 of 200 replications. I would check `result.alpha_r` and `result.alpha_n` and use `alpha_cap` to bound them if we have little overlap.

## Usage

```julia
using Crumble, DataFrames

result = crumble(df, ["A"];
                 outcome = "Y", mediators = ["M"], moc = ["Z"],
                 covar = ["W1", "W2", "W3"], effect = "RI",
                 control = crumble_control(alpha_cap = 100.0))
result.estimates["ride"]      # randomized interventional direct effect
```

`effect` is `"N"`, `"O"`, `"RI"` or `"RT"`; `"RI"` and `"RT"` need `moc`.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/xiangao/Crumble.jl")
```

Documentation: https://xiangao.github.io/Crumble.jl/
