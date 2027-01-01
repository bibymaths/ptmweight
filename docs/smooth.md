# Time-resolved weights

With `weight_time_mode = "smooth"`, each weight gets one value per time point: α(t), and β(t) with
`weight_time_vary = "alpha_beta"`. The constraints hold at every time: the α of a target sum to one, and so do the
β of a regulator.

## The model

One layer has targets k (sites or mRNAs) and regulators j (kinases or TFs). Each regulator has components s: its
base series (s = 0) and its own sites.

$$
A_j(t) = \sum_s \beta_{js}(t)\, X_{js}(t), \qquad
\hat y_k(t) = g\Big(b_k(t) + \sum_{j} \alpha_{kj}(t)\, A_j(t)\Big)
$$

In static mode every weight is the same at every time, and the objective is the Python tool's.

## Why a front

Without a coupling between times, the problem splits into one fit per time point. Each of those fits has more free
weights than data points, so the fit goes to about zero and the weights become arbitrary. ptmweight couples the
times by penalising how much the weights vary:

$$
\Phi_\lambda = F_\text{fit} + \lambda_\alpha F_\alpha + \lambda_\beta F_\beta, \qquad
F_\alpha = \sum_{k,j} \sum_m \Big(\frac{\alpha_{kj}(t_{m+1}) - \alpha_{kj}(t_m)}{\Delta\tau_m}\Big)^2
$$

F_β is defined the same way. No single λ is right for every data set, so ptmweight computes the whole **Pareto
front** of fit against variation, from the static solution (λ = ∞) to nearly free weights. Then it picks one point.

- **λ is dimensionless.** λ = λ̂ · C_fit / C_α, where C_fit and C_α are the curvatures of the two terms. At λ̂ = 1
  the smoothing term is as stiff as the fit. Rescaling the data, changing the time unit or stretching the time
  design leaves the front unchanged (gate A14).
- **The front is adaptive.** Points are added where neighbours are further apart than `weight_time_front_tol` in
  normalised coordinates, up to `weight_time_max_points`. With `alpha_beta` the front is 2-D, over (λ̂_α, λ̂_β).
- **Every point is a KKT point** of `min F_fit subject to F_α ≤ ε_α (, F_β ≤ ε_β)`. The solver is a proximal
  spectral projected gradient method with exact projections. Projected Newton steps finish the points where it
  stalls (gate A9).
- **Time** runs on τ = ln(1 + t/t₁) by default, where t₁ is the first positive time step. With
  `weight_time_metric = "linear"`, τ = t.

## Choosing the point

- `weight_time_select = "cv"` (the default): leave out one interior time at a time and refit at each λ. The
  left-out values are predicted with the weights interpolated linearly in τ and scored with the preset's loss. The
  λ with the lowest mean score is chosen.
- `weight_time_select = "knee"`: Kneedle on the normalised (F_α, F_fit) curve.

The manifest records the rule and the chosen point. At the chosen point, α(t) comes with a band: the min and max
over the accepted starts. Each edge also gets its total variation and its largest step.

## L1 variation: piecewise-constant weights

With `weight_time_variation = "l1"`, variation is measured by |Δα|/Δτ instead of its square. The weights of a point
are then piecewise constant, which answers the question "did this edge change, and when?". λ̂ runs from 0 to 1. At
λ̂ ≥ 1 the solution is exactly the static one (gate A7-L1). The design note is [L1 variation](l1-variation.md).

## Refined numerics

`weight_time_numerics = "refined"` changes only the front, never the static tables. It polishes the static solution
before the front starts. Where two minima coexist, it takes the one with the lower Φ. It ends with a projected
Newton pass over every point. It is slower and opt-in. The default path is unchanged.

## Reading a smooth-mode result

!!! warning "What α(t) means"
    The model is algebraic, with no delays or decay. Part of any α(t) variation may be missing kinetics.
    Cross-validation reduces this but doesn't remove it.

With one observation per target and time, the data alone don't fix α(t). The estimate is the smoothest α(t) that
explains them, and it equals the true α(t) only when the truth is that smoothest explanation. The synthetic
recovery test (gate A8) passes on a layer built to meet that condition (α RMSE 0.023) and fails on one that doesn't
(0.124). On real data, read α(t) as the least-varying weights consistent with the fit.

When nothing can vary over time, for example with one kinase per site and no baseline, the front is the static
point alone, and a Warning says why.

## Outputs

A smooth run writes contract 1.3: the 1.2 tables, which hold the static (λ = ∞) solution, plus `edge_weights_t`,
`regulator_weights_t`, `pareto_front` and `edge_variation`. The workbook gets the matching sheets Alpha(t), Beta(t),
Pareto Front and Edge Variation. The figures add PCA, t-SNE and UMAP embeddings of the edge trajectories, the
front and the fits. See [Outputs](outputs.md).
