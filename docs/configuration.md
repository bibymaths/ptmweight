# Configuration

## The Python tools' settings

ptmweight reads the same config files as the Python tools, with the same keys:

- KinOpt: `config.toml` with `[paths]`, `[kinopt]` and `[kinopt.modes.local]`, or a study's `kinopt.toml`;
- TFOpt: `config.toml` or a study's `tfopt.toml`, with `[tfopt]`.

Every setting of KinOpt 0.14.0's and TFOpt 0.4.0's `RunConfig` is ported with its name, default and validation
message. The exceptions are the controls listed below under refused settings. For what each setting does, see the
tools' own documentation: [KinOpt](https://bibymaths.github.io/KinOpt/Documentation/configuration.html),
[TFOpt](https://bibymaths.github.io/TFOpt/).

```toml
# KinOpt example (ptmweight kinopt example demo)
[paths]
data_dir    = "data"
results_dir = "results"

[kinopt]
input1     = "input1.csv"
network    = "network"
ids        = "ids.csv"
time_unit  = "min"
value_type = "linear_fc"
n_starts   = 4

[kinopt.modes.local]
method    = "scipy-slsqp"
loss_type = "weighted"
```

The two presets differ in these settings:

| | `kinopt` | `tfopt` |
|---|---|---|
| Edges | ptmweave `enzyme->site`, sign +1, onto a phospho site | ptmweave `tf->gene` |
| Losses | `base`, `weighted` (default), `softl1`, `cauchy`, `arctan` | 0 MSE, 1 MAE, 2 soft L1, 3 Cauchy, 4 arctan, 5 elastic net (default), 6 Tikhonov |
| `prediction_transform` default | `none` | `clip` |
| α prior | `alpha_prior`, `alpha_prior_strength` | — |
| Missing regulator data | `kinase_data_fallback`, `estimate_missing_kinases`, `control_protein` | `tf_data_fallback`, `fill_gaps` |
| Starts | `init_strategy = "hybrid"`, `n_starts = 64` | uniform(0.25, 0.75) then random or jitter, `n_starts = 64` |
| SLSQP accuracy | 1e-12 | `tol` (default 1e-10) |

ptmweight never changes an input silently. Every dropped row, edge or target, and every filled value, produces a
Warning. Warnings are listed in the manifest and in `RunResult.warnings`.

### Refused settings

A config that asks for one of these is refused, with a message naming the Python version that still has it:

- the JAXopt methods: `lbfgsb`, `projected-gradient`, `non-negative`, `unconstrained`;
- the legacy controls: `loss_version = 1`, `legacy_scale`, `ms_alignment = "legacy_position"`,
  `tf_protein_source = "legacy_first_site"`, `input4`, `kinopt.inputs.legacy`.

## Smooth-mode settings

These are ptmweight's own settings, shared by both presets. They go in `[kinopt]` or `[tfopt]`:

| Setting | Default | Values |
|---|---|---|
| `weight_time_mode` | `"static"` | `"static"`, `"smooth"` |
| `weight_time_vary` | `"alpha"` | `"alpha"` (β shared over time), `"alpha_beta"` |
| `weight_time_select` | `"cv"` | `"cv"` (leave one interior time out), `"knee"` |
| `weight_time_variation` | `"l2"` | `"l2"` (Σ (Δ/Δτ)²), `"l1"` (Σ \|Δ\|/Δτ: piecewise-constant weights) |
| `weight_time_metric` | `"log1p"` | `"log1p"` (τ = ln(1 + t/t₁)), `"linear"` (τ = t) |
| `weight_time_numerics` | `"standard"` | `"standard"`, `"refined"` |
| `weight_time_lambda_range` | `[1e-6, 1e6]` | two numbers lo < 1 < hi (dimensionless λ̂) |
| `weight_time_front_tol` | `0.02` | largest normalised distance between front neighbours, in (0, 1) |
| `weight_time_max_points` | 128 (1-D), 2500 (2-D) | the front's point cap |
| `weight_time_starts` | `4` | perturbed starts per front point |
| `weight_time_polish_max_vars` | `2000` | polish the selected point with SLSQP up to this many variables |

```toml
[tfopt]
weight_time_mode   = "smooth"
weight_time_vary   = "alpha_beta"
weight_time_select = "cv"
```

A smooth run is refused with fewer than 4 time points, and for TFOpt's loss 1 (MAE), which is not smooth in the
residual. The withdrawn settings `weight_time_lambda_grid` and `weight_time_gap` are refused with a message that
names their replacements. [Time-resolved weights](smooth.md) explains what each setting changes.
