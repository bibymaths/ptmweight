# Outputs

A run writes what the Python tool writes, plus the network exports. For the KinOpt example
(`ptmweight kinopt run demo/config.toml`):

```text
demo/results/
  kinopt_results.xlsx      the workbook
  run_config.json          the settings as run
  results.kinopt.zip       the run bundle (contract 1.2; 1.3 in smooth mode)
  results.sbml             SBML L3V1 core
  results.qual/            TabularQual CSVs (SBML-qual)
  results.sbgn             SBGN-ML Activity Flow
  General/ …               the figures, filed as KinOpt files them
```

## Workbook

The sheets, columns and row order are the Python tool's:

- **KinOpt:** Observed, Estimated, Residuals, Alpha Values, Beta Values, Summary, KKT, KKT Multipliers, Prediction
  Check, Dropped Kinase Edges, Metadata.
- **TFOpt:** Observed, Estimated, Residuals, Alpha Values, Beta Values, Optimization Results, KKT Diagnostics, KKT
  Multipliers, Prediction Check, Entities, Metadata.
- **Smooth mode adds:** Alpha(t), Beta(t), Pareto Front, Edge Variation.

## Run bundle

`<run>.kinopt.zip` or `<run>.tfopt.zip` follows the layout of **contract 1.2**, the contract of the Python tools.
It holds:

- the tables as Parquet (snappy);
- the `resim` tables and the `multistart_params` array;
- a manifest with the sha256 of every file.

`producer` records ptmweight. The zip entries carry the zip epoch, so the bytes do not depend on the clock. The
Python tools' own `check_bundle` accepts these bundles (gate A6), and so does `ptmweight check-bundle`.

Smooth runs write **contract 1.3**: the 1.2 tables unchanged, holding the static (λ = ∞) solution, plus:

| Table | Rows | Columns |
|---|---|---|
| `edge_weights_t` | edge × t | `alpha`, `alpha_lo`, `alpha_hi`, `baseline_share`, `conditional` |
| `regulator_weights_t` | regulator × component × t | `beta`, `beta_lo`, `beta_hi`, `beta_status` |
| `pareto_front` | front point | `lambda_alpha`, `lambda_beta`, `eps_alpha`, `eps_beta`, `F_fit`, `F_alpha`, `F_beta`, `kkt_passed`, `cv_score`, `selected`, `source` |
| `edge_variation` | edge | `total_variation`, `max_abs_delta` |

The manifest's `smooth` block records the settings, the selection rule and the chosen point.

## Network exports

Every run of both presets and both modes writes these, from the fitted α, β, b and the series:

- `<run>.sbml`: SBML L3V1 core. The series are parameters `X_*` (the values are in the annotation), and the weights
  are `alpha_*`, `beta_*` and `b_*`. Assignment rules give A_j = Σ β·X, z_k = b_k + Σ α·A and y_k = g(z_k). In
  smooth mode the annotation also holds α(t) and β(t).
- `<run>.qual/`: TabularQual CSVs (Species, Transitions, Interactions), which TabularQual turns into SBML-qual.
- `<run>.sbgn`: SBGN-ML Activity Flow, the same two-layer graph, with the weights in `<extension>`.

Qual and SBGN carry the graph and the signs only; the numbers are in the SBML. Ids follow SId rules, and a changed
id is a Warning.

## Figures

With the feature `plots` (on in the CLI and the wheel), a run draws the Python tool's figures as SVG and PDF; PNG
too with `--png`. A smooth run adds:

- `smooth_edge_trajectories_{pca,tsne,umap}`: one point per edge, its α(t) centred over time;
- `smooth_front_theta_{pca,tsne,umap}`: one point per front point, coloured by log₁₀ λ̂_α;
- `smooth_obs_vs_est_{pca,tsne,umap}`: per target, its observed, static and smooth series;
- `<target>_alpha_path_pca`: per target with two or more edges, its α vector over time.
