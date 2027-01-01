# Command line

```text
ptmweight <COMMAND>

  kinopt        KinOpt: kinase -> phosphosite weights
  tfopt         TFOpt: TF -> mRNA weights
  check-bundle  Check a run bundle (zip or folder) against its contract (1.2, or 1.3 for a smooth run)
                and its manifest's hashes
```

## `run`

```sh
ptmweight kinopt run config.toml        # KinOpt's config.toml, read as KinOpt reads it
ptmweight kinopt run path/to/study      # a study folder; results in <study>/results_kinopt
ptmweight tfopt run path/to/study       # results in <study>/results_tfopt
```

`PATH` is the tool's `config.toml` or a study folder. Either way, the settings, the inputs and the results folder
are found as the Python tool's `run` finds them.

| Option | Meaning |
|---|---|
| `--condition NAME` | The study's condition to fit, if it has several |
| `--threads N` | Threads of the multistart. Overrides `n_jobs` (default: `n_jobs`; −1 uses every core). Results do not depend on it. |
| `--kernel K` | `auto`, `scalar`, `avx2`, `neon` or `simd128`. All give the same bits. Default `auto` (the fastest that runs here). |
| `--no-plots` | Skip the figures (overrides `plots`) |
| `--no-bundle` | Skip the run bundle (overrides `bundle`) |
| `--png` | Also draw the figures as PNG |

Each override becomes a Warning (`cli_override`) in the manifest. At the end the command prints the best
objective, the selected start and where the results are:

```text
best objective 1.962052603 (start 2); results in demo/results
run bundle: demo/results/results.kinopt.zip
```

## `example`

```sh
ptmweight kinopt example demo           # demo/config.toml and demo/data/, as `kinopt example` writes them
ptmweight tfopt example demo_tf         # a TFOpt study folder: data.xlsx, network/, tfopt.toml
```

These are the same invented example projects as the Python tools' `example` commands.

## `check-bundle`

```sh
ptmweight check-bundle demo/results/results.kinopt.zip
# demo/results/results.kinopt.zip: ok (0 errors)
```

It checks a `<run>.kinopt.zip`, a `<run>.tfopt.zip` or an unpacked bundle folder against its contract: 1.2 for a
static run, 1.3 for a smooth one. It also checks the sha256 of every file against the manifest. The Python tools'
own `check_bundle` accepts the same bundles (gate A6).

## Progress

A run shows its stages, the starts as they finish (i of n) and, in smooth mode, the front points. The Python
`progress=` callback and the wasm worker get the same events.
