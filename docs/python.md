# Python API

`import ptmweight` gives the same engine as the command line. The fit runs in Rust, with the GIL released, and the
results come back as dicts of NumPy columns. pandas is not needed.

```sh
pip install ptmweight           # abi3 wheels, Python ≥ 3.11
```

## Usage

```python
from ptmweight import KinOpt, TFOpt

r = KinOpt.from_config("config.toml").run()      # or KinOpt.from_study("study")
r.alpha["Alpha"]                                 # a column of the Alpha Values sheet, in KinOpt's row order
r.objective, r.selected_start, r.accepted
r.warnings                                       # every change to the input, as {"code", "message"}
r.write()                                        # what `ptmweight kinopt run config.toml` writes
```

`run()` fits without writing. `write()` writes the results folder, the run bundle, the figures and the network
exports exactly as `ptmweight <tool> run` does. It writes to the plan's results folder unless given another one.

A sheet is a dict from column name to a 1-D NumPy array. Complete columns are float64 (missing values are NaN),
int64 or bool. Other columns are object arrays of str, with None for a missing value. To get a DataFrame:
`pandas.DataFrame(r.alpha)`.

### Smooth mode

Smooth mode is set in the config (see [Configuration](configuration.md)). `r.front` is the Pareto Front sheet, with
one row per front point, or None for a static run:

```python
r = TFOpt.from_study("study").run()
front = r.front
best = front["selected"].argmax()
front["lambda_alpha"][best], front["F_fit"][best]
```

### Progress

```python
def show(event):
    if event["event"] == "start":
        print(f"start {event['done']}/{event['total']}")

KinOpt.from_config("config.toml").run(progress=show, threads=8)
```

The events are `{"event": "stage", "stage", "message"}`, `{"event": "start", "done", "total"}` and, in smooth
mode, `{"event": "front_point", "done", "total"}`. If the callback raises an exception, the run stops and the
exception is raised. Ctrl-C stops a run.

## Reference

::: ptmweight
    options:
      members: [KinOpt, TFOpt, RunResult]
      show_root_heading: false
