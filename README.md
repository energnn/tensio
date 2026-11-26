# tensio

tensio frames the tertiary voltage control of a power transmission network as an
[EnerGNN](https://github.com/energnn/energnn) problem. Given a network snapshot, a graph neural network
proposes settings for three families of levers: shunt compensators, line switching and the voltage set
points of secondary voltage control zones. tensio scores each proposal with an AC load flow
([pypowsybl](https://github.com/powsybl/pypowsybl) and
[OpenLoadFlow](https://github.com/powsybl/powsybl-open-loadflow)) and returns the gradient of that score
with respect to the proposal, so that EnerGNN can train the network on it.

## Status

TO BE COMPLETED BY THE MAINTAINERS (maturity, intended use, support).

The code version is `0.0.2.dev0`. tensio cannot be installed from PyPI yet, see [Installation](#installation).

## How it relates to EnerGNN

EnerGNN trains a graph neural network against a `Problem`, an object with three methods
(see [Use Case Implementation](https://energnn.readthedocs.io/en/latest/custom_use_case.html) in the
EnerGNN documentation):

| EnerGNN method | What tensio returns |
|---|---|
| `get_context()` | The context *x*: the network converted to a graph (buses, lines, transformers, dangling lines, generators, batteries, loads, shunts, static var compensators, HVDC elements, secondary voltage control zones and units) plus the controllable levers. It is built once, when the problem is created, and returned unchanged. |
| `get_score(decision=y)` | The score *f(y; x)*: the decision *y* is applied to the network, one AC load flow is run, and the result is evaluated. Lower is better. |
| `get_gradient(decision=y)` | The gradient of the score with respect to *y*, a graph shaped like *y*. |

Each method also returns a dictionary of metrics. The EnerGNN `Trainer` only calls these three methods,
on a batch of problems given by a problem loader.

### The decision

The decision *y* holds one value `delta` per lever, in three families:

- `controllable_shunts`: shunt compensators, on or off. A shunt is on when its logit
  `z = z0 + delta * delta_shunt_factor` is positive, `z0` encoding its state in the input network.
- `controllable_lines`: lines, connected or not, with the same rule and `delta_lines_factor`. Lines already
  disconnected in the input network are not levers: a line can be switched off, not back on.
- `controllable_secondary_voltage_control_zones`: the voltage set point of each zone moves by
  `delta * delta_svc_zones_factor` kV.

With the `init_*_factor` settings at 1, `delta = 0` everywhere leaves the input network unchanged.
`get_zero_decision()` returns that decision.

### The score

The score is computed over the monitored elements. By default, these are the buses of the voltage levels
above 200 kV (`min_nominal_v`) and the connected lines and two-winding transformers between them. The
score adds three weighted terms, set in the `objective_function` section of the configuration:

- `lambda_i` times the current overload: squared excess of each current, as a fraction of its permanent
  limit, above `1 - epsilon_i`;
- `lambda_v` times the voltage term: squared excess of each bus voltage, normalised to its limits, outside
  the band `[epsilon_v, 1 - epsilon_v]`;
- `lambda_j` times the Joule losses, `|p1 + p2|` in MW summed over the monitored branches.

### The gradient

`get_gradient` works in five steps:

1. Apply the decision and run the load flow. If `get_score` has just run at the same decision, its load
   flow is reused.
2. Read the voltages, currents and active powers of the monitored elements.
3. Differentiate the score with respect to these outputs with JAX.
4. Map that derivative to the physical variables of the levers with a single pypowsybl `run_adjoint` call.
5. Map the result to `delta` through a differentiable relaxation of the switch: a sigmoid weighted by
   `beta`, plus a regularisation term `alpha_reg` that pulls each logit toward 0. The secondary voltage
   control zones are continuous and use a linear map.

The gradient therefore contains a term that the score does not have, which EnerGNN allows (see
"Decoupling gradients and score" in its documentation).

If the load flow diverges at a decision, there is no operating point to differentiate. `get_gradient` then
returns `retreat_scale * y` (0.01 by default), which moves the decision back toward zero under gradient
descent, and reports `"retreat": True` in its metrics.

### Batches, loader and storage

- `TensioProblemBatch` (`tensio.training.batch`) runs one Ray actor per problem, pads and collates the
  graphs of the batch, splits the batch decision between the actors and puts the gradients back together.
- `TensioProblemLoader` (`tensio.training.loader`) iterates over a dataset of problem instances. Each actor
  loads its own instance, then the run configuration is applied to it (`apply_run_config`).
- `TensioProblem.save` writes the prepared network as gzipped IIDM, a `state.pkl` file (objective, lever
  families, context graph) and a `metadata.json` file when metadata is attached. `TensioProblem.load` reads
  it back.

### Differences from the EnerGNN interface

- `create`, `load`, `get_zero_decision`, `set_metadata`, `get_metadata` and `apply_run_config` are tensio
  extensions, not part of the EnerGNN `Problem` interface. The EnerGNN `Trainer` does not call them.
- The metrics dictionaries are not empty outside a metrics step: `get_score` always reports whether the
  load flow converged, and `get_gradient` always reports either its timing or the retreat.

## Installation

tensio needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

Two of its dependencies, `pypowsybl-to-energnn` and `energnn-feature-store-client`, are not on PyPI yet.
Installing tensio with pip from PyPI does not work for now. Install it from a clone instead: uv takes these
two dependencies from their GitHub repositories, at the commits recorded in `uv.lock`.

```shell
git clone https://github.com/energnn/tensio.git
cd tensio
uv sync --locked
# Or for GPU support
uv sync --locked --extra gpu
```

## Quick start

[`examples/ieee118_minimal.py`](examples/ieee118_minimal.py) builds a problem on the IEEE 118-bus network
used by the tests and calls the three EnerGNN methods at the zero decision. From the root of the clone:

```shell
.venv/bin/python examples/ieee118_minimal.py
```

The core of it:

```python
from omegaconf import DictConfig
from tensio.problem import TensioProblem

cfg = DictConfig({
    "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
    "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
    "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
    "objective_function": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
})

problem = TensioProblem.create(
    network_path="tests/data/networks/ieee118.xiidm",
    lines_path="tests/data/config/controllable_lines.csv",
    shunts_path="tests/data/config/controllable_shunts.csv",
    secondary_voltage_control_path="tests/data/config/secondary_voltage_control_zones.csv",
    cfg=cfg,
)

context, _ = problem.get_context()                       # x
decision, _ = problem.get_zero_decision()                # y = 0, the network as given
score, info = problem.get_score(decision=decision)       # f(y; x), one AC load flow
gradient, _ = problem.get_gradient(decision=decision)    # shaped like y
```

## Input data

`TensioProblem.create` reads four files:

| Argument | Content |
|---|---|
| `network_path` | The network, in any format pypowsybl can load. The tests use XIIDM. |
| `lines_path` | Semicolon-separated CSV with a `line_id` column: the lines the decision may switch off. |
| `shunts_path` | Semicolon-separated CSV with a `shunt_id` column: the shunt compensators the decision may switch. |
| `secondary_voltage_control_path` | Semicolon-separated CSV with the columns `zone_name`, `voltage_level_id` (the pilot voltage level), `active_units` and `inactive_units` (comma-separated generator identifiers that take part, or not, in the zone). |

Rows that name an element absent from the network are dropped, and so are lines already disconnected.
A zone whose pilot voltage level is not found, or which has no unit, is skipped.

The configuration has four sections, as in the example above: `controllable_shunts`,
`controllable_lines`, `controllable_secondary_voltage_control_zones` and `objective_function`.

## Known limitations

- **Gradient and distributed slack.** The OpenLoadFlow sensitivity analysis ignores the distributed slack
  for these variable types, while the load flow distributes it (`PROPORTIONAL_TO_GENERATION_P_MAX`). On
  IEEE 118, the secondary voltage control gradient is 8 to 18 % too low, and 4 of the 12 switched-on
  shunts get a derivative of the wrong sign. With the distributed slack off, the gradient matches finite
  differences. The strict expected failure
  `tests/test_gradient.py::test_gradient_matches_finite_difference` tracks this and will fail once
  OpenLoadFlow is fixed. Upstream issue: TO BE COMPLETED BY THE MAINTAINERS.
- **pypowsybl 1.17.0 and ratio tap changers.** Since pypowsybl 1.17.0, a per-unit read of a ratio tap
  changer without a regulated terminal fails. When it prepares a network, and when it loads a saved
  instance, tensio gives each non-regulating ratio tap changer without one a regulated side (`TWO`). The
  load flow is unchanged. This workaround will be removed once pypowsybl is fixed.

## Development

```shell
uv sync --locked
.venv/bin/python -m pytest
.venv/bin/ruff check
```

Run pytest with the virtual environment's Python, not `uv run`: under `uv run`, Ray's uv hook rebuilds the
environment in every worker. Some tests start Ray actors.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

Do not report vulnerabilities in public issues. See [SECURITY.md](SECURITY.md).

`TensioProblem.load` unpickles the `state.pkl` file of an instance: only load instances you trust.

## Supporting institutions and funding

TO BE COMPLETED BY THE MAINTAINERS.

## Cite us

TO BE COMPLETED BY THE MAINTAINERS.

## License

tensio is distributed under the Mozilla Public License 2.0 (MPL-2.0). See [LICENSE](LICENSE).
