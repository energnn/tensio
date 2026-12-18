# Test data

Data files of the test suite. Fields marked `TO BE CONFIRMED BY THE AUTHORS` are not yet documented.

| Path | Content | How it is produced |
|---|---|---|
| `networks/ieee118.xiidm` | IEEE 118-bus network, IIDM 1.17, node-breaker topology, with additions (see below) | `TO BE CONFIRMED BY THE AUTHORS` |
| `networks/ieee118_violated.xiidm` | Same network, with lowered high voltage limits on buses that a lever can bring back within limits | `tests/create_ieee118_violated.py` |
| `config/controllable_lines.csv`, `config/controllable_shunts.csv`, `config/secondary_voltage_control_zones.csv` | Controllable lines, shunt compensators and secondary voltage control zones of the IEEE 118 network | `TO BE CONFIRMED BY THE AUTHORS` |
| `config/ieee300/*.csv` | The same for the IEEE 300 network, which the tests build with `pypowsybl.network.create_ieee300()` | `TO BE CONFIRMED BY THE AUTHORS` |
| `ieee118_gradient_reference.npz` | Reference gradients for `tests/test_gradient.py` | See the docstring of `tests/test_gradient.py` |
| `lever_metrics_reference.json` | Reference lever metrics for `tests/test_lever_metrics.py` | `UPDATE_LEVER_METRICS_REFERENCE=1 pytest tests/test_lever_metrics.py` |
| `train_config/train.yaml` | Training configuration for `tests/test_train_smoke.py` | `TO BE CONFIRMED BY THE AUTHORS` |

## `networks/ieee118.xiidm`

What the file shows:

- It starts from the public IEEE 118-bus test case and keeps the bus names of the IEEE common data format.
- Each voltage level is in node-breaker topology, with busbar sections, breakers and disconnectors.
- It adds elements that are not in the public case: ten voltage levels and four substations, with lines,
  transformers, loads and a generator; a VSC HVDC link, with one converter station in a voltage level of the
  public case and the other in an added one; eight filter shunt compensators next to the first converter
  station; a static VAR compensator; a secondary voltage control extension with two zones.
- Three of the added voltage levels, in the same substation, have ids that start with `.`, `Z` or a digit:
  `tests/test_selection_filters.py` uses them to test `exclude_voltage_level_id_regex`.
- Every substation carries the same country, which the country filter and border reduction tests rely on.

To be documented:

- Source case and version: `TO BE CONFIRMED BY THE AUTHORS`
- Tool and steps used to build the file: `TO BE CONFIRMED BY THE AUTHORS`
- License of the files in `tests/data/`: `TO BE CONFIRMED BY THE AUTHORS`

`networks/ieee118_violated.xiidm` is derived from `networks/ieee118.xiidm`. To rebuild it after a change to
the source network:

```shell
uv run python tests/create_ieee118_violated.py
```
