# Tensio

[![PyPI Latest Release](https://img.shields.io/pypi/v/tensio.svg)](https://pypi.org/project/tensio/)
[![MPL-2.0 License](https://img.shields.io/badge/license-MPL_2.0-blue.svg)](https://www.mozilla.org/en-US/MPL/2.0/)
[![Actions Status](https://github.com/energnn/tensio/actions/workflows/tests.yml/badge.svg)](https://github.com/energnn/tensio/actions/workflows/tests.yml)

An [EnerGNN](https://github.com/energnn/energnn) training pipeline for power systems voltage regulation.

Voltage regulation consists in adjusting voltage setpoints (of generators and / or of secondary voltage control zones) and
in connecting / disconnecting equipment (shunts and / or lines) to ensure that voltages remain in an acceptable range, while
minimizing overloads and Joule losses.

Tensio frames it as an optimization problem that a Graph Neural Network (GNN) learns to solve. The GNN reads the state of a
power grid and outputs a **decision**, which holds one value per lever (a decision filled with zeros leaves the network as it
is). The levers are:

- the **shunt compensators**, which a decision connects or disconnects;
- the **secondary voltage control zones**, whose target voltage it moves;
- the **generators** that no zone drives, whose voltage setpoint it moves;
- the **lines**, which it connects or disconnects (experimental, off by default).

The **objective function** is evaluated by an AC load flow, run on the network once the levers have moved. The lower, the
better:

```
score = λ_i · current overloads + λ_v · voltage violations + λ_j · Joule losses
```

- **current overloads**: `Σ max(0, i / i_max − (1 − ε_i))²` over both sides of the lines and two-winding transformers,
  where `i_max` is the permanent current limit;
- **voltage violations**: `Σ max(0, u − (1 − ε_v))² + max(0, ε_v − u)²` over the buses, where
  `u = (v − v_min) / (v_max − v_min)` is the voltage normalized by its limits;
- **Joule losses**: `Σ |p1 + p2|` over the lines and two-winding transformers, in MW.

The dead-bands `ε` (5 % by default) make a penalty start before its limit is reached, and the weights `λ` balance the three
terms: 1 by default for the overloads and for the voltage violations, and 0.01 for the Joule losses, which are only there to
separate equally compliant states.

The training is **self-supervised**: the GNN descends the gradient of this objective function with respect to its own
decisions, computed by differentiating through the load flow (*i.e.* no labels required).

Tensio provides:

- **`TensioProblem`**, an `energnn.problem.Problem` built from a [pypowsybl](https://github.com/powsybl/pypowsybl) network,
  with what an EnerGNN trainer expects of a problem:
    - `get_context`: the power grid data, framed as an `energnn.graph.Graph`, which is the input of the GNN;
    - `get_zero_decision`: a decision filled with zeros, framed as an `energnn.graph.Graph`;
    - `get_score`: the value of the objective function for a decision;
    - `get_gradient`: its gradient with respect to the decision, computed by differentiating through the load flow
      ([OpenLoadFlow](https://github.com/powsybl/powsybl-open-loadflow)), which is what makes the training
      self-supervised.
- **`TensioProblemBatch`** and **`TensioProblemLoader`**, a batch of problems and an iterator over such batches, each problem
  running in its own [Ray](https://github.com/ray-project/ray) actor so that the load flows of a batch run in parallel.
- **`tensio.feature_store`**, the same three classes plugged into an
  [EnerGNN Feature Store](https://github.com/energnn/energnn-feature-store), to train on large datasets.

Tensio is for researchers, engineers and students, whether they work in industry or in academia.

## Documentation

Work in progress. In the meantime, the docstrings describe every class and argument, and the
[EnerGNN documentation](https://energnn.readthedocs.io/) covers the models and the trainer.

## Installation

Tensio is available on [PyPI](https://pypi.org/project/tensio/) for Python >= 3.11.

```shell
pip install tensio
```

If you want to install the extra GPU dependencies, use:

```shell
pip install tensio[gpu]
```

The visualization features of EnerGNN can also be installed using the `viz` extra:

```shell
pip install tensio[viz]
```

## Quick Start

This example shows how to create a `TensioProblem` from a pypowsybl network, and how to use its gradient to perform a short
gradient descent on the decision (no model, no training here).

```python
from tensio import TensioProblem
from tensio.examples import create_ieee118

network = create_ieee118()
problem = TensioProblem(network)

decision, _ = problem.get_zero_decision()
score, info = problem.get_score(decision=decision, step_with_metrics=True)
print(f"Initial score = {score:.3f}, buses below their limit = {info['compute_score']['other']['n_bus_v_low']}")

for _ in range(100):
    gradient, _ = problem.get_gradient(decision=decision)
    decision.feature_flat_array -= gradient.feature_flat_array

score, info = problem.get_score(decision=decision, step_with_metrics=True)
print(f"Final score = {score:.3f}, buses below their limit = {info['compute_score']['other']['n_bus_v_low']}")
```

Three buses start below their low voltage limit. The descent brings them all back within their limits, and lowers the
Joule losses from 132.6 MW to 130.7 MW along the way.

The networks of `tensio.examples` are the IEEE networks of pypowsybl, with the voltage limits they lack. Any pypowsybl
network can be given instead, *e.g.* `pypowsybl.network.load("my_network.xiidm")`.

Now, this is how to train a model on a dataset of networks:

```python
import optax
from energnn.model.ready_to_use import TinyRecurrentEquivariantGNN
from energnn.trainer import Trainer
from tensio.examples import create_ieee14, create_ieee30, create_ieee57, create_ieee118
from tensio.training import TensioProblemLoader

# 1. Create a problem loader around a list of pypowsybl networks
networks = [create_ieee14(), create_ieee30(), create_ieee57(), create_ieee118()]
problem_loader = TensioProblemLoader(networks, batch_size=2)

# 2. Initialize a model
model = TinyRecurrentEquivariantGNN(
    in_structure=problem_loader.context_structure,
    out_structure=problem_loader.decision_structure,
)

# 3. Train the model
trainer = Trainer(model=model, gradient_transformation=optax.adam(1e-3))
trainer.train(train_loader=problem_loader, n_epochs=10)

# 4. Use the model
for problem_batch in problem_loader:
    context_batch, _ = problem_batch.get_context()
    decision_batch, _ = model.forward_batch(graph=context_batch)
    scores, _ = problem_batch.get_score(decision=decision_batch)
    break
```

Both examples rely on the defaults. A problem is described block by block, levers then simulation then loss, each by a
*selection* (which elements, fixed once the problem is created) and by *parameters* (which may still be changed afterwards).
The loader and the batch take the same arguments.

```python
from tensio import TensioProblem
from tensio.examples import create_ieee118
from tensio.process import LeverParameters, LeverSelection, LossParameters, LossSelection

problem = TensioProblem(
    create_ieee118(),
    lever_selection=LeverSelection(shunts=["B5-SH", "B34-SH"], generators=False),  # two shunts and no generator
    lever_parameters=LeverParameters(shunts={"delta_factor": 0.5}),  # how far a unit of decision moves a shunt
    loss_selection=LossSelection(min_nominal_v=200.0),  # only monitor what is above 200 kV
    loss_parameters=LossParameters(epsilon_v=0.1),  # penalize a voltage sooner, 10 % of its range away from a limit
)
```

## Advanced Usage

The loader above keeps every network in memory and builds each problem again whenever it enters a batch. To train on large
datasets, we recommend relying on the [EnerGNN Feature Store](https://github.com/energnn/energnn-feature-store), a service
that stores problem instances, datasets and training checkpoints. Problems are then built and stored once, and during
training each Ray actor downloads the instance it hosts. The versions of the problem, the batch and the loader that are
plugged into a feature store are in `tensio.feature_store`, which needs the `feature-store` extra:

```shell
pip install tensio[feature-store]
```

You need a running feature store: see
[how to run the feature store](https://github.com/energnn/energnn-feature-store/blob/main/docs/how_to_run_the_feature_store.md)
to set one up, and the
[documentation of its client](https://github.com/energnn/energnn-feature-store/blob/main/client/README.md) for everything
the `client` below can do.

A training then takes three steps, usually three separate scripts.

**1. Create the instances and register them.** A `FeatureStoreProblem` is a `TensioProblem` that carries what the feature
store knows an instance by: its name, the configuration it was built with and tags to select it by.

```python
from energnn_feature_store_client import FeatureStoreClient
from tensio.examples import create_ieee14, create_ieee30, create_ieee118
from tensio.feature_store import FeatureStoreProblem

client = FeatureStoreClient(project_name="my_project", feature_store_url="http://localhost:8000")

# An instance refers to the configuration it was built with, which is registered first
client.register_config(config_path="config.yaml", config_id="my_config")

networks = {"ieee14": create_ieee14(), "ieee30": create_ieee30(), "ieee118": create_ieee118()}
for name, network in networks.items():
    problem = FeatureStoreProblem(network, name=name, config_id="my_config", filter_tags={"origin": "ieee"})
    client.register_instance(problem)
```

**2. Create the dataset.** A dataset is a selection of the registered instances, along with the largest shapes of their
contexts and of their decisions, which every batch is padded to.

```python
from datetime import datetime

from energnn.graph import GraphShape, max_shape
from energnn_feature_store_client import ProblemDataset, ProblemMetadata

criteria = {"min_version": FeatureStoreProblem.get_code_version(), "config_id": "my_config"}
instances = [ProblemMetadata(**instance) for instance in client.get_instances_metadata(**criteria)]


def largest(key: str) -> dict:
    return max_shape([GraphShape.from_jsonable_dict(instance[key]) for instance in instances]).to_jsonable_dict()


dataset = ProblemDataset(
    name="my_dataset",
    split="train",
    version=1,
    instances=instances,
    context_max_shape=largest("context_shape"),
    decision_max_shape=largest("decision_shape"),
    generation_date=datetime.now(),
    selection_criteria=criteria,
)
client.register_dataset(dataset)
```

**3. Train a model.** A `FeatureStoreProblemLoader` iterates over a dataset. A run may give its own parameters to the
instances, here the weight of the Joule losses, in place of the ones they were built with, and its checkpoints are stored
in the feature store.

```python
from pathlib import Path

import optax
from energnn.model.ready_to_use import TinyRecurrentEquivariantGNN
from energnn.trainer import Trainer
from tensio.feature_store import FeatureStoreProblemLoader
from tensio.process import LossParameters

# Only the description of the dataset is downloaded here: each actor downloads the instance it hosts
output_dir = Path("data")
output_dir.mkdir(exist_ok=True)
dataset = client.download_dataset(
    name="my_dataset", split="train", version=1, output_dir=output_dir, download_instances=False
)
problem_loader = FeatureStoreProblemLoader(
    dataset, client, batch_size=2, shuffle=True, loss_parameters=LossParameters(lambda_j=0.1)
)

model = TinyRecurrentEquivariantGNN(
    in_structure=problem_loader.context_structure,
    out_structure=problem_loader.decision_structure,
)
trainer = Trainer(model=model, gradient_transformation=optax.adam(1e-3))
trainer.train(
    train_loader=problem_loader,
    n_epochs=10,
    checkpoint_manager=client.get_checkpoint_manager(run_id="my_run"),
)
```

## Development

To build this package locally from sources, we recommend using [uv](https://github.com/astral-sh/uv):

```shell
uv sync
# Or with any extra you would like to use, e.g. for GPU support
uv sync --extra gpu
```

Run the tests with the interpreter of the environment rather than with `uv run`, under which Ray builds the environment
again in each of its workers:

```shell
.venv/bin/python -m pytest
```

## Supporting Institutions

| RTE                                                                                                                                                                                                                                                              | Université de Liège                                                                                                                                                                                                                                              | INRIA                                                                                                                                                                                                                                                              |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <img src="https://raw.githubusercontent.com/energnn/energnn/main/docs/_static/rte_white.png#gh-dark-mode-only" height="100px"/> <img src="https://raw.githubusercontent.com/energnn/energnn/main/docs/_static/rte_black.png#gh-light-mode-only" height="100px"/> | <img src="https://raw.githubusercontent.com/energnn/energnn/main/docs/_static/ulg_white.png#gh-dark-mode-only" height="100px"/> <img src="https://raw.githubusercontent.com/energnn/energnn/main/docs/_static/ulg_black.png#gh-light-mode-only" height="100px"/> | <img src="https://raw.githubusercontent.com/energnn/energnn/main/docs/_static/inria_white.png#gh-dark-mode-only" width="160px"/> <img src="https://raw.githubusercontent.com/energnn/energnn/main/docs/_static/inria_black.png#gh-light-mode-only" width="160px"/> |

## Cite Us

```bibtex
@software{tensio,
    author = {{Committers of Tensio}},
    title = {{Tensio: An EnerGNN training pipeline for power systems voltage regulation.}},
    url = {https://github.com/energnn/tensio},
}
```
