# tensio

```python3
import pypowsybl.network as pn
from tensio import TensioProblem

network = pn.create_ieee118()
problem = TensioProblem.create(network)

decision, _ = problem.get_zero_decision()
score, _ = problem.get_score(decision=decision)

alpha = 10

for i in range(100):
    gradient, _ = problem.get_gradient(decision=decision)
    decision.feature_flat_array -= alpha * gradient.feature_flat_array
    score, _ = problem.get_score(decision=decision)
    print(f"Step {i} - Score{score}")

print(decision)
```