# Codex Macro Placement 2026 Contest – Frontier Ralph Loop Placer

This repo now contains a drop-in `placer.py` implementing a **frontier-focused, multistart hybrid placer** intended for macro-placement contest settings.

## Core ideas implemented

- **Multistart seeding** with both jittered initialization and recursive partition starts.
- **Active-frontier analytical optimization** that updates hot macros more aggressively.
- **Relaxation-wave stage** (Bellman-Ford-like propagation) between coarse and fine optimization.
- **Guided legalization** that prioritizes zero-overlap feasibility with displacement-aware scoring.
- **Strict overlap repair** pass that re-packs overlapping macros with anchor-grid + shelf fallback for valid outputs.
- **Elite archive strategy** that spends expensive evaluator calls only on top candidates.
- **SCUS-inspired notch penalty** in surrogate cost to discourage fragmented layouts.

## API

The class exposes a contest-friendly interface:

```python
from placer import FrontierRalphPlacer

placer = FrontierRalphPlacer()
macro_positions = placer.place(benchmark)
```

`benchmark` should provide macro sizes, initial positions, die dimensions, and connectivity.
The implementation includes flexible attribute probing and fallback behavior so it can be adapted quickly.

Validation helper:

```python
report = placer.validate_placement(benchmark, macro_positions)
print(report)  # is_valid, overlap_norm, out_of_bounds, surrogate_cost
```

## Why this reduces cost

- Most proposals are scored by a cheap surrogate.
- Expensive proxy/evaluator calls are reserved for elite candidates only.
- Frontier updates reduce wasted compute on macros with low current impact.
