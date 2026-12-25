# Crumble.jl Documentation

## Overview

Say we want to estimate one of the mediation effects in Liu, Williams, Rudolph, and Diaz
(2024). In Crumble.jl we use a Riesz representer for this purpose.

## Tutorials

- [Getting Started](getting-started.md) — Basic tutorial
- [Main Vignette](vignette.md) — Longer worked example

## API Reference

- [crumble()](crumble.md) — Main estimation function
- [crumble_control()](crumble_control.md) — Control parameters
- [sequential_module()](sequential_module.md) — Neural network architecture

## Effect Types

| Type | Code | Description |
|------|------|-------------|
| Natural | "N" | Natural direct/indirect effects |
| Organic | "O" | Organic effects |
| Randomized Interventional | "RI" | Randomized interventional effects |
| Recanting Twins | "RT" | Full decomposition (6 paths) |

## Installation

```julia
using Pkg
Pkg.add("Crumble")
```

Or for development:
```julia
Pkg.develop(path="/path/to/Crumble.jl")
```
