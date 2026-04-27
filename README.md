# Reachable Equilibria for the Neumann Heat Equation

This repository is a research-style applied mathematics project on the 1D heat equation with insulated boundaries and spatially distributed heater sources. The central question is simple to state and mathematically rich:

> If a desired temperature profile is not physically reachable as a steady state, what is the best attainable equilibrium, and how should one drive the system toward it?

The project answers that question by combining spectral analysis, modal projection, equilibrium geometry, Riccati-based optimization, and numerical simulation. The result is not just a controller, but a full computational workflow that starts from the PDE and ends with interpretable figures, diagnostics, and a written mathematical report.

## Why this project stands out

- It starts from an infinite-dimensional PDE, not a toy finite-dimensional state-space model.
- It identifies a real structural obstruction: under Neumann boundary conditions, the zero mode creates a reachability constraint at steady state.
- It replaces a naive "track the target directly" formulation with a mathematically consistent equilibrium projection.
- It turns theory into computation through basis expansion, quadrature, matrix assembly, Riccati synthesis, and closed-loop simulation.
- It is documented twice: as an executable notebook and as a formal report.

## Core mathematical idea

The governing model is the 1D heat equation on `[0,1]` with homogeneous Neumann boundary conditions. The state is expanded in the Neumann eigenbasis, producing a finite modal system after truncation. Distributed Gaussian heaters induce an input matrix through numerical projection.

The main subtlety is that a desired target profile is generally **not** a reachable equilibrium. Because the insulated rod conserves net thermal balance in the zero mode, the actuator family cannot realize arbitrary steady states. This project handles that obstruction in two steps:

1. Project the desired target onto the set of reachable equilibrium states.
2. Solve an infinite-horizon LQR problem in shifted coordinates around that reachable equilibrium.

This yields a closed loop that converges to the best physically achievable steady profile while keeping the infinite-horizon cost finite.

## What is in the repository

- [`lqr_1d_advanced.ipynb`](lqr_1d_advanced.ipynb): the main narrative notebook and best entry point.
- [`report.pdf`](report.pdf): polished writeup with the full derivation, interpretation, and numerical results.
- [`report.tex`](report.tex): LaTeX source of the report.
- [`main.py`](main.py): end-to-end script for the baseline pipeline.
- [`tracking.py`](tracking.py): equilibrium projection and shifted closed-loop simulation.
- [`lqr.py`](lqr.py): continuous-time Riccati solve and LQR gain construction.
- [`mpc.py`](mpc.py): discrete-time MPC extension for comparison with LQR.
- [`basis.py`](basis.py), [`projection.py`](projection.py), [`reconstruction.py`](reconstruction.py): spectral and numerical building blocks.
- [`figures/`](figures): generated plots used in the report and notebook.

## Report reference

The formal mathematical reference for the project is [`report.pdf`](report.pdf).

It develops the problem from first principles:

- PDE model of the insulated heat equation
- Neumann eigenfunction expansion and modal truncation
- reachability obstruction created by the zero eigenvalue
- equilibrium projection in a weighted modal geometry
- shifted infinite-horizon LQR formulation
- stabilizability discussion and numerical validation

If the notebook is the executable story, the report is the rigorous one.

## Notebook workflow

The main workflow lives in [`lqr_1d_advanced.ipynb`](lqr_1d_advanced.ipynb). It reads like a compact research note with code.

### 1. Build the spectral model

The notebook begins with the Neumann eigenbasis and the modal representation of the heat operator. This turns the PDE into a diagonal linear system whose coordinates have clear physical and mathematical meaning.

Relevant sections:

- `1. Neumann Eigenbasis`
- `2. Problem Setup`
- `2a. Target Choice`

### 2. Define the actuation geometry

The heater family is constructed from localized Gaussian source terms. The notebook then projects those sources into the modal basis to assemble the input matrix `B`, which encodes how each heater excites each mode.

Relevant sections:

- `3. Heater Family`
- `4. Initial Condition and Desired Target`
- `5. Modal Dynamics and Cost Matrices`

### 3. Compute the best reachable equilibrium

This is the conceptual center of the project. Instead of pretending that the desired target is reachable, the notebook solves for the closest equilibrium pair `(x_*, u_*)` satisfying the steady-state constraint

`A x_* + B u_* = 0`.

That step converts an inconsistent tracking problem into a well-posed one.

Relevant sections:

- `6. Best Reachable Equilibrium Pair`
- `7. Physical Interpretation of the Reachable Target`

### 4. Solve the shifted LQR problem

Once the reachable equilibrium is known, the notebook moves to deviation variables:

- `z = x - x_*`
- `v = u - u_*`

The infinite-horizon optimization is then posed around that equilibrium, and the Riccati equation is solved to obtain the optimal feedback gain.

Relevant section:

- `8. Shifted Infinite-Horizon LQR`

### 5. Simulate the closed loop

The notebook simulates the shifted feedback law and reconstructs the temperature field in physical space. This shows not only abstract state convergence, but actual thermal behavior on the rod.

Relevant sections:

- `9. Shifted Closed-Loop Simulation`
- `10. Temperature Snapshots`
- `11. Modal Error Coordinates`

### 6. Interpret the outputs

The last part of the notebook makes the mathematics visible:

- absolute control inputs converge to a nonzero equilibrium heating profile
- control increments decay to zero
- error to the reachable target goes to zero
- error to the original unattainable target settles at an irreducible floor
- cumulative shifted cost remains finite

Relevant sections:

- `12. Absolute Control Inputs`
- `13. Control Increments`
- `14. Tracking Errors to the Two References`
- `15. Shifted Cumulative Cost`

## Representative outputs

The figures below summarize the two most important messages: the state converges to the reachable equilibrium, and the gap to the original target is a structural limitation, not a numerical failure.

![Temperature snapshots](figures/temperature_snapshots.png)

![Tracking errors](figures/tracking_error_pair.png)

## Technical profile

From a hiring perspective, this repository demonstrates:

- mathematical modeling from PDEs to tractable computational systems
- spectral methods and basis-based discretization
- numerical linear algebra and Riccati-based optimization
- careful treatment of ill-posed formulations
- scientific Python implementation in a modular codebase
- technical communication through both notebook and formal report

## Running the project

The code is written in Python and uses the standard scientific stack:

- `numpy`
- `scipy`
- `matplotlib`
- `jupyter`

Suggested entry points:

- Open [`lqr_1d_advanced.ipynb`](lqr_1d_advanced.ipynb) for the full guided workflow.
- Read [`report.pdf`](report.pdf) for the formal theory and interpretation.
- Use [`main.py`](main.py) if you want the script-based pipeline instead of the notebook.

Because the package uses relative imports, the cleanest script execution mode is to run it as a module from the parent directory of this repository:

```bash
python -m heat_lqr_1d.main
```

## Short summary

This project is best understood as a small computational mathematics study of equilibrium geometry in a controlled diffusion system. It shows how operator-based reasoning, numerical projection, and optimization can be combined to solve a physically constrained PDE problem in a principled way.
