# deppro - ARXPS Depth Profile Analysis Package

A Python reimplementation of the ARXPS depth-profile analysis method that was developed
and validated in MATLAB. The project moves the method off MATLAB and toward practical
use.

## Quick Start

```python
import numpy as np
from deppro import (
    ElementConfig,
    TransferMatrix,
    GenericLayerSolver, GenericLayerConfig, LayerDefinition,
    SolverConfig,
)

# Transfer matrix
tm = TransferMatrix(
    depth=np.arange(0.5, 200.5, 1.0),   # Å, centers of the cells
    step_size=1.0,
    angles=[0, 15, 30, 45, 60],
    photon_energy=1486.6,
)

elements = [
    ElementConfig('Si', '2p', 'SiO2', binding_energy=103.5),
    ElementConfig('O', '1s', 'SiO2', binding_energy=532.0),
    ElementConfig('Si', '2p', 'Si', binding_energy=99.5),
]
tm.compute(np.full((200, 3), 1 / 3), elements)      # first guess of the concentrations

# GenericLayerSolver (thickness estimation for a known structure)
config = GenericLayerConfig(
    layers=[
        LayerDefinition(name="SiO2", element_indices=[0, 1], stoichiometry={0: 1, 1: 2}),
    ],
    substrate=LayerDefinition(name="Si", element_indices=[2], stoichiometry={2: 1}),
    initial_thicknesses=[30.0],
    initial_widths=[5.0],
    linked_element_index=1,
)
solver = GenericLayerSolver(tm, SolverConfig(method='LLS'), config)
result = solver.solve(I_obs)
tm.compute(result.D_opt, elements)                  # the mean free paths depend on the composition,
result = solver.solve(I_obs)                        # so solve again with that of the result
print(f"Thickness: {result.layer_thicknesses[0]:.2f} Å")
```

## The solver family

```
┌─────────────────────────────────────────────────────────────────────┐
│  GenericLayerSolver                                                 │
│    └─ any number of layers; optimizes thicknesses (and optionally   │
│       stoichiometry) under stoichiometric constraints               │
│    └─ use: thickness estimation for a known structure               │
│                                                                     │
│  FreeSolver                                                         │
│    └─ free optimization of the concentration at every depth         │
│    └─ MEM + exponential prior + optional constraints                │
│    └─ use: exploratory analysis of an unknown structure             │
│                                                                     │
│  SemiFreeSolver                                                     │
│    └─ substrate: fixed erf; surface: free optimization              │
│    └─ use: the intermediate approach                                │
│                                                                     │
│  EnergySeriesSolver (deppro.energy_series)                          │
│    └─ smooth profile from intensity ratios within each spectrum     │
│    └─ use: peak-area ratios with errors at several photon energies  │
└─────────────────────────────────────────────────────────────────────┘
```

## Test-inferred capabilities (src/deppro/tests)

> **Reorganization of 2026-07-29**: 46 research scripts that were named `test_*.py` but
> defined no tests were moved to homes by role. **pytest now collects only real tests.**
> Read "tests" and "scripts" in the table below as different things.
>
> | Kind | Location | How to run |
> |---|---|---|
> | Tests | `src/deppro/tests/`, `src/deppro/app/tests/` | `pytest` (slow tests excluded by default) |
> | Benchmarks | `src/deppro/benchmarks/{accuracy,noise,optimization,regularization,robustness}/` | `python <file>` |
> | Diagnostic scripts | `src/deppro/diagnostics/` | `python <file>` |

Capabilities that can be read off the tests (excerpt):

- Automatic interface detection (consensus of gradient, 50 % crossing and inflection point)
    - tests/unit/test_interface_detection.py
- Profile comparison metrics (Wasserstein-1, centroid, moments, layer-wise comparison)
    - tests/unit/test_metrics.py
- Pipeline integration (structure estimation → solver selection → thickness estimation)
    - tests/integration/test_pipeline.py
- Inverse reconstruction with FreeSolver (model-free) and comparison of regularizations
    - tests/solver/test_free_solver.py
- Layer-thickness estimation with SemiFreeSolver (semi-constrained) and comparison of regularizations
    - tests/solver/test_semifree_solver.py
- GenericLayerSolver (thickness estimation for a known structure, stoichiometric constraints)
    - tests/solver/test_generic_layer_solver.py
- Noise and robustness evaluation (Poisson / WLS)
    - tests/benchmark/noise/test_wls_poisson.py
    - tests/benchmark/robustness/test_narrow_angle.py
- Regularization-parameter selection (L-curve / GCV)
    - tests/benchmark/regularization/test_alpha_selection.py
- Performance regression of the MLX batch solvers
    - tests/benchmark/test_mlx_perf_regression.py
- Repository hygiene (a file named `test_` must define tests, enforced mechanically)
    - tests/unit/test_repo_hygiene.py

Scripts (not tests; the old paths were all `.../test_<name>.py`):

- Uniform mixture versus layered structure → `diagnostics/uniform_detection.py`
- Behavior of the structure estimator → `diagnostics/structure_analyzer.py`
- Thickness accuracy and a 5-layer stack → `diagnostics/thickness_accuracy.py`, `diagnostics/five_layer_free.py`
- Film structure with GenericLayer → `diagnostics/film_structure_solver.py`
- Failure rate over 100 trials → `benchmarks/robustness/failure_rate_100trials.py`
- Comparison of regularizations such as L1 → `benchmarks/regularization/l1_regularization.py`
- Numba JIT and solver comparison → `benchmarks/optimization/numba_jit.py`, `benchmarks/accuracy/solver_comparison.py`

Note: the benchmark and diagnostic scripts are exploratory checks. Their results depend
on conditions when applied to measured data.

### Solver comparison

| Solver | Degrees of freedom | What is optimized | Use |
|---------|--------|-------------|------|
| `GenericLayerSolver` | low | the thickness of each layer (and the stoichiometry with `optimize_stoichiometry=True`) | films with a known layer structure |
| `FreeSolver` | high | the concentration of every element at every depth | exploring a film of unknown structure |
| `SemiFreeSolver` | medium | the concentration of the free elements at each depth, and the position of the substrate interface expressed as an erf | films whose substrate interface is one erf (multilayers included) |
| `EnergySeriesSolver` | high | the fraction of every phase at a set of depth nodes, under a smoothness penalty | intensity ratios measured at several photon energies (and angles) |

`SemiFreeSolver` was used in the two published papers (JVST A, doi:10.1116/6.0005585;
SIA, doi:10.1002/sia.70123) for the analysis of C/Al₂O₃/TiO₂/Si multilayers (L1
regularization, interface width fixed at 5 Å FWHM).

## Handling of the interface width

The angle-resolved intensity depends on both the position and the width of an
interface through the same exponential attenuation, and the position is determined
far more strongly. The interface width is therefore not estimated but fixed
(`optimize_abruptness=False` and the like). The fixed width is a regularization choice,
not a measurement. The explanation of this treatment, and the sensitivity to the width
(2.5–10 Å) in the JVST analysis, are in §III.A of JVST A, doi:10.1116/6.0005585.

## Examples and feature descriptions

### FreeSolver example (`src/deppro/examples/freesolver_recommended.py`)

A synthetic 3-layer film (Al₂O₃ 0–15 Å / SiO₂ 15–45 Å / Si, erf interfaces with σ = 3 Å,
depth grid 0–98 Å in 2 Å steps), angles 0/30/45/60°, Al Kα, 2 % relative Gaussian
noise on the intensities (seed 42; clipped at 1e-6 after adding, then normalized per
angle), `SolverConfig.recommended(alpha=0.0003)` (MEM), exponential prior, and
constraints. RMSE is the RMSE of the concentrations over all depths and elements.

| Compound table | RMSE | χ² | Al³⁺ (0 Å) | Si⁰ (80 Å) | O²⁻ (0 Å) |
|---|---|---|---|---|---|
| Truth | – | – | 0.400 | 1.000 | 0.600 |
| Bundled with toyomacro v0.3.1 (default) | 0.1291 | 1.67e-03 | 0.385 | 0.890 | 0.602 |
| External `CompoundTable.csv` via `DEPPRO_COMPOUND_TABLE_PATH` | 0.1210 | 1.38e-03 | 0.387 | 0.912 | 0.602 |

Measured 2026-10-04 with Python 3.12.11 / NumPy 2.3.3 / SciPy 1.16.3. The result
depends on the source of the compound table. The compound table of toyomacro v0.8.1,
which the `fit` extra now installs, is identical to that of v0.3.1.

The "near-perfect reconstruction (RMSE 0.056, 2026-01-29)" that used to be stated
here has been withdrawn. The same example in the first version of this repository
(2026-07-16), with the same CSV table, also gives RMSE 0.1210, the same value as the
current version. Code changes since 2026-07-16 are therefore not the cause of the
difference from 0.056. The code and conditions of 2026-01-29, when 0.056 was written
down, cannot be verified and are not recorded in this repository.

**Settings of this example**:
1. **Exponential prior** (Livesey 1994): `d_penetration = λ_substrate`
2. **MEM regularization**: α = 0.0003 (the default of `SolverConfig.recommended()`. The
   value was chosen on the synthetic example with 2 % noise; a sweep over α has not been
   checked in the current version. Adjust it to the sample and the noise)
3. **Constraints**: `use_sum_constraint=True`, `use_charge_constraint=True`

### Films of variable composition

Giving `stoichiometry_bounds` to a `LayerDefinition` makes the stoichiometry an
optimization parameter (oxygen-deficient SiOx, nitrided layers, and so on).

**Example**:
```python
# Oxygen-deficient SiOx
layer = LayerDefinition(
    name="SiOx",
    element_indices=[0, 1],  # Si, O
    stoichiometry={0: 1, 1: 2.0},  # initial value: SiO2
    stoichiometry_bounds={1: (1.5, 2.0)},  # optimize the O ratio within 1.5-2.0
)

config = GenericLayerConfig(
    layers=[layer],
    substrate=...,
    optimize_stoichiometry=True,  # enable stoichiometry optimization
)
```

**Inspecting the result**:
```python
result = solver.solve(I_obs)
print(result.layer_stoichiometries)  # optimized stoichiometry of each layer
print(result.assumptions)            # the assumptions used (for display)
print(result.summary())              # summary
```

**Note**: the interface width stays fixed even when the stoichiometry is variable
(see "Handling of the interface width" above).

### Automatic substrate detection

`StructureAnalyzer.detect_substrate()` detects the substrate from angle-resolved data:

**Detection algorithms**:
1. **Slope method**: the element with the most negative `d(ln I)/d(1/cosθ)` is the deepest (the substrate)
2. **Ratio method**: the element with the smallest `I(60°)/I(0°)` is the deepest
3. **Compound substrate**: elements with similar slopes are grouped

**Fallback conditions**:
- all elements have a similar angle dependence → possibly a uniform mixture
- all elements have a positive slope → no substrate signal (possibly a thick film)

## Constraint system

SemiFreeSolver builds the following constraints in **algebraically**:

| Constraint | Formula | Implementation |
|------|------|------|
| Sum of concentrations | Σ D_e = 1 | algebraic |
| Charge conservation | Σ (oxidation state × D_e) = 0 | `free_linked_const` |

## Usage examples

### GenericLayerSolver (multilayer)

```python
config = GenericLayerConfig(
    layers=[
        LayerDefinition(name="C", element_indices=[0], stoichiometry={0: 1}),
        LayerDefinition(name="Al2O3", element_indices=[1, 4], stoichiometry={1: 2, 4: 3}),
        LayerDefinition(name="TiO2", element_indices=[2, 4], stoichiometry={2: 1, 4: 2}),
        LayerDefinition(name="SiO2", element_indices=[3, 4], stoichiometry={3: 1, 4: 2}),
    ],
    substrate=LayerDefinition(name="Si", element_indices=[5], stoichiometry={5: 1}),
    initial_thicknesses=[5.0, 15.0, 35.0, 30.0],
    initial_widths=[2.0, 3.0, 4.0, 5.0],
    linked_element_index=4,  # O
)
solver = GenericLayerSolver(tm, SolverConfig(method='LLS'), config)
```

### FreeSolver (using `SolverConfig.recommended()`)

```python
from deppro import (
    FreeSolver, SolverConfig, create_exponential_prior, IMFP
)

# IMFP of the substrate
imfp_si = IMFP.tpp2m(KE=1383, Nv=4, density=2.33, Aw=28.09, Eg=1.1)

# Exponential prior (Livesey 1994)
D_prior = create_exponential_prior(
    depth, n_elements=4, substrate_idx=2,
    d_penetration=imfp_si  # use the IMFP of the substrate
)

# MEM + α=0.0003 (default) + constraints
config = SolverConfig.recommended()

# Run the solver
solver = FreeSolver(tm, config, D_prior, elements=elements)
result = solver.solve(I_obs)
```

### SemiFreeSolver

#### Configuration example (multilayer, L1 regularization)

The values below show the form of the call; they are not the values used in the
papers' analyses. The settings of the JVST/SIA analyses (α and the form of the
objective) are in §III.A of JVST A, doi:10.1116/6.0005585.

```python
from deppro import SemiFreeSolver, SemiFreeSolverConfig, SolverConfig

config = SolverConfig(
    method='L1',      # L1 regularization
    alpha=1.0,        # regularization strength (example value); adjust to the data and the noise
    max_iter=100,
)

semi_free_config = SemiFreeSolverConfig(
    thickness_init=70.0,
    abruptness_init=5.0,         # interface width (FWHM, Å); fixed by default (optimize_abruptness=False)
    thickness_bounds=(10.0, 90.0),
    free_indices=[0, 1, 2, 3],   # C, Al, Ti, Si(ox)
    linked_indices=[4],          # O (determined by charge conservation)
    substrate_indices=[5],       # Si
)

solver = SemiFreeSolver(
    tm, config, semi_free_config,
    elements=elements,
    D_prior=None,     # no prior (a uniform value at the lower bound min_conc); the L1 term is then close to sum|D|
    use_numba=True,   # use the Numba JIT
)
result = solver.solve(I_obs)
```

#### Basic configuration (single layer)

```python
from deppro import SemiFreeSolver, SemiFreeSolverConfig

config = SemiFreeSolverConfig(
    thickness_init=30.0,
    abruptness_init=5.0,        # the interface width is kept fixed (see "Handling of the interface width" above)
    optimize_abruptness=False,
    free_indices=[0],           # optimized freely
    linked_indices=[1],         # determined by charge conservation
    substrate_indices=[2],      # substrate (erf)
)
solver = SemiFreeSolver(tm, SolverConfig(method='LLS'), config)
```

### EnergySeriesSolver (photon-energy series)

`deppro.energy_series` inverts a series in which the photon energy changes and the
emission angle need not. `EnergySeriesTransferMatrix` stacks one row per (photon energy,
angle) pair, energy by energy; `EnergySeriesSolver` fits ratios of intensities within each
row.

```python
import numpy as np
from deppro import ElementConfig
from deppro.energy_series import (
    EnergySeriesTransferMatrix, EnergySeriesSolver, IntensityRatio, cross_section_ratio,
)

# Measured, one value per photon energy: energies (eV), alloy_fraction (alloy share of the
# Au 4f area) and si_over_au (Si 2p area over Au 4f area, not corrected for cross sections)
tm = EnergySeriesTransferMatrix(
    depth=np.arange(0.5, 60.5, 1.0), step_size=1.0,   # Å, centers of the cells
    photon_energies=energies, angles=0.0,             # every energy with every angle
    work_function=0.0,                                # energies refer to the Fermi level
    imfp='TPP-2M',                                    # or 'TPP', 'TPP-2', 'JTP'
)
species = [
    ElementConfig('Au', '4f', 'Au', binding_energy=84.0),    # 0: metal, the substrate
    ElementConfig('Au', '4f', 'Au', binding_energy=84.7),    # 1: Au in the alloy
    ElementConfig('Si', '2p', 'Si', binding_energy=100.0),   # 2: all Si
]
s = cross_section_ratio(('Si', '2p'), ('Au', '4f'), tm.photon_energies)
ratios = [
    IntensityRatio([1], [0, 1], alloy_fraction, sigma=0.03),
    IntensityRatio([2], [0, 1], si_over_au, sigma=0.05 * s, sensitivity=s),
]
solver = EnergySeriesSolver(tm, species, substrate=0, nodes=np.arange(0.0, 60.0, 2.5), alpha=2.5)
result = solver.solve(ratios)            # result.D_opt: fractions [nDepth, nSpecies]
```

- **Model.** The value of a ratio is `scale × sensitivity ×` (emitters of the numerator
  seen at the surface) / (those of the denominator). `sensitivity` holds the known
  dependence of the raw peak areas on the photon energy (cross sections, analyzer
  transmission, angular asymmetry); leave it at 1 if the areas are already corrected.
  `scale` is a constant, 1 when all these and the densities are taken at face value. An
  error in the energy dependence of `sensitivity` moves the depths, and neither
  `scan_scale` nor `chi2` shows it. The mean free paths follow the fitted composition, and
  the substrate continues below the depth grid.
- **Species and ratios.** List one line per phase, and for the N states of one line give
  N − 1 fractions. N species need N − 1 independent ratios that link them all to the
  substrate; otherwise the data do not fix some of the amounts, and `solve` raises an error.
- **The factor between two core levels is not fitted.** For a film at the surface, with its
  level in the numerator, a factor that is too small is hidden by a thicker, more gradual
  film at nearly the same misfit: halving it roughly doubles the amount of the film species.
  One that is too large is hidden only while the film is thin or gradual.
  `solver.scan_scale(ratios, 1, [0.25, 0.5, 1, 2, 4])` solves again with the scale of
  `ratios[1]` multiplied by each factor. Quote only what holds along the scan and in nearly all
  refits of `bootstrap`, or state the factor together with the depth. The minimum of `chi2`
  is not an estimate of the factor: `chi2` usually falls toward the thicker film even when
  the true factor is 1.
- **Mean free paths.** All depths are proportional to them: an error of 10 % there changes
  every depth by about 10 % without a sign in `chi2`.
- **Average over the probed area.** The film is taken as uniform in the plane. Patches side
  by side are fitted just as well, at every energy and angle, with about the composition
  averaged over the area. A mixed layer or a gradual transition can therefore also be patches
  or islands; only a laterally resolved measurement tells them apart.
- **A flat surface.** A film of constant thickness on particles much larger than the depths
  is fitted just as well, but comes out too thick, by a factor of up to 2 for thin films.
- **Smoothness.** `alpha` (Å) weighs `∫(dD/dz)² dz` for each species and does not depend on
  the node spacing. `chi2` grows smoothly with it, so no value stands out: state the one
  used and give the range over `solver.scan_alpha(ratios, [0.1, 1, 10])` (factors on
  `alpha`). `result.n_effective` is about how many numbers the data fix at this `alpha`;
  compare `chi2` with `n_data − n_effective`.
- **Nodes.** The deepest one is pure substrate and must lie well below the film for every
  factor of a scan. Check this by adding deeper nodes, because `chi2` need not show it.
- **Random errors.** `solver.bootstrap(ratios)` fits data drawn from the fitted model and
  returns one result per sample. The spread can be skewed; quote percentiles, from enough
  samples that they do not change with `seed`. They leave out the smoothing, the factor and
  the mean free paths. For sharp layers the whole range usually lies slightly too deep, and
  the amount of the whole film tends to come out too large. The upper ends, and how often two
  layers change places, grow with the depth of the deepest node, because the data hardly
  limit traces far below the film; state that depth and `alpha` too.
- **Summary numbers** for species `e`, in Å: `result.amount(e)`, the thickness of a dense
  layer of the same material, and `result.median_depth(e)`, the depth above which half of it
  lies.
- **Cross sections.** `cross_section_ratio` adds the spin-orbit components of a subshell and
  raises an error outside the tabulated energies instead of extrapolating. The Yeh-Lindau
  table has no values between 1487 and 8048 eV; use `source='scofield'` there.
- **Other solvers.** `FreeSolver`, `SemiFreeSolver` and `GenericLayerSolver` accept an
  `EnergySeriesTransferMatrix` in place of a `TransferMatrix`; "angle" then means "row".
  First call `tm.compute(D, elements)` with a guess `D` of the concentrations
  [nDepth, nElement], and repeat with the result, because the mean free paths depend on it.
  The intensities must be corrected for the cross sections and the analyzer transmission,
  and the depth grid must reach several mean free paths below the film.

`python -m deppro.examples.energy_series_au_si` applies the solver to a published Au/Si
series and prints both scans.

### SemiFreeSolver + stoichiometric mode (NON / ONO analysis)

For systems in which O and N vary independently, such as NON (Si₃N₄/SiO₂/Si₃N₄/Si)
or ONO structures, use `stoichiometric_mode='stoichiometric'`.

```python
from deppro import SemiFreeSolver, SemiFreeSolverConfig

# Configuration for NON / ONO analysis
# Element indices: 0=Si-O, 1=O, 2=N, 3=Si-B
config = SemiFreeSolverConfig(
    free_indices=[1, 2],       # optimize O and N independently
    linked_indices=[],          # no linked elements (unlike charge_balance)
    substrate_indices=[3],      # Si-B

    stoichiometric_mode='stoichiometric',  # for NON / ONO
    stoichiometric_rules={
        0: ([1, 2], [0.5, 0.75])  # Si-O = 0.5*D_O + 0.75*D_N (stoichiometry)
    },
    stoichiometric_constraint_coeffs=[1.5, 1.75],  # (3/2)*O + (7/4)*N = 1 - SiB

    thickness_init=25.0,
    optimize_abruptness=False,
)
solver = SemiFreeSolver(tm, SolverConfig(method='LLS'), config)
result = solver.solve(I_obs)
```

### Choosing the stoichiometric mode

| System | Mode | Reason |
|---|--------|------|
| SiO₂/Si | `charge_balance` (default) | fixed O/Si ratio |
| C/Al₂O₃/TiO₂/SiO₂/Si | `charge_balance` | each layer has a fixed composition |
| NON (Si₃N₄/SiO₂/Si₃N₄) | `stoichiometric` | O and N vary independently at different depths |
| ONO (SiO₂/Si₃N₄/SiO₂) | `stoichiometric` | O and N vary independently at different depths |
| Oxygen-deficient SiOx | `stoichiometric` | the O ratio changes with depth |
| Graded SiGe | `stoichiometry_bounds` recommended | the composition changes continuously |

**Limits of automatic detection**:
- `StructureAnalyzer.use_stoichiometric_mode` is advisory
- multilayer oxides (fixed composition per layer) can be misdetected
- **choose the mode explicitly, based on an understanding of the system**

**How to tell them apart**:
1. **the same pair of elements (O/N) varies at different depths** → `stoichiometric`
2. **different compounds in different layers (fixed within each layer)** → `charge_balance`

**How to choose a mode**:
1. distinguishable by chemical shift → treat as separate elements → GenericLayerSolver
2. not distinguishable, and the composition differs between layers → stoichiometric_mode

### ARXPSPipeline (automatic analysis)

```python
from deppro import ARXPSPipeline

pipeline = ARXPSPipeline()
result = pipeline.analyze(
    I_obs, tm, elements,
    element_labels=['Si_ox', 'O', 'Si_bulk'],
)

if result.success:
    print(f"Thicknesses: {result.layer_thicknesses}")
```

### Automatic substrate detection + FreeSolver

```python
from deppro import (
    StructureAnalyzer, FreeSolver, SolverConfig,
    create_exponential_prior, IMFP
)

# Step 1: detect the substrate
analyzer = StructureAnalyzer()
result = analyzer.analyze_with_substrate_detection(I_obs, angles, element_labels)

if result.substrate_detection.has_substrate:
    substrate_idx = result.substrate_detection.substrate_indices[0]
    print(f"Detected substrate: {element_labels[substrate_idx]}")

    # Step 2: IMFP and exponential prior
    imfp_substrate = IMFP.tpp2m(KE=1383, Nv=4, density=2.33, Aw=28.09, Eg=1.1)
    D_prior = create_exponential_prior(
        depth, n_elements=4, substrate_idx=substrate_idx,
        d_penetration=imfp_substrate
    )

    # Step 3: run FreeSolver
    solver = FreeSolver(tm, SolverConfig.recommended(), D_prior, elements)
    result = solver.solve(I_obs)
else:
    print(f"⚠️ {result.substrate_detection.fallback_reason}")
    print("Give substrate_idx explicitly")
```

## Module Structure

```
deppro/
├── __init__.py              # package exports
├── depth_profile.py         # depth-profile generation
├── transfer_matrix.py       # transfer matrix, angle-resolved calculation
├── energy_series.py         # photon-energy series: stacked matrix and ratio solver
├── imfp.py                  # TPP-2M IMFP calculation
├── inverse_solver.py        # the inverse solvers
├── structure_analyzer.py    # automatic structure analysis
├── pipeline.py              # automatic analysis pipeline
├── benchmark.py             # benchmark system
├── cli_depth.py             # CLI tool
└── tests/                   # test suite
```

## CLI Commands

```bash
# Solve the inverse problem
python -m deppro.cli_depth solve --input intensity.csv --config model.yaml

# Generate a configuration-file template
python -m deppro.cli_depth init-config --model multilayer --output config.yaml

# Benchmark
python -m deppro.benchmark --quick
```

## Notes on high emission angles

- The larger the emission angle, the weaker the substrate signal. For a film that is
  thick compared with the IMFP, the signal is close to zero above about 75° (the angle
  at which it fades depends on the thickness and the IMFP)
- SemiFreeSolver normalizes by the substrate signal by default, so including angles
  with a weak substrate signal can make it unstable

## Regularization methods

### FreeSolver configuration

```python
# Preset
config = SolverConfig.recommended()  # MEM + α=0.0003 (default) + constraints

# Or by hand
config = SolverConfig(
    method='MEM',
    alpha=0.0003,              # the default of recommended(); adjust to the sample and the noise
    use_sum_constraint=True,   # Σconc = 1
    use_charge_constraint=True # charge conservation
)
```

**Note**: LLS does not use α, so the prior term has no effect. The exponential prior
needs MEM.

### Comparison of regularization methods

| Method | Character |
|------|------|
| `LLS` | no regularization (α unused) |
| `L1` | minimizes sum\|D − D_prior\|; in `FreeSolver` the default prior equals the lower bound, so under the sum-to-one constraint this term is constant and does not favor sparse profiles |
| `L2` | smooth solutions |
| `MEM` | maximum entropy; combined with the exponential prior |

The default α is 1.0 in `SolverConfig` and 0.0003 in `SolverConfig.recommended()`.
Neither suits every sample; adjust it to the data and the noise.

## Noise models

### Gaussian versus Poisson noise

⚠️ **Poisson X % and Gaussian X % are not directly comparable**

| Noise | Definition | Behavior at low intensity |
|--------|------|----------------|
| Gaussian X % | σ = X % at every intensity | constant |
| Poisson X % | σ = X % **only at the maximum intensity I = 1.0** | σ ≈ 3X % at I = 0.1 |

**RMS-equivalent comparison** (the ratio depends on the distribution of intensities;
the values below are a guide):
- Poisson 0.5 % ≈ Gaussian 2 % (RMS basis)
- Poisson 2 % ≈ Gaussian 8 % (RMS basis)

**Recommendation**: compare benchmark results at RMS-equivalent noise

## Physical background

### TPP-2M IMFP calculation

```python
from deppro import IMFP

imfp = IMFP.tpp2m(
    KE=1383.1,      # kinetic energy (eV)
    Nv=16,          # number of valence electrons
    density=2.2,    # g/cm³
    Aw=60.08,       # molecular weight (g/mol)
    Eg=9.0,         # band gap (eV)
)
# → 38.6 Å (SiO2, the value of the TPP-2M formula)
```

### Reference material parameters

| Compound | Density | Molecular weight | Valence electrons | Band gap |
|--------|------|--------|----------|---------------|
| SiO2 | 2.2 | 60.08 | 16 | 9.0 eV |
| Si | 2.33 | 28.09 | 4 | 1.1 eV |

## Dependencies

- numpy
- scipy
- matplotlib (for visualization)

## Related files

- `../tests/`: test suite
