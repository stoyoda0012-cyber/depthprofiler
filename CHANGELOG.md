# Changelog

All notable changes to `deppro` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases are
tagged `vX.Y.Z` on `main`; each tagged release is archived on Zenodo for a
citable DOI. Until 1.0 the API may change between minor versions.

## [Unreleased]

### Changed

- **The `fit` extra installs toyomacro v0.9.0** (was v0.8.1). With the default
  tables, the binding energies of Np to Fm (Z = 93 to 100) change for the 4p,
  4d, 4f, 5p, 5d and 6p doublets, 95 values in all: toyomacro now holds the
  values printed in the 2018 and 2019 Trzhaskovskaya tables, where it held one
  value for both members of a doublet. Np 4f7/2, for example, is 403.4 eV
  instead of 460.4, and Np 4f5/2 is 414.3. The kinetic energies of these lines
  change by the same amounts. No other element changes, and neither do the
  compound, cross-section and angular tables that deppro reads.

## [0.4.1] - 2026-12-26

### Changed

- **The `fit` extra installs toyomacro v0.8.1** (was v0.3.1). Its compound and
  Scofield tables are identical to those of v0.3.1. With the default tables,
  two values that deppro reads change:
  - Co 3p3/2 binding energy (also used for `3p`): 59 eV instead of 60, so the
    kinetic energy of that line is 1 eV higher.
  - Yeh-Lindau Cu 3d at 8047.8 eV: toyomacro withholds the printed value as a
    suspected misprint, so the line now ends at 1486.6 eV. Above that energy
    `CrossSectionDatabase` extrapolates instead of interpolating
    (`is_extrapolated` is set) and gives a smaller value: 0.23 times the
    previous one at 5414.7 eV, 0.15 times at 8047.8 eV.
    `energy_series.cross_section_ratio` raises a `ValueError` there.
- **The `nn` extra installs dnndenoiser v0.2.0** (was v0.1.2). The network code
  that `HaxpesDenoiser` loads is identical in the two releases, so existing
  weights load as before. `dnndenoiser infer` now reads a measured frame stack.
  dnndenoiser's own `evaluate` command and `SyntheticGenerator.save_hdf5` have
  breaking changes, and its `train --seed` now takes effect for `noise2clean`
  and `noise2noise`, where it was ignored; deppro uses none of these. See its
  changelog.
- The README no longer says that the two Anscombe acceptance tests pass on
  Linux: `test_anscombe_improves_poisson` fails in some Linux CI runs of the
  same solver code. The cause has not been established. The tests, their limits
  and the solvers are unchanged.

## [0.4.0] - 2026-12-26

### Added

- **Depth profiles from a photon-energy series** (`deppro.energy_series`).
  `EnergySeriesTransferMatrix` stacks the transfer matrices of several photon
  energies and emission angles, with a choice of mean free path formula (TPP,
  TPP-2, TPP-2M, JTP), and is accepted by `FreeSolver`, `SemiFreeSolver` and
  `GenericLayerSolver`. `EnergySeriesSolver` fits intensity ratios within each
  spectrum, so the photon energies need no common intensity scale. The constant
  factor between two core levels (film over substrate) is an input, not a fit
  parameter, because a factor that is too small is hidden by a thicker film:
  `scan_scale` shows the dependence. `cross_section_ratio` gives the ratio of
  two subshell cross sections. `python -m deppro.examples.energy_series_au_si`
  applies the solver to a published Au/Si series. Existing solvers and their
  results are unchanged.

### Fixed

- The Quick Start of `docs/api_reference.md` stopped with a `NameError` and
  never computed the transfer matrix. It now runs once `I_obs` holds the
  measured intensities.

## [0.3.0] - 2026-12-24

### Added

- **Web fixtures for layered films.** A synthetic case in
  `src/deppro/tests/fixtures/web/` can now give `layers` (thickness and film
  fractions, from the surface down) instead of one `film_fractions`; the
  procedure is documented in `web_fixtures.py`. Three cases use it: C / Al2O3
  / TiO2 / Si and HfO2 / SiO2 / Si at Ga K-alpha, and a thin HfO2 / SiO2 / Si
  at Al K-alpha. The twelve existing fixture files are unchanged.

- **An example that takes a folder of HAXPES-Lab `.pxt` files to a depth
  profile.** `python -m deppro.examples.haxpes_lab_depth_profile DATA_DIR
  --polar 30` sums the frames of an SES Fixed-mode, Angular56 measurement
  (angle slices pre-binned by SES), integrates the peak areas, and runs
  `SemiFreeSolver`; the sample (regions, compounds, roles, optional cross
  sections) is described in a YAML file (`haxpes_lab_sample.yaml`).
  `--inspect` lists the regions in the files and flags unreadable ones. The
  fitted thickness depends on the starting value and on the depth step, so
  the example solves from the nominal thickness and also prints the result
  for other starts. Checked on one data set only (C/Al2O3/TiO2/Si).
  A Japanese walk-through is in `docs/ja/HAXPES_LAB_QUICKSTART.md`.
- **Web fixtures for ports of the single-point inversion.**
  `src/deppro/tests/fixtures/web/` holds twelve cases (a film on a
  substrate, synthetic intensities or Poisson counts, inverted by
  `SemiFreeSolver.solve_alternating`) with deppro's NumPy-path results, for
  a port to another runtime such as Pyodide to check itself against. They
  are written by `python -m deppro.tests.web_fixtures --write` and are not
  part of the package. For contributors: `test_web_fixtures.py` fails when
  the forward model or the solver source changes, until the fixtures are
  regenerated and their diff reviewed.

### Fixed

- `deppro.simulate.run_simulation` failed with a bare `ZeroDivisionError`
  from the compiled generation kernel when the configured photon energy was
  below the preset's `min_photon_energy` (the default 1486.6 eV with the
  1s-orbital presets): the kinetic energies turned negative, TPP-2M returned
  NaN IMFPs, and nothing checked them. It now raises a `ValueError` naming
  the photon energy and the preset's minimum before any work, and
  `RandomProfileSampler.generate_batch` refuses a `lambda_basic` with
  non-finite or non-positive entries, naming the emitting elements. The CLI
  (`python -m deppro.simulate`), which already raised the energy
  automatically with a warning, is unchanged.
- `deppro solve --loops N` decayed the wrong term. Each loop after the first
  multiplied `alpha` by 0.8, which weakens the regularization, while the
  MATLAB original (`degree = degree*0.8` in `Run_DepthProfiling.m`),
  `FreeSolver.solve`, the streaming pipeline and the MLX batch solver all
  multiply the data weight `degree` by `degree_decay`, which strengthens it
  relative to the data term (`0.5*degree*chi2 + alpha*R`). The CLI now
  decays `degree` by `SolverConfig.degree_decay` (0.8) and keeps `alpha`
  fixed. **Results of `deppro solve` with `--loops` greater than 1 change;**
  a single loop (the default) is unaffected. The loop also rebuilt
  `SolverConfig` from a fixed list of fields, so any other field would have
  fallen back to its default from loop 2 on; it now carries every field
  over. `result.json` records `n_loops`, `degree_decay` and `degree_final`.
- `python -m deppro.streaming_pipeline` failed on its first pixel: Phase 1
  unpacked eight values from `solver_workers.worker_phase1`, which returns
  nine (chi2 and objective are separate). The worker's docstring said eight.
  An end-to-end Phase 1 test on a 2 × 2 synthetic map was added
  (`tests/integration/test_streaming_pipeline_phase1.py`).
- `deppro.simulate.H5Writer` wrote the binding energies only as
  `ezdeprof/BindingEnergy`; `streaming_io.StreamingDepthReader` (and the
  MATLAB dialect) read `ezdeprof/bindingenergy`. The writer now writes both,
  so a simulated map can be fed to the streaming pipeline.
- `GenericLayerSolver._build_profile` reset the linked-element column after
  the substrate had been added, so a substrate that contains the linked
  element (an oxide substrate with `linked_element_index` = O) lost its share
  of it and came out as the cation alone.
- `MLXBatchGenericLayerSolver` dropped the substrate's share of the linked
  element (`solvers_mlx.layer_lm.build_layer_coefficients`), the same
  defect as in `GenericLayerSolver._build_profile`. A substrate that
  contains the linked element (an oxide substrate) came out as the cation
  alone. **Results of `MLXBatchGenericLayerSolver` change for such
  substrates;** others are unaffected.
- `VectorizedBatchSolver._gradient_batch` returned the gradient of the
  unnormalised least squares while the residual and the reported chi2 use
  per-angle-normalised intensities; it now takes the normalisation Jacobian
  into account, as `FreeSolver._gradient` does (`check_grad` relative error
  ~80 % before, < 1e-4 after; `tests/solver/test_vectorized_batch_gradient.py`).

### Known limitations

- The limitations of 0.1.0 about `SemiFreeSolverConfig(gradient_mode=True)`,
  the semi-free MLX acceptance test and the Anscombe acceptance tests still
  apply.

## [0.2.0] - 2026-11-05

### Added

- **Ground truth beside a reconstruction.** `deppro.tools.gt_vs_recon`
  (`python -m deppro.tools.gt_vs_recon --gt GT.h5 --recon EST.h5`, or
  `render_gt_vs_recon` from Python) draws a 2x2 figure. The top row holds
  the 3D isosurfaces of the ground truth and of the reconstruction, from the
  same view, with the same crop and element colors (the view and crop
  conventions of `deppro.tools.triptych`). The bottom row holds their
  (x, y)-averaged depth profiles. A heading gives the frame's RMSE (%, over
  all pixels, depths and elements) and W1 (Å, the median over pixels,
  averaged over elements). `load_profile` reads either `/D_est/data` or
  `/Dstk` files. `check_compatible` refuses a pair whose grid, depth axis or
  element order differ, and it lists every difference. One frame gives a
  PNG. Several frames give an MP4 and a poster PNG. A relative output path
  goes under `gt_vs_recon/` in the outputs directory (`DEPPRO_OUTPUTS`, else
  `outputs/` in a checkout or in the current directory).
  `--no-depth-peeling` keeps panels from coming out blank under software
  OpenGL. Rendering needs pyvista and imageio (imageio-ffmpeg for video).
  No extra installs them. The metrics and checks run without them.
- **Citation metadata for the archive.** `CITATION.cff` carries the Zenodo
  concept DOI (10.5281/zenodo.23877023) and the v0.1.0 version DOI
  (10.5281/zenodo.23877024). The README has a DOI badge and a citation
  section that asks you to cite the version DOI of the release you used.
- `CONTRIBUTING.md` (reporting problems, proposing changes, development
  setup, tests and acceptance gates, style, use of AI tools, governance) and
  `SUPPORT.md` (where to ask, what is supported, expected response),
  linked from the README.
- **English-only check.** A repository test fails if a shipped module,
  `README.md`, `CITATION.cff`, `CHANGELOG.md`, `pyproject.toml` or a
  Markdown file under `docs/` contains kana or kanji. `docs/ja/` is exempt
  because it holds the Japanese translations. The test does not scan
  `CONTRIBUTING.md`, `SUPPORT.md`, `paper/` or the READMEs inside
  `src/deppro/`, and it does not match full-width CJK punctuation.

### Changed

- **Documentation is in English.** The README is English only. The
  Japanese README is now at `docs/ja/README.md`, and the English one is
  authoritative. `docs/api_reference.md`, `docs/data_format.md` and
  `docs/environment_variables.md` are translated. One file is still in
  Japanese: `src/deppro/examples/theory/README.md`. Comments, docstrings
  and most documents now use American spelling. Identifiers keep their
  spelling (`default_colours`, `_forward_normalised`, `analyser_mode` and
  others). The README and the JOSS paper still have some British spellings.
- **Messages, printed text and CLI help are in English.** This covers
  every shipped module. Function, class and argument names and CLI options
  did not change. The strings that changed are:
  - exception messages (`ValueError`, `RuntimeError`, `NotImplementedError`,
    `GenerationError`, `MatlabGenerationError`, `ManifestRejected`,
    `UnsupportedLayout`);
  - the warnings and suggestions that `StructureAnalyzer` and
    `ARXPSPipeline` return;
  - the names and messages of the physics checks (`composition sum`,
    `non-negativity`, `substrate convergence`);
  - the verdicts and notes from `deppro.producer.gui_check`;
  - the verbose output of `GenericLayerSolver`;
  - the log lines of `deppro.app.pipeline_bridge` (`bridge A:` … `bridge D:`);
  - the test-case descriptions in `deppro.benchmark`;
  - the printed output and plot labels of the examples, and the printed
    output of `deppro.io.H5Writer`;
  - the free-text `note` and `role` fields that the producer writes to
    `manifest.json`;
  - the `--help` text of `deppro.tools.triptych`.

  If your code matches the old Japanese text or a physics-check `name`,
  update it.
- **README and JOSS paper.**
  - Both say who the package is for, what goes in and what comes out.
  - The README has a new section, "What you can do with it". It includes a
    list of what has been done with the package, what the current code can
    do but has not been published, and what is still to be verified.
  - The README's note that there is no ready-made runner now refers to
    measured data only. It also points to
    `python -m deppro.benchmarks.run_solver_landscape` for simulated stacks,
    which needs a source checkout.
  - The paper adds a state-of-the-field comparison with instrument MEM
    software, QUASES-ARXPS and SESSA. It also cites Murdoch & McCulloch
    (2023) and PROPHESY. It now has the SIA volume, issue and pages
    (58(12), 1112–1128).
  - Two corrections, also made in `docs/api_reference.md`:
    - In `FreeSolver`, the default L1 prior equals the lower bound. Under
      the sum-to-one constraint the L1 term is then constant, so it does
      not favor sparse profiles.
    - In `SemiFreeSolver`, only L1, L2 and MEM pull the thickness toward
      its starting value. LLS has no penalty.

### Fixed

- **`deppro.visualize_4d.load_gt_4d` can read files from
  `deppro.simulate.writer.H5Writer`.** Before this fix it failed with
  `KeyError` on every such file. `H5Writer.finalize` now writes
  `ezdeprof/element`, the element names with charges (`'Si(+4)'`). It also
  writes `ezdeprof/dxdydt` as `[[nx, ny, nt]]` (shape (1, 3), float64), the
  layout that `deppro.app.write_depth_estimate` uses. `finalize` takes two
  new optional arguments, `nx` and `ny`. Pass both or neither; passing only
  one raises `ValueError`. With neither, the file records the samples as one
  row, `[[n_pixels, 1, 1]]`. If `n_pixels` is not a multiple of `nx * ny`,
  `finalize` raises `ValueError` before it writes anything. Files written by
  earlier versions still lack both datasets. `docs/data_format.md` (dialect
  D3, §4.2 and the §6 dialect test) now describes the new layout.

### Known limitations

- The limitations of 0.1.0 about `SemiFreeSolverConfig(gradient_mode=True)`,
  the semi-free MLX acceptance test and the Anscombe acceptance tests still
  apply.

## [0.1.0] - 2026-11-02

First public release. Development before this release took place in a
private repository; the public history starts with a single commit that
imports the files selected for publication, and the earlier history is not
part of this repository.

### Added

- **Forward model.** `TransferMatrix` maps a discretized depth profile of
  composition to angle-resolved intensities, from inelastic mean free paths
  (TPP-2M) and the emission geometry. Compound, element binding-energy and
  cross-section tables come from user-supplied files named by `DEPPRO_*`
  environment variables, or otherwise from the `toyomacro` package
  (extra `fit`). The NIST compound binding-energy table has no default and
  must be supplied through `DEPPRO_COMPOUND_BE_TABLE_PATH`.
- **Classical inverse solvers** (NumPy/SciPy, the reference
  implementations): `FreeSolver` (free composition at every depth),
  `SemiFreeSolver` (adds the film thickness) and `GenericLayerSolver`
  (layer thicknesses, optionally interface widths and stoichiometry).
  `FreeSolver` and `SemiFreeSolver` accept unregularised least squares or
  an L1, L2 or maximum-entropy regulariser.
- **Batched solvers on Apple-silicon GPUs** (`deppro.solvers_mlx`, extra
  `mlx`) for the same three families, and a neural-network inverse solver
  on MLX (`deppro.inference`).
- **Synthetic forward simulator** for round-trip tests from a profile to
  intensities and back.
- **HAXPES preprocessing** (`deppro.haxpes`): frame stacks, angle binning,
  cross-section correction, and a bridge to the `dnndenoiser` package for
  frame denoising (extra `nn`).
- **Stored-result check of the JVST and SIA data deposit**
  (`python -m deppro.haxpes.deposit_replay`) and a document listing what
  can and cannot be recomputed from public material
  (`docs/REPRODUCTION_JVST_SIA.md`).

### Known limitations

- `SemiFreeSolverConfig(gradient_mode=True)` is not available and raises
  `NotImplementedError`.
- One acceptance test of the semi-free MLX solver does not pass; numerical
  equivalence of the MLX and CPU solvers is not claimed for all settings.
- Two acceptance tests of the Anscombe transform pass on the Linux CI but
  fail on the author's macOS machine.
- Most of the documentation is in Japanese; English versions will follow.

See the README for details.
