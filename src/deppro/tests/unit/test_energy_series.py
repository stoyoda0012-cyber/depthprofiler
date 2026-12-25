"""
Tests of deppro.energy_series: stacked transfer matrices for a photon-energy
series and the inversion of intensity ratios.

The measured ratios used here are the photon-energy series of an Au/Si film
published in Surf. Sci. 778 (2027) 123150 (doi:10.1016/j.susc.2026.123150),
taken from its data collection, doi:10.5281/zenodo.22328112 (CC BY 4.0), file
``data/imfp_sweep/fit_TPP-2M.csv`` (Si 2p / Au 4f: ``Nsi_obs`` times
``sigma_ratio``). They were measured at the JAEA soft X-ray
beamline BL23SU of SPring-8 under the facility-sharing program of the Japan
Atomic Energy Agency (proposal numbers in the article).
"""

import dataclasses
import re
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import erf

pytest.importorskip("toyomacro.data", reason="toyomacro not installed (compound and cross-section tables)")

from deppro import (  # noqa: E402  (after importorskip)
    ElementConfig,
    FreeSolver,
    GenericLayerConfig,
    GenericLayerSolver,
    LayerDefinition,
    SemiFreeSolver,
    SemiFreeSolverConfig,
    SolverConfig,
    TransferMatrix,
    create_exponential_prior,
)
from deppro.energy_series import (  # noqa: E402
    EnergySeriesSolver,
    EnergySeriesTransferMatrix,
    IntensityRatio,
    cross_section_ratio,
    emitter_density,
)
from deppro.imfp import IMFP, CompoundDatabase  # noqa: E402

DEPTH = np.arange(0.5, 100.5, 1.0)
SIO2_SI = [
    ElementConfig('Si', '2p', 'SiO2', binding_energy=103.5, oxidation_state=4),
    ElementConfig('O', '1s', 'SiO2', binding_energy=532.0, oxidation_state=-2),
    ElementConfig('Si', '2p', 'Si', binding_energy=99.5, oxidation_state=0),
]
METAL, ALLOY, SILICON = 0, 1, 2
AU_SI = [
    ElementConfig('Au', '4f', 'Au', binding_energy=84.0),
    ElementConfig('Au', '4f', 'Au', binding_energy=84.7),
    ElementConfig('Si', '2p', 'Si', binding_energy=100.0),
]
ENERGIES = np.array([500.4, 656.4, 799.4, 949.4, 1089.4, 1254.0])
ALLOY_FRACTION = np.array([0.449533, 0.433076, 0.450142, 0.411811, 0.392781, 0.372824])
SI_OVER_AU = np.array([0.055468, 0.032667, 0.024555, 0.021400, 0.015070, 0.013020])  # raw areas


def au_si_solver(alpha=0.25, depth=DEPTH, nodes=np.arange(0.0, 60.0, 2.5), **kwargs):
    tm = EnergySeriesTransferMatrix(depth, depth[1] - depth[0], ENERGIES, work_function=0.0)
    return EnergySeriesSolver(tm, AU_SI, METAL, nodes, alpha, **kwargs)


def measured_ratios(scale=1.0):
    sensitivity = cross_section_ratio(('Si', '2p'), ('Au', '4f'), ENERGIES)
    return [
        IntensityRatio([ALLOY], [METAL, ALLOY], ALLOY_FRACTION, 0.03),
        IntensityRatio([SILICON], [METAL, ALLOY], SI_OVER_AU, 0.05 * sensitivity, sensitivity, scale),
    ]


def oxide_profile(thickness, width=2.0):
    substrate = 0.5 * (1 + erf((DEPTH - thickness) / width))
    return np.column_stack([(1 - substrate) / 3, 2 * (1 - substrate) / 3, substrate])


def random_node_values(solver, rng, concentration=1.0):
    u = rng.dirichlet(np.full(len(solver.elements), concentration), solver.nodes.size)
    u[-1] = np.eye(len(solver.elements))[solver.substrate]
    return u


def interpolate(depth, nodes, node_values):
    return np.column_stack([np.interp(depth, nodes, column) for column in node_values.T])


def peak_areas(tm, D, elements):
    """Areas [row, species] from the matrices of the package, with the mean attenuation inside every cell."""
    tm.compute(D, elements)
    cell = tm.step_size / (tm.lambda_obs * np.cos(np.deg2rad(tm.angles))[:, None, None])
    return np.sum(tm.trans_mat * -np.expm1(-cell) / cell * D, axis=1) * [emitter_density(e) for e in elements]


# -----------------------------------------------------------------------------
# Forward model
# -----------------------------------------------------------------------------

def test_rows_equal_the_single_energy_matrices():
    D = oxide_profile(20.0)
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, [800.0, 1486.6], [0.0, 40.0]).compute(D, SIO2_SI)
    assert tm.n_angles == 4 and tm.trans_mat.shape == (4, 100, 3)
    for row, (energy, angle) in enumerate([(800.0, 0.0), (800.0, 40.0), (1486.6, 0.0), (1486.6, 40.0)]):
        single = TransferMatrix(DEPTH, 1.0, [angle], energy).compute(D, SIO2_SI)
        np.testing.assert_allclose(tm.trans_mat[row], single.trans_mat[0], rtol=1e-12)
        np.testing.assert_allclose(tm.lambda_obs[row], single.lambda_obs, rtol=1e-12)
        np.testing.assert_allclose(tm.forward(D)[row], single.forward(D)[0], rtol=1e-12)


def test_explicit_rows_and_correction():
    D = oxide_profile(20.0)
    grid = EnergySeriesTransferMatrix(DEPTH, 1.0, [800.0, 1486.6], [0.0, 40.0]).compute(D, SIO2_SI)
    L = np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 1.0]])
    rows = EnergySeriesTransferMatrix.from_rows(DEPTH, 1.0, [(1486.6, 40.0), (800.0, 0.0)])
    rows.compute(D, SIO2_SI, L_correction=L)
    np.testing.assert_allclose(rows.trans_mat, grid.trans_mat[[3, 0]] * L[:, None, :], rtol=1e-12)


def test_rows_use_every_option():
    depth, options = np.arange(0.25, 60.0, 0.5), dict(work_function=3.0, gamma_eff=0.8)
    D = np.full((depth.size, 3), 1 / 3)
    single = TransferMatrix(depth, 0.5, [40.0], 800.0, **options).compute(D, SIO2_SI)
    for tm in (EnergySeriesTransferMatrix(depth, 0.5, [800.0], 40.0, **options),
               EnergySeriesTransferMatrix.from_rows(depth, 0.5, [(800.0, 40.0)], **options)):
        np.testing.assert_allclose(tm.compute(D, SIO2_SI).trans_mat, single.trans_mat, rtol=1e-12)


def test_imfp_formula_can_be_chosen():
    compound = CompoundDatabase().get('SiO2')
    kinetic = 1000.0 - 99.5 - 4.5
    for version, name in enumerate(['TPP', 'TPP-2', 'TPP-2M', 'JTP'], start=1):
        for tm in (EnergySeriesTransferMatrix(DEPTH, 1.0, [1000.0], imfp=name),
                   EnergySeriesTransferMatrix.from_rows(DEPTH, 1.0, [(1000.0, 0.0)], imfp=name)):
            lam = tm.calculate_lambda_basic(SIO2_SI)[0, 2, 0]           # Si 2p of Si, through SiO2
            assert lam == pytest.approx(IMFP.from_compound(kinetic, compound, version), rel=1e-12)


@pytest.mark.parametrize('kwargs, message', [
    ({'imfp': 'TPP2M'}, 'imfp must be one of'),
    ({'angles': [0.0, 90.0]}, 'emission angles'),
    ({'angles': -10.0}, 'emission angles'),
    ({'gamma_eff': 0.0}, 'gamma_eff must be positive'),
    ({'depth': np.array([0.5, 1.5, 3.5])}, 'uniform grid'),
    ({'step_size': 0.5}, 'uniform grid'),
    ({'photon_energies': []}, 'non-empty'),
    ({'photon_energies': [np.nan]}, 'finite'),
])
def test_invalid_geometry(kwargs, message):
    arguments = {'depth': DEPTH, 'step_size': 1.0, 'photon_energies': [1000.0], **kwargs}
    with pytest.raises(ValueError, match=message):
        EnergySeriesTransferMatrix(**arguments)


def test_photon_energy_too_low_for_a_line_is_refused():
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, [1000.0, 580.0])
    with pytest.raises(ValueError, match='O1s .* kinetic energy of 43.5 eV at a photon energy of 580 eV'):
        tm.compute(oxide_profile(20.0), SIO2_SI)


@pytest.mark.parametrize('thickness', [15.0, 40.0])
def test_other_solvers_take_an_energy_series(thickness):
    """One emission angle; only the photon energy changes."""
    D = oxide_profile(thickness)
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, [800, 1000, 1250, 1500, 2000, 3000]).compute(D, SIO2_SI)
    I = tm.forward(D)
    semifree = SemiFreeSolver(
        tm, SolverConfig(method='L1', alpha=1e-4, max_iter=500),
        SemiFreeSolverConfig(free_indices=[0], linked_indices=[1], substrate_indices=[2],
                             thickness_init=25.0, abruptness_init=2.0),
        elements=SIO2_SI,
    ).solve(I)
    layers = GenericLayerSolver(
        tm, SolverConfig(method='LLS', max_iter=500),
        GenericLayerConfig(
            layers=[LayerDefinition(name='SiO2', element_indices=[0, 1], stoichiometry={0: 1, 1: 2})],
            substrate=LayerDefinition(name='Si', element_indices=[2], stoichiometry={2: 1}),
            initial_thicknesses=[25.0], initial_widths=[2.0], linked_element_index=1),
    ).solve(I)
    assert semifree.thickness == pytest.approx(thickness, abs=0.5)
    assert layers.layer_thicknesses[0] == pytest.approx(thickness, abs=0.5)

    prior = create_exponential_prior(DEPTH, n_elements=3, substrate_idx=2, d_penetration=30.0)
    free = FreeSolver(tm, SolverConfig(method='MEM', alpha=3e-4, max_iter=300), prior, elements=SIO2_SI).solve(I)
    np.testing.assert_allclose(tm.forward(free.D_opt), I, atol=0.05)
    assert DEPTH[np.argmax(free.D_opt[:, 2] > 0.5)] == pytest.approx(thickness, abs=2.0)


# -----------------------------------------------------------------------------
# Sensitivity between core levels
# -----------------------------------------------------------------------------

def test_cross_section_ratio_of_whole_subshells():
    from deppro.haxpes.cross_section_loader import CrossSectionDatabase
    database = CrossSectionDatabase()

    def sigma(symbol, orbitals, source):
        return sum(database.get_cross_section(symbol, o, 1254.0, source=source).cross_section_Mb for o in orbitals)

    yeh = cross_section_ratio(('Si', '2p'), ('Au', '4f'), [1254.0])
    assert yeh[0] == pytest.approx(sigma('Si', ['2p'], 'yeh_lindau') / sigma('Au', ['4f'], 'yeh_lindau'))
    # The loader's Scofield '2p' is 2p3/2 alone, so both components have to be added.
    scofield = cross_section_ratio(('Si', '2p'), ('Au', '4f'), [1254.0], source='scofield')
    assert scofield[0] == pytest.approx(
        sigma('Si', ['2p1/2', '2p3/2'], 'scofield') / sigma('Au', ['4f5/2', '4f7/2'], 'scofield'))
    assert scofield[0] == pytest.approx(yeh[0], rel=0.2)
    component = cross_section_ratio(('Ag', '3d'), ('Si', '2p3/2'), [1254.0], source='scofield')
    assert component[0] == pytest.approx(
        sigma('Ag', ['3d3/2', '3d5/2'], 'scofield') / sigma('Si', ['2p3/2'], 'scofield'))


def test_the_given_cross_section_table_is_used():
    class Doubled:
        """Every cross section of silicon is twice the tabulated one."""
        def get_cross_section(self, symbol, *args, **kwargs):
            from deppro.haxpes.cross_section_loader import CrossSectionDatabase
            entry = CrossSectionDatabase().get_cross_section(symbol, *args, **kwargs)
            factor = 2 if symbol == 'Si' else 1
            return dataclasses.replace(entry, cross_section_Mb=factor * entry.cross_section_Mb)

    lines = ('Si', '2p'), ('Au', '4f'), [1254.0]
    np.testing.assert_allclose(cross_section_ratio(*lines, database=Doubled()), 2 * cross_section_ratio(*lines))


@pytest.mark.parametrize('orbital, energy, source, message', [
    ('2p', 500.0, 'scofield', 'does not cover Si 2p1/2 at 500 eV'),
    ('2p', 9251.7, 'yeh_lindau', 'does not cover Si 2p at 9251.7 eV'),
    ('2p3/2', 1254.0, 'yeh_lindau', 'no spin-orbit components'),
    ('2p', 1254.0, 'other', 'source must be'),
])
def test_cross_sections_are_not_guessed(orbital, energy, source, message):
    with pytest.raises(ValueError, match=message):
        cross_section_ratio(('Si', orbital), ('Au', '4f'), [energy], source=source)


def test_emitter_density():
    # Diamond-structure silicon: eight atoms in a cube of 5.431 angstrom
    assert emitter_density(SIO2_SI[2]) == pytest.approx(8 / 5.431 ** 3, rel=0.01)
    # Two oxygen atoms for every silicon atom in SiO2
    assert emitter_density(SIO2_SI[1]) == pytest.approx(2 * emitter_density(SIO2_SI[0]))
    with pytest.raises(ValueError, match='does not occur'):
        emitter_density(ElementConfig('Si', '2p', 'Au', binding_energy=100.0))


# -----------------------------------------------------------------------------
# Inversion of ratios: the objective and its minimum
# -----------------------------------------------------------------------------

def objective(solver, ratios, u):
    """The documented objective, written with the matrices of the package and nothing from the solver."""
    step = solver.tm.step_size
    depth = np.arange(step / 2, 400.0, step)    # deep enough to need no correction below the grid
    rows = zip(solver.tm.photon_energies, solver.tm.angles)
    tm = EnergySeriesTransferMatrix.from_rows(depth, step, rows, 0.0, solver.tm.gamma_eff)
    I = peak_areas(tm, interpolate(depth, solver.nodes, u), solver.elements)
    total = 0.0
    for r in ratios:
        model = r.scale * r.sensitivity * I[:, r.numerator].sum(axis=1) / I[:, r.denominator].sum(axis=1)
        total += np.sum(((model - r.values) / r.sigma) ** 2)
    spacing = np.diff(solver.nodes)[:, None]
    return total + np.sum(solver.alpha * (np.diff(u, axis=0) / spacing) ** 2 * spacing)


def test_derivative():
    solver = au_si_solver()
    data = solver._check(measured_ratios())
    u = random_node_values(solver, np.random.default_rng(0))
    _, _, jacobian = solver._model(u, data)
    step = 1e-6
    for node, species in [(0, 0), (3, 1), (10, 2), (22, 1)]:
        v = np.stack([u, u])
        v[:, node, species] += [step, -step]
        upper, lower = (solver._model(w, data)[1] for w in v)
        np.testing.assert_allclose(jacobian[:, node, species], (upper - lower) / (2 * step), rtol=1e-6, atol=1e-7)


def test_result_is_the_minimum_of_the_documented_objective():
    """Checked against an independent evaluation and a general-purpose optimizer."""
    solver = au_si_solver(alpha=1.0, nodes=np.array([0.0, 8.0, 16.0, 24.0, 36.0]))
    ratios = measured_ratios()
    result = solver.solve(ratios)
    assert result.converged
    assert result.objective == pytest.approx(objective(solver, ratios, result.node_values), rel=1e-6)

    last = result.node_values[-1:]
    general = minimize(
        lambda x: objective(solver, ratios, np.concatenate([x.reshape(-1, 3), last])),
        np.full(12, 1 / 3), method='SLSQP', bounds=[(0, 1)] * 12,
        constraints={'type': 'eq', 'fun': lambda x: x.reshape(-1, 3).sum(axis=1) - 1},
        options={'maxiter': 200, 'ftol': 1e-10},
    )
    assert result.objective <= general.fun + 1e-6
    np.testing.assert_allclose(result.node_values[:-1].ravel(), general.x, atol=0.01)


def test_objective_with_every_setting_changed():
    """Thin cells, two angles, gamma_eff, one alpha per species, and a substrate that is not species 0."""
    tm = EnergySeriesTransferMatrix(np.arange(0.25, 80.0, 0.5), 0.5, ENERGIES[:3], [0.0, 50.0],
                                    work_function=0.0, gamma_eff=0.8)
    solver = EnergySeriesSolver(tm, [AU_SI[SILICON], AU_SI[METAL], AU_SI[ALLOY]], 1,
                                np.arange(0.0, 60.0, 5.0), alpha=[0.5, 1.0, 2.0])
    ratios = [IntensityRatio([2], [1, 2], ALLOY_FRACTION, 0.03),
              IntensityRatio([0], [1, 2], SI_OVER_AU, 0.004, 0.08)]
    result = solver.solve(ratios)
    assert result.converged
    np.testing.assert_array_equal(solver.alpha, [0.5, 1.0, 2.0])
    np.testing.assert_array_equal(result.node_values[-1], [0.0, 1.0, 0.0])
    assert result.objective == pytest.approx(objective(solver, ratios, result.node_values), rel=1e-6)
    for fitted, residual, ratio in zip(result.fitted, result.residuals, ratios):
        np.testing.assert_allclose(residual, (fitted - ratio.values) / ratio.sigma, atol=1e-9)


def test_result_does_not_depend_on_the_start():
    solver, rng = au_si_solver(), np.random.default_rng(1)
    reference = solver.solve(measured_ratios())
    for _ in range(5):
        other = solver.solve(measured_ratios(), initial=random_node_values(solver, rng))
        np.testing.assert_allclose(other.D_opt, reference.D_opt, atol=1e-4)


@pytest.mark.parametrize('spacing, alpha', [(5.0, 2.5), (2.5, 1e-3)])
def test_nearly_pure_starts_reach_the_same_profile(spacing, alpha):
    """Far from the minimum the full step overshoots, and many species vanish and return on the way."""
    solver, data = au_si_solver(alpha, nodes=np.arange(0.0, 60.0, spacing)), measured_ratios(0.05)
    reference = solver.solve(data)
    for seed in range(3):
        start = random_node_values(solver, np.random.default_rng(seed), concentration=0.2)
        other = solver.solve(data, initial=start)
        assert other.converged
        np.testing.assert_allclose(other.D_opt, reference.D_opt, atol=1e-3)


def test_contradictory_data_still_converge():
    """No profile gives such ratios; without step halving the iteration would go round in circles."""
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, [500.4, 656.4, 949.4], work_function=0.0)
    silicon = np.array([2.6, 1.9, 1.3])
    result = EnergySeriesSolver(tm, AU_SI, METAL, [0.0, 30.0, 60.0], alpha=2.0).solve([
        IntensityRatio(ALLOY, [METAL, ALLOY], [0.8, 0.25, 0.7], 0.001),
        IntensityRatio(SILICON, [METAL, ALLOY], silicon, 0.05 * silicon),
    ])
    assert result.converged and result.n_iterations < 50


def test_a_hidden_substrate_does_not_end_the_fit_early():
    """At 60 degrees the metal is up to 10,000 times weaker than the alloy above it."""
    nodes = np.arange(0.0, 60.0, 5.0)
    truth = np.zeros((nodes.size, 3))
    truth[:, SILICON] = np.interp(nodes, [0, 20], [1, 0])
    truth[:, METAL] = np.interp(nodes, [35, 45], [0, 1])
    truth[:, ALLOY] = 1 - truth.sum(axis=1)
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, ENERGIES, [0.0, 60.0], work_function=0.0)
    metal, alloy, silicon = peak_areas(tm, interpolate(DEPTH, nodes, truth), AU_SI).T
    result = EnergySeriesSolver(tm, AU_SI, METAL, nodes, alpha=1e-3).solve([
        IntensityRatio(ALLOY, METAL, alloy / metal, 0.03 * alloy / metal),
        IntensityRatio(SILICON, METAL, silicon / metal, 0.03 * silicon / metal),
    ])
    assert result.converged and result.chi2 < 0.2
    assert result.amount(ALLOY) == pytest.approx(30.0, abs=0.5)


def test_the_common_size_of_the_errors_does_not_matter():
    """Errors times c and alpha over c^2 divide the whole objective by c^2; the minimum stays where it is."""
    reference = au_si_solver().solve(measured_ratios())
    small = [dataclasses.replace(r, sigma=1e-8 * np.asarray(r.sigma)) for r in measured_ratios()]
    result = au_si_solver(alpha=0.25e16).solve(small)
    np.testing.assert_allclose(result.D_opt, reference.D_opt, atol=1e-6)
    assert result.n_effective == pytest.approx(reference.n_effective, rel=1e-6)
    np.testing.assert_allclose(au_si_solver().solve(small).node_values.sum(axis=1), 1.0, atol=1e-9)     # same alpha


def test_result_does_not_depend_on_the_grid():
    """Neither on its end (the substrate below it is part of the model) nor on the cell width."""
    reference = au_si_solver().solve(measured_ratios())
    for depth in (np.arange(0.5, 60.5, 1.0), np.arange(0.5, 400.5, 1.0)):
        other = au_si_solver(depth=depth).solve(measured_ratios())
        np.testing.assert_allclose(other.node_values, reference.node_values, atol=1e-6)
    fine = au_si_solver(depth=np.arange(0.125, 100.0, 0.25)).solve(measured_ratios())
    for species in (ALLOY, SILICON):
        assert fine.amount(species) == pytest.approx(reference.amount(species), rel=0.01)
        assert fine.median_depth(species) == pytest.approx(reference.median_depth(species), abs=0.05)


def test_the_given_compound_table_is_used():
    database = CompoundDatabase()
    database._compounds['Si'] = dataclasses.replace(database.get('Si'), density=2 * database.get('Si').density)
    solver, reference = au_si_solver(compound_db=database), au_si_solver()
    assert solver.densities[SILICON] == pytest.approx(2 * reference.densities[SILICON])
    assert np.all(solver._attenuation[:, :, SILICON] > 1.1 * reference._attenuation[:, :, SILICON])


# -----------------------------------------------------------------------------
# Known films and the measured series
# -----------------------------------------------------------------------------

def test_known_film_is_recovered():
    """Silicon on an alloy layer on metal; two angles, no noise."""
    nodes = np.arange(0.0, 60.0, 5.0)
    truth = np.zeros((nodes.size, 3))
    truth[:, SILICON] = np.interp(nodes, [0, 15], [1, 0])
    truth[:, ALLOY] = np.interp(nodes, [0, 15, 30], [0, 1, 0])
    truth[:, METAL] = 1 - truth.sum(axis=1)
    energies, angles = np.linspace(500.0, 6000.0, 8), [0.0, 60.0]
    depth = np.arange(0.5, 1500.5, 1.0)         # deep enough for the highest energy
    I = peak_areas(EnergySeriesTransferMatrix(depth, 1.0, energies, angles),
                   interpolate(depth, nodes, truth), AU_SI)
    gold = I[:, METAL] + I[:, ALLOY]
    geometry = EnergySeriesTransferMatrix(DEPTH, 1.0, energies, angles)
    result = EnergySeriesSolver(geometry, AU_SI, METAL, nodes, alpha=1e-3).solve([
        IntensityRatio(ALLOY, [METAL, ALLOY], I[:, ALLOY] / gold, 1e-4),
        IntensityRatio(SILICON, [METAL, ALLOY], I[:, SILICON] / gold, 1e-4),
    ])
    assert result.converged and result.chi2 < 0.01
    np.testing.assert_allclose(result.node_values, truth, atol=0.02)


@pytest.mark.parametrize('silicon, alloy, width', [(5.0, 20.0, 2.0), (8.0, 16.0, 0.2), (3.0, 40.0, 4.0)])
def test_film_of_another_shape_is_recovered(silicon, alloy, width):
    """Layers that the nodes cannot represent, the six measured energies, no noise."""
    depth = np.arange(0.05, 400.0, 0.1)
    covered = 0.5 * (1 + erf((depth - silicon) / width))
    metal = covered * 0.5 * (1 + erf((depth - alloy) / width))
    I = peak_areas(EnergySeriesTransferMatrix(depth, 0.1, ENERGIES, work_function=0.0),
                   np.column_stack([metal, covered - metal, 1 - covered]), AU_SI)
    gold = I[:, METAL] + I[:, ALLOY]
    result = au_si_solver().solve([
        IntensityRatio(ALLOY, [METAL, ALLOY], I[:, ALLOY] / gold, 0.01),
        IntensityRatio(SILICON, [METAL, ALLOY], I[:, SILICON] / gold, 0.05 * I[:, SILICON] / gold),
    ])
    assert result.amount(SILICON) == pytest.approx(silicon, rel=0.1)
    assert result.amount(ALLOY) == pytest.approx(alloy - silicon, rel=0.1)
    assert result.median_depth(SILICON) == pytest.approx(silicon / 2, abs=1.0)
    assert result.median_depth(ALLOY) == pytest.approx((silicon + alloy) / 2, abs=1.0)


@pytest.mark.parametrize('first, second', [((5, 10), (0, 0)), ((4, 36), (4, 0)), ((10, 6), (0, 6))])
def test_patches_side_by_side_are_fitted_as_a_mixed_film(first, second):
    """Each (silicon, alloy) thickness on half of the area: the data fit, and the amounts are the averages."""
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, ENERGIES, [0.0, 60.0], work_function=0.0)
    I = np.zeros((tm.n_angles, 3))
    for silicon, alloy in (first, second):
        layer = np.searchsorted([silicon, silicon + alloy], DEPTH)
        I += peak_areas(tm, np.eye(3)[np.array([SILICON, ALLOY, METAL])[layer]], AU_SI)
    gold = I[:, METAL] + I[:, ALLOY]
    result = EnergySeriesSolver(tm, AU_SI, METAL, np.arange(0.0, 60.0, 2.5), alpha=0.25).solve([
        IntensityRatio(ALLOY, [METAL, ALLOY], I[:, ALLOY] / gold, 0.03),
        IntensityRatio(SILICON, [METAL, ALLOY], I[:, SILICON] / gold, 0.05),
    ])
    assert result.n_data == 24 and result.chi2 < 0.5
    assert result.amount(SILICON) == pytest.approx((first[0] + second[0]) / 2, rel=0.1)
    assert result.amount(ALLOY) == pytest.approx((first[1] + second[1]) / 2, rel=0.1)


def test_film_on_particles_comes_out_too_thick():
    """Si (5 A) on alloy (10 A) on gold spheres much larger than the depths, no noise."""
    node, weight = np.polynomial.legendre.leggauss(20)
    cosine = (node + 1) / 2                             # weight 2 d(cosine) per projected area, cosine 0 to 1
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, ENERGIES, np.rad2deg(np.arccos(cosine)), work_function=0.0)
    layers = np.array([SILICON, ALLOY, METAL])[np.searchsorted([5, 15], DEPTH)]
    I = np.tensordot(weight, peak_areas(tm, np.eye(3)[layers], AU_SI).reshape(6, 20, 3), axes=(0, 1))
    gold = I[:, METAL] + I[:, ALLOY]
    result = au_si_solver().solve([
        IntensityRatio(ALLOY, [METAL, ALLOY], I[:, ALLOY] / gold, 0.03),
        IntensityRatio(SILICON, [METAL, ALLOY], I[:, SILICON] / gold, 0.05 * I[:, SILICON] / gold),
    ])
    assert result.chi2 < 0.5
    assert 1.5 < result.amount(SILICON) / 5 < 2.1
    assert 1.5 < result.amount(ALLOY) / 10 < 2.1
    assert result.median_depth(SILICON) < result.median_depth(ALLOY)


def test_the_order_of_the_layers_holds_along_the_scan_but_the_depths_do_not():
    results = au_si_solver().scan_scale(measured_ratios(), [1], [0.25, 0.5, 1.0, 2.0, 4.0])
    for result in results:
        assert result.converged and result.chi2 < 3             # 12 data: every factor fits
        assert result.median_depth(SILICON) < result.median_depth(ALLOY)
        assert result.D_opt[DEPTH > 45, METAL].min() > 0.9
    assert np.all(np.diff([r.median_depth(ALLOY) for r in results]) < 0)
    silicon = np.array([r.amount(SILICON) for r in results])
    np.testing.assert_allclose(silicon[:-1] / silicon[1:], 2.0, atol=0.4)       # half the factor, twice the amount


def test_example(capsys, tmp_path):
    from deppro.examples.energy_series_au_si import main
    figure = tmp_path / 'profiles.png'
    main(['--figure', str(figure)])
    assert figure.stat().st_size > 10000
    text = capsys.readouterr().out.split('\nwrote')[0]
    assert '12 measured ratios fix about 4 numbers' in text
    for expected in ([1, 2.07, 3.7, 14.6, 5.3, 10.0, 17], [25, 2.57, 4.6, 18.9, 5.7, 12.2, 14]):    # factor, alpha
        row = next(line for line in text.splitlines() if line.split()[:1] == [str(expected[0])])
        assert [float(x) for x in re.findall(r'[\d.]+', row)] == pytest.approx(expected, rel=0.05)
    assert '(400 refits' in text            # with fewer, the upper ends below change with the random numbers
    last = [int(x) for x in re.findall(r'\d+', text.strip().splitlines()[-1])]
    # Lower ends of the ranges, and Si above Au-Si; the upper ends change with the random numbers
    assert [last[0], last[2]] == pytest.approx([3, 13], abs=2) and last[4] > 70


# -----------------------------------------------------------------------------
# Reported numbers, scans, errors
# -----------------------------------------------------------------------------

def test_constraints_and_reported_numbers():
    result = au_si_solver().solve(measured_ratios())
    assert result.D_opt.min() >= 0
    np.testing.assert_allclose(result.D_opt.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_array_equal(result.D_opt[DEPTH >= 57.5], np.tile([1.0, 0.0, 0.0], (np.sum(DEPTH >= 57.5), 1)))
    assert result.chi2 == pytest.approx(sum(np.sum(r ** 2) for r in result.residuals))
    assert result.n_data == 12
    silicon = result.D_opt[:, SILICON]
    assert result.amount(SILICON) == pytest.approx(silicon.sum())
    half = result.median_depth(SILICON)         # linear inside a cell; cell k reaches from k to k + 1
    assert silicon[:int(half)].sum() + silicon[int(half)] * (half % 1) == pytest.approx(silicon.sum() / 2)
    silicon[:] = 0.0
    assert np.isnan(result.median_depth(SILICON))


def test_effective_number_of_data():
    """One free node, three fractions that sum to one: with almost no penalty the data fix two numbers."""
    result = au_si_solver(alpha=1e-6, nodes=np.array([0.0, 40.0])).solve(measured_ratios())
    assert result.node_values[0].min() > 0.01
    assert result.n_effective == pytest.approx(2.0, abs=0.01)


@pytest.mark.parametrize('alpha', [0.25, 25.0])
def test_effective_number_is_the_response_of_the_fit_to_the_data(alpha):
    """Sum over the data of d(fitted value) / d(measured value), by finite differences."""
    solver, data = au_si_solver(alpha, nodes=np.arange(0.0, 60.0, 5.0)), measured_ratios()
    response = 0.0
    for k, ratio in enumerate(data):
        for row, step in enumerate(0.02 * np.broadcast_to(ratio.sigma, 6)):
            upper, lower = (
                solver.solve([*data[:k], dataclasses.replace(ratio, values=ratio.values + shift), *data[k + 1:]])
                for shift in (step * np.eye(6)[row], -step * np.eye(6)[row]))
            response += (upper.fitted[k][row] - lower.fitted[k][row]) / (2 * step)
    assert solver.solve(data).n_effective == pytest.approx(response, rel=0.02)


def test_scans():
    solver = au_si_solver()
    scaled = solver.scan_scale(measured_ratios(2.0), 1, [0.25])[0]
    np.testing.assert_allclose(scaled.D_opt, solver.solve(measured_ratios(0.5)).D_opt, atol=1e-6)
    results = solver.scan_alpha(measured_ratios(), [0.1, 1.0, 100.0])
    np.testing.assert_allclose(results[2].D_opt, au_si_solver(alpha=25.0).solve(measured_ratios()).D_opt, atol=1e-6)
    assert np.all(np.diff([r.chi2 for r in results]) > 0)
    assert results[0].n_effective > results[2].n_effective
    np.testing.assert_array_equal(solver.alpha, 0.25)
    with pytest.raises(ValueError, match='positive'):
        solver.scan_alpha(measured_ratios(), [1.0, 0.0])


def test_scan_scale_moves_every_ratio_of_the_group():
    solver, data = au_si_solver(), measured_ratios()
    direct = solver.solve([dataclasses.replace(r, scale=0.8) for r in data])
    np.testing.assert_allclose(solver.scan_scale(data, [0, 1], [0.8])[0].D_opt, direct.D_opt, atol=1e-6)


def test_scan_alpha_keeps_one_weight_per_species():
    scanned = au_si_solver(alpha=[0.1, 0.2, 0.4]).scan_alpha(measured_ratios(), [10.0])[0]
    direct = au_si_solver(alpha=[1.0, 2.0, 4.0]).solve(measured_ratios())
    np.testing.assert_allclose(scanned.D_opt, direct.D_opt, atol=1e-6)


def test_the_given_densities_are_used():
    """Twice the density of silicon acts like half the scale; the common unit does not matter."""
    reference = au_si_solver()
    solver = au_si_solver(densities=100 * reference.densities * [1, 1, 2])
    np.testing.assert_allclose(solver.solve(measured_ratios(0.5)).D_opt,
                               reference.solve(measured_ratios()).D_opt, atol=1e-6)


def test_a_missing_value_has_no_effect():
    """The documented way to leave out a value: any number with a very large sigma."""
    alloy, silicon = measured_ratios()
    sigma = np.where(np.arange(6) == 2, 1e9, 0.03)
    zero, one = (au_si_solver().solve([
        dataclasses.replace(alloy, values=np.where(sigma > 1, v, ALLOY_FRACTION), sigma=sigma), silicon])
        for v in (0.0, 1.0))
    np.testing.assert_allclose(zero.D_opt, one.D_opt, atol=1e-6)
    assert zero.converged and zero.n_data == 12


def test_a_rejected_step_gives_no_numpy_warning():
    """Au over Si: a trial step takes away all silicon, and the ratio becomes infinite."""
    alloy, silicon = measured_ratios()
    inverse = IntensityRatio([METAL, ALLOY], SILICON, 1 / SI_OVER_AU, silicon.sigma / SI_OVER_AU ** 2,
                             1 / silicon.sensitivity, 1 / 4)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert au_si_solver(alpha=2.5, nodes=np.arange(0.0, 60.0, 1.0)).solve([alloy, inverse]).converged


def test_bootstrap_draws_the_stated_noise():
    solver, data = au_si_solver(nodes=np.arange(0.0, 60.0, 5.0)), measured_ratios()
    best = solver.solve(data)
    samples = solver.bootstrap(data, n_samples=100, seed=3)
    drawn = [np.array([s.fitted[k] - s.residuals[k] * r.sigma for s in samples]) for k, r in enumerate(data)]
    z = np.hstack([(v - best.fitted[k]) / r.sigma for k, (v, r) in enumerate(zip(drawn, data))])
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=0.4)     # around the fit, not around the data
    np.testing.assert_allclose(z.std(axis=0), 1, atol=0.25)
    assert np.abs(np.corrcoef(z.T) - np.eye(12)).max() < 0.5    # independent rows
    direct = solver.solve([dataclasses.replace(r, values=v[0]) for r, v in zip(data, drawn)])
    np.testing.assert_allclose(samples[0].D_opt, direct.D_opt, atol=1e-5)
    repeated, other = (solver.bootstrap(data, n_samples=1, seed=seed)[0] for seed in (3, 4))
    np.testing.assert_array_equal(repeated.D_opt, samples[0].D_opt)
    assert not np.allclose(other.D_opt, samples[0].D_opt)


def test_bootstrap_keeps_the_scale():
    solver, data = au_si_solver(), measured_ratios(0.25)
    sample = solver.bootstrap(data, n_samples=1)[0]
    drawn = [dataclasses.replace(r, values=f - e * r.sigma)
             for r, f, e in zip(data, sample.fitted, sample.residuals)]
    np.testing.assert_allclose(sample.D_opt, solver.solve(drawn).D_opt, atol=1e-5)


def test_bootstrap_when_a_line_with_two_states_has_vanished():
    """In the best fit both amounts are about 1e-8; a refit that starts there can stop at once."""
    species = [AU_SI[METAL], AU_SI[ALLOY], SIO2_SI[2], SIO2_SI[0]]
    tm = EnergySeriesTransferMatrix(np.arange(0.5, 60.5, 1.0), 1.0, ENERGIES, work_function=0.0)
    solver = EnergySeriesSolver(tm, species, METAL, np.arange(0.0, 60.0, 2.5), alpha=2.5)
    data = [measured_ratios()[0], IntensityRatio(3, [2, 3], np.array([0.65, 0.62, 0.58, 0.61, 0.55, 0.57]), 0.05),
            IntensityRatio([2, 3], [METAL, ALLOY], np.zeros(6), 0.003)]
    assert min(sample.n_iterations for sample in solver.bootstrap(data, n_samples=40)) > 1


# -----------------------------------------------------------------------------
# No silent failure
# -----------------------------------------------------------------------------

def test_missing_convergence_is_reported():
    with pytest.warns(RuntimeWarning, match='did not converge'):
        result = au_si_solver(max_iter=1).solve(measured_ratios())
    assert not result.converged and result.n_iterations == 1


def test_ratios_that_leave_an_amount_open_are_refused():
    """The penalty alone would decide the amount, at a small chi2."""
    alloy, silicon = measured_ratios()
    over_alloy = dataclasses.replace(silicon, denominator=ALLOY)
    metal = dataclasses.replace(alloy, numerator=METAL, values=1 - alloy.values)
    solver = au_si_solver()
    for ratios in ([alloy],                     # no silicon
                   [over_alloy, over_alloy],    # no metal
                   [silicon, silicon],          # nothing tells the alloy from the metal
                   [alloy, metal],              # twice the same content, and no silicon
                   [alloy, dataclasses.replace(silicon, values=np.zeros(6), sigma=1e9)],     # silicon never measured
                   [dataclasses.replace(r, sigma=1e9) for r in (alloy, silicon)]):          # nothing measured
        with pytest.raises(ValueError, match='do not fix the amounts of all 3 species'):
            solver.solve(ratios)
    assert solver.solve([over_alloy, alloy]).converged      # a chain: silicon - alloy - metal
    solver.solve([alloy, dataclasses.replace(silicon, sigma=30 * silicon.sensitivity)])     # measured, however badly
    solver.solve([alloy, dataclasses.replace(silicon, scale=1e-5)])     # measured: sigma is small against the values
    # Complete, although the third ratio would follow from the first two if these were equal
    five = EnergySeriesSolver(solver.tm, [*AU_SI, AU_SI[SILICON], AU_SI[SILICON]], METAL, [0.0, 50.0], 1.0)
    five.solve([IntensityRatio(a, b, np.ones(6), 0.1) for a, b in [(0, 1), (2, 4), ([0, 2], [1, 4]), (3, 0)]])


@pytest.mark.parametrize('change, message', [
    ({'values': ALLOY_FRACTION[:3]}, 'alloy: expected 6 values'),
    ({'sigma': [0.03, 0.03]}, 'alloy: expected 6 values'),
    ({'values': np.full(6, np.nan)}, 'finite'),
    ({'sigma': 0.0}, 'sigma must be positive and finite'),
    ({'sigma': np.inf}, 'sigma must be positive and finite'),
    ({'scale': -1.0}, 'scale and sensitivity must be positive'),
    ({'sensitivity': np.nan}, 'scale and sensitivity must be positive'),
    ({'numerator': [3]}, 'numerator must hold'),
    ({'numerator': [-1]}, 'numerator must hold'),
    ({'numerator': [1, 1]}, 'numerator must hold'),
    ({'denominator': []}, 'denominator must hold'),
])
def test_invalid_ratios(change, message):
    ratio = dataclasses.replace(measured_ratios()[0], label='alloy', **change)
    with pytest.raises(ValueError, match=message):
        au_si_solver().solve([ratio])


@pytest.mark.parametrize('kwargs, message', [
    ({'alpha': [0.0, 0.0, 1.0]}, 'alpha must be'),
    ({'alpha': -1.0}, 'alpha must be'),
    ({'nodes': [-5.0, 10.0]}, 'non-negative'),
    ({'nodes': [0.0, 10.0, 5.0]}, 'increasing'),
    ({'nodes': [0.0, 200.0]}, 'depth grid must reach'),
    ({'depth': np.arange(0.0, 100.0, 1.0)}, 'centers of equal cells'),
    ({'densities': [1.0, 1.0]}, 'one positive value per species'),
    ({'densities': [1.0, 0.0, 1.0]}, 'one positive value per species'),
    ({'max_iter': 0}, 'max_iter must be'),
])
def test_invalid_solver_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        au_si_solver(**kwargs)


@pytest.mark.parametrize('initial', [np.full((24, 3), 0.5), np.full((3, 3), 1 / 3),
                                     np.tile([1.5, -0.5, 0.0], (24, 1))])
def test_invalid_start(initial):
    with pytest.raises(ValueError, match='initial must'):
        au_si_solver().solve(measured_ratios(), initial=initial)


def test_later_changes_of_the_arrays_do_not_reach_the_solver():
    nodes = np.arange(0.0, 60.0, 2.5)
    solver = au_si_solver(nodes=nodes)
    nodes[1] = 1.0
    solver.solve(measured_ratios()).nodes[2] = 1.0
    np.testing.assert_array_equal(solver.nodes, np.arange(0.0, 60.0, 2.5))


def test_other_refusals():
    solver, data = au_si_solver(), measured_ratios()
    plain = TransferMatrix(DEPTH, 1.0, [0.0], 1254.0)
    tm = EnergySeriesTransferMatrix(DEPTH, 1.0, [1000.0])
    unnamed = ElementConfig('Si', '2p', 'Si', binding_energy=100.0)
    unnamed.binding_energy = None
    no_silicon = np.tile([1.0, 0.0, 0.0], (24, 1))
    for message, call in [
        ('pairs', lambda: EnergySeriesTransferMatrix.from_rows(DEPTH, 1.0, [1000.0, 1200.0])),
        ('no binding energy for Si2p', lambda: tm.calculate_lambda_basic([unnamed])),
        ('D must have shape', lambda: tm.compute(np.full((100, 2), 0.5), AU_SI)),
        ('L_correction must have shape', lambda: tm.compute(np.full((100, 3), 1 / 3), AU_SI, L_correction=np.ones((1, 1)))),
        ('substrate must be', lambda: EnergySeriesSolver(tm, AU_SI, 3, [0.0, 50.0], 1.0)),
        ('must be an EnergySeriesTransferMatrix', lambda: EnergySeriesSolver(plain, AU_SI, 0, [0.0, 50.0], 1.0)),
        ('group must hold', lambda: solver.scan_scale(data, [2], [1.0])),
        ('no ratios given', lambda: solver.solve([])),
        ('denominator of a ratio vanishes', lambda: solver.solve(
            [data[0], IntensityRatio(ALLOY, SILICON, np.ones(6), 0.1)], initial=no_silicon)),
    ]:
        with pytest.raises(ValueError, match=message):
            call()
