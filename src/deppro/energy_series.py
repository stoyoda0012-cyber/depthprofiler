"""
Depth Profiles from a Photon-Energy Series
==========================================

At a synchrotron the probing depth can be changed with the photon energy
instead of the emission angle: the kinetic energy of a line, and with it the
inelastic mean free path, grows with the photon energy, while the probed spot
stays the same. Inverting such a series is an established approach, for thin
films (C. Weiland et al., Surf. Interface Anal. 46, 407 (2014),
doi:10.1002/sia.5517) and for liquid interfaces (M. Ozon et al., J. Synchrotron
Rad. 30, 941 (2023), doi:10.1107/S1600577523006124). This module has two parts.

``EnergySeriesTransferMatrix`` stacks the transfer matrices of several photon
energies. Each row is one measurement, a (photon energy, emission angle) pair.
It is a ``TransferMatrix``, so ``FreeSolver``, ``SemiFreeSolver`` and
``GenericLayerSolver`` accept an energy series, an angle series or both.

``EnergySeriesSolver`` works on intensity *ratios* within one spectrum, such as
the fraction of one chemical state in a core level or the ratio of two core
levels. The photon flux, the analyzed area and the exposure time cancel in such
a ratio, so spectra taken at different photon energies need no common intensity
scale. The composition is a piecewise linear profile of phase fractions that
are non-negative and sum to one at every depth, with a first-derivative
(Tikhonov) smoothness penalty.

What such a series can and cannot fix
-------------------------------------
A few photon energies carry a few independent numbers, far fewer than a profile
has nodes, so part of every profile comes from the assumptions:

* **The constant factor between two core levels** (cross sections, analyzer
  transmission, atomic densities). For a film at the surface, with its level in
  the numerator, a factor that is too small is hidden by a thicker, more
  gradual film at nearly the same misfit; halving it roughly doubles the amount
  of the film species. One that is too large is hidden as long as the film is
  thin or gradual. The factor and the depth scale therefore cannot both be
  fitted. The solver takes the factor as an input (``IntensityRatio.scale``),
  and ``scan_scale`` shows what moves with it.
* **The energy dependence of the sensitivity** (``IntensityRatio.sensitivity``).
  It is taken as known, and ``scan_scale`` does not test it. In the Au/Si
  example an error of 10 % at both ends of the series, in opposite
  directions, moves the median depth of Si from 4 to 2.5 or 6 A, about as
  much as a factor of 2 in the constant, and ``chi2`` hardly shows it.
* **The mean free paths.** All depths are proportional to them, and the misfit
  does not reveal an error in them. Elastic scattering is neglected, as in the
  whole package.
* **The average over the probed area.** The film is taken as uniform in the
  plane. Patches side by side are fitted just as well, at every energy and
  angle, with about the composition averaged over the area. A mixed layer or a
  gradual transition can therefore also be patches or islands; only a
  laterally resolved measurement tells them apart.
* **A flat surface.** A film of constant thickness on particles much larger
  than the depths is fitted just as well, but comes out too thick, by a factor
  of up to 2 for thin films.
* **The smoothness weight** ``alpha``; ``scan_alpha`` shows its effect.

The random errors of the ratios come on top; ``bootstrap`` estimates them.

Usage:
    import numpy as np
    from deppro import ElementConfig
    from deppro.energy_series import (
        EnergySeriesTransferMatrix, EnergySeriesSolver, IntensityRatio,
        cross_section_ratio,
    )

    energies = [500.0, 800.0, 1254.0]
    tm = EnergySeriesTransferMatrix(
        depth=np.arange(0.5, 100.5, 1.0), step_size=1.0,
        photon_energies=energies, angles=0.0,
        work_function=0.0)                                  # energies refer to the Fermi level

    species = [
        ElementConfig('Au', '4f', 'Au', binding_energy=84.0),   # metal
        ElementConfig('Au', '4f', 'Au', binding_energy=84.7),   # alloy
        ElementConfig('Si', '2p', 'Si', binding_energy=100.0),  # all Si
    ]
    s = cross_section_ratio(('Si', '2p'), ('Au', '4f'), tm.photon_energies)
    # measured, one value per photon energy; si_over_au is not corrected for cross sections
    ratios = [
        IntensityRatio([1], [0, 1], alloy_fraction, sigma=0.03),
        IntensityRatio([2], [0, 1], si_over_au, sigma=0.05 * s, sensitivity=s),
    ]

    solver = EnergySeriesSolver(tm, species, substrate=0,
                                nodes=np.arange(0.0, 60.0, 2.5), alpha=2.5)
    result = solver.solve(ratios)
    result.D_opt                                            # (n_depth, n_species)
    solver.scan_scale(ratios, [1], [0.25, 0.5, 1, 2, 4])    # one result per factor

Example with measured data: ``python -m deppro.examples.energy_series_au_si``.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .depth_profile import ElementConfig, parse_compound_formula
from .imfp import IMFP, CompoundDatabase
from .transfer_matrix import TransferMatrix

if TYPE_CHECKING:
    from .haxpes.cross_section_loader import CrossSectionDatabase

__all__ = [
    'IMFP_FORMULAS',
    'EnergySeriesTransferMatrix',
    'IntensityRatio',
    'EnergySeriesSolver',
    'EnergySeriesResult',
    'cross_section_ratio',
    'emitter_density',
]

# Names of the formulas behind the ``version`` argument of ``IMFP.calculate``.
IMFP_FORMULAS = {'TPP': 1, 'TPP-2': 2, 'TPP-2M': 3, 'JTP': 4}

_MIN_KINETIC_ENERGY = 50.0  # eV; no formula was fitted to lower energies (see ``imfp``)
_AVOGADRO_A3 = 0.602214076  # N_A x 1e-24: g/cm^3 / (g/mol) -> formula units per cubic angstrom


# =============================================================================
# Forward model
# =============================================================================

class EnergySeriesTransferMatrix(TransferMatrix):
    """
    Transfer matrices of several photon energies, stacked as rows.

    Row r of ``trans_mat`` is the transfer matrix that ``TransferMatrix`` gives
    for the photon energy ``photon_energies[r]`` and the emission angle
    ``angles[r]``. The attributes that the solvers read keep their meaning,
    with "angle" replaced by "row": ``angles`` and ``n_angles`` count rows.
    ``lambda_basic`` and ``lambda_obs`` get the row as a first axis, and
    ``photon_energy`` is None because there is no single value. As in
    ``TransferMatrix``, the signal of a cell is attenuated by the cells above
    it but not inside the cell itself, so keep the cells thin.

    The intensities passed to ``FreeSolver``, ``SemiFreeSolver`` or
    ``GenericLayerSolver`` must be corrected row by row for the
    photoionization cross sections, which depend on the photon energy, and for
    the analyzer transmission. These solvers see only the depth grid, so it
    must reach several mean free paths below the film.
    """

    def __init__(
        self,
        depth: np.ndarray,
        step_size: float,
        photon_energies: Sequence[float],
        angles: Union[float, Sequence[float]] = 0.0,
        work_function: float = 4.5,
        gamma_eff: float = 1.0,
        imfp: str = 'TPP-2M',
    ):
        """
        Every photon energy is combined with every angle, energy by energy.
        Use ``from_rows`` when the angles differ between the energies.

        Args:
            depth: Uniform depth grid in Angstroms [nDepth]. The attenuation
                counts whole cells above, so the grid points are the centers
                of the cells: use ``np.arange(0.5, 100.5, 1.0)`` rather than
                ``np.arange(0, 100, 1.0)`` for 1 Angstrom cells.
            step_size: Width of the cells in Angstroms
            photon_energies: Photon energies (eV)
            angles: Emission angle(s) in degrees from the surface normal
            work_function: Work function (eV). Use 0 when the kinetic energies
                are referred to the Fermi level.
            gamma_eff: Effective gamma factor
            imfp: Formula for the inelastic mean free path, a key of
                ``IMFP_FORMULAS``
        """
        energies = np.atleast_1d(np.asarray(photon_energies, dtype=np.float64))
        thetas = np.atleast_1d(np.asarray(angles, dtype=np.float64))
        if energies.ndim != 1 or thetas.ndim != 1 or not energies.size or not thetas.size:
            raise ValueError("photon_energies and angles must be non-empty and one-dimensional")
        self._init_rows(
            depth, step_size, np.repeat(energies, thetas.size), np.tile(thetas, energies.size),
            work_function, gamma_eff, imfp,
        )

    def _init_rows(self, depth, step_size, energies, thetas, work_function, gamma_eff, imfp):
        if imfp not in IMFP_FORMULAS:
            raise ValueError(f"imfp must be one of {list(IMFP_FORMULAS)}, got {imfp!r}")
        if not np.all(np.isfinite(energies)):
            raise ValueError("photon_energies must be finite")
        cells = np.asarray(depth, dtype=np.float64)
        if cells.ndim != 1 or cells.size < 2 or not np.allclose(np.diff(cells), step_size, rtol=1e-6, atol=0):
            raise ValueError("depth must be a uniform grid with the spacing step_size")
        if not np.all((thetas >= 0) & (thetas < 90)):
            raise ValueError("emission angles must be in [0, 90) degrees from the surface normal")
        if not gamma_eff > 0:
            raise ValueError("gamma_eff must be positive")
        TransferMatrix.__init__(
            self, depth=depth, step_size=step_size, angles=thetas,
            photon_energy=None, work_function=work_function, gamma_eff=gamma_eff,
        )
        self.photon_energies = energies
        self.imfp = imfp

    @classmethod
    def from_rows(
        cls,
        depth: np.ndarray,
        step_size: float,
        rows: Iterable[Tuple[float, float]],
        work_function: float = 4.5,
        gamma_eff: float = 1.0,
        imfp: str = 'TPP-2M',
    ) -> 'EnergySeriesTransferMatrix':
        """Create the matrix from explicit (photon energy, emission angle) pairs."""
        table = np.asarray(list(rows), dtype=np.float64)
        if table.ndim != 2 or table.shape[1] != 2:
            raise ValueError("rows must be (photon energy, emission angle) pairs")
        tm = cls.__new__(cls)
        tm._init_rows(depth, step_size, table[:, 0], table[:, 1], work_function, gamma_eff, imfp)
        return tm

    def calculate_lambda_basic(
        self,
        elements: List[ElementConfig],
        compound_db: Optional[CompoundDatabase] = None,
    ) -> np.ndarray:
        """
        Mean free paths of every line in every compound, for every row.

        Returns:
            lambda_basic: [nRow, nElement, nElement] in Angstroms;
            entry [r, i, j] is line i in the compound of element j.
        """
        if compound_db is None:
            compound_db = CompoundDatabase()
        compounds = [compound_db.get(e.compound) for e in elements]
        version = IMFP_FORMULAS[self.imfp]
        out = np.empty((self.n_angles, len(elements), len(elements)))
        for i, element in enumerate(elements):
            if element.binding_energy is None:
                raise ValueError(f"no binding energy for {element.label}")
            kinetic = self.photon_energies - element.binding_energy - self.work_function
            if not np.all(kinetic >= _MIN_KINETIC_ENERGY):
                row = np.argmin(kinetic)
                raise ValueError(
                    f"{element.label} (binding energy {element.binding_energy:g} eV) has a kinetic energy of "
                    f"{kinetic[row]:g} eV at a photon energy of {self.photon_energies[row]:g} eV; the mean "
                    f"free path formulas need at least {_MIN_KINETIC_ENERGY:g} eV"
                )
            for j, compound in enumerate(compounds):
                out[:, i, j] = IMFP.from_compound(kinetic, compound, version)
        return out

    def compute(
        self,
        D: np.ndarray,
        elements: List[ElementConfig],
        compound_db: Optional[CompoundDatabase] = None,
        L_correction: Optional[np.ndarray] = None,
    ) -> 'EnergySeriesTransferMatrix':
        """
        Compute the stacked transfer matrix for a given composition.

        Args:
            D: Composition used to weight the mean free paths [nDepth, nElement]
            elements: List of element configurations
            compound_db: Compound database (optional)
            L_correction: Angular correction factors [nRow, nElement] (optional)

        Returns:
            self (for chaining)
        """
        D = np.asarray(D, dtype=np.float64)
        if D.shape != (self.n_depth, len(elements)):
            raise ValueError(f"D must have shape {(self.n_depth, len(elements))}, got {D.shape}")
        self.n_elements = len(elements)
        self.lambda_basic = self.calculate_lambda_basic(elements, compound_db)
        self.lambda_obs = np.empty((self.n_angles, self.n_depth, self.n_elements))
        self.trans_mat = np.empty((self.n_angles, self.n_depth, self.n_elements))
        for r in range(self.n_angles):
            row = TransferMatrix(
                self.depth, self.step_size, self.angles[r:r + 1], self.photon_energies[r],
                self.work_function, self.gamma_eff,
            )
            self.lambda_obs[r] = row.calculate_lambda_obs(D, self.lambda_basic[r])
            self.trans_mat[r] = row.calculate_trans_mat(self.lambda_obs[r])[0]
        self.L_correction = L_correction
        if L_correction is not None:
            L = np.asarray(L_correction, dtype=np.float64)
            if L.shape != (self.n_angles, self.n_elements):
                raise ValueError(f"L_correction must have shape {(self.n_angles, self.n_elements)}, got {L.shape}")
            self.trans_mat *= L[:, np.newaxis, :]
        return self


# =============================================================================
# Sensitivity between core levels
# =============================================================================

_SPIN_ORBIT = {'p': ('1/2', '3/2'), 'd': ('3/2', '5/2'), 'f': ('5/2', '7/2')}


def _subshell_cross_section(database, line: Tuple[str, str], energy: float, source: str) -> float:
    """Cross section (Mb) of a whole subshell, or of one spin-orbit component."""
    symbol, orbital = line
    if '/' in orbital and source == 'yeh_lindau':
        raise ValueError(
            f"the Yeh-Lindau table has no spin-orbit components; use '{orbital[:2]}' "
            f"instead of '{orbital}' for {symbol}"
        )
    parts = [orbital]
    if source == 'scofield' and len(orbital) == 2 and orbital[1] in _SPIN_ORBIT:
        # The loader maps '2p' to 2p3/2 alone; an area over both components needs both.
        parts = [orbital + j for j in _SPIN_ORBIT[orbital[1]]]
    total = 0.0
    for part in parts:
        query = database.get_cross_section(symbol, part, energy, source=source)
        low, high = query.energy_range
        if not low <= energy <= high:           # the loader would extrapolate above the table
            raise ValueError(
                f"the {source} table does not cover {symbol} {part} at {energy:g} eV "
                f"(tabulated from {low:g} to {high:g} eV)"
            )
        total += float(query.cross_section_Mb)
    return total


def cross_section_ratio(
    numerator: Tuple[str, str],
    denominator: Tuple[str, str],
    photon_energies: Sequence[float],
    source: str = 'yeh_lindau',
    database: Optional['CrossSectionDatabase'] = None,
) -> np.ndarray:
    """
    Ratio of two photoionization cross sections at each photon energy.

    An orbital without a spin-orbit label ('2p', '4f') means the whole
    subshell. Give the component ('2p3/2') when only that peak was integrated;
    only the Scofield table has components.

    Args:
        numerator: (element symbol, orbital), for example ('Si', '2p')
        denominator: (element symbol, orbital), for example ('Au', '4f')
        photon_energies: Photon energies (eV)
        source: 'yeh_lindau' (up to 8047.8 eV; Cu 3d up to 1486.6 eV
            since toyomacro v0.7.0) or 'scofield' (1 to 30 keV);
            other energies raise ValueError. Values between the tabulated
            energies are interpolated; Yeh-Lindau has none between 1487 and
            8048 eV, so use Scofield there.
        database: ``CrossSectionDatabase`` to use (default: a new one)

    Returns:
        ratio: one value per photon energy
    """
    if source not in ('yeh_lindau', 'scofield'):
        raise ValueError(f"source must be 'yeh_lindau' or 'scofield', got {source!r}")
    if database is None:
        from .haxpes.cross_section_loader import CrossSectionDatabase
        database = CrossSectionDatabase()
    return np.array([
        _subshell_cross_section(database, numerator, energy, source)
        / _subshell_cross_section(database, denominator, energy, source)
        for energy in np.atleast_1d(np.asarray(photon_energies, dtype=np.float64))
    ])


def emitter_density(element: ElementConfig, compound_db: Optional[CompoundDatabase] = None) -> float:
    """
    Emitting atoms per cubic Angstrom in the compound of ``element``.

    Computed from the density and the molecular weight in the compound table
    and the number of atoms of the element in the formula.
    """
    if compound_db is None:
        compound_db = CompoundDatabase()
    compound = compound_db.get(element.compound)
    count = parse_compound_formula(element.compound).get(element.symbol, 0)
    if not count:
        raise ValueError(
            f"{element.symbol} does not occur in the formula '{element.compound}'; "
            f"pass the emitter densities explicitly"
        )
    return _AVOGADRO_A3 * compound.density / compound.molecular_weight * count


# =============================================================================
# Inversion of intensity ratios
# =============================================================================

@dataclass
class IntensityRatio:
    """
    A measured ratio of peak areas, one value per row of the transfer matrix.

    The model for row r is::

        scale * sensitivity[r] * sum_{e in numerator} n_e I_e(r)
                               / sum_{e in denominator} n_e I_e(r)

    where I_e(r) is the attenuated depth integral of species e and n_e its
    emitter density. A species may appear in both groups (the fraction of one
    chemical state in a core level). All values are treated as independent, so
    give N - 1 fractions for the N states of one line.

    Attributes:
        numerator: Index (or indices) of the species whose areas are summed above
        denominator: Index (or indices) of the species whose areas are summed below
        values: Measured ratios [nRow]. For a missing value give 0 and a very
            large sigma such as 1e9 (``n_data`` still counts it). A ratio
            without any measured value does not count as given.
        sigma: Standard error of the values, one number or one per row
        sensitivity: Known row-dependent factor between the two groups: cross
            sections (``cross_section_ratio``), angular asymmetry, analyzer
            transmission. Leave at 1 for states of the same core level and for
            values that are already corrected.
        scale: Row-independent factor between the two groups. 1 means that
            cross sections, transmission and densities are taken at face value.
        label: Name used in messages
    """
    numerator: Union[int, Sequence[int]]
    denominator: Union[int, Sequence[int]]
    values: np.ndarray
    sigma: Union[float, np.ndarray]
    sensitivity: Union[float, np.ndarray] = 1.0
    scale: float = 1.0
    label: str = ''


@dataclass
class EnergySeriesResult:
    """Result of ``EnergySeriesSolver``."""
    depth: np.ndarray               # Depth of the cells (Å) [nDepth]
    step_size: float                # Width of the cells (Å)
    D_opt: np.ndarray               # Phase fractions [nDepth, nSpecies]
    nodes: np.ndarray               # Depth of the nodes (Å) [nNode]
    node_values: np.ndarray         # Phase fractions at the nodes [nNode, nSpecies]
    fitted: List[np.ndarray]        # Model value of each ratio [nRow]
    residuals: List[np.ndarray]     # (fitted - measured) / sigma of each ratio [nRow]
    chi2: float                     # Sum of the squared residuals
    penalty: float                  # Value of the smoothness penalty
    n_data: int                     # Number of measured values
    n_effective: float              # Numbers that the data fix at this alpha (trace of the resolution matrix)
    n_iterations: int               # Gauss-Newton iterations; the last one only finds that no step is left
    converged: bool                 # The linearized problem predicts no further decrease

    @property
    def objective(self) -> float:
        """Minimized quantity: chi2 + penalty."""
        return self.chi2 + self.penalty

    def amount(self, species: int) -> float:
        """
        Thickness (Å) of a dense layer that holds the same material.

        For the substrate this is only the part inside the depth grid.
        """
        return float(self.D_opt[:, species].sum() * self.step_size)

    def median_depth(self, species: int) -> float:
        """
        Depth (Å) above which half of the amount of a species lies.

        Less sensitive than a center of mass to traces far below the probed
        depth, which the data hardly fix. Meaningless when ``amount`` is close
        to zero, because the fit leaves traces of an absent species. For the
        substrate it depends on where the grid ends.
        """
        above = np.concatenate([[0.0], np.cumsum(self.D_opt[:, species])])
        if above[-1] <= 0:
            return float('nan')
        edges = self.depth[0] + self.step_size * (np.arange(above.size) - 0.5)
        return float(np.interp(above[-1] / 2, above, edges))


class EnergySeriesSolver:
    """
    Depth profile from intensity ratios, for energy and angle series.

    Minimizes::

        sum_ratios sum_rows ((model - value) / sigma)^2
            + sum_species alpha_e * integral (dD_e/dz)^2 dz

    over profiles D that are linear between the nodes, non-negative and sum to
    one at every depth. The deepest node, and everything below it without
    limit, is the substrate. D_e is the volume fraction of the phase in which
    species e emits; the emitter densities turn it into a number of atoms.
    The penalty selects one profile among the many that fit. ``chi2`` grows
    smoothly with ``alpha``, so no value stands out: state the one used and
    give the range over ``scan_alpha``.

    The mean free paths are those of the composition D itself, so they change
    with the profile during the fit. Attenuation is also counted inside the
    cell that emits. The minimization is a Gauss-Newton iteration with exact
    derivatives and an active-set method for the constraints.
    """

    def __init__(
        self,
        transfer_matrix: EnergySeriesTransferMatrix,
        elements: List[ElementConfig],
        substrate: int,
        nodes: Sequence[float],
        alpha: Union[float, Sequence[float]],
        densities: Optional[Sequence[float]] = None,
        compound_db: Optional[CompoundDatabase] = None,
        max_iter: int = 200,
    ):
        """
        Args:
            transfer_matrix: Geometry of the series: depth grid, photon
                energies, angles and mean free path formula. It need not be
                computed, and it is not modified. For an angle series give it
                one photon energy and all angles. Angular corrections belong
                in ``IntensityRatio.sensitivity``.
            elements: One entry per species, that is, one line of each phase.
                Chemical states of one core level are separate species. Two
                lines of the same phase would count as two phases that share
                the volume.
            substrate: Index of the species that fills the sample from the
                deepest node downward
            nodes: Depths (Å) between which the profile is linear, increasing
                from the surface (0) downward. The deepest one is the pure
                substrate, the others are free. It must lie well below the
                film for every factor of a scan; check this by adding deeper
                nodes, because ``chi2`` need not show it.
            alpha: Weight (Å) of the smoothness penalty, one number or one per
                species (zero for at most one of them). The penalty does not
                depend on the node spacing.
            densities: Emitting atoms per unit volume in each phase, in any
                common unit. Default: ``emitter_density`` of each element.
            compound_db: Compound database (default: a new one)
            max_iter: Maximum number of Gauss-Newton iterations
        """
        if not isinstance(transfer_matrix, EnergySeriesTransferMatrix):
            raise ValueError("transfer_matrix must be an EnergySeriesTransferMatrix, also for an angle series")
        if not np.isclose(transfer_matrix.depth[0], transfer_matrix.step_size / 2):
            raise ValueError("the depths must be the centers of equal cells that start at the surface")
        self.tm = transfer_matrix
        self.elements = list(elements)
        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if compound_db is None:
            compound_db = CompoundDatabase()
        n = len(self.elements)

        if not 0 <= substrate < n:
            raise ValueError(f"substrate must be an index into elements (0 to {n - 1}), got {substrate}")
        self.substrate = int(substrate)

        self.nodes = np.array(nodes, dtype=np.float64)
        if self.nodes.ndim != 1 or self.nodes.size < 2 or np.any(np.diff(self.nodes) <= 0) or self.nodes[0] < 0:
            raise ValueError("nodes must be at least two increasing, non-negative depths")
        if self.nodes[-1] > transfer_matrix.depth[-1]:
            raise ValueError("the depth grid must reach the deepest node")

        self.alpha = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (n,)).copy()
        if not np.all(np.isfinite(self.alpha) & (self.alpha >= 0)) or np.sum(self.alpha == 0) > 1:
            raise ValueError("alpha must be non-negative, and zero for at most one species")

        if densities is None:
            densities = [emitter_density(e, compound_db) for e in self.elements]
        self.densities = np.array(densities, dtype=np.float64)
        if self.densities.shape != (n,) or not np.all(np.isfinite(self.densities) & (self.densities > 0)):
            raise ValueError("densities must hold one positive value per species")

        # Linear interpolation from the nodes to the depth cells [nDepth, nNode]
        self._interp = np.column_stack([
            np.interp(transfer_matrix.depth, self.nodes, unit) for unit in np.eye(self.nodes.size)
        ])
        # Attenuation of line e in one cell filled with phase i [nRow, e, i]
        cosine = np.cos(np.deg2rad(transfer_matrix.angles))[:, None, None]
        self._attenuation = transfer_matrix.step_size / (
            transfer_matrix.gamma_eff * cosine
            * transfer_matrix.calculate_lambda_basic(self.elements, compound_db)
        )

    # -------------------------------------------------------------------------
    # Public methods
    # -------------------------------------------------------------------------

    def solve(
        self,
        ratios: Sequence[IntensityRatio],
        initial: Optional[np.ndarray] = None,
    ) -> EnergySeriesResult:
        """
        Find the profile for the given ratios.

        Args:
            ratios: Measured ratios. For N species at least N - 1 independent
                ones, which link all species to the substrate; with fewer, the
                smoothness penalty would invent some of the amounts.
            initial: Node values [nNode, nSpecies] to start from (default: an
                equal mixture); the last row is replaced by the substrate. The
                objective is not convex; use this to check that a result does
                not depend on the start.

        Returns:
            EnergySeriesResult
        """
        data = self._check(ratios)
        n = len(self.elements)
        shape = (self.nodes.size, n)
        if initial is None:
            u = np.full(shape, 1.0 / n)
        else:
            u = np.array(initial, dtype=np.float64)
            if u.shape != shape:
                raise ValueError(f"initial must have shape {shape}, got {u.shape}")
            if not np.all(u >= 0) or not np.allclose(u.sum(axis=1), 1.0, rtol=0, atol=1e-6):
                raise ValueError("initial must be non-negative and sum to one at every node")
            u /= u.sum(axis=1, keepdims=True)
        u[-1] = np.eye(n)[self.substrate]

        u, steps, converged = self._minimize(u, data)
        if not converged:
            warnings.warn("EnergySeriesSolver did not converge; raise max_iter or alpha",
                          RuntimeWarning, stacklevel=2)
        fitted, residual, jacobian = self._model(u, data)
        return EnergySeriesResult(
            depth=np.array(self.tm.depth), step_size=float(self.tm.step_size), D_opt=self._interp @ u,
            nodes=self.nodes.copy(), node_values=u,
            fitted=fitted, residuals=np.split(residual, len(data)),
            chi2=float(residual @ residual), penalty=self._penalty(u),
            n_data=residual.size, n_effective=self._effective(u, jacobian),
            n_iterations=steps, converged=converged,
        )

    def scan_scale(
        self,
        ratios: Sequence[IntensityRatio],
        group: Sequence[int],
        factors: Sequence[float],
    ) -> List[EnergySeriesResult]:
        """
        Solve again with the scale of some ratios multiplied by each factor.

        A flat ``chi2`` along the scan means that the data do not fix the
        factor; whatever moves along the scan then depends on the value assumed
        for it. The minimum is not an estimate of the factor: ``chi2`` usually
        falls toward the thicker film even when the true factor is 1.

        Args:
            ratios: Measured ratios
            group: Index (or indices) of the ratios that share the factor, for
                example all chemical states of one core level
            factors: Factors to apply to ``IntensityRatio.scale``

        Returns:
            One result per factor
        """
        members = set(np.atleast_1d(group).tolist())
        if not members or not members <= set(range(len(ratios))):
            raise ValueError(f"group must hold indices of ratios (0 to {len(ratios) - 1})")
        return [
            self.solve([replace(r, scale=r.scale * float(f)) if i in members else r
                        for i, r in enumerate(ratios)])
            for f in factors
        ]

    def scan_alpha(self, ratios: Sequence[IntensityRatio], factors: Sequence[float]) -> List[EnergySeriesResult]:
        """Solve again with ``alpha`` multiplied by each factor; one result per factor."""
        results = []
        for f in factors:
            if not (np.isfinite(f) and f > 0):
                raise ValueError("factors must be positive")
            solver = copy.copy(self)
            solver.alpha = self.alpha * float(f)
            results.append(solver.solve(ratios))
        return results

    def bootstrap(
        self,
        ratios: Sequence[IntensityRatio],
        n_samples: int = 200,
        seed: Optional[int] = 0,
    ) -> List[EnergySeriesResult]:
        """
        Fits to data drawn from the fitted model plus noise.

        The spread shows how far random errors of size ``sigma`` move the
        profile. It can be skewed or have two maxima, so quote percentiles
        rather than a standard deviation, from enough samples that they do not
        change with ``seed``. It leaves out the smoothness penalty, the scale
        factors and the mean free paths. For sharp layers the whole range
        usually lies slightly too deep, and the amount of the whole film tends
        to come out too large. The upper ends, and how often two layers change
        places, grow with the depth of the deepest node, because the data
        hardly limit traces far below the film; state that depth and ``alpha``
        too.

        Returns:
            One result per sample
        """
        best = self.solve(ratios)
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(n_samples):
            noisy = [replace(r, values=rng.normal(fit, r.sigma)) for r, fit in zip(ratios, best.fitted)]
            samples.append(self.solve(noisy))
        return samples

    # -------------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------------

    def _check(self, ratios) -> List[dict]:
        """Validate the ratios and bring them to arrays."""
        rows, n = self.tm.n_angles, len(self.elements)
        if not ratios:
            raise ValueError("no ratios given")
        data = []
        for k, ratio in enumerate(ratios):
            name = ratio.label or f"ratio {k}"
            groups = []
            for side in ('numerator', 'denominator'):
                index = np.atleast_1d(getattr(ratio, side)).tolist()
                if not index or len(set(index)) != len(index) or not set(index) <= set(range(n)):
                    raise ValueError(f"{name}: {side} must hold distinct species indices (0 to {n - 1})")
                groups.append(np.isin(np.arange(n), index).astype(np.float64))
            values, sigma, sensitivity = (
                np.asarray(x, dtype=np.float64) for x in (ratio.values, ratio.sigma, ratio.sensitivity))
            if values.shape != (rows,) or not {sigma.shape, sensitivity.shape} <= {(), (rows,)}:
                raise ValueError(f"{name}: expected {rows} values, one per row, and for sigma and "
                                 f"sensitivity one number or one per row")
            sigma, factor = np.broadcast_to(sigma, rows), np.broadcast_to(ratio.scale * sensitivity, rows)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name}: values must be finite")
            if not np.all(np.isfinite(sigma) & (sigma > 0)):
                raise ValueError(f"{name}: sigma must be positive and finite")
            if not np.all(np.isfinite(factor) & (factor > 0)):
                raise ValueError(f"{name}: scale and sensitivity must be positive")
            data.append({'num': groups[0], 'den': groups[1], 'values': values, 'sigma': sigma,
                         'factor': factor})

        # The ratios of arbitrary areas must give these areas back, up to one common factor.
        # A ratio without any measured value (sigma far above value and factor in every row) does not count.
        area = np.random.default_rng(0).uniform(1, 2, n)
        rows = [d['num'] - (d['num'] @ area) / (d['den'] @ area) * d['den'] for d in data
                if np.any(d['sigma'] < 1e3 * np.maximum(d['factor'], np.abs(d['values'])))]
        if np.linalg.matrix_rank(rows) < n - 1:
            raise ValueError(f"the measured ratios do not fix the amounts of all {n} species: they must link every "
                             f"species to the substrate, with N - 1 fractions for the N states of one line")
        return data

    def _transmission(self, D) -> Tuple[np.ndarray, np.ndarray]:
        """
        Attenuation of line e in each cell, and the fraction of its signal that leaves the sample.

        The fraction is the mean over the thickness of the cell. The last cell
        stands for the whole substrate below its upper edge. Both are
        [nRow, nDepth, e].
        """
        cell = np.einsum('rei,zi->rze', self._attenuation, D)
        transmission = np.exp(cell - np.cumsum(cell, axis=1)) / cell
        transmission[:, :-1] *= -np.expm1(-cell[:, :-1])
        return cell, transmission

    def _model(self, u, data):
        """Ratios, whitened residuals and their derivative [nData, nNode, nSpecies]."""
        n = len(self.elements)
        D = self._interp @ u
        cell, transmission = self._transmission(D)
        signal = transmission * D * self.densities
        intensity = signal.sum(axis=1)                                      # [r, e]
        # Derivative of intensity [r, e] with respect to u [k, i]: more emitters of e ...
        slope = np.zeros(intensity.shape + u.shape)
        own = np.arange(n)
        slope[:, own, :, own] = np.einsum('rze,zk->erk', transmission * self.densities, self._interp)
        # ... and more attenuation of the signal from below and from the cell itself
        # (the last cell is always pure substrate, so its own term does not matter)
        below = intensity[:, None, :] - np.cumsum(signal, axis=1) + signal * (1 / cell - 1 / np.expm1(cell))
        slope -= np.einsum('rei,rek->reki', self._attenuation, np.einsum('rze,zk->rek', below, self._interp))

        fitted, residual, jacobian = [], [], []
        for d in data:
            denominator = intensity @ d['den']
            ratio = intensity @ d['num'] / denominator
            fitted.append(d['factor'] * ratio)
            residual.append((fitted[-1] - d['values']) / d['sigma'])
            weight = d['num'] - ratio[:, None] * d['den']
            weight = weight * (d['factor'] / (denominator * d['sigma']))[:, None]
            jacobian.append(np.einsum('re,reki->rki', weight, slope))
        return fitted, np.concatenate(residual), np.concatenate(jacobian)

    def _penalty(self, u) -> float:
        return float(np.sum(self.alpha * np.diff(u, axis=0) ** 2 / np.diff(self.nodes)[:, None]))

    def _penalty_matrix(self) -> np.ndarray:
        """The penalty as a quadratic form in the node values, ordered (node, species)."""
        difference = np.diff(np.eye(self.nodes.size), axis=0) / np.sqrt(np.diff(self.nodes))[:, None]
        return np.kron(difference.T @ difference, np.diag(self.alpha))

    def _minimize(self, u, data):
        """Gauss-Newton iteration. Returns the node values, the number of iterations and success."""
        n = u.shape[1]
        size = u.size - n                       # the deepest node does not vary
        penalty = self._penalty_matrix()

        def evaluate(x):
            """Objective, half its gradient, and the derivative of the residuals."""
            v = np.concatenate([x, u[-1]])
            with np.errstate(divide='ignore', invalid='ignore'):
                _, r, J = self._model(v.reshape(u.shape), data)
                J = J.reshape(r.size, -1)[:, :size]
                value = float(r @ r) + self._penalty(v.reshape(u.shape))
                return value, J.T @ r + (penalty @ v)[:size], J

        x = u[:-1].ravel()
        value, gradient, J = evaluate(x)
        if not np.isfinite(value):
            raise ValueError("the denominator of a ratio vanishes for the initial profile")
        converged = False
        for step in range(1, self.max_iter + 1):
            H = J.T @ J + penalty[:size, :size]
            direction = _simplex_qp(H, H @ x - gradient, x, n) - x
            slope = gradient @ direction        # negative: the objective falls along the step
            if -slope < 1e-12 * (1.0 + value):
                converged = True
                break
            length, trial = 1.0, evaluate(x + direction)
            while not trial[0] <= value and length > 1e-10:             # nan is rejected too
                length *= 0.5
                trial = evaluate(x + length * direction)
            x = np.maximum(x + length * direction, 0.0)
            value, gradient, J = trial
        return np.concatenate([x, u[-1]]).reshape(u.shape), step, converged

    def _effective(self, u, jacobian) -> float:
        """Trace of the resolution matrix of the data, for the species present at each node."""
        n = u.shape[1]
        size = u.size - n
        present = np.flatnonzero(u[:-1].ravel() > 1e-6)
        J = jacobian.reshape(len(jacobian), -1)[:, :size]
        H = J.T @ J + self._penalty_matrix()[:size, :size]
        scale = np.diag(H).max()
        system = _bordered(H / scale, present, n)
        rhs = np.zeros((len(system), len(J)))
        rhs[:present.size] = J[:, present].T
        return float(np.sum(rhs * np.linalg.solve(system, rhs)) / scale)


# =============================================================================
# Quadratic problem on simplices
# =============================================================================

def _bordered(H, index, n):
    """
    Equations for the entries ``index`` when every block of n entries keeps its sum.

    The entries of H should be of order one, like those of the closure equations.
    """
    blocks = len(H) // n
    closure = (index // n == np.arange(blocks)[:, None]).astype(np.float64)
    return np.block([[H[np.ix_(index, index)], closure.T], [closure, np.zeros((blocks, blocks))]])


def _simplex_qp(H, g, x, n):
    """
    Minimize x'Hx/2 - g'x where every block of n entries is non-negative and sums to one.

    Primal active-set method, started from the feasible point ``x``.
    """
    scale = np.diag(H).max()
    H, g = H / scale, g / scale
    x = x.copy()
    present = x > 0
    entry, barred = -1, np.zeros(x.size, dtype=bool)
    for _ in range(20 * x.size):
        # Minimum with the absent entries held at zero
        index = np.flatnonzero(present)
        solution = np.linalg.solve(_bordered(H, index, n), np.concatenate([g[index], np.ones(x.size // n)]))
        target = np.zeros_like(x)
        target[index] = solution[:index.size]
        negative = np.flatnonzero(target < 0)
        if negative.size:                       # go only as far as the first entry that reaches zero
            fraction = x[negative] / (x[negative] - target[negative])
            first = negative[np.argmin(fraction)]
            barred[first] = first == entry and x[first] == 0       # it returned only because of rounding
            x = np.maximum(x + fraction.min() * (target - x), 0.0)
            x[first] = 0.0
            present[first] = False
            continue
        x = target
        # An absent entry returns if a small amount of it would lower the objective by more than
        # rounding. The entries of H can span many orders of magnitude, so each one has its own limit.
        closure = np.repeat(solution[index.size:], n)
        price = H @ x - g + closure + 1e-14 * (np.abs(H) @ x + np.abs(g) + np.abs(closure))
        price[present | barred] = 0.0
        entry = np.argmin(price)
        if price[entry] >= 0:
            break
        present[entry] = True
    return x
