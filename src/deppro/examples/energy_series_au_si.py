"""
Depth profile of an Au/Si film from a photon-energy series
==========================================================

An Au film (nominally 80 nm) on Si(100), held in O2 below the Au-Si eutectic
temperature: silicon has reached the Au surface and part of the Au near the
surface is alloyed. Au 4f and Si 2p were measured at six photon energies at
one fixed geometry, so the probing depth changes with the photon energy only.

Three species share the depth profile: metallic Au (which fills the sample
below the deepest node), Au in the Au-Si alloy, and all Si. Two ratios are
fitted at each photon energy: the alloy fraction of Au 4f, and the area of
Si 2p over the area of Au 4f.

The script prints how the profile depends on two choices that the data do not
fix: the factor between Si 2p and Au 4f (cross sections, asymmetry,
transmission and densities), and the weight of the smoothness penalty. The
last lines give the effect of the random errors as ranges. The layers keep
their order along both scans, but random errors reverse it in about one refit
in eight, and the depths and amounts change: quote them with the factor and
with these ranges. With deeper nodes (the deepest is at 57.5 A here) or a
smaller alpha the upper ends grow and more refits reverse the order, about one
in four at 97.5 A or at alpha 0.25 A.

Three more assumptions do not show in the output. The cross-section ratio is
taken from the table at every photon energy; an error of 10 % at both ends of
the series, in opposite directions, moves the Si depth at factor 1 from 4 to
2.5 or 6 A. All depths are proportional to the mean free paths. All Si is
counted as elemental silicon, although about two thirds of its signal come
from oxide; counting that part as SiO2 moves the Au-Si depth at factor 1 from
15 to 18 A.

Data: S. Toyoda et al., Surf. Sci. 778 (2027) 123150,
doi:10.1016/j.susc.2026.123150, Sample G, measured at the JAEA soft X-ray
beamline BL23SU of SPring-8 under the facility-sharing program of the Japan
Atomic Energy Agency (proposal numbers in the article). The ratios are from
the data collection doi:10.5281/zenodo.22328112 (CC BY 4.0), file
``data/imfp_sweep/fit_TPP-2M.csv`` in ``frozen_collection.zip``; the Si 2p /
Au 4f values listed there are divided by the cross-section ratio and are
multiplied by it again here. The errors are the values assumed in
``fit_O2_stage1_semifree.py`` in ``code.zip``. They are probably too large:
chi2 is about 2 where about 8 would be normal. The article used a separate
fit, and its depths differ from those printed here: the Au-Si band has its
maximum at 20.5 A in its Fig. 6(c), and at 12.5 A here for factor 1.

Run::

    python -m deppro.examples.energy_series_au_si
    python -m deppro.examples.energy_series_au_si --figure au_si.png

Needs the ``[fit]`` extra (toyomacro: compound and cross-section tables).
"""

import argparse

import numpy as np

from deppro import ElementConfig
from deppro.energy_series import (
    EnergySeriesSolver,
    EnergySeriesTransferMatrix,
    IntensityRatio,
    cross_section_ratio,
)

PHOTON_ENERGY = np.array([500.4, 656.4, 799.4, 949.4, 1089.4, 1254.0])           # eV
ALLOY_FRACTION = np.array([0.449533, 0.433076, 0.450142, 0.411811, 0.392781, 0.372824])
SI_OVER_AU = np.array([0.055468, 0.032667, 0.024555, 0.021400, 0.015070, 0.013020])   # raw areas
SIGMA_FRACTION = 0.03
SIGMA_SI_OVER_AU = 0.05         # after division by the cross-section ratio

METAL, ALLOY, SILICON = 0, 1, 2
SPECIES = [
    ElementConfig('Au', '4f', 'Au', binding_energy=84.0),
    ElementConfig('Au', '4f', 'Au', binding_energy=84.7),
    ElementConfig('Si', '2p', 'Si', binding_energy=100.0),
]


def build(alpha=2.5):
    """The solver and the measured ratios."""
    tm = EnergySeriesTransferMatrix(
        depth=np.arange(0.5, 60.5, 1.0), step_size=1.0,         # angstrom
        photon_energies=PHOTON_ENERGY, angles=0.0,
        work_function=0.0,                                      # energies refer to the Fermi level
    )
    solver = EnergySeriesSolver(tm, SPECIES, substrate=METAL, nodes=np.arange(0.0, 60.0, 2.5), alpha=alpha)
    sensitivity = cross_section_ratio(('Si', '2p'), ('Au', '4f'), PHOTON_ENERGY)
    ratios = [
        IntensityRatio([ALLOY], [METAL, ALLOY], ALLOY_FRACTION, SIGMA_FRACTION, label='alloy fraction'),
        IntensityRatio([SILICON], [METAL, ALLOY], SI_OVER_AU, SIGMA_SI_OVER_AU * sensitivity,
                       sensitivity=sensitivity, label='Si 2p / Au 4f'),
    ]
    return solver, ratios


def print_table(name, values, results):
    """The depth of a species is the one above which half of its amount lies."""
    print(f"{name:>8} {'chi2':>6} | {'med. depth (A)':^15} | {'amount (A)':^15} | {'metal > 50 %':>12}")
    print(f"{'':8} {'':6} | {'Si':>7} {'Au-Si':>7} | {'Si':>7} {'Au-Si':>7} | {'below (A)':>12}")
    for value, r in zip(values, results):
        not_metal = np.flatnonzero(r.D_opt[:, METAL] < 0.5)
        boundary = r.depth[not_metal[-1]] + r.step_size / 2 if not_metal.size else 0.0
        print(f"{value:8g} {r.chi2:6.2f} | {r.median_depth(SILICON):7.1f} {r.median_depth(ALLOY):7.1f} | "
              f"{r.amount(SILICON):7.1f} {r.amount(ALLOY):7.1f} | {boundary:12.1f}")


def plot(path, ratios, factors, results):
    """The measured ratios with the fit for factor 1, and one profile per factor."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.0), layout='constrained')
    data, *profiles = axes.flat
    for ratio, fitted, marker in zip(ratios, results[factors.index(1)].fitted, 'os'):
        line, = data.plot(PHOTON_ENERGY, fitted / ratio.sensitivity, '-')
        data.errorbar(PHOTON_ENERGY, ratio.values / ratio.sensitivity, ratio.sigma / ratio.sensitivity,
                      fmt=marker, color=line.get_color(), label=ratio.label)
    data.set(xlabel='Photon energy (eV)', ylabel='Ratio (cross sections divided out)', ylim=(0, None),
             title='data, and fit for factor 1')
    data.legend(frameon=False)
    for ax, factor, result in zip(profiles, factors, results):
        for species, label in ((SILICON, 'Si'), (ALLOY, 'Au-Si'), (METAL, 'Au')):
            ax.plot(result.depth, result.D_opt[:, species], label=label)
        ax.set(xlabel='Depth (Å)', ylabel='Fraction', ylim=(0, 1), title=f'factor {factor:g}')
    profiles[0].legend(frameon=False)
    fig.savefig(path, dpi=200)
    print(f"\nwrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--alpha', type=float, default=2.5, help='smoothness weight in angstrom (default 2.5)')
    parser.add_argument('--figure', help='write the measured ratios and the profiles to this file')
    args = parser.parse_args(argv)

    solver, ratios = build(args.alpha)
    factors = [0.25, 0.5, 1, 2, 4]
    by_factor = solver.scan_scale(ratios, 1, factors)
    reference = by_factor[factors.index(1)]
    print(f"{reference.n_data} measured ratios fix about {reference.n_effective:.0f} numbers\n")
    print("Factor between Si 2p and Au 4f, relative to the tabulated value")
    print_table('factor', factors, by_factor)

    weights = [0.1, 1.0, 10.0]
    print("\nWeight of the smoothness penalty, at factor 1")
    print_table('alpha', [args.alpha * w for w in weights], solver.scan_alpha(ratios, weights))

    depths = np.array([[r.median_depth(SILICON), r.median_depth(ALLOY)]
                       for r in solver.bootstrap(ratios, n_samples=400)])
    low, high = np.percentile(depths, [16, 84], axis=0)
    print(f"\nRandom errors at factor 1 ({len(depths)} refits to noise of the assumed size, 16-84 % range)")
    print(f"median depth of Si {low[0]:.0f}-{high[0]:.0f} A, of Au-Si {low[1]:.0f}-{high[1]:.0f} A; "
          f"Si lies above Au-Si in {np.mean(depths[:, 0] < depths[:, 1]):.0%} of the refits")

    if args.figure:
        plot(args.figure, ratios, factors, by_factor)
    return by_factor


if __name__ == '__main__':
    main()
