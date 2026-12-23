"""Integration tests for Unfold using Si FHI-aims data (uc_1_sc_2_aims / uc_2_sc_1_aims)."""

import numpy
import pytest
from phonopy import Phonopy
from phonopy.cui.load import load as load_phonopy
from phonopy.file_IO import read_force_constants_hdf5
from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
from phonopy.unfolding.core import Unfolding

from unphold import Unfold
from unphold.utils import atoms_ph2ase, concatenate_bands, gaussian_function

SI_TMAT = numpy.diag([2, 2, 2])

SI_KPATH = [
    [  # fractional coordinates in unit cell BZ
        [0.0, 0.0, 0.0],  # G
        [0.5, 0.0, 0.5],  # X
        [0.625, 0.25, 0.625],  # U
        [1.0, 1.0, 1.0],  # G1
        [0.5, 0.5, 0.5],  # L
    ]
]

SI_BZ_PATH = [["G", "X", "U", "G1", "L"]]

ENERGY_GRID = numpy.arange(-1.0, 18.0001, 0.01)
SIGMA = 0.1


def _load_si(data_dir, name, primitive_matrix=None) -> Phonopy:
    """Load phonopy object + force constants for one Si run directory.

    Args:
        primitive_matrix: Passed to phonopy. Use ``'P'`` (identity) when loading
            a SC-as-unitcell run (e.g. ``uc_2_sc_1_aims``) so that phonopy 4+ does
            not auto-reduce to the 2-atom FCC primitive (default changed to ``'auto'``).
    """
    run_dir = data_dir / "si" / name
    ph = load_phonopy(run_dir / "phonopy.yaml", primitive_matrix=primitive_matrix)
    ph.force_constants = read_force_constants_hdf5(run_dir / "force_constants.h5")
    return ph


def _build_si_kpts() -> tuple[list[numpy.ndarray], numpy.ndarray, list[bool], list[int]]:
    kpts_uc, connections = get_band_qpoints_and_path_connections(SI_KPATH, npoints=21)
    kpts_flat, bz_idx = concatenate_bands(kpts_uc, connections)
    return kpts_uc, kpts_flat, connections, bz_idx


@pytest.mark.filterwarnings("ignore:it is strongly recommended to provide perm_sc2gen")
def test_si_weight_conservation(data_dir):
    """Unfolding weight sum per k-point must equal 3 * n_uc_atoms = 6 (Si 2-atom PC)."""
    ph_sc = _load_si(data_dir, "uc_2_sc_1_aims", primitive_matrix="P")

    kpts_uc, kpts_flat, connections, _ = _build_si_kpts()
    kpts_sc = [kpt @ SI_TMAT.T for kpt in kpts_uc]  # transfrom from fractional UC to fractional SC

    ph_sc.run_band_structure(kpts_sc, path_connections=connections, labels=SI_BZ_PATH[0])

    atoms_uc = atoms_ph2ase(_load_si(data_dir, "uc_1_sc_2_aims", primitive_matrix="P").unitcell)
    atoms_sc = atoms_ph2ase(ph_sc.unitcell)

    unfold = Unfold(unitcell=atoms_uc, supercell=atoms_sc, transformation_matrix=SI_TMAT)
    unfold.set_kpts_in_unitcell(kpts_flat, format="fractional")
    unfold.calculate_sc_phonon(dyn_sc=ph_sc.dynamical_matrix, factor="thz")
    unfold.calculate_weights()

    expected = 3 * len(atoms_uc)  # = 6
    weight_sum_mean = unfold.weights.sum(axis=1).mean()
    assert abs(weight_sum_mean - expected) < 1e-6, f"Weight sum mean {weight_sum_mean:.8f} != {expected}"


@pytest.mark.filterwarnings("ignore:it is strongly recommended to provide perm_sc2gen")
def test_si_unfolding_against_phonopy(data_dir):
    """Compare ideal Si weights at two nondegenerate k-points, one folded and one not."""
    ph_sc = _load_si(data_dir, "uc_2_sc_1_aims", primitive_matrix="P")
    atoms_uc = atoms_ph2ase(_load_si(data_dir, "uc_1_sc_2_aims", primitive_matrix="P").unitcell)
    unfold = Unfold(unitcell=atoms_uc, supercell=atoms_ph2ase(ph_sc.unitcell), transformation_matrix=SI_TMAT)
    kpts = numpy.array([[0.07, 0.11, 0.13], [0.37, 0.11, 0.13]])
    unfold.set_kpts_in_unitcell(kpts, format="fractional")
    unfold.calculate_sc_phonon(dyn_sc=ph_sc.dynamical_matrix, factor="thz")
    unfold.calculate_weights()

    reference = Unfolding(ph_sc, SI_TMAT, unfold.sc_by_tmat.get_scaled_positions(), unfold.perm_sc2gen, kpts)
    reference.run()
    numpy.testing.assert_allclose(unfold.weights, reference.unfolding_weights, atol=1e-8, rtol=0)


@pytest.mark.filterwarnings("ignore:it is strongly recommended to provide perm_sc2gen")
def test_si_spectral_matches_uc(data_dir):
    """For a perfect SC, unfolded spectral function must reproduce the UC phonon spectrum.

    Pearson r > 0.9999 and max normalised |diff| < 0.001 (manually validated: r = 1.0, diff = 0, machine precision).
    """
    ph_uc = _load_si(data_dir, "uc_1_sc_2_aims", primitive_matrix="P")
    ph_sc = _load_si(data_dir, "uc_2_sc_1_aims", primitive_matrix="P")

    kpts_uc, kpts_flat, connections, _ = _build_si_kpts()
    kpts_sc = [kpt @ SI_TMAT.T for kpt in kpts_uc]

    ph_uc.run_band_structure(kpts_uc, path_connections=connections, labels=SI_BZ_PATH[0])
    ph_sc.run_band_structure(kpts_sc, path_connections=connections, labels=SI_BZ_PATH[0])

    atoms_uc = atoms_ph2ase(ph_uc.unitcell)
    atoms_sc = atoms_ph2ase(ph_sc.unitcell)

    unfold = Unfold(unitcell=atoms_uc, supercell=atoms_sc, transformation_matrix=SI_TMAT)
    unfold.set_kpts_in_unitcell(kpts_flat, format="fractional")
    unfold.calculate_sc_phonon(dyn_sc=ph_sc.dynamical_matrix, factor="thz")
    unfold.calculate_weights()
    spectral_unfolded, grid, _ = unfold.calculate_spectral_function_on_grid(grid=ENERGY_GRID, sigma=SIGMA)

    # Build reference UC spectral function (weight=1 per mode)
    uc_freqs_flat = numpy.concatenate(
        [seg[:-1] if c else seg for seg, c in zip(ph_uc.band_structure.frequencies, connections, strict=True)]
    )  # (nkpts_flat, n_uc_modes)
    assert uc_freqs_flat.shape[0] == len(kpts_flat)

    spectral_uc = numpy.stack(
        [gaussian_function(grid, mu=uc_freqs_flat[ik], sigma=SIGMA).sum(axis=0) for ik in range(len(kpts_flat))]
    )  # (nkpts, ngrid)

    a = spectral_unfolded.ravel()
    b = spectral_uc.ravel()
    pearson_r = numpy.corrcoef(a, b)[0, 1]

    a_norm = a / a.max()
    b_norm = b / b.max()
    max_rel_diff = numpy.abs(a_norm - b_norm).max()

    assert pearson_r > 0.9999, f"Pearson r = {pearson_r:.6f}, expected > 0.9999"
    assert max_rel_diff < 0.001, f"Max normalised |diff| = {max_rel_diff:.4f}, expected < 0.001"


@pytest.mark.filterwarnings("ignore:it is strongly recommended to provide perm_sc2gen")
@pytest.mark.parametrize(
    "primitive_matrix",
    [
        [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],  # reduced cell (fewer atoms)
        [[1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # unimodular basis change (same atom count)
    ],
)
def test_calculate_sc_phonon_mismatched_primitive_raises(data_dir, primitive_matrix):
    """calculate_sc_phonon rejects a dynamical matrix whose primitive cell differs from supercell."""
    ph_sc = _load_si(data_dir, "uc_2_sc_1_aims", primitive_matrix=primitive_matrix)
    atoms_uc = atoms_ph2ase(_load_si(data_dir, "uc_1_sc_2_aims", primitive_matrix="P").unitcell)
    atoms_sc = atoms_ph2ase(ph_sc.unitcell)

    unfold = Unfold(unitcell=atoms_uc, supercell=atoms_sc, transformation_matrix=SI_TMAT)
    unfold.set_kpts_in_unitcell(numpy.array([[0.0, 0.0, 0.0]]), format="fractional")
    with pytest.raises(ValueError, match="primitive_matrix"):
        unfold.calculate_sc_phonon(dyn_sc=ph_sc.dynamical_matrix, factor="thz")


@pytest.mark.filterwarnings("ignore:it is strongly recommended to provide perm_sc2gen")
def test_si_spectral_metric(data_dir):
    """With ``metric``, A is unchanged and A_f = sum_nu f w g; a wrong metric shape raises."""
    ph_sc = _load_si(data_dir, "uc_2_sc_1_aims", primitive_matrix="P")
    atoms_uc = atoms_ph2ase(_load_si(data_dir, "uc_1_sc_2_aims", primitive_matrix="P").unitcell)
    unfold = Unfold(unitcell=atoms_uc, supercell=atoms_ph2ase(ph_sc.unitcell), transformation_matrix=SI_TMAT)
    unfold.set_kpts_in_unitcell(numpy.linspace(SI_KPATH[0][0], SI_KPATH[0][1], 6), format="fractional")
    unfold.calculate_sc_phonon(dyn_sc=ph_sc.dynamical_matrix, factor="thz")
    unfold.calculate_weights()

    spectral, grid, _ = unfold.calculate_spectral_function_on_grid(grid=ENERGY_GRID, sigma=SIGMA)
    metric = numpy.random.default_rng(0).uniform(size=unfold.weights.shape)
    (spectral_a, spectral_f), _, _ = unfold.calculate_spectral_function_on_grid(ENERGY_GRID, SIGMA, metric=metric)

    expected = numpy.stack(
        [
            (w * f) @ gaussian_function(grid, mu=e, sigma=SIGMA)
            for w, f, e in zip(unfold.weights, metric, unfold.bs_sc_energies, strict=True)
        ]
    )
    numpy.testing.assert_allclose(spectral_a, spectral, rtol=0, atol=1e-12)
    numpy.testing.assert_allclose(spectral_f, expected, rtol=1e-10, atol=1e-12)

    with pytest.raises(ValueError, match="metric shape"):
        unfold.calculate_spectral_function_on_grid(metric=metric[:, :-1])
