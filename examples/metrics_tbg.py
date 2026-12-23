"""Phonon mode character metrics on twisted bilayer graphene (TBG).

For each metric (APR, longitudinality L, verticality V_p2) the script plots the spectral
function A unfolded onto the layer-0 primitive cell, colored by the metric of the layer-0
atoms (A_f / A) with A as the opacity.

Data: tests/data/tbg/m_2_r_1_sc_4_mace/
Description: 76-atom TBG moire cell, force constants, tmat.npz and gp_pc.xyz

Writes figures to examples/output/ (gitignored), regardless of the current working directory:
    python examples/metrics_tbg.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.build import make_supercell
from ase.io import read
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from phonopy.cui.load import load as load_phonopy
from phonopy.file_IO import read_force_constants_hdf5
from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections

from unphold import Unfold
from unphold.metrics import compute_APR, compute_L, compute_V
from unphold.utils import (
    atoms_ph2ase,
    calculate_pc_rotation_angle,
    concatenate_bands,
    match_two_2d_atoms_pbc_with_2d_frac_shift,
)

DATA_TBG_DEFAULT = Path(__file__).parent.parent / "tests" / "data" / "tbg" / "m_2_r_1_sc_4_mace"
OUTPUT_DEFAULT = Path(__file__).parent / "output"

KPATH = [
    [
        [0.0, 0.0, 0.0],  # G
        [0.5, 0.0, 0.0],  # M
        [2 / 3, 1 / 3, 0.0],  # K
        [0.0, 0.0, 0.0],  # G
    ]
]
KLABELS = ["G", "M", "K", "G"]

CMAP = LinearSegmentedColormap.from_list("Reds_trunc", plt.get_cmap("Reds")(np.linspace(0.25, 1.0, 256)))
NORM = Normalize(vmin=0, vmax=1)


def _decorate_ax(ax, hsp_x, freq_max):
    for x in hsp_x[1:-1]:
        ax.axvline(x, color="gray", linestyle=":", linewidth=0.7)
    ax.set_xticks(hsp_x)
    ax.set_xticklabels(KLABELS)
    ax.set_xlim(hsp_x[0], hsp_x[-1])
    ax.set_ylim(-2.0, freq_max)
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.7)
    ax.set_ylabel("Frequency (THz)")
    ax.set_xlabel("k-path in layer-0 primitive cell BZ")


def plot_metric(unfold, metric, cbar_label, k_dist, hsp_x, freq_max, path):
    # with a metric, the first element is the pair (A, A_f) from one Gaussian expansion
    (spectral, spectral_metric), grid, _ = unfold.calculate_spectral_function_on_grid(metric=metric)

    # color: spectral-weighted mean of the metric, A_f / A; opacity: the spectral function A itself
    spectral_max = np.percentile(spectral, 99.5)
    metric_mean = np.divide(
        spectral_metric, spectral, out=np.zeros_like(spectral), where=spectral > 1e-4 * spectral_max
    )
    rgba = CMAP(NORM(metric_mean.T))  # A_f / A as color
    rgba[..., 3] = np.clip(spectral.T / spectral_max, 0.0, 1.0)  # spectral / weight as opacity

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pcolormesh(k_dist, grid, rgba, shading="nearest", rasterized=True)
    fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), ax=ax, label=cbar_label)
    _decorate_ax(ax, hsp_x, freq_max)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"wrote {path}")


def main(tbg_dir: Path, npoints: int, output: Path):
    output.mkdir(parents=True, exist_ok=True)

    ph_tbg = load_phonopy(tbg_dir / "phonopy.yaml", primitive_matrix="P")
    ph_tbg.force_constants = read_force_constants_hdf5(tbg_dir / "force_constants.h5")
    atoms_tbg_uc = atoms_ph2ase(ph_tbg.unitcell)
    atoms_gp_pc = read(tbg_dir / "gp_pc.xyz")
    tmat_l0 = dict(**np.load(tbg_dir / "tmat.npz", allow_pickle=True))["tmat_l0"]

    # --- Unfold onto the layer-0 primitive cell, with the same matching as unfold_tbg.py ---
    atoms_pc_rot = calculate_pc_rotation_angle(atoms_gp_pc, tmat_l0)["atoms_pc_rot"]
    layer0_indices = np.where(atoms_tbg_uc.positions[:, 2] < atoms_tbg_uc.positions[:, 2].mean())[0]
    match_result = match_two_2d_atoms_pbc_with_2d_frac_shift(
        atoms_tbg_uc[layer0_indices],
        make_supercell(atoms_pc_rot, tmat_l0),
        shift_0_frac=0.005,
        shift_0_seg=6,
        shift_1_frac=0.005,
        shift_1_seg=6,
        spatial_tolerance=1.0,  # moire relaxation causes real out-of-plane bending
        tolerance_xyz_scaler=np.array([0.5, 0.5, 1.5]),
        ignore_z=False,
    )
    unfold = Unfold(
        unitcell=atoms_pc_rot,
        supercell=atoms_tbg_uc,
        transformation_matrix=tmat_l0,
        perm_sc2gen=layer0_indices[match_result["atoms_indices_a2b"]],
        verbose=True,
    )

    kpts_segs, connections = get_band_qpoints_and_path_connections(KPATH, npoints=npoints)
    kpts_flat, bz_idx = concatenate_bands(kpts_segs, connections)
    unfold.set_kpts_in_unitcell(kpts_flat, format="fractional")
    unfold.calculate_sc_phonon(dyn_sc=ph_tbg.dynamical_matrix, factor="thz", show_progress=True)
    unfold.calculate_weights()

    # --- Metrics of every supercell mode, evaluated on its layer-0 atoms only ---
    nkpts, natoms3, nbands = unfold.bs_sc_eigenvecs.shape
    eigvecs_l0 = unfold.bs_sc_eigenvecs.reshape(nkpts, natoms3 // 3, 3, nbands)[:, layer0_indices]
    eigvecs_l0 = eigvecs_l0.reshape(nkpts, 3 * len(layer0_indices), nbands)
    atoms_l0 = unfold.sc[layer0_indices]

    apr = compute_APR(atoms=atoms_l0, ph_eigvecs=eigvecs_l0)
    lgt = compute_L(atoms=atoms_l0, ph_eigvecs=eigvecs_l0, q=unfold.kpts_cart)
    vp2 = compute_V(atoms=atoms_l0, ph_eigvecs=eigvecs_l0)

    # x axis: path length along the connected k-path
    k_dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(unfold.kpts_cart, axis=0), axis=1))])
    hsp_x = k_dist[bz_idx]
    freq_max = 1.05 * unfold.bs_sc_energies.max()

    plot_metric(unfold, apr, "APR", k_dist, hsp_x, freq_max, output / "tbg_metrics_apr.png")
    plot_metric(unfold, lgt, "Longitudinality $L$", k_dist, hsp_x, freq_max, output / "tbg_metrics_L.png")
    plot_metric(unfold, vp2, "Verticality $V^{p=2}$", k_dist, hsp_x, freq_max, output / "tbg_metrics_Vp2.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-tbg",
        type=Path,
        default=DATA_TBG_DEFAULT,
        help="TBG moire case dir with phonopy.yaml, force_constants.h5, tmat.npz and gp_pc.xyz "
        f"(default: {DATA_TBG_DEFAULT})",
    )
    parser.add_argument(
        "--kpts",
        type=int,
        default=101,
        help="Number of k-points per k-path segment (default: 101)",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT, help="output directory for figures")
    args = parser.parse_args()
    main(args.data_tbg, args.kpts, args.output)
