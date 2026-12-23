"""Core phonon unfolding classes.

Provides:

- [`Unfold`][unphold.unfold.Unfold]: general supercell → unitcell phonon band unfolding
"""

import os
import pickle
import time
import warnings

import numpy
from ase.atoms import Atoms as aseAtoms
from ase.build.supercells import make_supercell
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, DynamicalMatrixNAC
from phonopy.phonon.band_structure import BandStructure
from phonopy.physical_units import get_physical_units as _get_phonopy_units
from tqdm import tqdm

from .utils import band_expansion, fractional_part_around_zero, match_two_atoms

_pu = _get_phonopy_units()
VASP_TO_THZ = _pu.DefaultToTHz
VASP_TO_EV = VASP_TO_THZ * _pu.THzToEv
VASP_TO_CM = VASP_TO_THZ * _pu.THzToCm

# storage format version for Unfold.{save,load}
_SAVE_FORMAT_VERSION = 1


class Unfold:
    """Unfold phonon band structure from a Phonopy supercell (SC) to a unit cell (UC).

    The UC is any cell that tiles the SC through an integer transformation matrix. In most
    applications it is the primitive cell, but unfolding requires only commensurability.

    The spectral weight at UC k-point **k** for supercell band $\\nu$ is:

    $$w_{k,\\nu} = \\frac{1}{N_{UC}} \\sum_i
      |\\langle \\phi^{UC}_{k,i} | \\Psi^{SC}_{k,\\nu} \\rangle|^2$$

    where $N_{UC}$ is the number of unit cells in the supercell.

    The correspondence between the ideal, unit-cell-generated supercell (``sc_by_tmat``,
    built from ``unitcell`` and ``transformation_matrix``) and the real supercell
    (``supercell``, which Phonopy actually diagonalised) is given by a single array,
    ``perm_sc2gen``: for each atom in ``sc_by_tmat``, the index of the corresponding atom
    in ``supercell``, or ``-1`` if there is none.

    This one array covers what used to be three separate mechanisms:

    - **Atom reordering**: ``supercell`` and ``sc_by_tmat`` list the same atoms in a
      different order (the common case) - ``perm_sc2gen`` just encodes the permutation.
    - **Projecting a subset of atoms** (e.g. one layer of a bilayer): pass ``unitcell``/
      ``transformation_matrix`` for that one layer, and let ``perm_sc2gen`` map its ideal
      sites onto the corresponding atoms in the *full* ``supercell`` - atoms belonging to
      other layers simply never appear as values.
    - **Vacancies**: an ideal site with no real counterpart (e.g. a missing atom) is
      marked with ``-1``. Its row contributes a zero vector to the projection instead of
      raising an error. See [Handling defects](#handling-defects) below.

    If ``perm_sc2gen`` is not supplied, it is computed automatically by matching
    ``supercell`` and ``sc_by_tmat`` position-by-position (see
    [`match_two_atoms`][unphold.utils.match_two_atoms]); this only works when the two
    have identical atom counts / species and no defects.

    ## Handling defects

    For a supercell with vacancies, mark the corresponding ideal sites in
    ``perm_sc2gen`` with ``-1``. The projector is built by zero-padding: an ideal site
    with no real counterpart contributes nothing to the inner product, rather than being
    excluded from the basis.

    ## Example

        from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
        from unphold import Unfold
        from unphold.utils import concatenate_bands

        special_points = {
            "G": [0.0, 0.0, 0.0],
            "M": [0.5, 0.5, 0.0],
            "K": [1/3, 2/3, 0.0],
        }
        bz_labels = ["G", "M", "K", "G"]
        kpath = [[special_points[l] for l in bz_labels]]
        kpts_list, connections = get_band_qpoints_and_path_connections(kpath, npoints=41)
        kpts, bz_label_indices = concatenate_bands(kpts_list, connections)

        unfold = Unfold(unitcell, supercell, tmat, verbose=True)
        unfold.set_kpts_in_unitcell(kpts, format="fractional")
        unfold.calculate_sc_phonon(ph.dynamical_matrix, "meV")
        unfold.calculate_weights()
        spectral, grid, sigma = unfold.calculate_spectral_function_on_grid()
    """

    def __init__(
        self,
        unitcell: aseAtoms,
        supercell: aseAtoms,
        transformation_matrix: numpy.ndarray,
        angle: float | None = None,
        spatial_tolerance: float = 5e-2,
        perm_sc2gen: numpy.ndarray | None = None,
        verbose: bool = False,
        compensate_disp_phase: bool = False,
    ):
        """
        Args:
            unitcell (aseAtoms): Unit cell to unfold onto.
            supercell (aseAtoms): Supercell from the phonon calculation
                (retrieve via ``phonopy.unitcell`` after converting with ``atoms_ph2ase``).
            transformation_matrix (numpy.ndarray): Integer matrix mapping unitcell → supercell.
            angle (float, optional): Rotation angle in degrees to align the generated supercell
                with the Phonopy supercell (moire systems).
            spatial_tolerance (float): Atom-matching tolerance in Angstrom.
            perm_sc2gen (numpy.ndarray, optional): Index array of shape
                ``(nucs_in_sc * len(unitcell),)``, one entry per atom of the ideal
                Phonopy-generated supercell (``sc_by_tmat``), giving the index of the
                corresponding atom in ``supercell``, or ``-1`` if there is none (vacancy,
                or an atom outside the region being projected - e.g. the other layer of
                a bilayer). If ``None``, computed automatically by matching ``supercell``
                to ``sc_by_tmat`` position-by-position (requires equal atom counts and no
                vacancies).
            verbose (bool): Show progress bars.
            compensate_disp_phase (bool): To project extended-zone phonon modes
                onto ideal sites in `sc_by_tmat`, multiply each matched atom's mode by
                $\\exp(2\\pi i\\,\\mathbf{k}\\cdot\\delta\\mathbf{s})$.
                Here $\\delta\\mathbf{s}$ is the static displacement from the ideal site
                in supercell fractional coordinates.
                Applies only to the default algorithm (v2).

        Note:
            Prepare supercell data and load the supercell with ``primitive_matrix="P"``.
        """
        self.uc = unitcell.copy()
        self.sc = supercell.copy()
        self.tmat = transformation_matrix
        self.angle = angle
        self.sc_by_tmat = None
        self.perm_sc2gen = perm_sc2gen
        self.spatial_tolerance = spatial_tolerance
        self.verbose = verbose
        self.compensate_disp_phase = compensate_disp_phase
        self.prepare()

    def __repr__(self):
        return (
            f"Unfold(uc={self.uc.symbols}, sc={self.sc.symbols}, tmat={self.tmat}, "
            f"angle={self.angle}, spatial_tolerance={self.spatial_tolerance:.2e})"
        )

    def prepare(self):
        """Validate geometry and precompute lattice/BZ vectors.

        Called automatically on construction. Re-call if you modify ``tmat`` or ``angle``.

        Relations::

            sc_lattice = tmat @ uc_lattice
            uc_BZ      = tmat.T @ sc_BZ
        """
        self.sc_by_tmat = make_supercell(self.uc, self.tmat, wrap=False)
        if self.angle is not None:
            if not isinstance(self.angle, (int, float)):
                raise TypeError(f"angle={self.angle!r} must be a float in degrees")
            self.sc_by_tmat.rotate(self.angle, "z", rotate_cell=True)

        if self.perm_sc2gen is not None:
            if not isinstance(self.perm_sc2gen, numpy.ndarray):
                raise TypeError(f"perm_sc2gen={self.perm_sc2gen!r} must be a numpy.ndarray")
            if self.perm_sc2gen.shape != (len(self.sc_by_tmat),):
                raise ValueError(
                    f"perm_sc2gen should have shape ({len(self.sc_by_tmat)},) "
                    f"(one entry per atom of sc_by_tmat), got {self.perm_sc2gen.shape}"
                )
            _valid = self.perm_sc2gen >= 0
            if not numpy.all(self.perm_sc2gen[_valid] < len(self.sc)):
                raise ValueError("perm_sc2gen has out-of-range entries")
            if len(numpy.unique(self.perm_sc2gen[_valid])) != _valid.sum():
                raise ValueError("perm_sc2gen must be injective on its non-vacant (>= 0) entries")
        else:
            warnings.warn("it is strongly recommended to provide perm_sc2gen", stacklevel=2)
            _match = match_two_atoms(self.sc, self.sc_by_tmat, spatial_tolerance=self.spatial_tolerance)
            if _match["fail_reason"] is not None:
                raise ValueError(_match["fail_reason"])
            self.perm_sc2gen = _match["atoms_indices_a2b"]

        self._displacements_frac = None
        self.nucs_in_sc = len(self.sc_by_tmat) // len(self.uc)

        self.uc_la = numpy.array(self.uc.cell)
        self.uc_bz = numpy.array(self.uc.cell.reciprocal())
        self.sc_la = numpy.array(self.sc.cell)
        self.sc_bz = numpy.array(self.sc.cell.reciprocal())
        if not numpy.allclose(self.sc_la[:2, :2], (self.tmat @ self.uc_la)[:2, :2], atol=3e-2):
            raise ValueError("supercell lattice is inconsistent with tmat @ unitcell lattice in the xy plane")
        if not numpy.allclose(self.uc_bz[:2, :2], (self.tmat.T @ self.sc_bz)[:2, :2], atol=3e-2):
            raise ValueError("unitcell reciprocal lattice is inconsistent with tmat.T @ supercell reciprocal lattice")

    def set_kpts_in_unitcell(
        self,
        kpts: numpy.ndarray,
        format: str = "fractional",
    ):
        """Set the k-points to evaluate, given in the unit-cell BZ.

        Cartesian coordinates are without the 2π prefactor (i.e. in units of inverse Angstrom).

        Args:
            kpts (numpy.ndarray): K-points, shape ``(nkpts, 3)``.
            format (str): ``"fractional"`` (default) or ``"cartesian"``.
        """
        if format == "fractional":
            self.kpts_cart = numpy.matmul(kpts, self.uc_bz)
            self.kpts_uc_frac = kpts
            self.kpts_sc_frac = numpy.matmul(self.kpts_uc_frac, self.tmat.T)
        elif format == "cartesian":
            self.kpts_cart = kpts
            self.kpts_uc_frac = numpy.matmul(kpts, numpy.linalg.inv(self.uc_bz))
            self.kpts_sc_frac = numpy.matmul(kpts, numpy.linalg.inv(self.sc_bz))
        else:
            raise ValueError(f"format={format!r} not supported")
        assert numpy.allclose(self.kpts_uc_frac @ self.uc_bz, self.kpts_cart)
        assert numpy.allclose(self.kpts_sc_frac @ self.sc_bz, self.kpts_cart)

    def calculate_sc_phonon(
        self,
        dyn_sc: DynamicalMatrix | DynamicalMatrixNAC,
        factor: float | str = VASP_TO_EV,
        save_fpath: str | None = None,
        show_progress: bool = False,
    ):
        """Diagonalise the supercell dynamical matrix along the set k-path.

        This is the most expensive step.

        Args:
            dyn_sc: Dynamical matrix from ``phonopy.dynamical_matrix``. Phonopy builds
                it on ``phonopy.primitive``, so the Phonopy object must be loaded with
                ``primitive_matrix="P"`` to keep it on the same cell as ``supercell``
                (see [`Unfold`][unphold.unfold.Unfold]).
            factor (float or str): Energy unit conversion. Strings: ``"ev"``, ``"mev"``,
                ``"thz"``, ``"cm"``. Default: ``VASP_TO_EV``.
            save_fpath (str, optional): Path to save results as ``.npz``.
            show_progress (bool): If True, diagonalise k-points one by one with a
                progress bar. If False (default), diagonalise all k-points in a
                single Phonopy call (faster, but progress cannot be tracked since
                it is internal to Phonopy).

        Raises:
            ValueError: If ``factor`` is unsupported, or if ``dyn_sc.primitive`` does
                not match ``self.sc`` (e.g. when Phonopy was loaded without
                ``primitive_matrix="P"``).
        """
        if isinstance(factor, float):
            pass
        elif isinstance(factor, str):
            factor = factor.lower()
            if factor not in ("ev", "mev", "thz", "cm"):
                raise ValueError(f"factor={factor!r} not supported")
            factor = {"ev": VASP_TO_EV, "mev": VASP_TO_EV * 1e3, "thz": VASP_TO_THZ, "cm": VASP_TO_CM}[factor]
        else:
            raise ValueError(f"factor={factor!r} not supported")

        dyn_prim = dyn_sc.primitive
        if len(dyn_prim) != len(self.sc) or not numpy.allclose(dyn_prim.cell, self.sc_la, atol=1e-5):
            raise ValueError(
                "dyn_sc.primitive does not match supercell "
                f"(got {len(dyn_prim)} atoms vs {len(self.sc)}, or mismatched cell vectors). "
                'Load the Phonopy object with primitive_matrix="P" so that dyn_sc is built on the same cell as supercell.'
            )

        time_start = time.time()
        if show_progress:
            iterator = tqdm(self.kpts_sc_frac, desc="Diagonalizing")
            energies_list = []
            eigenvecs_list = []
            for kpt in iterator:
                bs_sc = BandStructure(
                    paths=[[kpt]],
                    dynamical_matrix=dyn_sc,
                    with_eigenvectors=True,
                    factor=factor,
                )
                energies_list.append(bs_sc.frequencies[0][0])
                eigenvecs_list.append(bs_sc.eigenvectors[0][0])
            self.bs_sc_energies = numpy.array(energies_list)
            self.bs_sc_eigenvecs = numpy.array(eigenvecs_list)
        else:
            bs_sc = BandStructure(
                paths=[self.kpts_sc_frac],
                dynamical_matrix=dyn_sc,
                with_eigenvectors=True,
                factor=factor,
            )
            self.bs_sc_energies = bs_sc.frequencies[0]
            self.bs_sc_eigenvecs = bs_sc.eigenvectors[0]
        time_end = time.time()
        if self.verbose:
            print(
                f"Band structure: {time_end - time_start:.2f}s for {len(self.kpts_sc_frac)} k-points "
                f"({(time_end - time_start) / len(self.kpts_sc_frac):.3f}s/k-point)."
            )
        if save_fpath is not None:
            if not save_fpath.endswith(".npz"):
                warnings.warn("save_fpath should end with .npz - appending.", stacklevel=2)
                save_fpath += ".npz"
            os.makedirs(os.path.dirname(save_fpath), exist_ok=True)
            numpy.savez(
                file=save_fpath,
                bs_sc_energies=self.bs_sc_energies,
                bs_sc_eigenvecs=self.bs_sc_eigenvecs,
                kpts_sc_frac=self.kpts_sc_frac,
                factor=factor,
            )

    def _calculate_weights_one_kpt_v1(self, kpt_idx: int) -> numpy.ndarray:
        """Spectral weights of every supercell band at one k-point (explicit-basis form).

        Mathematically identical to ``_calculate_weights_one_kpt_v2``, but it builds the
        projection basis as an explicit matrix instead of exploiting its structure. Kept as
        a reference implementation to cross-check ``v2`` against.

        It evaluates the same expression,

        $$w_{k,\\nu} = \\frac{1}{N_{uc}} \\sum_i
          \\big| \\langle \\phi^{uc}_{k,i} | \\Psi^{sc}_{k,\\nu} \\rangle \\big|^2$$

        by materialising the unit-cell Cartesian displacement basis
        $\\{\\phi^{uc}_{k,i}\\}$: ``uc_modes`` is the $3 N^{uc}_{atoms}$ identity, and
        ``numpy.tile`` replicates it over the $N_{uc}$ cells, giving a
        ``(3 * gen_natoms, 3 * uc_natoms)`` matrix whose column $i = (\\kappa, \\alpha)$ is
        1 on every copy of atom $\\kappa$ along $\\alpha$ and 0 elsewhere. The ``einsum``
        then contracts it with the supercell eigenvectors to form the overlaps.

        Because that basis matrix is a tiled identity, contracting against it *is* summing
        over the $N_{uc}$ copies of each atom, which is what ``v2`` does directly. So the
        matrix is almost entirely zeros, it is k-independent yet rebuilt at every k-point,
        and the ``.conj()`` is a no-op on a real basis. ``v2`` is preferred.

        Args:
            kpt_idx (int): Index into ``kpts_uc_frac``.

        Returns:
            numpy.ndarray: Weights, shape ``(sc_nbands,)``.
        """
        uc_natoms = len(self.uc)
        sc_natoms = len(self.sc)
        gen_natoms = len(self.sc_by_tmat)

        uc_modes = numpy.diag(numpy.ones(3 * uc_natoms)).reshape(uc_natoms, 3, 3 * uc_natoms)
        uc2gen_modes = numpy.tile(uc_modes, (self.nucs_in_sc, 1, 1)).reshape(3 * gen_natoms, 3 * uc_natoms)

        sc_modes = self.bs_sc_eigenvecs[kpt_idx]
        nbands = sc_modes.shape[-1]
        sc_modes = sc_modes.reshape(sc_natoms, 3, nbands)

        # Gather sc atoms into generated-supercell order, zero-padding vacant sites
        # (where perm_sc2gen == -1) so they contribute nothing to the projection.
        sc2gen_modes = numpy.zeros((gen_natoms, 3, nbands), dtype=sc_modes.dtype)
        valid = self.perm_sc2gen >= 0
        sc2gen_modes[valid] = sc_modes[self.perm_sc2gen[valid]]
        sc2gen_modes = sc2gen_modes.reshape(3 * gen_natoms, nbands)

        weights = numpy.einsum("in,ib->nb", uc2gen_modes.conj(), sc2gen_modes)
        weights = (numpy.abs(weights) ** 2).sum(axis=0)

        return weights / self.nucs_in_sc

    def _calculate_weights_one_kpt_v2(self, kpt_idx: int) -> numpy.ndarray:
        """Spectral weights of every supercell band at one k-point.

        With the default phase convention, this evaluates

        $$w_{k,\\nu} = \\frac{1}{N_{uc}} \\sum_{\\kappa\\alpha}
          \\Big| \\sum_p e^{sc}_{(p\\kappa)\\alpha,\\nu}(k) \\Big|^2$$

        The unit-cell Cartesian displacement basis vector for (atom $\\kappa$, direction
        $\\alpha$) is 1 on every copy of $\\kappa$ and 0 elsewhere, so the overlap with a
        supercell eigenvector is just the sum over the $N_{uc}$ copies. No extra Bloch phase
        appears: the supercell eigenvector is evaluated at the extended-zone point
        $q' = k$, and phonopy's atomic gauge already carries the phase.

        Args:
            kpt_idx (int): Index into ``kpts_uc_frac``.

        Returns:
            numpy.ndarray: Weights, shape ``(sc_nbands,)``.
        """
        uc_natoms = len(self.uc)
        gen_natoms = len(self.sc_by_tmat)

        sc_modes = self.bs_sc_eigenvecs[kpt_idx]
        nbands = sc_modes.shape[-1]
        sc_modes = sc_modes.reshape(len(self.sc), 3, nbands)

        # Gather sc atoms into generated-supercell order, zero-padding vacant sites
        # (where perm_sc2gen == -1) so they contribute nothing to the projection.
        sc2gen_modes = numpy.zeros((gen_natoms, 3, nbands), dtype=sc_modes.dtype)
        valid = self.perm_sc2gen >= 0
        sc2gen_modes[valid] = sc_modes[self.perm_sc2gen[valid]]

        if self.compensate_disp_phase:
            """
            Since phonon modes are evaluated in the extended BZ, atomic displacements
            from ideal sites introduce a BZ-zone-dependent phase (i.e. k & k+G).
            With compensate_disp_phase=True, we equivalently project on the ideal-site
            basis; with compensate_disp_phase=False, we project on the displaced-site
            basis.
            """
            if self._displacements_frac is None:
                delta = self.sc.positions[self.perm_sc2gen[valid]] - self.sc_by_tmat.positions[valid]
                # Remove the common translation before wrapping periodic components.
                ds = (delta - delta[:1]) @ self.sc_bz.T
                ds[:, self.sc.pbc] = fractional_part_around_zero(ds[:, self.sc.pbc])
                self._displacements_frac = numpy.zeros((gen_natoms, 3))
                self._displacements_frac[valid] = ds
            phase = numpy.exp(2j * numpy.pi * (self._displacements_frac @ self.kpts_sc_frac[kpt_idx]))
            sc2gen_modes = sc2gen_modes * phase[:, None, None]

        # sc_by_tmat is built cell-major (by default param), so the copies of each unit-cell atom
        # are the leading axis and the overlap is a plain sum over it.
        overlap = sc2gen_modes.reshape(self.nucs_in_sc, uc_natoms, 3, nbands).sum(axis=0)
        return (numpy.abs(overlap) ** 2).sum(axis=(0, 1)) / self.nucs_in_sc

    _calculate_weights_one_kpt = _calculate_weights_one_kpt_v2

    def calculate_weights(self, algo_version: int = 2):
        """Calculate spectral weights for all k-points.

        Please use v2, because v1 is not efficient enough. Only v2 applies `compensate_disp_phase`.
        Results are stored in ``self.weights``, shape ``(nkpts, sc_nbands)``.
        """
        weights = []
        iterator = (
            tqdm(range(len(self.kpts_uc_frac)), desc="Projecting") if self.verbose else range(len(self.kpts_uc_frac))
        )
        for kpt_idx in iterator:
            if algo_version == 1:
                weights.append(self._calculate_weights_one_kpt_v1(kpt_idx))
            elif algo_version == 2:
                weights.append(self._calculate_weights_one_kpt_v2(kpt_idx))
            else:
                raise ValueError(f"algo_version={algo_version} not supported")
        self.weights = numpy.array(weights)

    def _calculate_spectral_function_on_grid_one_kpt(
        self,
        kpt_idx: int,
        grid: numpy.ndarray,
        sigma: float,
        metric: numpy.ndarray | None = None,
    ) -> numpy.ndarray | tuple[numpy.ndarray, numpy.ndarray]:
        weights = self.weights[kpt_idx]
        sc_energies = self.bs_sc_energies[kpt_idx]
        sc_energies_expanded = band_expansion(energies=sc_energies, grid=grid, sigma=sigma)
        spectral = numpy.einsum("j,jk->k", weights, sc_energies_expanded)
        if metric is None:
            return spectral
        return spectral, numpy.einsum("j,jk->k", weights * metric[kpt_idx], sc_energies_expanded)

    def calculate_spectral_function_on_grid(
        self,
        grid: numpy.ndarray | None = None,
        sigma: float | None = None,
        metric: numpy.ndarray | None = None,
    ) -> tuple[numpy.ndarray | tuple[numpy.ndarray, numpy.ndarray], numpy.ndarray, float]:
        """Project weighted supercell bands onto an energy grid to obtain the spectral function.

        If ``grid`` and ``sigma`` are None, sensible defaults are chosen automatically
        from the range of ``bs_sc_energies``.

        Args:
            grid (numpy.ndarray, optional): 1D energy grid.
            sigma (float, optional): Gaussian broadening width (same units as energies).
            metric (numpy.ndarray, optional): Per-mode metric arr for weighting the contributions, (nkpts, sc_nbands),
                to multiply with the weights.

        Returns:
            tuple: ``(A, grid, sigma)``, or ``((A, A_f), grid, sigma)`` if ``metric`` is given.
                ``A`` and ``A_f`` have shape ``(nkpts, ngrid)``. Nothing is stored on ``self``.
        """
        if metric is not None and numpy.shape(metric) != self.weights.shape:
            raise ValueError(f"metric shape {numpy.shape(metric)} != weights shape {self.weights.shape}")
        if grid is None and sigma is None:
            _div = (self.bs_sc_energies.max() - self.bs_sc_energies.min()) / 2000
            _overshoot = self.bs_sc_energies.max() * 0.05
            grid = numpy.arange(
                self.bs_sc_energies.min() - _overshoot,
                self.bs_sc_energies.max() + _overshoot,
                _div,
            )
            sigma = 5 * _div
        else:
            assert isinstance(grid, numpy.ndarray) and grid.ndim == 1
            assert isinstance(sigma, float) and sigma > 0

        iterator = (
            tqdm(range(len(self.kpts_uc_frac)), desc="Building Grids")
            if self.verbose
            else range(len(self.kpts_uc_frac))
        )
        spectral_function_on_grid = []
        for kpt_idx in iterator:
            spectral_function_on_grid.append(
                self._calculate_spectral_function_on_grid_one_kpt(kpt_idx, grid, sigma, metric)
            )
        if metric is None:  # then spectral_function_on_grid is a list of 1D arr
            return numpy.stack(spectral_function_on_grid, axis=0), grid, sigma
        # or we shall unpack the list of (A, A_f) pairs
        spectral, spectral_metric = numpy.stack(spectral_function_on_grid, axis=1)
        return (spectral, spectral_metric), grid, sigma

    def load_sc_phonon(self, save_fpath: str) -> float:
        """Load a previously saved supercell phonon band structure.

        Note:
            This function is no longer used in the current workflow, only for backward compatibility.

        Args:
            save_fpath (str): Path to the ``.npz`` file written by :meth:`calculate_sc_phonon`.

        Returns:
            float: The energy conversion factor used when the file was saved.
        """
        if not os.path.exists(save_fpath):
            raise FileNotFoundError(f"File {save_fpath} does not exist.")
        data = numpy.load(save_fpath, allow_pickle=True)
        assert data["bs_sc_energies"].shape[0] == self.kpts_sc_frac.shape[0]
        assert data["bs_sc_energies"].shape[1] == len(self.sc) * 3
        assert data["bs_sc_eigenvecs"].shape[1] == len(self.sc) * 3
        self.bs_sc_energies = data["bs_sc_energies"]
        self.bs_sc_eigenvecs = data["bs_sc_eigenvecs"]
        assert numpy.allclose(self.kpts_sc_frac, data["kpts_sc_frac"])
        return float(data["factor"])

    def save(self, fpath: str):
        """Serialise the Unfold state to disk.

        Args:
            fpath (str): Output path.
        """
        payload = {
            "format_version": _SAVE_FORMAT_VERSION,
            "unitcell": self.uc,
            "supercell": self.sc,
            "transformation_matrix": self.tmat,
            "angle": self.angle,
            "spatial_tolerance": self.spatial_tolerance,
            "perm_sc2gen": self.perm_sc2gen,
            "verbose": self.verbose,
            "compensate_disp_phase": self.compensate_disp_phase,
            "kpts_uc_frac": getattr(self, "kpts_uc_frac", None),
            "bs_sc_energies": getattr(self, "bs_sc_energies", None),
            "bs_sc_eigenvecs": getattr(self, "bs_sc_eigenvecs", None),
            "weights": getattr(self, "weights", None),
        }
        with open(fpath, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, fpath: str) -> "Unfold":
        """Load a serialised Unfold object.

        Args:
            fpath (str): Path written by :meth:`save`.

        Returns:
            Unfold: Deserialised object.

        Raises:
            ValueError: If the file is not an unPHold save file or its format version is not supported.
        """
        with open(fpath, "rb") as f:
            payload = pickle.load(f)
        if not isinstance(payload, dict) or payload.get("format_version") != _SAVE_FORMAT_VERSION:
            raise ValueError(f"{fpath} is not a supported unPHold save file")
        obj = cls(
            unitcell=payload["unitcell"],
            supercell=payload["supercell"],
            transformation_matrix=payload["transformation_matrix"],
            angle=payload["angle"],
            spatial_tolerance=payload["spatial_tolerance"],
            perm_sc2gen=payload["perm_sc2gen"],
            verbose=payload["verbose"],
            compensate_disp_phase=payload.get(
                "compensate_disp_phase", payload.get("compensate_relaxation_phase", False)
            ),
        )
        # kpts_sc_frac/kpts_cart are not stored - re-derived from kpts_uc_frac and tmat
        if payload["kpts_uc_frac"] is not None:
            obj.set_kpts_in_unitcell(payload["kpts_uc_frac"], format="fractional")
        if payload["bs_sc_energies"] is not None:
            obj.bs_sc_energies = payload["bs_sc_energies"]
        if payload["bs_sc_eigenvecs"] is not None:
            obj.bs_sc_eigenvecs = payload["bs_sc_eigenvecs"]
        if payload["weights"] is not None:
            obj.weights = payload["weights"]
        return obj
