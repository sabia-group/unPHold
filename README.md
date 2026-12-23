# unPHold

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17714099.svg)](https://doi.org/10.5281/zenodo.17714099)
[![Documentation Status](https://readthedocs.org/projects/unphold/badge/?version=latest)](https://unphold.readthedocs.io/en/latest/?badge=latest)
[![CI](https://github.com/sabia-group/unPHold/actions/workflows/tests_main.yml/badge.svg)](https://github.com/sabia-group/unPHold/actions/workflows/tests_main.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/sabia-group/unPHold/blob/main/LICENSE)

**unPHold** is a Python package for phonon unfolding and mode characterization in complex supercells.

**Documentation**: [unphold.readthedocs.io](https://unphold.readthedocs.io/en/latest/)

## Features

- Handles 3D and 2D systems, moiré superlattices, layered materials, defective structures, and relaxed or deregistered structures.
- Per-mode unfolding weights and unfolded band structure visualization.
- Mode-character metrics: acoustic participation ratio (APR), longitudinality (L), and out-of-plane verticality (V).
- Visualization of metric-weighted spectral functions and real-space phonon displacements.
- Built on [phonopy](https://phonopy.github.io/phonopy/): unPHold reuses phonopy's force constants and structural data, so it works with any force-constant source, including density-functional theory (DFT) codes and machine-learning interatomic potentials (MLIPs).

## Installation

Install from GitHub:

```bash
pip install git+https://github.com/sabia-group/unPHold.git
```

See the [installation guide](https://unphold.readthedocs.io/en/latest/installation/) for details.

## Quickstart

```python
from unphold import Unfold

unfold = Unfold(
    unitcell=uc_atoms,           # primitive cell (ase.Atoms)
    supercell=sc_atoms,          # supercell (ase.Atoms)
    transformation_matrix=tmat,  # supercell transformation matrix
)
unfold.set_kpts_in_unitcell(kpts, format="fractional")
unfold.calculate_sc_phonon(dyn_sc=ph_sc.dynamical_matrix)
unfold.calculate_weights()
spectral, grid, _ = unfold.calculate_spectral_function_on_grid(grid=freq_grid, sigma=0.1)
```

Example scripts are available at [`examples/`](https://github.com/sabia-group/unPHold/tree/main/examples), including bulk Si, twisted bilayer graphene, and graphene monolayer with a vacancy. Step-by-step walkthroughs are in the [tutorials](https://unphold.readthedocs.io/en/latest/tutorials/si/).

## Contributing

Contributions, bug reports, and questions are welcome. See [docs/contributing.md](https://github.com/sabia-group/unPHold/blob/main/docs/contributing.md) for guidelines on reporting issues, setting up a development environment, and submitting pull requests.

## Citation

If you use unPHold in your research, please cite this Zenodo record: [10.5281/zenodo.17714099](https://doi.org/10.5281/zenodo.17714099).

## Contact

zekun.lou@mpsd.mpg.de

mr2102@cam.ac.uk

## License

unPHold is distributed under the [MIT license](https://github.com/sabia-group/unPHold/blob/main/LICENSE).
