# Metrics for mode characterization

Beyond the unfolding weight, unPHold provides three scalar metrics that characterize the eigenvector of each phonon mode.
They can be computed directly from the phonon eigenvectors, or equally from the unfolded modes.
A hands-on tutorial that computes and plots all three metrics on monolayer graphene and twisted bilayer graphene is available at [Graphene phonon mode characterization](../tutorials/metrics.md).

As a reminder of notation: \(e^\kappa_{\mathbf{q},n}\) is the norm\(=1\) eigenvector component of phonon mode \(n\) at wavevector \(\mathbf{q}\) on atom \(\kappa\), and \(N\) is the number of atoms.

## Acoustic participation ratio (APR)

The acoustic participation ratio[^kamencek] measures how in-phase the atomic displacements are, distinguishing acoustic-like from optic-like modes:

\[
\mathrm{APR}_{\mathbf{q},n} =
\frac{2}{N(N+1)}
\frac{
\left| \sum_{\kappa \leq \kappa'} A_{\kappa\kappa'} \right|^2
}{
\sum_{\kappa \leq \kappa'} \left| A_{\kappa\kappa'} \right|^2
},
\qquad
A_{\kappa\kappa'} = \dfrac{(e^\kappa_{\mathbf{q},n})^\dagger e^{\kappa'}_{\mathbf{q},n}}{\sqrt{m_\kappa m_{\kappa'}}}
\]

where \(m_\kappa\) are the atomic masses and the sum runs over unique atom pairs.
\(\mathrm{APR}=1\) indicates an acoustic-like mode (atoms moving in phase); \(\mathrm{APR}\to 0\) indicates an optic-like mode.
Computed by [`unphold.metrics.compute_APR()`][unphold.metrics.compute_APR].

## Longitudinality (L)

Longitudinality[^legenstein] measures how much a mode's displacement aligns with its propagation direction
\(\hat{\mathbf{q}}\):

\[
L_{\mathbf{q},n} =
\frac{1}{N} \left| \sum_{\kappa=1}^{N}
\frac{\hat{\mathbf{q}} \cdot e^\kappa_{\mathbf{q},n}}{|e^\kappa_{\mathbf{q},n}|} \right|
\]

Each atom contributes only its displacement direction, normalised per atom, so displacement amplitudes do not enter.
\(L=1\) marks a purely longitudinal in-phase mode and \(L=0\) a purely transverse one.
The projections are averaged with their sign, so an antiphase longitudinal mode also gives \(L=0\).
Computed by [`unphold.metrics.compute_L()`][unphold.metrics.compute_L].

## Verticality (V)

Verticality measures how much of a mode's motion is out of the xy-plane, along \(\hat{\mathbf{z}}\).
The preferred definition is the \(p=2\) form,

\[
V^{p=2}_{\mathbf{q},n} =
\sum_\kappa |\hat{\mathbf{z}} \cdot e^\kappa_{\mathbf{q},n}|^2,
\]

with \(V=1\) purely out-of-plane, \(V=0\) purely in-plane, and \(V=0.5\) as the threshold (for example a single atom vibrating 45 degrees from the z-axis).
The complement \((1-V)\) measures how in-plane the mode is.
Computed by [`unphold.metrics.compute_V()`][unphold.metrics.compute_V].

[^kamencek]: T. Kamencek, *Understanding Phonon-Related Properties in Metal-Organic Frameworks for Controlling Their Mechanical and Thermal Characteristics*, PhD thesis, Technische Universität Graz (2022).
[^legenstein]: L. Legenstein, L. Reicht, T. Kamencek, and E. Zojer, *Anisotropic Phonon Bands in H-Bonded Molecular Crystals: The Instructive Case of α-Quinacridone*, ACS Mater. Au **3**, 371 (2023).

## Weighted spectral function

To visualize the phonon mode character \(f_{\mathbf{q},n}\) with the unfolded spectral function (see [definition](../theory/unfolding.md#visualizing-by-spectral-function)), we define the weighted spectral function:

\[
A_f(\mathbf{q}, \omega) = \sum_n f_{\mathbf{q},n} w_{\mathbf{q},n}\, g_\sigma(\omega - \omega_{\mathbf{q}n}).
\]

The \(f_{\mathbf{q},n}\) can be any per-mode quantity, e.g. metrics like APR, L, or V, or any other user-defined quantity.
With \(f_{\mathbf{q},n}=1\), \(A_f(\mathbf{q}, \omega)\) reduces to the original spectral function \(A(\mathbf{q}, \omega)\).
