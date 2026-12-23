# Graphene phonon mode characterization

Different phonon mode branches have different physical character, which we quantify with metrics computed from the phonon eigenvectors.
In this section, we compute the three mode character metrics (see [Metrics for mode characterization](../theory/metrics.md)) on monolayer graphene and twisted bilayer graphene, and plot the band structure colored by each metric.

<figure markdown>
  ![Graphene bands with branch names](../assets/graphene_bands_labeled.png){ width=350 }
  <figcaption>Monolayer graphene phonon bands with branch names.</figcaption>
</figure>

The full scripts are available at [`examples/metrics_graphene.py`](https://github.com/sabia-group/unPHold/blob/main/examples/metrics_graphene.py) for graphene and [`examples/metrics_tbg.py`](https://github.com/sabia-group/unPHold/blob/main/examples/metrics_tbg.py) for twisted bilayer graphene (TBG).
We obtain the graphene forces from the model [MACE-OMAT-0](https://github.com/ACEsuit/mace-foundations); data is available at [`tests/data/graphene`](https://github.com/sabia-group/unPHold/blob/main/tests/data/graphene).
The TBG system is the 76-atom moiré cell (twist angle 13.17&deg;) of the [TBG tutorial](twisted_bilayer.md), with forces from a TBG-specialized MACE model; data is available at [`tests/data/tbg/m_2_r_1_sc_4_mace`](https://github.com/sabia-group/unPHold/blob/main/tests/data/tbg/m_2_r_1_sc_4_mace).
The following code snippets come from the full scripts.


---

## Preparing inputs

The metrics need phonon eigenvectors, so we must run the band structure with `with_eigenvectors=True`:

```python
ph.run_band_structure(kpts, path_connections=connections, with_eigenvectors=True)
bs = ph.band_structure
```

We use the k-path $\Gamma$-$M$-$K$-$\Gamma$ in the hexagonal Brillouin zone (BZ).
All metric functions accept eigenvectors of shape `(nqpoints, natoms*3, nbands)` and return an array of shape `(nqpoints, nbands)` with values between 0 and 1 for each mode.
The `*_from_phonopy` convenience wrappers loop over the k-path segments of a `Phonopy` object and return one such array per segment:

```python
apr = compute_APR_from_phonopy(ph)
lgt = compute_L_from_phonopy(ph)
v = compute_V_from_phonopy(ph)
```

In the figures below, each band appears as a line colored by the metric value of that mode, using a single-color colormap from light red (0) to dark red (1).

Apart from simply calculating the metrics, we can also characterize the unfolded phonon bands using the weighted spectral functions (see [definition](../theory/metrics.md#weighted-spectral-function)):

```python
(spectral, spectral_metric), grid, _ = unfold.calculate_spectral_function_on_grid(metric=metric)
```
where `metric` can be any quantity with one value per supercell phonon mode.
Here for TBG, we unfold the phonon bands onto the bottom layer.

## Acoustic participation ratio

[`compute_APR`][unphold.metrics.compute_APR] quantifies how in-phase the atomic displacements of a mode are.
For both graphene and TBG, the three branches that emerge close to zero frequency at \(\Gamma\) carry larger APR values than the other branches.
In TBG, the ZA branches appear fainter than LA and TA, since their unfolding weight (which sets the opacity) is half that of the other two.

<figure markdown>
  ![Graphene bands colored by APR](../assets/graphene_metrics_apr.png){ width=320 }
  ![TBG unfolded spectrum colored by APR](../assets/tbg_metrics_apr.png){ width=320 }
  <figcaption>
    <strong>Acoustic participation ratio (APR).</strong> <strong>Left:</strong> graphene phonon bands colored by APR.
    <strong>Right:</strong> unfolded TBG spectral function, colored by APR, opacity set by unfolding weight.
  </figcaption>
</figure>

## Longitudinality

[`compute_L`][unphold.metrics.compute_L] measures the alignment of the displacements with the propagation direction.
At \(\Gamma\) itself the propagation direction is undefined, and L is evaluated as 0.
The LA branches in both graphene and TBG are marked in dark red. L does not distinguish LO from TO, due to a limitation of the metric (see [theory](../theory/metrics.md)).

<figure markdown>
  ![Graphene bands colored by L](../assets/graphene_metrics_L.png){ width=320 }
  ![TBG unfolded spectrum colored by L](../assets/tbg_metrics_L.png){ width=320 }
  <figcaption>
    <strong>Longitudinality (L).</strong> <strong>Left:</strong> graphene phonon bands colored by L.
    <strong>Right:</strong> unfolded TBG spectral function, colored by APR, opacity set by unfolding weight.
  </figcaption>
</figure>

## Verticality

[`compute_V`][unphold.metrics.compute_V] measures the out-of-plane (here, z) share of the displacements.
In both graphene and TBG, the ZA and ZO branches have V close to 1, while all the other branches are close to 0.

<figure markdown>
  ![Graphene bands colored by verticality](../assets/graphene_metrics_Vp2.png){ width=320 }
  ![TBG unfolded spectrum colored by verticality](../assets/tbg_metrics_Vp2.png){ width=320 }
  <figcaption>
    <strong>Verticality (V).</strong> <strong>Left:</strong> graphene phonon bands colored by V.
    <strong>Right:</strong> unfolded TBG spectral function, colored by APR, opacity set by unfolding weight.
  </figcaption>
</figure>
