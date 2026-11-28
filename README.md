# TESSERA

**TESSERA** (Tessellating Ensembles of Sparse Single-cell contacts to Enable Recovery of chromatin Architecture) builds
metacells from single-cell Hi-C data. It computes cell similarities from contact maps at several resolutions
(50 kb, 500 kb and 1 Mb by default) and, optionally, from paired modalities, fits metacells jointly across these views
by kernel archetypal analysis, and pools the contacts of each metacell into contact maps for structural analysis.

Documentation: https://tessera-sc3dg.readthedocs.io

## Installation

```bash
conda create -n tessera python=3.9
conda activate tessera
pip install torch            # choose the build matching your CUDA version
git clone https://github.com/CCCKW/TESSERA.git
cd TESSERA
pip install .
```

## Quick start

```python
import tessera

hdata = tessera.HData(
    data_dir="pairs/",                        # one .pairs(.gz) file per cell
    output_dir="output/",
    genome_reference_path="hg19.chrom.sizes",
    chrom_list=[f"chr{i}" for i in range(1, 23)],
    resolutions=[50000, 500000, 1000000],
)
tessera.pp.process_and_load(hdata, cpu_num=10)

tessera.tl.init_model(hdata, n_metacells=50, lambda_balance=0.01, lambda_consistency=0.01, lambda_ortho=0.001)
tessera.tl.compute_kernels(hdata)
tessera.tl.initialize_waypoints(hdata, seed=32, n_micro_clusters=300)
tessera.tl.fit(hdata)

hdata.obs["metacell"]                         # metacell of each cell
tessera.tl.aggregate_metacell_mat(hdata)      # metacell contact matrices
```

See the [tutorial](https://tessera-sc3dg.readthedocs.io/en/latest/tutorials/lee_snm3c.html) for a complete example.

## Repository layout

| Path | Content |
|---|---|
| `tessera/core` | `HData` container and constructors |
| `tessera/pp` | Preprocessing of contact files into per-resolution views (adapted from Higashi) |
| `tessera/tl` | Model fitting, evaluation and metacell aggregation |
| `tessera/pl` | Plotting |
| `tessera/utils` | Model, aggregation, balancing and evaluation code |
| `docs/` | Sphinx documentation (Read the Docs) |

## License

MIT License (see `LICENSE`). Code in `tessera/pp` is adapted from [Higashi](https://github.com/ma-compbio/Higashi)
(MIT License); see `THIRD_PARTY_NOTICES.md`.

## Citation

Citation will be added on publication.
