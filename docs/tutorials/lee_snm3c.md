# Metacells from snm3C-seq of human prefrontal cortex

This tutorial builds TESSERA metacells from the snm3C-seq data of adult human prefrontal cortex of Lee et al.
(*Nature Methods*, 2019), evaluates them against the published cell-type labels and pools their contacts into
metacell contact maps. The settings are those used in the TESSERA benchmark for this dataset.

## Data

Download the processed contact files and the chromosome-size file:

- Contact files (4,236 cells, hg19): **`<DATA_LINK>`**
- Chromosome sizes: `hg19.chrom.sizes` from UCSC

There is one `.pairs.gz` file per cell. The file name holds the cell-type label after the first underscore,
for example `SRR9010627_L4.pairs.gz` is a layer 4 excitatory neuron. The file format is described in
{doc}`../input_data`.

```python
import os
import numpy as np
import pandas as pd
import tessera

data_dir = "data/lee2019/pairs"                 # folder with the .pairs.gz files
output_dir = "output/lee2019"                   # intermediate and result files are written here
genome_reference_path = "data/hg19.chrom.sizes"
chrom_list = [f"chr{i}" for i in range(1, 23)]
resolutions = [50000, 500000, 1000000]
```

## 1. Create the HData object

{class}`tessera.HData` holds the input paths, the per-view embeddings, the fitted model and the metacell results.
One Hi-C view is registered for each resolution (`hic_50000`, `hic_500000`, `hic_1000000`).

```python
hdata = tessera.HData(
    data_dir=data_dir,
    output_dir=output_dir,
    genome_reference_path=genome_reference_path,
    chrom_list=chrom_list,
    resolutions=resolutions,
)
```

## 2. Preprocess the contacts

{func}`tessera.pp.process_and_load` counts the contacts of each cell, bins them into per-chromosome matrices at each
resolution, computes a cell embedding per resolution (PCA keeping 75% of the variance, plus a UMAP for display) and
loads everything into `hdata`. Results are cached in `output_dir`; with `force_process=False` the cached files are
loaded without recomputation.

```python
tessera.pp.process_and_load(hdata, force_process=True, cpu_num=10, gpu_num=8)
hdata.list_views()
```

After this step `hdata.obs["depth"]` holds the number of contacts per cell, and `hdata.views_pca`,
`hdata.views_umap` and `hdata.views_mat` hold the embeddings and contact matrices of each view.

## 3. Add cell-type labels

Labels are only used for evaluation and plotting; TESSERA does not use them to build metacells. They must follow the
order in which the files were read (see {doc}`../input_data`), which for a folder is the order of `os.listdir`:

```python
files = [f for f in os.listdir(data_dir) if f.endswith((".pairs.gz", ".pairs"))]
hdata.obs["label"] = [f.split(".pairs")[0].split("_")[1] for f in files]
hdata.obs["label"].value_counts()
```

## 4. Choose the number of metacells

{func}`tessera.tl.recommend_metacell_num` clusters the cells with Leiden on the 1-Mb embedding and, for each cluster,
proposes between total depth / `target_depth_max` and total depth / `target_depth_min` metacells (defaults: 20 and
40 million contacts per metacell). The cluster proposals are summed into a recommended range.

```python
min_k, max_k = tessera.tl.recommend_metacell_num(hdata, ref_view=1000000)
print(min_k, max_k)
```

Here we use *K* = 50, the setting shown in the TESSERA paper for this dataset.

## 5. Fit the model

The model is set up with {func}`tessera.tl.init_model`; the keyword arguments are passed to the model. The values
below are those of the benchmark.

```python
tessera.tl.init_model(
    hdata,
    n_metacells=50,
    lambda_balance=0.01,       # weight of the size-balance term
    lambda_consistency=0.01,   # weight of the cross-view consistency term
    lambda_ortho=0.001,        # weight of the orthogonality term
    adaptive_weight=True,      # learn the weight of each view
    weight_method="consensus",
    max_iter=100,
    min_size_threshold=0.002,  # metacells below this size fraction are respawned
    respawn_interval=100,
    split_metric="pca",
)
```

Kernels are computed for each Hi-C view, the archetypes are initialized from micro-clusters, and the model is fitted:

```python
tessera.tl.compute_kernels(hdata)                       # Hi-C views only; use_views="all" adds paired modalities
tessera.tl.initialize_waypoints(hdata, data_type="pca", seed=32, n_micro_clusters=300)
tessera.tl.fit(hdata, n_threads=5)
```

{func}`tessera.tl.fit` writes the metacell of each cell to `hdata.obs["metacell"]` (numbered from 1) and per-metacell
statistics (total depth, number of cells, mean depth and, when labels exist, the dominant label) to `hdata.metacells`.

```python
hdata.metacells.head()
```

## 6. Evaluate the metacells

{func}`tessera.tl.evaluate` compares the metacells with the cell-type labels and prints the mean purity, accuracy
(fraction of cells whose label equals the dominant label of their metacell), the size-weighted global score and the
compactness and separation of the metacells in the embedding.

```python
purity_df, metrics = tessera.tl.evaluate(hdata, hdata.obs["label"])
```

In our run with these settings, *K* = 50 gave a mean purity of 0.935, an accuracy of 0.948 and a global score of
0.836. Small differences between runs and hardware are expected.

## 7. Visualize

```python
tessera.pl.plot_metacells2(hdata, resolution=1000000, label_col="label")   # metacells on the 1-Mb UMAP
tessera.pl.plot_metacell_sizes(hdata)
tessera.pl.plot_depth_distribution(hdata)
```

## 8. Metacell contact maps

### From the preprocessed matrices

{func}`tessera.tl.aggregate_metacell_mat` sums the per-cell matrices of each view into metacell matrices, stored in
`hdata.metacell_data["mat"]`. Regions can then be plotted, for example all metacells whose dominant label is
inhibitory (*Pvalb*):

```python
tessera.tl.aggregate_metacell_mat(hdata)

tessera.pl.plot_metacell_region(
    hdata, "chr2", 170_000_000, 174_000_000, 50000,
    celltype="Pvalb", cell_type_col="dominant_label",
    base_on="mat", balance=False, ncols=4,
)
```

### Cooler files

{func}`tessera.tl.aggregate_metacell_pairs` concatenates the contact files of the member cells into one pairs file per
metacell and converts them to `.cool` and multiresolution `.mcool` files with cooler, which can be used by cooler,
cooltools, HiGlass and other Hi-C tools. {func}`tessera.tl.balance_metacells` then balances each `.mcool` at a given
resolution by iterative correction.

```python
tessera.tl.aggregate_metacell_pairs(
    hdata, n_jobs=10,
    convert_to_cool=True, convert_to_mcool=True,
    resolution=10000, mcool_resolutions=[50000, 100000, 500000, 1000000],
)
tessera.tl.balance_metacells(hdata, resolution=50000, n_jobs=10)

tessera.pl.plot_metacell_region(
    hdata, "chr2", 170_000_000, 174_000_000, 50000,
    celltype="Pvalb", cell_type_col="dominant_label",
    base_on="pair", balance=True,
)
```

The files are written to `output_dir/merge/` and their paths are kept in `hdata.metacell_data["mcool"]`.

## 9. Save and reload

```python
hdata.write_h5ad(os.path.join(output_dir, "lee2019_tessera_K50.h5ad"))
hdata = tessera.HData.read_h5ad(os.path.join(output_dir, "lee2019_tessera_K50.h5ad"))
```

The `.h5ad` file stores the views, `obs`, the metacell tables and the fitted model.
