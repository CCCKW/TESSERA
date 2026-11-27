# Input data

TESSERA starts from one contact file per cell plus a chromosome-size file.

## Contact files

- One tab-separated file per cell, plain (`.pairs`) or gzip-compressed (`.pairs.gz`).
- Columns 2–5 are read as `chrom1`, `pos1`, `chrom2`, `pos2`; column 1 (for example a read ID) and any columns after the
  fifth are ignored. Each line counts as one contact.
- Lines starting with `#` are skipped, and the first remaining line is read as a header line.
- Intrachromosomal contacts closer than 2.5 kb (other than zero distance) are removed during preprocessing.

Example (first lines of a cell from the Lee et al. snm3C-seq dataset):

```text
2_G10_AD001	chr10	100009388	chr10	100008957
2_G10_AD001	chr10	100056673	chr10	100056279
2_G10_AD001	chr10	100077961	chr10	100110905
```

`HData(data_dir=...)` accepts either

- a **folder**, in which all files ending in `.pairs` or `.pairs.gz` are used, or
- a **text file** (`.txt` or `.txt.gz`) with one contact-file path per line.

## Cell order

Cells are indexed in the order in which the files are read: the order returned by `os.listdir` for a folder, or the
order of the lines for a text file. Per-cell metadata, such as cell-type labels added to `hdata.obs`, must follow the
same order. A text file of paths makes this order explicit and is the safest choice:

```python
import os

data_dir = "/path/to/pairs"
files = sorted(f for f in os.listdir(data_dir) if f.endswith((".pairs", ".pairs.gz")))
with open("cells.txt", "w") as fh:
    for f in files:
        fh.write(os.path.join(data_dir, f) + "\n")
```

## Chromosome sizes

A two-column, tab-separated file (`chrom`, `length`) for the reference genome, such as the UCSC `hg19.chrom.sizes`.
Only the chromosomes listed in `chrom_list` are used.

```text
chr1	249250621
chr2	243199373
```

## Paired modalities (optional)

Embeddings of other modalities measured in the same cells (RNA, DNA methylation, ATAC) can be added as extra views with
{func}`tessera.pp.add_omics_view`, either as precomputed arrays (cells × features, same cell order) or from an
`AnnData` object.
