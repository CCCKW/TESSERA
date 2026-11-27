# TESSERA

**TESSERA** (Tessellating Ensembles of Sparse Single-cell contacts to Enable Recovery of chromatin Architecture) builds
metacells from single-cell Hi-C (scHi-C) data. Cells with similar chromatin contacts are grouped, and their contacts are
pooled into metacell contact maps that are dense enough for structural analysis (compartments, domains, loops) while
retaining differences between cell states.

TESSERA

- computes cell similarities separately from contact maps at several genomic resolutions (by default 50 kb, 500 kb and
  1 Mb) and, optionally, from paired modalities measured in the same cells (RNA, DNA methylation, ATAC);
- fits metacells jointly across these views by kernel archetypal analysis, with a balance term that keeps metacell
  sizes comparable;
- stores all views, the fitted model and the metacell maps in one container, `HData`, with a
  scanpy-like interface (`tessera.pp`, `tessera.tl`, `tessera.pl`).

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
input_data
```

```{toctree}
:maxdepth: 2
:caption: Tutorials

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

## Citation

If you use TESSERA, please cite the TESSERA paper (citation will be added on publication).

## License

TESSERA is released under the MIT License. The scHi-C preprocessing code in `tessera/pp` is adapted from
[Higashi](https://github.com/ma-compbio/Higashi) (MIT License); see `THIRD_PARTY_NOTICES.md`.
