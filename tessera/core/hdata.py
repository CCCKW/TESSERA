import pandas as pd
import numpy as np
import os

# Supported modality types
MODALITY_HIC  = "hic"
MODALITY_RNA  = "rna"
MODALITY_METH = "meth"
MODALITY_ATAC = "atac"


def _make_view_key(modality: str, resolution: int = None) -> str:
    """
    Generate a standardized view key.
    - Hi-C, with resolution: "hic_50000"
    - Other modalities, no resolution needed: "rna", "meth"
    - To distinguish views of the same modality: "rna_sample1"
    """
    if resolution is not None:
        return f"{modality}_{resolution}"
    return modality


class HData:
    """
    TESSERA multi-level data container.
    Supports multiple modalities and views (multi-resolution Hi-C, RNA, METH, ATAC, etc.).

    View key conventions:

    - HiC:  "hic_<resolution>"  e.g. "hic_50000"
    - RNA:  "rna"  or with a suffix, "rna_sample1"
    - METH: "meth" or with a resolution, "meth_50000"
    - Legacy interface: the integer key 50000 => equivalent to "hic_50000"

    View configurations are stored in hdata.view_configs::

        {
          "hic_50000": {"modality": "hic", "resolution": 50000, "data_dir": ...},
          "rna":       {"modality": "rna", "resolution": None,  "data_dir": ...},
        }
    """
    def __init__(self, data_dir=None, output_dir=None, genome_reference_path=None,
                 chrom_list=None, resolutions=None):
        # --- Basic configuration (primary Hi-C path) ---
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.genome_reference_path = genome_reference_path
        self.chrom_list = chrom_list if chrom_list is not None else []
        # Compatibility with old h5ad files: resolutions may have been serialized as a list of strings
        self.resolutions = sorted(int(r) for r in resolutions) if resolutions else []

        # --- View metadata ---
        # key: view_key (str), value: dict with modality/resolution/data_dir/...
        self.view_configs = {}
        # Automatically register a view configuration for each Hi-C resolution
        for res in self.resolutions:
            vk = _make_view_key(MODALITY_HIC, res)
            self.view_configs[vk] = {
                "modality": MODALITY_HIC,
                "resolution": res,
                "data_dir": data_dir,
            }

        # --- Single-cell-level data (keys are view_key strings) ---
        self.views_pca = {}
        self.views_umap = {}
        self.views_embedding = {}
        self.views_mat = {}
        self.views_is = {}
        self.obs = pd.DataFrame()

        # --- Metacell-level data ---
        self.metacells = pd.DataFrame()
        self.metacell_data = {
            'pairs': {},
            'cool': {},
            'mcool': {}
        }

        # --- State and model ---
        self.uns = {}
        self.model = None

    # ------------------------------------------------------------------
    # View management API
    # ------------------------------------------------------------------
    def add_view_config(self, view_key: str, modality: str, resolution: int = None,
                        data_dir: str = None, **kwargs):
        """
        Register the metadata of a new view.
        view_key should preferably be generated with _make_view_key(modality, resolution).

        Examples
        --------
        >>> hdata.add_view_config("rna", modality="rna", data_dir="/path/to/rna.h5ad")
        >>> hdata.add_view_config("meth_50000", modality="meth", resolution=50000,
        ...                       data_dir="/path/to/meth")
        """
        self.view_configs[view_key] = {
            "modality": modality,
            "resolution": resolution,
            "data_dir": data_dir,
            **kwargs,
        }

    def add_view(self, view_key: str, modality: str,
                 pca=None, umap=None, embedding=None, mat=None, is_score=None,
                 resolution: int = None, data_dir: str = None, **kwargs):
        """
        Register a view configuration and write the corresponding views_* data in one step.

        Parameters
        ----------
        view_key : str
            Unique identifier string of the view, e.g. "rna", "meth_50000".
        modality : str
            Modality type; preferably one of the constants MODALITY_HIC/RNA/METH/ATAC.
        pca : ndarray of shape (N, d)
            PCA dimensionality-reduction result.
        umap : ndarray of shape (N, 2)
            UMAP coordinates.
        embedding : ndarray of shape (N, d)
            Raw embedding vectors.
        mat : dict {chrom: sparse_matrix}
            Sparse contact matrices (Hi-C only).
        is_score : ndarray of shape (N, bins)
            Insulation scores (Hi-C only).
        resolution : int
            Resolution (meaningful for Hi-C/METH).
        data_dir : str
            Path to the raw data of this modality.
        """
        self.add_view_config(view_key, modality=modality, resolution=resolution,
                             data_dir=data_dir, **kwargs)
        if pca is not None:
            self.views_pca[view_key] = pca
        if umap is not None:
            self.views_umap[view_key] = umap
        if embedding is not None:
            self.views_embedding[view_key] = embedding
        if mat is not None:
            self.views_mat[view_key] = mat
        if is_score is not None:
            self.views_is[view_key] = is_score

    def list_views(self):
        """Return a summary DataFrame of all registered views."""
        rows = []
        all_keys = set(self.view_configs) | set(self.views_pca) | \
                   set(self.views_umap) | set(self.views_embedding) | \
                   set(self.views_mat) | set(self.views_is)
        for vk in sorted(all_keys, key=str):
            cfg = self.view_configs.get(vk, {})
            rows.append({
                "view_key":  vk,
                "modality":  cfg.get("modality", "unknown"),
                "resolution": cfg.get("resolution"),
                "has_pca":   vk in self.views_pca,
                "has_umap":  vk in self.views_umap,
                "has_embedding": vk in self.views_embedding,
                "has_mat":   vk in self.views_mat,
                "has_is":    vk in self.views_is,
            })
        return pd.DataFrame(rows).set_index("view_key") if rows else pd.DataFrame()

    # ------------------------------------------------------------------
    # Backward compatibility: access by int resolution == "hic_<res>"
    # ------------------------------------------------------------------
    def _resolve_view_key(self, key):
        """Automatically convert an int key (legacy interface) to the "hic_<res>" string key."""
        if isinstance(key, int):
            return _make_view_key(MODALITY_HIC, key)
        return key

    @property
    def n_cells(self):
        return len(self.obs) if not self.obs.empty else 0

    @property
    def n_metacells(self):
        return len(self.metacells) if not self.metacells.empty else 0

    def __getitem__(self, mask):
        """
        Subset cells by a boolean mask or an integer index array and return a new HData object.

        Examples
        --------
            sub = hdata[hdata.obs['label'].isin(['adult'])]
            sub = hdata[hdata.obs['label'] == 'L23']
        """
        mask_arr = np.asarray(mask)
        idx = np.where(mask_arr)[0] if mask_arr.dtype == np.bool_ else mask_arr

        new = HData(
            data_dir=self.data_dir,
            output_dir=self.output_dir,
            genome_reference_path=self.genome_reference_path,
            chrom_list=list(self.chrom_list),
            resolutions=list(self.resolutions),
        )
        new.view_configs = {k: dict(v) for k, v in self.view_configs.items()}
        new.uns = dict(self.uns)
        new.metacells = self.metacells.copy()
        new.metacell_data = self.metacell_data
        new.model = self.model

        new.obs = self.obs.iloc[idx].copy()

        for prefix in ['pca', 'umap', 'embedding', 'is']:
            src = getattr(self, f'views_{prefix}')
            dst = getattr(new, f'views_{prefix}')
            for vk, arr in src.items():
                dst[vk] = arr[idx]

        for vk, chrom_dict in self.views_mat.items():
            new.views_mat[vk] = {chrom: arr[idx] for chrom, arr in chrom_dict.items()}

        return new

    def __repr__(self):
        descr = f"HData object with {self.n_cells} cells and {self.n_metacells} metacells\n"
        descr += f"    obs columns: {list(self.obs.columns)}\n"

        # Show multi-view information grouped by view
        if self.view_configs:
            descr += f"    views ({len(self.view_configs)} registered):\n"
            for vk, cfg in self.view_configs.items():
                mod = cfg.get("modality", "?")
                res = cfg.get("resolution")
                res_str = f"  res={res}" if res is not None else ""
                has = []
                if vk in self.views_pca:       has.append("pca")
                if vk in self.views_umap:      has.append("umap")
                if vk in self.views_embedding: has.append("emb")
                if vk in self.views_mat:       has.append("mat")
                if vk in self.views_is:        has.append("is")
                descr += f"      [{vk}] modality={mod}{res_str}  data={has}\n"
        else:
            descr += f"    views_pca: {list(self.views_pca.keys())}\n"

        descr += f"    uns keys: {list(self.uns.keys())}\n"

        if self.n_metacells > 0:
            descr += f"    metacells cols: {list(self.metacells.columns)}\n"
            data_types = [k for k, v in self.metacell_data.items() if v]
            descr += f"    metacell_data: {data_types}\n"

        if self.model is not None:
            descr += f"    model: MultiViewSEACells (trained: {getattr(self.model, 'initialized', False)})\n"
        return descr

    def write_h5ad(self, path):
        """
        Export the information of all views to .h5ad format, in the style of scanpy/anndata.
        Basic view features are stored in AnnData.obsm where possible; unsupported special structures are stored in uns as bytes (pickle format).
        The trained model is included.
        """
        import anndata as ad
        import pickle
        import numpy as np

        obs = self.obs.copy() if (hasattr(self, 'obs') and not self.obs.empty) else pd.DataFrame(index=[str(i) for i in range(self.n_cells)])
        if not obs.empty:
            obs.index = obs.index.astype(str)

        adata = ad.AnnData(obs=obs)

        # Store unstructured and metadata
        def _stringify_keys(d):
            if isinstance(d, dict):
                return {str(k): _stringify_keys(v) for k, v in d.items()}
            elif isinstance(d, (list, tuple)):
                return [_stringify_keys(i) for i in d]
            return d

        def _destringify_keys(d):
            if isinstance(d, dict):
                res = {}
                for k, v in d.items():
                    if isinstance(k, str) and k.isdigit():
                        k = int(k)
                    res[k] = _destringify_keys(v)
                return res
            elif isinstance(d, list):
                return [_destringify_keys(i) for i in d]
            return d

        adata.uns['hdata_base_attrs'] = _stringify_keys({
            'data_dir': getattr(self, 'data_dir', None),
            'output_dir': getattr(self, 'output_dir', None),
            'genome_reference_path': getattr(self, 'genome_reference_path', None),
            'chrom_list': getattr(self, 'chrom_list', []),
            'resolutions': getattr(self, 'resolutions', [])
        })
        adata.uns['metacell_data'] = _stringify_keys(getattr(self, 'metacell_data', {'pairs': {}, 'cool': {}, 'mcool': {}}))
        # Serialize multi-view metadata
        adata.uns['view_configs'] = _stringify_keys(getattr(self, 'view_configs', {}))

        if hasattr(self, 'metacells') and not self.metacells.empty:
            adata.uns['metacells'] = self.metacells

        if hasattr(self, 'uns') and isinstance(self.uns, dict):
            for k, v in self.uns.items():
                adata.uns[f"uns_{k}"] = _stringify_keys(v)

        # Store views dynamically. It can natively go to obsm if it is ndarray or sparse.
        # Otherwise, fall back to pickle in numpy uint8 byte arrays to store arbitrary dict elements.
        for prefix in ['pca', 'umap', 'embedding', 'mat', 'is']:
            view_dict = getattr(self, f"views_{prefix}", {})
            for k, v in view_dict.items():
                try:
                    # AnnData requirement: First dimension of obsm has to match n_obs
                    # and must be an array-like or sparse matrix.
                    if getattr(v, "shape", [0])[0] == self.n_cells:
                         adata.obsm[f"views_{prefix}_{k}"] = v
                    else:
                         raise ValueError("Shape mismatch")
                except Exception:
                    # Pickling to uint8 array to store any unsupported objects natively in h5ad.
                    adata.uns[f"__failed_views_{prefix}_{k}"] = np.frombuffer(pickle.dumps(v), dtype=np.uint8)

        # Store the model
        if getattr(self, 'model', None) is not None:
             adata.uns['hdata_model_bytes'] = np.frombuffer(pickle.dumps(self.model), dtype=np.uint8)
        else:
             adata.uns['hdata_model_bytes'] = None

        adata.write_h5ad(path)

    @classmethod
    def read_h5ad(cls, path):
        """
        Restore a complete HData object from .h5ad (the inverse of the built-in write_h5ad).
        """
        import anndata as ad
        import pickle

        def _destringify_keys(d):
            if isinstance(d, dict):
                res = {}
                for k, v in d.items():
                    if isinstance(k, str) and k.isdigit():
                        k = int(k)
                    res[k] = _destringify_keys(v)
                return res
            elif isinstance(d, list):
                return [_destringify_keys(i) for i in d]
            return d

        adata = ad.read_h5ad(path)
        base_attrs = _destringify_keys(adata.uns.get('hdata_base_attrs', {}))
        
        obj = cls(
            data_dir=base_attrs.get('data_dir'),
            output_dir=base_attrs.get('output_dir'),
            genome_reference_path=base_attrs.get('genome_reference_path'),
            chrom_list=base_attrs.get('chrom_list'),
            resolutions=[int(r) for r in base_attrs.get('resolutions', [])]
        )
        
        obj.metacell_data = _destringify_keys(adata.uns.get('metacell_data', {'pairs': {}, 'cool': {}, 'mcool': {}}))
        obj.obs = adata.obs
        if 'metacells' in adata.uns:
             obj.metacells = adata.uns['metacells']

        # Restore view_configs (the new format is read directly, no destringify needed)
        raw_view_configs = adata.uns.get('view_configs', {})
        obj.view_configs = dict(raw_view_configs)

        # Ensure all view dicts exist
        for prefix in ['pca', 'umap', 'embedding', 'mat', 'is']:
            if not hasattr(obj, f"views_{prefix}"):
                setattr(obj, f"views_{prefix}", {})

        def _migrate_view_key(view_k: str) -> str:
            """Migrate a legacy purely numeric string key (e.g. "50000") to the new format "hic_50000"."""
            if view_k.isdigit():
                new_k = _make_view_key(MODALITY_HIC, int(view_k))
                # If view_configs has no matching entry, add one
                if new_k not in obj.view_configs:
                    obj.view_configs[new_k] = {
                        "modality": MODALITY_HIC,
                        "resolution": int(view_k),
                        "data_dir": obj.data_dir,
                    }
                return new_k
            return view_k

        # Restore views from obsm
        for k in list(adata.obsm.keys()):
            if k.startswith("views_"):
                parts = k.split("_", 2)
                if len(parts) == 3:
                    view_k = _migrate_view_key(parts[2])
                    getattr(obj, f"views_{parts[1]}")[view_k] = adata.obsm[k]

        for k, v in adata.uns.items():
            if k.startswith("uns_"):
                obj.uns[k.replace("uns_", "", 1)] = v
            elif k.startswith("__failed_views_"):
                parts = k.replace("__failed_views_", "", 1).split("_", 1)
                if len(parts) == 2:
                    prefix, view_k = parts
                    view_k = _migrate_view_key(view_k)
                    getattr(obj, f"views_{prefix}")[view_k] = pickle.loads(
                        v.tobytes() if hasattr(v, "tobytes") else bytes(v))

        model_bytes = adata.uns.get('hdata_model_bytes', None)
        if model_bytes is not None:
             obj.model = pickle.loads(model_bytes.tobytes() if hasattr(model_bytes, "tobytes") else bytes(model_bytes))

        return obj