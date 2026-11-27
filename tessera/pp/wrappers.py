import os
import pandas as pd
import numpy as np
import seaborn as sns

from .pp_code import tessera_process
from tessera.core.hdata import _make_view_key, MODALITY_HIC, MODALITY_RNA, MODALITY_METH, MODALITY_ATAC

def process_and_load(hdata, force_process=True, cpu_num=10, gpu_num=8, scaler_data=True):
    """
    API entry point of the preprocessing module (analogous to scanpy.pp)
    
    1. Calls the low-level tessera_process to run the computation
    2. Attaches the computed outputs (PCA, UMAP, depth, etc.) to the HData object in a standard layout
    """
    # ---------------------------------------------------------
    # Step 1: Call the original low-level computation logic, unchanged
    # ---------------------------------------------------------
    if force_process:
        tessera_process(
            output_dir=hdata.output_dir,
            data_dir=hdata.data_dir,
            genome_reference_path=hdata.genome_reference_path,
            chrom_list=hdata.chrom_list,
            resolution=hdata.resolutions,
            scaler_data=scaler_data,
            cpu_num=cpu_num,
            gpu_num=gpu_num
        )
        print("✅ Low-level data processing (tessera_process) finished.")

    # ---------------------------------------------------------
    # Step 2: Attach the resulting matrices to hdata.views_*, with keys of the form "hic_<resolution>"
    # ---------------------------------------------------------
    for res in hdata.resolutions:
        vk = _make_view_key(MODALITY_HIC, res)

        pca_path = os.path.join(hdata.output_dir, f'pca_vec_{res}.npy')
        umap_path = os.path.join(hdata.output_dir, f'umap_vec_{res}.npy')
        emb_path  = os.path.join(hdata.output_dir, f'embedding_vec_{res}.npy')

        if os.path.exists(pca_path):
            hdata.views_pca[vk] = np.load(pca_path)
        if os.path.exists(umap_path):
            hdata.views_umap[vk] = np.load(umap_path)
        if os.path.exists(emb_path):
            hdata.views_embedding[vk] = np.load(emb_path)

        # Make sure the view_config is registered
        if vk not in hdata.view_configs:
            hdata.add_view_config(vk, modality=MODALITY_HIC, resolution=res,
                                  data_dir=hdata.data_dir)

        # Attach the single-cell sparse contact matrices preprocessed by Higashi
        temp_raw_dir = os.path.join(hdata.output_dir, f'temp_{res}', 'raw')
        if os.path.exists(temp_raw_dir):
            if vk not in hdata.views_mat:
                hdata.views_mat[vk] = {}
            for chrom in hdata.chrom_list:
                mat_path = os.path.join(temp_raw_dir, f'{chrom}_sparse_adj.npy')
                if os.path.exists(mat_path):
                    hdata.views_mat[vk][chrom] = np.load(mat_path, allow_pickle=True)

    # ---------------------------------------------------------
    # Step 3: Extract depth and ground-truth cell labels and store them in hdata.obs
    # ---------------------------------------------------------
    # Read depth
    depth_path = os.path.join(hdata.output_dir, "depth.txt")
    if os.path.exists(depth_path):
        hdata.obs['depth'] = pd.read_csv(depth_path, header=None)[0].values

    # # Extract labels (reuses the os.listdir traversal of the original code exactly, so the order matches depth.txt)
    # labels = []
    # for pair in os.listdir(hdata.data_dir):
    #     if pair.endswith(".pairs.gz") or pair.endswith(".pairs"):
    #         # Take the middle part, such as _Astro_, as the label
    #         label = pair.split('.pairs')[0].split('_')[1] 
    #         labels.append(label)
            
    # hdata.obs['label'] = labels

    # ---------------------------------------------------------
    # Step 4: Build the legend color map and store it in the unstructured dict hdata.uns
    # ---------------------------------------------------------
    # unique_labels = list(set(labels))
    # palette = sns.color_palette("husl", len(unique_labels))
    # label_color_map = {label: palette[i] for i, label in enumerate(unique_labels)}
    # hdata.uns['label_colors'] = label_color_map
    
    print("✅ Data successfully attached to the HData object.")


def recompute_embedding(
    hdata,
    resolutions=None,
    n_components=0.75,
    random_state=42,
    scaler_data=True,
    umap_min_dist=1.0,
    umap_n_neighbors=15,
    n_chrom=None,
):
    """
    Recompute PCA and UMAP from an existing node_feats.hdf5 and update the corresponding views in hdata.

    Can be called after process_and_load; only the dimensionality-reduction step is rerun, without rerunning Higashi processing.

    Parameters
    ----------
    hdata : HData
        HData object.
    resolutions : list, optional
        Resolutions to recompute. Defaults to all of hdata.resolutions.
    n_components : float or int, default 0.75
        Fraction of variance or number of components kept by PCA.
    random_state : int, default 42
        Random seed.
    scaler_data : bool, default True
        Whether to apply StandardScaler to node_feats.
    umap_min_dist : float, default 1.0
        UMAP min_dist parameter.
    umap_n_neighbors : int, default 15
        UMAP n_neighbors parameter.
    n_chrom : int, optional
        Number of chromosomes to read from node_feats.hdf5. If None, inferred from the file.
    """
    import h5py
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from umap import UMAP
    from tessera.core.hdata import _make_view_key, MODALITY_HIC

    if resolutions is None:
        resolutions = hdata.resolutions

    for res in resolutions:
        vk = _make_view_key(MODALITY_HIC, res)
        node_feats_path = os.path.join(hdata.output_dir, f"temp_{res}", "node_feats.hdf5")

        if not os.path.exists(node_feats_path):
            print(f"⚠️  {node_feats_path} not found, skipping resolution {res}.")
            continue

        print(f"🔄 Recomputing PCA/UMAP: resolution={res} ...")

        # Read node_feats
        with h5py.File(node_feats_path, 'r') as f:
            n = n_chrom if n_chrom is not None else len(f['cell'])
            data = np.concatenate([f['cell'][str(i)][:] for i in range(n)], axis=1)

        if scaler_data:
            embedding = StandardScaler().fit_transform(data)
        else:
            embedding = data

        # Correct negative values (consistent with the original load_data)
        if np.min(embedding) < 0:
            embedding_for_save = embedding + np.abs(np.min(embedding))
        else:
            embedding_for_save = embedding

        pca_vec = PCA(n_components=n_components, random_state=random_state).fit_transform(embedding)
        umap_vec = UMAP(
            random_state=random_state,
            min_dist=umap_min_dist,
            n_neighbors=umap_n_neighbors,
        ).fit_transform(pca_vec)

        # Save to disk (overwriting old files)
        np.save(os.path.join(hdata.output_dir, f"pca_vec_{res}.npy"), pca_vec)
        np.save(os.path.join(hdata.output_dir, f"umap_vec_{res}.npy"), umap_vec)
        np.save(os.path.join(hdata.output_dir, f"embedding_vec_{res}.npy"), embedding_for_save)

        # Update the in-memory views of hdata
        hdata.views_pca[vk] = pca_vec
        hdata.views_umap[vk] = umap_vec
        hdata.views_embedding[vk] = embedding_for_save

        print(f"  ✅ Resolution {res}: PCA shape={pca_vec.shape}, UMAP shape={umap_vec.shape}")

    print("✅ recompute_embedding finished.")


def cal_is(hdata, resolution=50000, window=6, n_jobs=10, force=False):
    """
    Compute the genome-wide insulation score feature matrix (cells x bins) for all cells in hdata.
    Computed directly from the sparse matrices in hdata.views_mat, which have been imputed/smoothed by Higashi.
    If a local cache (.npy) exists, it is loaded instantly.
    
    Parameters
    ----------
    hdata : HData
        HData object; process_and_load must have been run.
    resolution : int, default 50000
        Scanning resolution (50 kb by default).
    window : int, default 6
        Sliding window size (number of bins).
    n_jobs : int, default 10
        Number of thread-pool workers (a thread pool suffices because the computation is purely in memory).
    force : bool, default False
        Whether to ignore the local npy cache and recompute.
    """
    import os
    import numpy as np
    import concurrent.futures
    from tqdm import tqdm
    from tessera.utils.tad import compute_insulation_score
    
    vk = _make_view_key(MODALITY_HIC, resolution)
    output_path = os.path.join(hdata.output_dir, f"is_vec_{resolution}.npy")

    if os.path.exists(output_path) and not force:
        print(f"✅ Found cached IS matrix, attaching it directly to views_is['{vk}']...")
        hdata.views_is[vk] = np.load(output_path)
        return hdata.views_is[vk]

    print(f"🚀 Computing IS matrix (view={vk}, window={window}, threads={n_jobs})...")

    if vk not in hdata.views_mat or not hdata.views_mat[vk]:
        print(f"❌ {vk} not found in hdata.views_mat; run process_and_load first.")
        return None

    chrom_list = hdata.chrom_list
    mat_dict   = hdata.views_mat[vk]

    missing = [c for c in chrom_list if c not in mat_dict]
    if missing:
        print(f"❌ Missing chromosome contact matrices: {missing}")
        return None

    cell_num = len(mat_dict[chrom_list[0]])

    def _compute_cell_is(cell_idx):
        return np.concatenate([
            compute_insulation_score(mat_dict[ch][cell_idx], window=window, normalize=True)
            for ch in chrom_list
        ])

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_jobs) as executor:
        for res_is in tqdm(executor.map(_compute_cell_is, range(cell_num)),
                           total=cell_num, desc="Calculating IS"):
            results.append(res_is)

    is_matrix = np.vstack(results)
    np.save(output_path, is_matrix)
    hdata.views_is[vk] = is_matrix
    print(f"🎯 IS matrix done: {is_matrix.shape[0]} cells x {is_matrix.shape[1]} bins, cached to {output_path}.")
    return is_matrix


def add_omics_view(hdata, view_key: str, modality: str,
                   pca=None, umap=None, embedding=None,
                   adata=None, obsm_pca_key='X_pca', obsm_umap_key='X_umap',
                   resolution: int = None, data_dir: str = None,
                   n_components: float = 0.75, random_state: int = 42,
                   **kwargs):
    """
    Add a non-Hi-C modality view (e.g. RNA, METH, ATAC) to HData.

    Usage 1: pass matrices directly
        tessera.pp.add_omics_view(hdata, view_key="rna", modality="rna",
                                pca=my_pca_matrix, umap=my_umap_matrix)

    Usage 2: extract from AnnData (dimensionality-reduction results already in obsm)
        tessera.pp.add_omics_view(hdata, view_key="rna", modality="rna",
                                adata=rna_adata,
                                obsm_pca_key="X_pca", obsm_umap_key="X_umap")

    Usage 3: pass AnnData.X; PCA + UMAP are run automatically
        tessera.pp.add_omics_view(hdata, view_key="rna", modality="rna",
                                adata=rna_adata)

    Parameters
    ----------
    hdata : HData
        HData object.
    view_key : str
        Unique view identifier, e.g. "rna", "meth", "meth_50000".
    modality : str
        Modality type, e.g. MODALITY_RNA / "rna".
    pca : ndarray of shape (N, d), optional
        Precomputed PCA result.
    umap : ndarray of shape (N, 2), optional
        Precomputed UMAP result.
    embedding : ndarray of shape (N, d), optional
        Raw embedding vectors.
    adata : AnnData
        AnnData object used to extract features automatically.
    obsm_pca_key : str
        Key of the PCA result in adata.obsm.
    obsm_umap_key : str
        Key of the UMAP result in adata.obsm.
    resolution : int
        Resolution (used by views defined at a genomic resolution, such as METH).
    data_dir : str
        Path to the raw data (recorded as metadata only).
    n_components : float
        Fraction of variance (0-1) kept when PCA is computed automatically.
    random_state : int
        Random seed.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from umap import UMAP

    # Extract existing dimensionality-reduction results from AnnData.obsm
    if adata is not None:
        if pca is None and obsm_pca_key in adata.obsm:
            pca = adata.obsm[obsm_pca_key]
        if umap is None and obsm_umap_key in adata.obsm:
            umap = adata.obsm[obsm_umap_key]
        if embedding is None and 'X_embedding' in adata.obsm:
            embedding = adata.obsm['X_embedding']

    # PCA still missing → compute it from the raw matrix
    if pca is None and adata is not None and adata.X is not None:
        print(f"[add_omics_view:{view_key}] No precomputed PCA found, running PCA automatically (n_components={n_components})...")
        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=n_components, random_state=random_state).fit_transform(X_scaled)
        print(f"    PCA finished, {pca.shape[1]} components kept.")

    # UMAP still missing → compute it from PCA
    if umap is None and pca is not None:
        print(f"[add_omics_view:{view_key}] No precomputed UMAP found, running UMAP automatically...")
        umap = UMAP(random_state=random_state, min_dist=1).fit_transform(pca)
        print(f"    UMAP finished.")

    hdata.add_view(
        view_key=view_key,
        modality=modality,
        pca=pca,
        umap=umap,
        embedding=embedding,
        resolution=resolution,
        data_dir=data_dir,
        **kwargs,
    )

    n_cells_info = pca.shape[0] if pca is not None else "?"
    print(f"✅ View [{view_key}] (modality={modality}) added, n_cells={n_cells_info}.")