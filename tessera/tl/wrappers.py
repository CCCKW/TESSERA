from ..utils.rec_num import recommend_by_leiden
from ..utils.model import MultiViewSEACells
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.metrics import pairwise_distances
from tessera.core.hdata import _make_view_key, MODALITY_HIC


def _resolve_pca_view(hdata, key):
    """
    Resolve an int resolution key or a string key to a key that actually exists in views_pca.
    - int 500000  -> try 'hic_500000' first, then fall back to the int itself
    - str 'rna'   -> used as is
    """
    if isinstance(key, int):
        str_key = _make_view_key(MODALITY_HIC, key)
        if str_key in hdata.views_pca:
            return str_key
        # Backward compatibility: in case the key is still an int
        if key in hdata.views_pca:
            return key
        raise KeyError(f"View '{str_key}' not found in views_pca (nor the legacy int key {key}); "
                       f"available keys: {list(hdata.views_pca.keys())}")
    if key in hdata.views_pca:
        return key
    raise KeyError(f"View '{key}' not found in views_pca; available keys: {list(hdata.views_pca.keys())}")


def evaluate_metacell(hdata, use_view=None, metric="euclidean"):
    """
    Step X: Evaluate the spatial distribution of metacells by computing compactness and separation.

    Parameters
    ----------
    hdata : HData
        Core data object; must contain reduced-dimension features (hdata.views_pca) and metacell assignments (hdata.obs['metacell']).
    use_view : int or str
        Which view's reduced-dimension features to use. If None, the first view is used.
    metric : str
        Distance metric, 'euclidean' by default; can also be set to 'cosine'.

    Returns
    -------
    res_df : pd.DataFrame
        Table of detailed metrics for each metacell.
    metrics_summary : dict
        Dict with the global mean compactness and separation.
    """
    print("\n" + "=" * 60)
    print("Computing metacell spatial structure metrics (Compactness & Separation)...")
    print("=" * 60)

    # 1. Get the reduced-dimension coordinate matrix
    if use_view is None:
        used_view_name = list(hdata.views_pca.keys())[0]
    else:
        used_view_name = _resolve_pca_view(hdata, use_view)
    coords = hdata.views_pca[used_view_name]

    print(f"Feature view used: {used_view_name} (distance metric: {metric})")

    # 2. Get the existing assignments
    cell_to_metacell = hdata.obs["metacell"].values
    df = pd.DataFrame({"metacell_id": cell_to_metacell})

    mc_ids = []
    compactness_list = []
    centroids = []

    # 3. Compute the within-metacell distance (compactness) and centroid of each metacell
    groups = df.groupby("metacell_id")
    for mc_id, group in groups:
        idx = group.index.values
        sub_coords = coords[idx]

        # Take the mean of the local cluster as its centroid
        centroid = sub_coords.mean(axis=0)

        if len(sub_coords) > 1:
            dists = pairwise_distances(
                sub_coords, centroid.reshape(1, -1), metric=metric
            )
            compactness = dists.mean()
        else:
            compactness = 0.0  # Set to 0 when there is only one cell

        mc_ids.append(mc_id)
        compactness_list.append(compactness)
        centroids.append(centroid)

    centroids = np.array(centroids)

    # 4. Compute the nearest distance between centroids (separation)
    if len(centroids) > 1:
        cent_dists = pairwise_distances(centroids, metric=metric)
        # Exclude self-distances
        np.fill_diagonal(cent_dists, np.inf)
        separation_list = cent_dists.min(axis=1)
    else:
        separation_list = np.array([0.0])

    # 5. Min-max normalize to [0, 1] and express as a "score: 1 is best, 0 is worst"
    comp_min, comp_max = np.min(compactness_list), np.max(compactness_list)
    sep_min, sep_max = np.min(separation_list), np.max(separation_list)

    comp_range = (comp_max - comp_min) if (comp_max - comp_min) > 0 else 1.0
    sep_range = (sep_max - sep_min) if (sep_max - sep_min) > 0 else 1.0

    # Raw distance: smaller is more compact -> shorter distance gives a higher score
    compactness_score = 1.0 - (np.array(compactness_list) - comp_min) / comp_range
    # Raw distance: larger is more separated -> longer distance gives a higher score
    separation_score = (np.array(separation_list) - sep_min) / sep_range

    # Build the result DataFrame
    res_df = pd.DataFrame(
        {
            "raw_compactness_dist": compactness_list,
            "raw_separation_dist": separation_list,
            "compactness": compactness_score,  # [0, 1] score, 1 is best
            "separation": separation_score,  # [0, 1] score, 1 is best
        },
        index=mc_ids,
    )

    mean_compactness = float(res_df["compactness"].mean())
    mean_separation = float(res_df["separation"].mean())

    # ====== Formatted printout, following the evaluate function ======
    print("-" * 40)
    print(
        f"Global mean Compactness Score: {mean_compactness:.4f} (range 0-1, 1 = most compact/best)"
    )
    print(
        f"Global mean Separation Score : {mean_separation:.4f} (range 0-1, 1 = most separated/best)"
    )
    print("-" * 40)

    metrics_summary = {
        "mean_compactness": mean_compactness,
        "mean_separation": mean_separation,
    }

    # 6. Write the evaluation results into the object attributes
    if "metrics" not in hdata.uns:
        hdata.uns["metrics"] = {}
    hdata.uns["metrics"].update(metrics_summary)

    hdata.uns["cs_res_df"] = res_df
    hdata.uns["mean_compactness"] = mean_compactness
    hdata.uns["mean_separation"] = mean_separation

    # 7. Append to the main metacell table hdata.metacells
    if (
        not hasattr(hdata, "metacells")
        or hdata.metacells is None
        or hdata.metacells.empty
    ):
        hdata.metacells = res_df.copy()
    else:
        # Insert into hdata.metacells by index mapping, to avoid order mismatches between steps
        hdata.metacells["raw_compactness_dist"] = res_df["raw_compactness_dist"]
        hdata.metacells["raw_separation_dist"] = res_df["raw_separation_dist"]
        hdata.metacells["compactness"] = res_df["compactness"]
        hdata.metacells["separation"] = res_df["separation"]

    print("✅ Spatial distribution metrics computed and merged into hdata.metacells and hdata.uns.")
    return res_df, metrics_summary


def calculate_overmerging_metrics(cell_to_metacell, true_labels):
    """
    Assess whether a metacell partition shows over-merging into "large and impure" metacells (over-merging / hub effect).

    Parameters
    ----------
    cell_to_metacell : array-like
        Array of length N with the metacell ID assigned to each single cell.
    true_labels : array-like
        Array of length N with the ground-truth cell type of each single cell.

    Returns
    -------
    dict
        The two metrics WCOS and HWIS, both in [0, 1]. Values closer to 1 are better; values closer to 0 indicate more severe over-merging.
    """
    df = pd.DataFrame({"metacell_id": cell_to_metacell, "true_label": true_labels})

    total_cells = len(df)

    # Penalty of each metacell
    penalties = []
    squared_penalties = []

    # Iterate over all metacells
    for mc_id, group in df.groupby("metacell_id"):
        size = len(group)
        size_fraction = size / total_cells  # Fraction of all cells in this metacell (0 to 1)

        # Compute the purity of this metacell
        # Purity = fraction of the most frequent ground-truth cell type in this metacell
        mode_count = group["true_label"].value_counts().iloc[0]
        purity = mode_count / size
        impurity = 1.0 - purity  # Impurity (0 to 1)

        # Compute the penalty terms
        penalty = size_fraction * impurity
        squared_penalty = (size_fraction**2) * impurity

        penalties.append(penalty)
        squared_penalties.append(squared_penalty)

    # ---------------------------------------------------------
    # Metric 1: WCOS (Worst-Case Overmerging Score)
    # Focuses on the single worst metacell, i.e. the extreme case that is both largest and most impure.
    # If a metacell holds 300/700 cells with purity of only 0.2, then penalty = (300/700) * 0.8 ≈ 0.34
    # WCOS = 1 - 0.34 = 0.66 (a marked drop)
    # ---------------------------------------------------------
    max_penalty = np.max(penalties) if penalties else 0
    wcos = 1.0 - max_penalty

    # ---------------------------------------------------------
    # Metric 2: HWIS (Hub-Weighted Impurity Score)
    # Assesses global health. Squaring heavily penalizes uneven size distributions (large metacells are weighted quadratically).
    # This metric shows well whether an algorithm relies on a few "catch-all" metacells to absorb hard-to-classify cells.
    # ---------------------------------------------------------
    agg_squared_penalty = np.sum(squared_penalties) if squared_penalties else 0
    hwis = 1.0 - agg_squared_penalty

    return {"WCOS": float(wcos), "HWIS": float(hwis)}


def recommend_metacell_num(
    hdata,
    target_depth_min=20 * 1e6,
    target_depth_max=40 * 1e6,
    resolution_param=2.0,
    n_neighbors=15,
    ref_view=1000000,
    plot_result=True,
    save_path = None
):
    """
    Step 2: Recommend a range of metacell numbers and save it to hdata
    Calls the underlying recommend_by_leiden directly, without changing any algorithmic logic.
    """
    # Take depth from the unified HData table
    depth_array = hdata.obs["depth"].values

    min_k, max_k = recommend_by_leiden(
        depth_array=depth_array,
        features=hdata.views_pca[_resolve_pca_view(hdata, ref_view)],
        target_depth_min=target_depth_min,
        target_depth_max=target_depth_max,
        resolution=resolution_param,
        n_neighbors=n_neighbors,
        plot_result=plot_result,
        save_path=save_path
        
    )

    # Save the recommended range in the unstructured dict for later use
    hdata.uns["recommended_k"] = (min_k, max_k)
    return min_k, max_k


def init_model(hdata, n_metacells, **kwargs):
    """
    Step 3: Initialize model parameters, instantiate MultiViewSEACells and attach it to hdata
    """
    # Default parameters
    default_params = {}
    default_params.update(kwargs)

    # Instantiate the original class without modifying its internals
    hdata.model = MultiViewSEACells(n_metacells=n_metacells, **default_params)
    print(f"✅ Model parameters initialized, target number of metacells: {n_metacells}")


def compute_kernels(hdata, use_views=None):
    """
    Step 4: Compute kernel matrices: build an RBF kernel from the PCA matrix of each selected view and pass them to the model.

    Parameters
    ----------
    use_views : None, 'all' or list of str
        Which views are used to compute the kernel matrices.
            None (default) — only views with modality='hic' (original behavior)
            'all'          — all views in hdata.views_pca (including RNA/METH/ATAC)
            list[str]      — an explicit list of view keys, e.g. ['hic_50000', 'hic_500000', 'rna']

    Examples
    --------
        tessera.tl.compute_kernels(hdata)                          # Hi-C only
        tessera.tl.compute_kernels(hdata, use_views='all')         # all views
        tessera.tl.compute_kernels(hdata, use_views=['hic_500000', 'rna'])  # explicit list
    """
    if hdata.model is None:
        raise ValueError("Model not initialized; run tessera.tl.init_model(hdata, ...) first")

    if use_views is None:
        # Default: use the hic modality only
        selected_keys = [
            k for k in hdata.views_pca
            if hdata.view_configs.get(k, {}).get('modality', MODALITY_HIC) == MODALITY_HIC
        ]
        if not selected_keys:
            # Without view configs, use all views (compatibility with old data)
            selected_keys = list(hdata.views_pca.keys())
    elif use_views == 'all':
        selected_keys = list(hdata.views_pca.keys())
    else:
        # Explicitly specified by the user: check that the views exist
        missing = [k for k in use_views if k not in hdata.views_pca]
        if missing:
            raise KeyError(f"The following views do not exist in hdata.views_pca: {missing}\n"
                           f"available views: {list(hdata.views_pca.keys())}")
        selected_keys = list(use_views)

    pca_list = [normalize(hdata.views_pca[k], norm="l2", axis=1) for k in selected_keys]
    # Record the view keys actually used in uns for later inspection
    hdata.uns['kernel_views'] = selected_keys
    print(f"  Views used for kernel computation ({len(selected_keys)}): {selected_keys}")

    # Delegate entirely to the underlying kernel computation
    hdata.model.compute_kernels(pca_list, save_dir=None)



def initialize_waypoints(
    hdata, data_type="pca", seed=32, n_micro_clusters=None, ref_view_res=500000,
    init_method='minibatch_fps'
):
    """
    Step 5: Initialize the model, then visualize the waypoints for confirmation

    Parameters
    ----------
    init_method : str
        Waypoint initialization strategy.
            'minibatch_fps' (default): MiniBatchKMeans micro-clusters + FPS (this method)
            'greedy_fps'             : global greedy FPS directly (SEACells style)
            'random'                 : uniform random sampling (baseline)
    """
    if hdata.model is None:
        raise ValueError("Model not initialized")

    if n_micro_clusters is None:
        n_micro_clusters = hdata.model.n_metacells

    # Call the underlying initialize
    hdata.model.initialize(
        seed=seed, data_type=data_type, n_micro_clusters=n_micro_clusters,
        init_method=init_method
    )

    # Following the original workflow, this step plots the result directly for confirmation


def fit(hdata, n_threads=10):
    """
    Step 6: Fit the model and store the result (metacell assignments) in HData.obs
    Also initializes the basic statistics of each metacell.
    Metacell IDs start from 1.
    """
    if hdata.model is None:
        raise ValueError("Model not initialized; run tessera.tl.init_model(hdata, ...) first")

    hdata.model.fit(n_threads=n_threads)
    # IDs start from 1: the raw labels are 0-indexed, so add 1
    hdata.obs["metacell"] = hdata.model.labels + 1

    # Initialize the basic statistics table hdata.metacells
    meta_stats = hdata.obs.groupby("metacell").agg({"depth": ["sum", "count", "mean"]})
    meta_stats.columns = ["total_depth", "cell_count", "mean_depth"]

    if "label" in hdata.obs.columns:

        def get_dominant(x):
            return x.value_counts().index[0]

        meta_stats["dominant_label"] = hdata.obs.groupby("metacell")["label"].apply(
            get_dominant
        )

    hdata.metacells = meta_stats
    print(
        "✅ Model fitting finished; metacell labels (numbered from 1) saved, basic attributes (depth, composition, etc.) initialized in hdata.metacells."
    )


def calculate_metrics(hdata, cell_types):
    """
    Step 1: Compute the core evaluation metrics and cache them as model attributes (computation only, no plotting)

    Parameters
    ----------
    cell_types : array-like
        Ground-truth cell type labels.

    Returns
    -------
    purity_df : DataFrame
        DataFrame with the purity and size evaluation metrics.
    """

    print("\n" + "=" * 60)
    print("Computing evaluation metrics...")
    print("=" * 60)
    labels = hdata.obs["metacell"].values
    # Build the base DataFrame
    df = pd.DataFrame({"CellType": cell_types, "Metacell": labels})

    overmerge = calculate_overmerging_metrics(df["Metacell"], df["CellType"])
    wcos = overmerge["WCOS"]
    hwis = overmerge["HWIS"]

    def celltype_frac(x):
        val_counts = x["CellType"].value_counts()
        return val_counts.values[0] / val_counts.values.sum()

    def dominant_celltype(x):
        return x["CellType"].value_counts().index[0]

    # Aggregate
    celltype_fraction = df.groupby("Metacell").apply(celltype_frac)
    celltype_dom = df.groupby("Metacell").apply(dominant_celltype)
    cell_num = df.groupby("Metacell").count()["CellType"]

    purity = pd.concat([celltype_dom, celltype_fraction, cell_num], axis=1)
    purity.columns = ["CellType", "CellType_purity", "cell_num"]

    # Compute penalty factors and baseline adjustment from the data
    avg_size = purity["cell_num"].mean()
    thre = 2 * avg_size

    # 1. Penalty for too-small metacells
    purity["w_min"] = 1 - (1 / np.sqrt(purity["cell_num"]))
    purity.loc[purity["cell_num"] == 1, "w_min"] = 0.0  # Handle the special case

    # 2. Penalty for too-large metacells
    excess_ratio = (purity["cell_num"] - thre) / avg_size
    excess_ratio = excess_ratio.clip(lower=0)
    purity["w_max"] = 1 / (1 + excess_ratio)

    # 3. Chance-corrected baseline
    num_unique_types = df["CellType"].nunique()
    baseline = 1.0 / num_unique_types
    purity["P_adj"] = (purity["CellType_purity"] - baseline) / (1 - baseline)
    purity["P_adj"] = purity["P_adj"].clip(lower=0)

    # 4. Final core metric EP_v2
    purity["EP_v2"] = purity["P_adj"] * purity["w_min"] * purity["w_max"]

    # Record internal attributes
    mean_purity_ = purity["CellType_purity"].mean()
    global_score_ = (purity["EP_v2"] * purity["cell_num"]).sum() / purity[
        "cell_num"
    ].sum()

    # Compute accuracy and map labels for plotting
    hash_meta = purity["CellType"].to_dict()
    df["meta_lb"] = df["Metacell"].map(hash_meta)
    accuracy_ = (df["CellType"] == df["meta_lb"]).sum() / df.shape[0]

    print(f"✅ Metrics computed! ({num_unique_types} cell types found)")
    return purity, df, avg_size, thre, wcos, hwis


def evaluate(hdata, true_labels):
    """
    Step 9: Evaluate the model and compute purity
    """

    # Make sure the structure metrics (compactness & separation) are computed
    evaluate_metacell(hdata)

    purity_df, eval_df_cache, avg_size_cache, thre_cache, wcos, hwis = (
        calculate_metrics(hdata, true_labels)
    )
    accuracy = (
        eval_df_cache["CellType"] == eval_df_cache["meta_lb"]
    ).sum() / eval_df_cache.shape[0]
    global_score = (purity_df["EP_v2"] * purity_df["cell_num"]).sum() / purity_df[
        "cell_num"
    ].sum()
    comp = hdata.uns.get("mean_compactness", np.nan)
    sep = hdata.uns.get("mean_separation", np.nan)

    print("-" * 40)
    print(f"Mean Purity                 : {purity_df['CellType_purity'].mean():.4f}")
    print(f"Accuracy                    : {accuracy:.4f}")
    print(f"Global Score (weighted)     : {global_score:.4f}")
    print(f"Over-merging score (WCOS)   : {wcos:.4f}")
    print(f"Hub-weighted impurity (HWIS): {hwis:.4f}")
    if not pd.isna(comp):
        print(f"Compactness                 : {comp:.4f}")
    if not pd.isna(sep):
        print(f"Separation                  : {sep:.4f}")
    print("-" * 40)

    metrics_summary = {
        "mean_purity": purity_df["CellType_purity"].mean(),
        "accuracy": accuracy,
        "global_score": global_score,
        "WCOS": wcos,
        "HWIS": hwis,
        "compactness": comp,
        "separation": sep,
    }

    hdata.uns["purity_df"] = purity_df
    if "metrics" not in hdata.uns:
        hdata.uns["metrics"] = {}
    hdata.uns["metrics"].update(metrics_summary)
    hdata.uns["eval_df_cache"] = eval_df_cache
    hdata.uns["avg_size_cache"] = avg_size_cache
    hdata.uns["thre_cache"] = thre_cache
    hdata.uns["accuracy"] = accuracy
    hdata.uns["global_score"] = global_score
    hdata.uns["wcos"] = wcos
    hdata.uns["hwis"] = hwis

    # ==============================================================
    # Added: append the core purity metrics to the existing hdata.metacells
    # ==============================================================
    # Drop columns that duplicate basic attributes (cell_num corresponds to cell_count, CellType to dominant_label)
    cols_to_add = [c for c in purity_df.columns if c not in ["CellType", "cell_num"]]

    if "hdata.metacells" not in hdata.__dict__ or hdata.metacells.empty:
        hdata.metacells = purity_df.copy()

    if hdata.metacells.empty:
        hdata.metacells = purity_df.copy()  # Defensive: in case the user did not run fit normally
    else:
        for col in cols_to_add:
            hdata.metacells[col] = purity_df[col]

    print("✅ Evaluation metrics computed; purity scores (EP_v2, etc.) synced to hdata.metacells.")
    return purity_df, metrics_summary
