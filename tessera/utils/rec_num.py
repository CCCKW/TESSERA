import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
import anndata as ad
from typing import Tuple

def recommend_n_metacells_global(
    depth_array: np.ndarray, 
    target_depth_min: float = 500e6, 
    target_depth_max: float = 800e6,
    min_cells_per_metacell: int = 10,
    plot_simulation: bool = True
) -> Tuple[int, int]:
    """
    Recommend a range for the number of metacells from the global depth (takes a numpy array directly).
    """
    cell_depths = np.asarray(depth_array).flatten()
    total_depth = np.sum(cell_depths)
    n_cells = len(cell_depths)
    
    # Minimum K from the maximum target depth
    min_k = int(np.round(total_depth / target_depth_max))
    # Maximum K from the minimum target depth
    max_k = int(np.round(total_depth / target_depth_min))
    
    # Boundary constraint checks
    upper_bound_k = n_cells // min_cells_per_metacell
    min_k = max(1, min(min_k, upper_bound_k))
    max_k = max(1, min(max_k, upper_bound_k))
    if min_k > max_k:
        min_k = max_k
        
    print(f"🌍 Global recommendation: n_metacells range = [{min_k}, {max_k}]")
    print(f"   (expected mean depth from {total_depth/max_k:.2e} to {total_depth/min_k:.2e})")
    
    if plot_simulation:
        # Simulate with the midpoint K
        mid_k = (min_k + max_k) // 2
        print(f"   Simulating the distribution with midpoint K={mid_k}...")
        _simulate_and_plot(cell_depths, mid_k, target_depth_min, target_depth_max)
        
    return min_k, max_k

def recommend_by_leiden(
    depth_array: np.ndarray,
    features: np.ndarray,
    target_depth_min: float = 500e6,  # lower bound of the target depth
    target_depth_max: float = 800e6,  # upper bound of the target depth
    min_metacells_per_cluster: int = 1,
    resolution: float = 1.0,
    n_neighbors: int = 15,
    plot_result: bool = True,
    save_path = None
) -> Tuple[int, int]:
    """
    Recommend a range for the number of metacells using Leiden clustering and the depth of each cluster.
    """
    cell_depths = np.asarray(depth_array).flatten()
    
    if len(cell_depths) != features.shape[0]:
        raise ValueError(f"Number of cells in the depth array ({len(cell_depths)}) does not match the number of cells in the feature matrix ({features.shape[0]})!")
        
    print(f"Building AnnData and computing the neighbor graph (n_neighbors={n_neighbors})...")
    adata = ad.AnnData(X=features,  dtype=features.dtype)
    
    # 2. Work around kernel crashes caused by OpenMP on macOS
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    
    
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep='X')
    
    print(f"Running Leiden clustering (resolution={resolution})...")
    sc.tl.leiden(adata, resolution=resolution, key_added='leiden')
    
    cluster_labels = adata.obs['leiden'].values
    clusters = np.unique(cluster_labels)
    n_clusters = len(clusters)
    print(f"✅ Clustering done: {n_clusters} clusters found.")

    # === Compute the recommended K range ===
    cluster_stats = []
    total_min_k = 0
    total_max_k = 0
    
    for c in clusters:
        mask = cluster_labels == c
        c_cells = mask.sum()
        c_depth = np.sum(cell_depths[mask])
        
        # Split this cluster's total depth into min_K and max_K
        min_k_raw = int(np.round(c_depth / target_depth_max))
        max_k_raw = int(np.round(c_depth / target_depth_min))
        
        # Protect small clusters: ensure each cluster gets at least the specified number of metacells
        c_min_k = max(min_metacells_per_cluster, min_k_raw)
        c_max_k = max(min_metacells_per_cluster, max_k_raw)
        if c_min_k > c_max_k:
            c_min_k = c_max_k
            
        total_min_k += c_min_k
        total_max_k += c_max_k
        
        # Rule of thumb: preferably no more than 5 metacells per cluster, otherwise it may be over-split
        total_max_k = min(total_max_k, n_clusters * 5)
        
        cluster_stats.append({
            'Cluster': c,
            'Cells': c_cells,
            'Total_Depth': c_depth,
            'Min_K': c_min_k,
            'Max_K': c_max_k
        })
        
    stats_df = pd.DataFrame(cluster_stats).sort_values('Cells', ascending=False)
    
    print(f"\n💡 Leiden-based recommendation: final total n_metacells range = [{total_min_k}, {total_max_k}]")
    
    # === Visualization ===
    if plot_result:
        fig, ax1 = plt.subplots(figsize=(12, 6))
        sns.barplot(data=stats_df, x='Cluster', y='Cells', color='lightgrey', ax=ax1, label='Cell Count')
        ax1.set_ylabel('Number of Cells', color='grey', fontsize=12)
        ax1.tick_params(axis='y', labelcolor='grey')
        plt.xticks(rotation=45)
        plt.legend(loc='upper left')
        
        ax2 = ax1.twinx()
        
        # Shade the K range
        x_positions = np.arange(len(stats_df))
        ax2.fill_between(x_positions, stats_df['Min_K'], stats_df['Max_K'], color='red', alpha=0.2, label='K Range')
        
        # Draw the midpoint line
        mid_k = (stats_df['Min_K'] + stats_df['Max_K']) / 2
        sns.lineplot(x=x_positions, y=mid_k, color='red', marker='o', ax=ax2, label='Mid K', linewidth=2, markersize=8)
        
        ax2.set_ylabel('Allocated Metacells (K)', color='red', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='red')
        
        plt.title(f'Metacell Allocation per Leiden Cluster (Total K = {total_min_k} ~ {total_max_k})', fontsize=14)
        plt.legend(loc='upper right')
        fig.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, dpi=300)
    
        plt.show()

    return total_min_k, total_max_k

def _simulate_and_plot(cell_depths, k, min_target, max_target):
    """
    (Internal) Simulate the metacell depth distribution when cells are split evenly.
    """
    np.random.seed(42)
    shuffled_depths = np.random.permutation(cell_depths)
    simulated_metacells = np.array_split(shuffled_depths, k)
    simulated_depths = [np.sum(mc) for mc in simulated_metacells]
    
    p05 = np.percentile(simulated_depths, 5)
    p95 = np.percentile(simulated_depths, 95)
    
    plt.figure(figsize=(10, 6))
    sns.histplot(simulated_depths, kde=True, bins=30, color='#4A90E2', edgecolor='white')
    plt.axvspan(min_target, max_target, color='green', alpha=0.15, label='Target Depth Range')
    plt.axvline(min_target, color='green', linestyle='--', linewidth=2)
    plt.axvline(max_target, color='green', linestyle='--', linewidth=2)
    plt.axvline(p05, color='red', linestyle=':', label=f'5th Percentile ({p05:.2e})')
    plt.axvline(p95, color='red', linestyle=':', label=f'95th Percentile ({p95:.2e})')
    
    plt.title(f'Simulated Metacell Depth Distribution (using mid_k={k})', fontsize=14)
    plt.xlabel('Metacell Total Depth', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()