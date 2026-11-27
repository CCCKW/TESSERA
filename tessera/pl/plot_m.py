import math
import cooler
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from matplotlib.colors import LogNorm
from ..utils.tad import compute_insulation_score
from ..core.hdata import _make_view_key, MODALITY_HIC


def _resolve_view_key(hdata, resolution, view_dict_name='views_umap'):
    """
    Convert an int resolution (legacy interface) into a key that actually exists in the views_* dict.
    - int 500000  -> 'hic_500000' (if present), otherwise fall back to the plain int
    - str 'rna'   -> passed through unchanged
    """
    view_dict = getattr(hdata, view_dict_name, {})
    if isinstance(resolution, int):
        str_key = _make_view_key(MODALITY_HIC, resolution)
        if str_key in view_dict:
            return str_key
        if resolution in view_dict:   # backward compatibility
            return resolution
        raise KeyError(f"{view_dict_name} has no view '{str_key}'; "
                       f"available keys: {list(view_dict.keys())}")
    if resolution in view_dict:
        return resolution
    raise KeyError(f"{view_dict_name} has no view '{resolution}'; "
                   f"available keys: {list(view_dict.keys())}")


def _fetch_metacell_region_matrix(hdata, metacell_id, chrom, start, end, resolution,
                                  base_on='pair', balance=True):
    """Read the local contact matrix of the given metacell; return None on failure."""
    if base_on == 'pair':
        if metacell_id not in hdata.metacell_data.get('mcool', {}):
            return None
        mcool_path = hdata.metacell_data['mcool'][metacell_id]
        uri = f"{mcool_path}::/resolutions/{resolution}"
        clr = cooler.Cooler(uri)
        return clr.matrix(balance=balance).fetch((chrom, start, end))

    if base_on in ['mat', 'mat_redist', 'mat_consensus', 'mat_EM']:
        mat_store = hdata.metacell_data.get(base_on, {})
        hic_res = f"hic_{resolution}"
        str_res = hic_res if hic_res in mat_store else str(resolution)
        if base_on not in hdata.metacell_data or str_res not in hdata.metacell_data[base_on]:
            return None

        mcool_dict = hdata.metacell_data[base_on][str_res]
        if metacell_id not in mcool_dict or chrom not in mcool_dict[metacell_id]:
            return None

        whole_chrom_mat = mcool_dict[metacell_id][chrom]
        start_bin = int(start // resolution)
        end_bin = int(np.ceil(end / resolution))
        max_bins = whole_chrom_mat.shape[0]
        start_bin, end_bin = max(0, start_bin), min(max_bins, end_bin)

        import scipy.sparse as sp
        if sp.issparse(whole_chrom_mat):
            return whole_chrom_mat.tocsr()[start_bin:end_bin, start_bin:end_bin].toarray()
        return whole_chrom_mat[start_bin:end_bin, start_bin:end_bin]

    raise ValueError("base_on must be 'pair', 'mat', 'mat_redist', 'mat_consensus' or 'mat_EM'")


def _plot_upper_triangle_rot45(ax, mat, cmap='Reds', vmin=None, vmax=None):
    """Plot the upper triangle rotated by 45 degrees (main diagonal parallel to the horizontal axis)."""
    mat = np.asarray(mat, dtype=float)
    n = mat.shape[0]
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("Input matrix must be square.")

    # Keep only the upper triangle (including the diagonal)
    upper = mat.copy()
    upper[np.tril_indices(n, k=-1)] = np.nan

    # Map (i, j) to rotated coordinates: x=(i+j)/2, y=(j-i)/2
    i_edge, j_edge = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij')
    x_edge = (i_edge + j_edge) / 2.0
    y_edge = (j_edge - i_edge) / 2.0

    mappable = ax.pcolormesh(x_edge, y_edge, upper, shading='flat', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlim(0, n)
    ax.set_ylim(-0.5, n / 2.0)
    ax.set_aspect('equal')
    ax.margins(x=0, y=0)
    ax.set_xticks([])
    ax.set_yticks([])
    return mappable


def _fill_nan_nearest_1d(arr):
    """Fill NaNs in a 1D array by nearest neighbor so that the color strip has no gaps."""
    out = np.asarray(arr, dtype=float).copy()
    n = out.shape[0]
    if n == 0:
        return out

    valid = ~np.isnan(out)
    if not np.any(valid):
        return np.zeros_like(out)

    first_valid = np.where(valid)[0][0]
    last_valid = np.where(valid)[0][-1]
    out[:first_valid] = out[first_valid]
    out[last_valid + 1:] = out[last_valid]

    for i in range(first_valid + 1, last_valid + 1):
        if np.isnan(out[i]):
            out[i] = out[i - 1]

    for i in range(last_valid - 1, first_valid - 1, -1):
        if np.isnan(out[i]):
            out[i] = out[i + 1]

    return out


def plot_celltype_triangle_heatmaps(
    hdata,
    cell_type,
    chrom,
    start,
    end,
    resolution,
    balance=True,
    base_on='pair',
    ncols=4,
    cell_type_col='cell_type',
    cmap='Reds',
    log1p=True,
    fill_diagonal_zero=True,
    vmax=None,
    vmin=None,
    ins_window=10,
    ins_normalize=True,
    ins_flank_bins=0,
    ins_cmap='coolwarm',
    ins_vmin=None,
    ins_vmax=None,
    strip_height=0.22,
    strip_gap=0.0,
    save_path=None,
    dpi=300,
):
    """
    Plot "upper triangle rotated by 45 degrees" heatmaps for all metacells of the given cell type, with an insulation score strip underneath.

    Each metacell subplot has two parts:

    1) Top: only the upper triangle of the contact matrix; after rotation the main diagonal is horizontal.
    2) Bottom: insulation score blocks for the same region (one cell per bin).

    Notes:

    - To avoid length mismatch caused by edge effects, set ins_flank_bins > 0,
      i.e. compute IS on [start-flank, end+flank] first, then crop back to [start, end].
    - strip_height controls the IS strip thickness (relative ratio).
    - strip_gap controls the gap between the triangle heatmap and the IS strip (relative to the triangle height).
      Positive values move it further away, 0 means touching, negative values move it closer (slight overlap allowed).
    """
    if not hasattr(hdata, 'metacells') or cell_type_col not in hdata.metacells.columns:
        raise ValueError(f"hdata.metacells has no column '{cell_type_col}'; please check the name of the column that stores cell types.")

    target_obs = hdata.metacells[hdata.metacells[cell_type_col] == cell_type]
    m_ids = target_obs.index.tolist()
    if not m_ids:
        print(f"No metacell found with cell type '{cell_type}'; please check that the name is correct.")
        return

    print(f"Found {len(m_ids)} metacells of type '{cell_type}', rendering triangle heatmaps and insulation strips...")

    nrows = math.ceil(len(m_ids) / ncols)
    fig = plt.figure(figsize=(ncols * 4.4, nrows * 4.4))
    outer = fig.add_gridspec(nrows, ncols, wspace=0.25, hspace=0.35)

    last_mappable = None
    last_ins_mappable = None

    for i, m_id in enumerate(m_ids):
        r, c = divmod(i, ncols)
        # Use height_ratios and hspace to control subplot sizes and spacing precisely
        hm_ratio = 4.0
        strip_ratio = max(0.02, float(strip_height))
        hm_to_strip_gap = float(strip_gap) * hm_ratio  # convert the gap into a ratio
        inner = outer[r, c].subgridspec(
            2, 1,
            height_ratios=[hm_ratio, strip_ratio],
            hspace=hm_to_strip_gap
        )
        ax_hm = fig.add_subplot(inner[0])
        ax_ins = fig.add_subplot(inner[1], sharex=ax_hm)

        try:
            mat = _fetch_metacell_region_matrix(
                hdata,
                metacell_id=m_id,
                chrom=chrom,
                start=start,
                end=end,
                resolution=resolution,
                base_on=base_on,
                balance=balance,
            )
            if mat is None:
                ax_hm.set_title(f"{m_id} (No data)")
                ax_hm.axis('off')
                ax_ins.axis('off')
                continue

            mat = np.nan_to_num(np.asarray(mat, dtype=float))
            if log1p:
                mat = np.log1p(mat)
            if fill_diagonal_zero:
                np.fill_diagonal(mat, 0)

            last_mappable = _plot_upper_triangle_rot45(
                ax_hm,
                mat,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            ax_hm.set_title(str(m_id), fontsize=10)

            n_bins = mat.shape[0]

            # Optional: compute IS on an extended interval, then crop to the target interval so its length matches the main plot
            # Extend by at least ins_window to reduce NaNs at the edges.
            flank_bins_effective = max(int(ins_flank_bins), int(ins_window))
            if flank_bins_effective > 0:
                ext_start = max(0, int(start - flank_bins_effective * resolution))
                ext_end = int(end + flank_bins_effective * resolution)
                ext_mat = _fetch_metacell_region_matrix(
                    hdata,
                    metacell_id=m_id,
                    chrom=chrom,
                    start=ext_start,
                    end=ext_end,
                    resolution=resolution,
                    base_on=base_on,
                    balance=balance,
                )

                if ext_mat is not None:
                    ext_mat = np.nan_to_num(np.asarray(ext_mat, dtype=float))
                    if log1p:
                        ext_mat = np.log1p(ext_mat)
                    if fill_diagonal_zero:
                        np.fill_diagonal(ext_mat, 0)

                    ins_ext = compute_insulation_score(ext_mat, window=ins_window, normalize=ins_normalize)
                    start_offset = int((start - ext_start) // resolution)
                    ins = ins_ext[start_offset:start_offset + n_bins]
                else:
                    ins = compute_insulation_score(mat, window=ins_window, normalize=ins_normalize)
            else:
                ins = compute_insulation_score(mat, window=ins_window, normalize=ins_normalize)

            # Fallback: make sure the IS length equals the heatmap diagonal length
            if len(ins) < n_bins:
                pad = np.full(n_bins - len(ins), np.nan)
                ins = np.concatenate([ins, pad])
            elif len(ins) > n_bins:
                ins = ins[:n_bins]

            # Fill edge NaNs so the strip does not look "shorter"
            ins = _fill_nan_nearest_1d(ins)

            # Show IS below as blocks with "one cell per bin"
            # Render with pcolormesh on bin edges so the x axis matches the plot above exactly
            x_edges = np.arange(n_bins + 1)
            y_edges = np.array([0.0, 1.0])
            ins_strip = ins[np.newaxis, :]
            last_ins_mappable = ax_ins.pcolormesh(
                x_edges,
                y_edges,
                ins_strip,
                shading='flat',
                cmap=ins_cmap,
                vmin=ins_vmin,
                vmax=ins_vmax,
                antialiased=False,
            )
            ax_ins.set_xlim(0, n_bins)
            ax_ins.set_ylim(0, 1)
            ax_ins.margins(x=0, y=0)
            ax_ins.tick_params(axis='x', labelbottom=False)
            ax_ins.set_yticks([])
            ax_ins.spines['top'].set_visible(False)
            ax_ins.spines['right'].set_visible(False)
            ax_ins.spines['left'].set_visible(False)
            ax_ins.set_ylabel('IS', fontsize=8, rotation=0, labelpad=8)

        except Exception:
            ax_hm.set_title(f"{m_id} (Error)")
            ax_hm.axis('off')
            ax_ins.axis('off')

    # Hide unused grid cells
    for j in range(len(m_ids), nrows * ncols):
        rr, cc = divmod(j, ncols)
        ax_empty = fig.add_subplot(outer[rr, cc])
        ax_empty.axis('off')

    if last_mappable is not None:
        cbar = fig.colorbar(last_mappable, ax=fig.axes, shrink=0.45, pad=0.01)
        cbar.ax.tick_params(labelsize=8)

    if last_ins_mappable is not None:
        # Add a separate horizontal colorbar for the IS strip so it is not confused with the main heatmap colorbar.
        cax_ins = fig.add_axes([0.12, 0.03, 0.35, 0.015])
        cbar_ins = fig.colorbar(last_ins_mappable, cax=cax_ins, orientation='horizontal')
        cbar_ins.ax.tick_params(labelsize=8)
        cbar_ins.set_label('IS', fontsize=8)

    fig.suptitle(
        f"Triangle Heatmap + Insulation | Cell Type: {cell_type} | {chrom}:{start}-{end} @ {resolution//1000}kb",
        y=1.01,
        fontsize=14,
        fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.98])

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_metacell_insulation_strips(
    hdata,
    chrom,
    start,
    end,
    resolution,
    balance=True,
    base_on='pair',
    cell_type_col='cell_type',
    metacell_order=None,
    ins_window=10,
    ins_normalize=True,
    ins_flank_bins=0,
    log1p=True,
    fill_diagonal_zero=True,
    ins_cmap='coolwarm',
    ins_vmin=None,
    ins_vmax=None,
    row_height=0.3,
    label_fontsize=9,
    show_colorbar=True,
    figsize=None,
    save_path=None,
    dpi=300,
):
    """
    Stack the insulation scores of multiple metacells into one heatmap.

    All rows form one matrix rendered with a single pcolormesh call, with no gaps between rows.
    Y-axis labels are cell types; rows of the same type share one centered label.

    Parameters
    ----------
    hdata : HiCData
        Data object with a metacells attribute.
    chrom, start, end, resolution : Genomic region parameters.
    balance : bool
        Whether to use the balanced matrix.
    base_on : str
        Matrix source.
    cell_type_col : str
        Column in hdata.metacells that stores cell types.
    metacell_order : list or None
        Ordered list of metacell ids (top to bottom).
        If None, sort automatically by grouping on cell_type_col.
    ins_window : int
        Insulation score window size (in bins).
    ins_normalize : bool
        Whether to normalize the insulation score.
    ins_flank_bins : int
        Number of extra flanking bins to reduce edge NaNs (at least ins_window is used).
    log1p : bool
        Whether to apply log1p when reading the matrix.
    fill_diagonal_zero : bool
        Whether to set the diagonal to zero.
    ins_cmap : str
        Colormap for the IS blocks.
    ins_vmin, ins_vmax : float or None
        Lower/upper bounds of the IS colormap; if None, inferred from the data range.
    row_height : float
        Height of each row (inches), default 0.3.
    label_fontsize : int
        Font size of the y-axis cell type labels.
    show_colorbar : bool
        Whether to show the colorbar.
    figsize : tuple or None
        Figure size; if None, inferred automatically.
    save_path : str or None
        Output path.
    dpi : int
        Output resolution (dpi).
    """
    if not hasattr(hdata, 'metacells'):
        raise ValueError("hdata has no metacells attribute; please check the data.")

    # Determine metacell order
    if metacell_order is not None:
        m_ids = list(metacell_order)
    else:
        if cell_type_col in hdata.metacells.columns:
            m_ids = hdata.metacells.sort_values(cell_type_col).index.tolist()
        else:
            m_ids = hdata.metacells.index.tolist()

    n_strips = len(m_ids)
    if n_strips == 0:
        print("No metacell available.")
        return

    # id -> cell type mapping
    id_to_ct = {}
    if cell_type_col in hdata.metacells.columns:
        id_to_ct = hdata.metacells[cell_type_col].to_dict()

    # Genomic parameters
    n_bins = int((end - start) // resolution)
    flank_bins_effective = max(int(ins_flank_bins), int(ins_window))
    ext_start = max(0, int(start - flank_bins_effective * resolution))
    ext_end = int(end + flank_bins_effective * resolution)
    start_offset = int((start - ext_start) // resolution)

    # Collect all IS into a matrix (n_strips x n_bins)
    all_ins = []
    for m_id in m_ids:
        try:
            ext_mat = _fetch_metacell_region_matrix(
                hdata, metacell_id=m_id, chrom=chrom,
                start=ext_start, end=ext_end, resolution=resolution,
                base_on=base_on, balance=balance,
            )
            if ext_mat is None:
                all_ins.append(np.full(n_bins, np.nan))
                continue
            ext_mat = np.nan_to_num(np.asarray(ext_mat, dtype=float))
            if log1p:
                ext_mat = np.log1p(ext_mat)
            if fill_diagonal_zero:
                np.fill_diagonal(ext_mat, 0)
            ins_ext = compute_insulation_score(ext_mat, window=ins_window, normalize=ins_normalize)
            ins = ins_ext[start_offset:start_offset + n_bins]
            if len(ins) < n_bins:
                ins = np.concatenate([ins, np.full(n_bins - len(ins), np.nan)])
            elif len(ins) > n_bins:
                ins = ins[:n_bins]
            ins = _fill_nan_nearest_1d(ins)
        except Exception:
            ins = np.full(n_bins, np.nan)
        all_ins.append(ins)

    mat2d = np.vstack(all_ins)  # shape: (n_strips, n_bins)

    # Global vmin/vmax
    if ins_vmin is None or ins_vmax is None:
        flat = mat2d[~np.isnan(mat2d)]
        if ins_vmin is None:
            ins_vmin = float(np.nanmin(flat)) if len(flat) else -1
        if ins_vmax is None:
            ins_vmax = float(np.nanmax(flat)) if len(flat) else 1

    # Figure size
    if figsize is None:
        fig_w = max(8, min(24, n_bins * 0.08))
        fig_h = max(2, n_strips * row_height + 1.0)
        figsize = (fig_w, fig_h)

    fig, ax = plt.subplots(figsize=figsize)

    x_edges = np.arange(n_bins + 1)
    y_edges = np.arange(n_strips + 1)  # 0..n_strips, each row takes 1 unit

    mappable = ax.pcolormesh(
        x_edges, y_edges, mat2d,
        shading='flat',
        cmap=ins_cmap,
        vmin=ins_vmin,
        vmax=ins_vmax,
        antialiased=False,
    )
    ax.set_xlim(0, n_bins)
    ax.set_ylim(0, n_strips)
    ax.margins(x=0, y=0)
    ax.invert_yaxis()  # first row on top

    # Y axis: group by cell type, one centered label per group
    ct_list = [id_to_ct.get(m, '') for m in m_ids]
    # Find the first/last row of each cell type group and compute the center
    group_ticks = []   # tick positions (row centers)
    group_labels = []  # labels
    i = 0
    while i < n_strips:
        ct = ct_list[i]
        j = i + 1
        while j < n_strips and ct_list[j] == ct:
            j += 1
        center = (i + j) / 2.0  # center (axis inverted, coordinates still run forward 0..n_strips)
        group_ticks.append(center)
        group_labels.append(ct if ct else str(m_ids[i]))
        i = j

    ax.set_yticks(group_ticks)
    ax.set_yticklabels(group_labels, fontsize=label_fontsize)
    ax.tick_params(axis='y', length=0)  # hide tick marks

    # Draw separator lines at cell type boundaries
    boundaries = set()
    for k in range(1, n_strips):
        if ct_list[k] != ct_list[k - 1]:
            boundaries.add(k)
    for b in boundaries:
        ax.axhline(b, color='white', linewidth=1.5, lw=1.5)

    # X-axis coordinates
    tick_positions = np.linspace(0, n_bins, min(10, n_bins + 1), dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        [f"{(start + t * resolution) // 1000}kb" for t in tick_positions],
        rotation=30, ha='right', fontsize=8,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_colorbar:
        cbar = fig.colorbar(mappable, ax=ax, shrink=0.5, pad=0.02)
        cbar.set_label('IS', fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        f"Insulation Score Heatmap | {chrom}:{start}-{end} @ {resolution // 1000}kb",
        fontsize=11, fontweight='bold',
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_basic_purity(hdata,figsize=(8, 6), save_path=None, dpi=300):
    """Visualization 1: basic purity bar plot"""
    purity_df = hdata.uns['purity_df']
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=figsize)
    sns.barplot(x='CellType', y='CellType_purity', data=purity_df)
    plt.xticks(rotation=45)
    plt.title('Basic Purity by Cell Type')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_views(hdata, label=None, ncols=3, save_path=None, dpi=300):
    """
    Plot UMAP scatter plots for multiple views, with the grid layout adapted to the number of views.
    
    Parameters:
    - hdata: HData object
    - label: an external label array or a column name in obs (optional).
    - ncols: number of plots per row, default 3.
    """
    # 1. Determine which labels to use
    if label is not None:
        if isinstance(label, str) and label in hdata.obs.columns:
            plot_labels = hdata.obs[label].values
        else:
            plot_labels = np.asarray(label)
    else:
        if hdata.obs.empty or 'label' not in hdata.obs:
            raise ValueError("label was not provided and hdata.obs has no default label.")
        plot_labels = hdata.obs['label'].values

    if len(plot_labels) != hdata.n_cells:
        raise ValueError(f"Length of the provided labels ({len(plot_labels)}) does not match the number of cells ({hdata.n_cells}).")

    # 2. Build the color mapping
    unique_labels = sorted(list(set(plot_labels)))
    palette = sns.color_palette("husl", len(unique_labels))
    color_map = {lbl: palette[i] for i, lbl in enumerate(unique_labels)}
    colors = [color_map[lbl] for lbl in plot_labels]
    
    # 3. Collect all views
    views = list(hdata.views_umap.keys())
    num_views = len(views)
    
    if num_views == 0:
        print("No UMAP data found (hdata.views_umap is empty).")
        return
        
    nrows = math.ceil(num_views / ncols)
    actual_ncols = min(num_views, ncols)
    
    fig, axes = plt.subplots(nrows, actual_ncols, figsize=(actual_ncols * 5, nrows * 5))
    
    if isinstance(axes, plt.Axes):
        axes = [axes]
    else:
        axes = axes.flatten()
        
    for i, res in enumerate(views):
        ax = axes[i]
        ax.scatter(hdata.views_umap[res][:,0], hdata.views_umap[res][:,1], c=colors, s=5)
        ax.set_title(f'View: {res}')
        
        # Turn off axis ticks for a cleaner plot
        ax.set_xticks([])
        ax.set_yticks([])
        
    # Hide unused subplots
    for j in range(num_views, len(axes)):
        axes[j].axis('off')

    # Add legend
    handles = [plt.Line2D([0], [0], marker='o', color='w', 
                          markerfacecolor=color_map[lbl], markersize=8, label=lbl) 
               for lbl in unique_labels]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()



def plot_depth_distribution(hdata, save_path=None, dpi=300):
    """
    Plot a histogram of the sequencing depth distribution.
    """
    if 'depth' not in hdata.obs:
        raise ValueError("Depth information is missing; please run tessera.pp.process_and_load(hdata) first")
        
    plt.figure(figsize=(8, 5))
    mean_depth = hdata.obs['depth'].mean()
    print(f'mean_depth:{mean_depth/1e7:.2f}M')
    
    sns.histplot(hdata.obs['depth'], bins=30, kde=True)
    plt.axvline(mean_depth, color='red', linestyle='--', label=f'Mean Depth: {mean_depth:.2f}')
    
    plt.title('Depth Distribution')
    plt.xlabel('Depth')
    plt.ylabel('Frequency')
    if 'save_path' in locals() and save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()

# ==========================================================
# 2. Visualization of core model results (wrappers around methods in the underlying plotting.py)
# ==========================================================



def plot_ep_score(hdata,figsize=(12, 6), save_path=None, dpi=300):
    """Visualization 3: bar plot of the final evaluation score EP_v2"""
    purity_df = hdata.uns['purity_df']
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=figsize)
    sns.barplot(x='CellType', y='EP_v2', data=purity_df)
    plt.xticks(rotation=45)
    plt.title('EP v2 Score by Cell Type (Corrected & Penalized)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_umap_assignment(hdata,resolution=None,  figsize=(7,7), save_path=None, dpi=300):
    """
    Visualization 4: single UMAP scatter plot (colored by the metacell ID assigned by the model)
    Note: this plot depends only on the model results and can be called before calculate_metrics
    """
    if resolution is None:
        raise ValueError("Please provide the resolution argument to select the corresponding UMAP coordinates")
    
    labels = hdata.obs['label'].values
    
    umap_coords = hdata.views_umap[_resolve_view_key(hdata, resolution, 'views_umap')]
    
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=figsize)
    sns.scatterplot(x=umap_coords[:, 0], y=umap_coords[:, 1], 
                    hue=labels, palette='tab20', s=5, legend=False, rasterized=True)
    plt.title("UMAP: Metacell Assignments")
    plt.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()





def plot_umap_comparison(hdata, resolution=None,  figsize=(14, 6), save_path=None, dpi=300):

        """
        Visualization 5: side-by-side UMAP comparison (left: smoothed predicted types; right: true single-cell types)
        """
        if resolution is None:
            raise ValueError("Please provide the resolution argument to select the corresponding UMAP coordinates")

        umap_coords = hdata.views_umap[_resolve_view_key(hdata, resolution, 'views_umap')]
        
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(1, 2, figsize=figsize)
        df = hdata.uns['eval_df_cache']
        
        # Get and sort all unique cell types so the left and right plots share one color mapping
        unified_hue_order = sorted(df['CellType'].dropna().unique())
   
        # Left: assigned metacell type
        sns.scatterplot(x=umap_coords[:, 0], y=umap_coords[:, 1], 
                        hue=df['meta_lb'], hue_order=unified_hue_order, 
                        palette='tab20', s=5, ax=ax[0], legend=False, rasterized=True)
        ax[0].set_title("UMAP: Metacell Imputed Cell Types")
      
        
        # Right: true single-cell type
        sns.scatterplot(x=umap_coords[:, 0], y=umap_coords[:, 1], 
                        hue=df['CellType'], hue_order=unified_hue_order, 
                        palette='tab20', s=5, ax=ax[1], legend=True, rasterized=True)
        ax[1].set_title("UMAP: Original Cell Types")

        
        # Put the legend on the right to avoid covering points
        ax[1].legend(loc='center left', bbox_to_anchor=(1, 0.5), markerscale=3)
        plt.tight_layout()
        if 'save_path' in locals() and save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.show()
 





def plot_metacell_sizes(hdata, figsize=(8, 6), bins=20, save_path=None, dpi=300):
    purity_df_ = hdata.uns['purity_df']
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=figsize)
    plt.hist(purity_df_['cell_num'], bins=bins, color='skyblue', edgecolor='black')
    plt.title('Distribution of Metacell Sizes')
    plt.xlabel('Number of Cells')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()
        
        



def plot_initialization(hdata, resolution=None, title="Initialization Waypoints",figsize=(8, 6), save_path=None, dpi=300):
    if resolution is None:
        raise ValueError("Please provide the resolution argument to select the corresponding UMAP coordinates")
    umap_coords = hdata.views_umap[_resolve_view_key(hdata, resolution, 'views_umap')]
    
    waypoints = hdata.model.waypoints
    
    plt.figure(figsize=figsize)
    plt.scatter(umap_coords[:, 0], umap_coords[:, 1], c='lightgrey', s=5, alpha=0.5, rasterized=True)
    wp_coords = umap_coords[waypoints, :]
    plt.scatter(wp_coords[:, 0], wp_coords[:, 1], c='red', s=60, edgecolors='black', linewidth=1, label='Initial Waypoints', zorder=10)
    plt.title(title)
    plt.axis('off')
    plt.legend()
    if 'save_path' in locals() and save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()

def plot_specific_metacell(hdata, metacell_id,resolution=None, figsize=(8, 6), save_path=None, dpi=300):
    if resolution is None:
        raise ValueError("Please provide the resolution argument to select the corresponding UMAP coordinates")
    labels = hdata.obs['metacell'].values
    umap_coords = hdata.views_umap[_resolve_view_key(hdata, resolution, 'views_umap')]
    indices = np.where(labels == metacell_id)[0]
    
    plt.figure(figsize=figsize)
    plt.scatter(umap_coords[:, 0], umap_coords[:, 1], c='lightgrey', s=5, alpha=0.3, label='Background')
    
    if len(indices) > 0:
        target_coords = umap_coords[indices]
        plt.scatter(target_coords[:, 0], target_coords[:, 1], c='red', s=20, label=f'Metacell {metacell_id}')
        center = np.mean(target_coords, axis=0)
        plt.scatter(center[0], center[1], c='black', marker='x', s=100, linewidth=2, label='Centroid')
        
    plt.title(f"Visual Diagnosis: Metacell {metacell_id}")
    plt.legend()
    if 'save_path' in locals() and save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()






def plot_metacells(hdata,resolution=None, title="Final Metacell Positions", min_size=50, max_size=500, show_idx=False, save_path=None, dpi=300):
    if resolution is None:
        raise ValueError("Please provide the resolution argument to select the corresponding UMAP coordinates")
    labels = hdata.obs['metacell']
    umap_coords = hdata.views_umap[_resolve_view_key(hdata, resolution, 'views_umap')]
    metacell_coords = []
    metacell_counts = []
    present_indices = np.unique(labels)
    
    for k in present_indices:
        indices = np.where(labels == k)[0]
        metacell_coords.append(np.mean(umap_coords[indices], axis=0))
        metacell_counts.append(len(indices))
    
    metacell_coords = np.array(metacell_coords)
    metacell_counts = np.array(metacell_counts)
    
    if len(metacell_counts) == 0:
        print("Warning: no active metacells found.")
        return

    if len(metacell_counts) > 1 and metacell_counts.max() > metacell_counts.min():
        norm_sizes = (metacell_counts - metacell_counts.min()) / (metacell_counts.max() - metacell_counts.min())
        plot_sizes = min_size + norm_sizes * (max_size - min_size)
    else:
        plot_sizes = np.full(len(metacell_counts), (min_size + max_size) / 2)

    plt.figure(figsize=(10, 8))
    plt.scatter(umap_coords[:, 0], umap_coords[:, 1], c='lightgrey', s=5, alpha=0.5, rasterized=True)
    plt.scatter(metacell_coords[:, 0], metacell_coords[:, 1], 
                c='blue', s=plot_sizes, edgecolors='white', linewidth=1, alpha=0.8, zorder=10)
    
    min_c = metacell_counts.min()
    max_c = metacell_counts.max()
    mid_c = int((min_c + max_c) / 2)
    legend_sizes = [min_size, (min_size+max_size)/2, max_size]
    legend_labels = [f'{min_c} cells', f'{mid_c} cells', f'{max_c} cells']
    
    handles = []
    for s, l in zip(legend_sizes, legend_labels):
        handles.append(plt.scatter([], [], c='blue', alpha=0.8, s=s, edgecolors='white', label=l))
    handles.append(plt.scatter([], [], c='lightgrey', s=20, label='Single Cells'))
    
    plt.legend(handles=handles, title="Metacell Size (Count)", loc='center left', bbox_to_anchor=(1, 0.5), labelspacing=1.5, borderpad=1)
    
    if show_idx:
        for i, k in enumerate(present_indices):
            plt.text(metacell_coords[i, 0], metacell_coords[i, 1], str(k), 
                        fontsize=10, ha='center', va='center', color='black', fontweight='bold', zorder=20)
    
    plt.title(f"{title}\n(Metacells: {len(metacell_coords)}, Count Range: {min_c}-{max_c})")
    plt.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_metacells2(hdata, resolution=None, title="Final Metacell Positions", min_size=50, max_size=500, show_idx=False, show_count=False, label_col='label', cell_alpha=0.3, metacell_alpha=0.8, save_path=None, dpi=300):
    """
    Show metacell positions on the UMAP colored by the dominant cell type (dominant label),
    and color the underlying single cells as well.
    """
    if resolution is None:
        raise ValueError("Please provide the resolution argument to select the corresponding UMAP coordinates")
    labels = hdata.obs['metacell']
    umap_coords = hdata.views_umap[_resolve_view_key(hdata, resolution, 'views_umap')]
    metacell_coords = []
    metacell_counts = []
    metacell_dominant_labels = []
    present_indices = np.unique(labels)
    
    import pandas as pd
    has_labels = False
    if label_col in hdata.obs.columns:
        cell_labels = hdata.obs[label_col].values
        has_labels = True
        
    for k in present_indices:
        indices = np.where(labels == k)[0]
        metacell_coords.append(np.mean(umap_coords[indices], axis=0))
        metacell_counts.append(len(indices))
        if has_labels:
            dom_label = pd.Series(cell_labels[indices]).value_counts().index[0]
            metacell_dominant_labels.append(dom_label)
        else:
            metacell_dominant_labels.append("Unknown")
            
    metacell_coords = np.array(metacell_coords)
    metacell_counts = np.array(metacell_counts)
    
    if len(metacell_counts) == 0:
        print("Warning: no active metacells found.")
        return

    if len(metacell_counts) > 1 and metacell_counts.max() > metacell_counts.min():
        norm_sizes = (metacell_counts - metacell_counts.min()) / (metacell_counts.max() - metacell_counts.min())
        plot_sizes = min_size + norm_sizes * (max_size - min_size)
    else:
        plot_sizes = np.full(len(metacell_counts), (min_size + max_size) / 2)

    plt.figure(figsize=(10, 8))
    
    # Prepare the color mapping first
    mc_colors = ['blue'] * len(metacell_coords)
    cell_colors_list = 'lightgrey'
    handles = []
    
    if has_labels:
        if 'eval_df_cache' in hdata.uns:
            unified_hue_order = sorted(hdata.uns['eval_df_cache']['CellType'].dropna().unique())
        else:
            unified_hue_order = sorted(pd.Series(cell_labels).dropna().unique())
            
        palette = sns.color_palette('tab20', n_colors=len(unified_hue_order))
        color_map = {lbl: palette[i] for i, lbl in enumerate(unified_hue_order)}
        
        mc_colors = [color_map.get(lbl, 'blue') for lbl in metacell_dominant_labels]
        cell_colors_list = [color_map.get(lbl, 'lightgrey') for lbl in cell_labels]
        
        # Add category legend
        for lbl in unified_hue_order:
            handles.append(plt.scatter([], [], c=[color_map[lbl]], s=100, edgecolors='none', linewidth=0, label=lbl))
        # blank separator
        handles.append(plt.scatter([], [], c='white', s=0, label=''))

    # Draw the underlying single cells
    plt.scatter(umap_coords[:, 0], umap_coords[:, 1], c=cell_colors_list, s=5, alpha=cell_alpha, rasterized=True, edgecolors='none', linewidth=0)

    # Draw the metacells on top
    plt.scatter(metacell_coords[:, 0], metacell_coords[:, 1],
            c=mc_colors, s=plot_sizes, edgecolors='none', linewidths=0, alpha=metacell_alpha, zorder=10)
    min_c = metacell_counts.min()
    max_c = metacell_counts.max()
    mid_c = int((min_c + max_c) / 2)
    legend_sizes = [min_size, (min_size+max_size)/2, max_size]
    legend_labels = [f'{min_c} cells', f'{mid_c} cells', f'{max_c} cells']
    
    # Size legend
    for s, l in zip(legend_sizes, legend_labels):
        handles.append(plt.scatter([], [], c='gray', alpha=0.8, s=s, edgecolors='none', linewidth=0, label=l))
    handles.append(plt.scatter([], [], c='lightgrey', s=20, edgecolors='none', linewidth=0, label='Single Cells'))
    
    plt.legend(handles=handles, title="Metacell Legend", loc='center left', bbox_to_anchor=(1, 0.5), labelspacing=1.0, borderpad=1)
    
    if show_idx:
        for i, k in enumerate(present_indices):
            plt.text(metacell_coords[i, 0], metacell_coords[i, 1], str(k), 
                        fontsize=10, ha='center', va='center', color='black', fontweight='bold', zorder=20)
    elif show_count:
        for i, cnt in enumerate(metacell_counts):
            plt.text(metacell_coords[i, 0], metacell_coords[i, 1], str(cnt),
                        fontsize=8, ha='center', va='center', color='black', fontweight='bold', zorder=20)
    
    plt.title(f"{title}\n(Metacells: {len(metacell_coords)}, Count Range: {min_c}-{max_c})")
    plt.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_metacell_heatmap(hdata, metacell_id, chrom, start, end, resolution, balance=True, base_on='pair', cmap='Reds', vmin=None, vmax=None,log1p=True,fill_diagonal_zero=True,save_path=None, dpi=300, **kwargs):
    """
    Plot a high-resolution Hi-C heatmap of a single metacell in the given region.
    
    Parameters:
    - hdata: core data object
    - metacell_id: ID of the target metacell (string or number; cast to match)
    - chrom: chromosome name (e.g. 'chr1')
    - start: start position (bp)
    - end: end position (bp)
    - resolution: resolution
    - base_on: 'pair' (read from mcool) or 'mat' (read the views_mat aggregation result directly)
    - balance: whether to use the balanced matrix (bool; only applies to 'pair' mode)
    """
    if base_on == 'pair':
        if 'mcool' not in hdata.metacell_data or metacell_id not in hdata.metacell_data['mcool']:
            raise ValueError(f"Metacell '{metacell_id}' has no mcool record. Please make sure aggregate_metacell_pairs has been run.")
            
        mcool_path = hdata.metacell_data['mcool'][metacell_id]
        try:
            uri = f"{mcool_path}::/resolutions/{resolution}"
            clr = cooler.Cooler(uri)
            mat = clr.matrix(balance=balance).fetch((chrom, start, end))
        except Exception as e:
            raise ValueError(f"Cannot read resolution {resolution} from the mcool file. Make sure the pair pipeline initialized this resolution. Details: {e}")
            
    elif base_on in ['mat', 'mat_redist', 'mat_consensus', 'mat_EM']:
        dict_key = base_on
        mat_store = hdata.metacell_data.get(dict_key, {})
        hic_res = f"hic_{resolution}"
        str_res = hic_res if hic_res in mat_store else str(resolution)
        if dict_key not in hdata.metacell_data or str_res not in hdata.metacell_data[dict_key]:
            raise ValueError(f"No {base_on}-aggregated data found at resolution {resolution}. Please run the corresponding aggregation function first.")

        mcool_dict = hdata.metacell_data[dict_key][str_res]
        if metacell_id not in mcool_dict:
             raise ValueError(f"Metacell '{metacell_id}' has no {base_on} aggregation record.")
             
        if chrom not in mcool_dict[metacell_id]:
             raise ValueError(f"No aggregated matrix found for chromosome {chrom}.")
             
        whole_chrom_mat = mcool_dict[metacell_id][chrom]
        start_bin = int(start // resolution)
        end_bin = int(np.ceil(end / resolution))
        
        max_bins = whole_chrom_mat.shape[0]
        start_bin = max(0, start_bin)
        end_bin = min(max_bins, end_bin)
        
        mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin].toarray()
    else:
        raise ValueError("base_on must be 'pair' or 'mat'")

    mat = np.nan_to_num(mat) # replace NaN with 0
    if log1p:
        mat = np.log1p(mat)
    if fill_diagonal_zero:
        np.fill_diagonal(mat, 0)
    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal') # force square aspect
    
    if vmax is None:
        if vmin is None:
            sns.heatmap(mat,cmap='Reds',cbar=True,ax=ax)
        else:
            sns.heatmap(mat,cmap='Reds',cbar=True,ax=ax,vmin=vmin)
    else:
        if vmin is None:
            sns.heatmap(mat,cmap='Reds',cbar=True,ax=ax,vmax=vmax)
        else:
            sns.heatmap(mat,cmap='Reds',cbar=True,ax=ax,vmin=vmin,vmax=vmax)
    
    # Add decorations
    ax.set_title(f"Metacell: {metacell_id}\n{chrom}:{start}-{end} @ {resolution//1000}kb", pad=15)
    ax.set_xlabel("Genomic Bins")
    ax.set_ylabel("Genomic Bins")

    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()
    return mat

def plot_cell_of_metacell_heatmap(hdata, metacell_id, cell_id, chrom, start, end, resolution, balance=True, base_on='pair', cmap='Reds', vmin=None, vmax=None, log1p=True, fill_diagonal_zero=True, save_path=None, dpi=300, **kwargs):
    """
    Plot a high-resolution Hi-C heatmap of a single original cell within the given metacell.
    
    Parameters:
    - hdata: core data object
    - metacell_id: ID of the target metacell (used for validation if recorded in hdata.obs; otherwise only shown in the title)
    - cell_id: ID of the target single cell (index position or name in hdata.obs.index)
    - other parameters are the same as in plot_metacell_heatmap
    """
    mat = None
    if base_on == 'pair':
        # Try to find an existing single-cell cool/mcool file
        # If cell_id is an integer index, infer the corresponding file name from the file order in hdata.data_dir
        cell_name = str(cell_id)
        if isinstance(cell_id, int) or str(cell_id).isdigit():
            idx = int(cell_id)
            import os
            from ..pp.pp_code import _collect_pair_files
            # Same file list and order as preprocessing
            all_files = [os.path.basename(f) for f in _collect_pair_files(hdata.data_dir)]
            if idx < len(all_files):
                cell_name = all_files[idx].split('.pairs')[0]
        
        # Search the relevant directories for a matching mcool/cool file
        mcool_path = None
        import os
        search_dirs = [hdata.data_dir, hdata.output_dir]
        for s_dir in search_dirs:
            if not os.path.exists(s_dir): continue
            for root, _, files in os.walk(s_dir):
                for f in files:
                    if f.endswith('.mcool') or f.endswith('.cool'):
                        if cell_name in f or str(cell_id) in f:
                            mcool_path = os.path.join(root, f)
                            break
                if mcool_path: break
            if mcool_path: break
            
        if not mcool_path:
            raise ValueError(f"No .mcool or .cool file found for single cell '{cell_id}'; please make sure the file has been generated or use base_on='mat'.")
            
        try:
            import cooler
            if mcool_path.endswith('.mcool'):
                uri = f"{mcool_path}::/resolutions/{resolution}"
            else:
                uri = f"{mcool_path}::/resolutions/{resolution}"
                if not cooler.fileops.is_multires_file(mcool_path):
                    uri = mcool_path
            clr = cooler.Cooler(uri)
            mat = clr.matrix(balance=balance).fetch((chrom, start, end))
        except Exception as e:
            raise ValueError(f"Cannot read data from file {mcool_path}. Details: {e}")
            
    elif base_on in ['mat', 'mat_redist', 'mat_consensus']:
        if not hdata.views_mat:
            raise ValueError("hdata.views_mat is empty; please make sure preprocessing has been run.")
        _vk = _resolve_view_key(hdata, resolution, 'views_mat')
        if chrom not in hdata.views_mat[_vk]:
            raise ValueError(f"No views_mat data found for chromosome {chrom}.")
            
        try:
            cell_idx = hdata.obs.index.get_loc(cell_id)
        except KeyError:
            if isinstance(cell_id, int) and cell_id < len(hdata.obs):
                cell_idx = cell_id
            else:
                raise ValueError(f"Cell ID '{cell_id}' is not in hdata.obs.index.")
                
        whole_chrom_mat = hdata.views_mat[_vk][chrom][cell_idx]
        start_bin = int(start // resolution)
        end_bin = int(np.ceil(end / resolution))
        max_bins = whole_chrom_mat.shape[0]
        start_bin = max(0, start_bin)
        end_bin = min(max_bins, end_bin)
        
        # hdata.views_mat usually holds sparse matrices; convert to dense and slice
        import scipy.sparse as sp
        if sp.issparse(whole_chrom_mat):
            mat = whole_chrom_mat.tocsr()[start_bin:end_bin, start_bin:end_bin].toarray()
        else:
            mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin]
    else:
        raise ValueError("base_on must be 'pair' or 'mat'")

    mat = np.nan_to_num(mat)
    if log1p:
        mat = np.log1p(mat)
    if fill_diagonal_zero:
        np.fill_diagonal(mat, 0)
        
    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal')
    
    if vmax is None:
        if vmin is None:
            sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax)
        else:
            sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin)
    else:
        if vmin is None:
            sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax, vmax=vmax)
        else:
            sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin, vmax=vmax)
    
    ax.set_title(f"Metacell: {metacell_id} | Cell: {cell_id}\n{chrom}:{start}-{end} @ {resolution//1000}kb", pad=15)
    ax.set_xlabel("Genomic Bins")
    ax.set_ylabel("Genomic Bins")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()
    return mat


def plot_celltype_heatmaps(hdata, cell_type, chrom, start, end, resolution, 
                            balance=True, base_on='pair', ncols=4, 
                            cell_type_col='cell_type', cmap='Reds',
                            log1p=True, fill_diagonal_zero=True,
                             vmax=None, vmin=None, save_path=None, dpi=300):
    """
    Plot Hi-C heatmaps of all metacells of the given cell type (in a grid).
    
    Parameters:
    - hdata: core data object
    - cell_type: name of the target cell type
    - chrom: chromosome name
    - start: start position
    - end: end position
    - resolution: resolution
    - base_on: 'pair' (read from mcool) or 'mat' (read the views_mat aggregation result directly)
    - balance: whether to use the balanced matrix
    - ncols: number of plots per grid row
    - cell_type_col: column in hdata.metacell_obs that records cell types, default 'cell_type'
    """
    # 1. Get all metacell IDs of the given cell type
    if not hasattr(hdata, 'metacells') or cell_type_col not in hdata.metacells.columns:
        raise ValueError(f"hdata.metacells has no column '{cell_type_col}'; please check the name of the column that stores cell types.")
        
    target_obs = hdata.metacells[hdata.metacells[cell_type_col] == cell_type]
    m_ids = target_obs.index.tolist()
    
    if not m_ids:
        print(f"No metacell found with cell type '{cell_type}'; please check that the name is correct.")
        return
        
    print(f"Found {len(m_ids)} metacells of type '{cell_type}', rendering...")
    
    # 2. Initialize the grid canvas
    nrows = math.ceil(len(m_ids) / ncols)
    # Scale the canvas with the number of rows and columns so each subplot is visually square
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    
    if isinstance(axes, plt.Axes):
        axes = [axes] # single-subplot case
    else:
        axes = axes.flatten() # flatten for easy iteration
        
    # 3. Render each subplot
    for i, m_id in enumerate(m_ids):
        ax = axes[i]
        ax.set_aspect('equal') # force a strictly square coordinate system inside the subplot
        
        try:
            if base_on == 'pair':
                if m_id not in hdata.metacell_data.get('mcool', {}):
                    ax.set_title(f"{m_id}\n(No mcool data)")
                    ax.axis('off')
                    continue
                mcool_path = hdata.metacell_data['mcool'][m_id]
                uri = f"{mcool_path}::/resolutions/{resolution}"
                clr = cooler.Cooler(uri)
                mat = clr.matrix(balance=balance).fetch((chrom, start, end))
                
            elif base_on in ['mat', 'mat_redist', 'mat_consensus', 'mat_EM']:
                dict_key = base_on
                mat_store = hdata.metacell_data.get(dict_key, {})
                hic_res = f"hic_{resolution}"
                str_res = hic_res if hic_res in mat_store else str(resolution)
                if dict_key not in hdata.metacell_data or str_res not in hdata.metacell_data[dict_key]:
                    raise ValueError(f"No {base_on}-aggregated data found at this resolution.")
                mcool_dict = hdata.metacell_data[dict_key][str_res]
                if m_id not in mcool_dict or chrom not in mcool_dict[m_id]:
                    ax.set_title(f"{m_id}\n(No mat data)")
                    ax.axis('off')
                    continue
                
                whole_chrom_mat = mcool_dict[m_id][chrom]
                start_bin = int(start // resolution)
                end_bin = int(np.ceil(end / resolution))
                max_bins = whole_chrom_mat.shape[0]
                start_bin, end_bin = max(0, start_bin), min(max_bins, end_bin)
                mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin].toarray()
            else:
                raise ValueError("base_on must be 'pair' or 'mat'")

            mat = np.nan_to_num(mat)
            if log1p:
                mat = np.log1p(mat)
            if fill_diagonal_zero:
                np.fill_diagonal(mat, 0)

            if vmax is None:
                if vmin is None:
                    sns.heatmap(mat,cmap=cmap,cbar=True,ax=ax)
                else:
                    sns.heatmap(mat,cmap=cmap,cbar=True,ax=ax,vmin=vmin)
            else:
                if vmin is None:
                    sns.heatmap(mat,cmap=cmap,cbar=True,ax=ax,vmax=vmax)
                else:
                    sns.heatmap(mat,cmap=cmap,cbar=True,ax=ax,vmin=vmin,vmax=vmax)
            
            
            ax.set_title(m_id)
            
            # Turn off redundant axis ticks in the multi-panel figure for a clean look
            ax.set_xticks([])
            ax.set_yticks([])
        except Exception as e:
            ax.set_title(f"{m_id}\n(Error)")
            ax.axis('off')
            
    # 4. Hide unused empty subplots
    for j in range(len(m_ids), len(axes)):
        axes[j].axis('off')
        
    # Set the main title
    plt.suptitle(f"Cell Type: {cell_type} | Region: {chrom}:{start}-{end} @ {resolution//1000}kb", 
                 y=1.02, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()

def plot_metacell_region(hdata, chrom, start, end, resolution, celltype=None, 
                         balance=True, base_on='pair', ncols=4, named_on=None,
                         cell_type_col='cell_type', cmap='Reds',
                         log1p=True, fill_diagonal_zero=True,
                         vmax=None, vmin=None, save_path=None, dpi=300, **kwargs):
    """
    Plot metacell Hi-C heatmaps for the given region (in a grid).
    
    Parameters:
    - hdata: core data object
    - chrom: chromosome name
    - start: start position
    - end: end position
    - resolution: resolution
    - celltype: name of the target cell type. If given, only metacells of this cell type are plotted; otherwise all metacells are plotted.
    - base_on: 'pair' (read from mcool) or 'mat' (read the views_mat aggregation result directly)
    - balance: whether to use the balanced matrix
    - ncols: number of plots per grid row
    - named_on: if given, use this column of hdata.metacells for the subplot titles
    - cell_type_col: column in hdata.metacells that records cell types, default 'cell_type'
    """
    # 1. Get the metacell IDs to plot
    if celltype is not None:
        if not hasattr(hdata, 'metacells') or cell_type_col not in hdata.metacells.columns:
            raise ValueError(f"hdata.metacells has no column '{cell_type_col}'; please check the name of the column that stores cell types.")
            
        target_obs = hdata.metacells[hdata.metacells[cell_type_col] == celltype]
        m_ids = target_obs.index.tolist()
        if not m_ids:
            print(f"No metacell found with cell type '{celltype}'; please check that the name is correct.")
            return
        title_prefix = f"Cell Type: {celltype}"
    else:
        # plot all metacells
        if hasattr(hdata, 'metacells'):
            m_ids = hdata.metacells.index.tolist()
        elif base_on == 'pair' and 'mcool' in hdata.metacell_data:
            m_ids = list(hdata.metacell_data['mcool'].keys())
        elif base_on in ['mat', 'mat_redist', 'mat_consensus', 'mat_EM']:
            mat_store = hdata.metacell_data.get(base_on, {})
            hic_res = f"hic_{resolution}"
            str_res = hic_res if hic_res in mat_store else str(resolution)
            if base_on in hdata.metacell_data and str_res in hdata.metacell_data[base_on]:
                m_ids = list(hdata.metacell_data[base_on][str_res].keys())
            else:
                m_ids = []
        else:
            m_ids = []
            
        if not m_ids:
            print("No metacell data found.")
            return
        title_prefix = "All Metacells"
        
    print(f"Found {len(m_ids)} metacells, rendering...")
    
    if len(m_ids) > 100:
        print(f"Warning: number of metacells ({len(m_ids)}) exceeds 100; plotting may be slow.")
        
    # 2. Initialize the grid canvas
    nrows = math.ceil(len(m_ids) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    
    if isinstance(axes, plt.Axes):
        axes = [axes] # single-subplot case
    else:
        axes = axes.flatten() # flatten for easy iteration
        
    # 3. Render each subplot
    for i, m_id in enumerate(m_ids):
        ax = axes[i]
        ax.set_aspect('equal') # force a strictly square coordinate system inside the subplot
        
        try:
            if base_on == 'pair':
                if m_id not in hdata.metacell_data.get('mcool', {}):
                    ax.set_title(f"{m_id}\n(No mcool data)")
                    ax.axis('off')
                    continue
                mcool_path = hdata.metacell_data['mcool'][m_id]
                uri = f"{mcool_path}::/resolutions/{resolution}"
                clr = cooler.Cooler(uri)
                mat = clr.matrix(balance=balance).fetch((chrom, start, end))
                
            elif base_on in ['mat', 'mat_redist', 'mat_consensus', 'mat_EM']:
                dict_key = base_on
                mat_store = hdata.metacell_data.get(dict_key, {})
                hic_res = f"hic_{resolution}"
                str_res = hic_res if hic_res in mat_store else str(resolution)
                if dict_key not in hdata.metacell_data or str_res not in hdata.metacell_data[dict_key]:
                    raise ValueError(f"No {base_on}-aggregated data found at this resolution.")
                mcool_dict = hdata.metacell_data[dict_key][str_res]
                if m_id not in mcool_dict or chrom not in mcool_dict[m_id]:
                    ax.set_title(f"{m_id}\n(No {base_on} data)")
                    ax.axis('off')
                    continue
                
                whole_chrom_mat = mcool_dict[m_id][chrom]
                start_bin = int(start // resolution)
                end_bin = int(np.ceil(end / resolution))
                max_bins = whole_chrom_mat.shape[0]
                start_bin, end_bin = max(0, start_bin), min(max_bins, end_bin)
                
                import scipy.sparse as sp
                if sp.issparse(whole_chrom_mat):
                    mat = whole_chrom_mat.tocsr()[start_bin:end_bin, start_bin:end_bin].toarray()
                else:
                    mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin]
            else:
                raise ValueError("base_on must be 'pair' or 'mat'")

            mat = np.nan_to_num(mat)
            if log1p:
                mat = np.log1p(mat)
            if fill_diagonal_zero:
                np.fill_diagonal(mat, 0)

            if vmax is None:
                if vmin is None:
                    sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax)
                else:
                    sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin)
            else:
                if vmin is None:
                    sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax, vmax=vmax)
                else:
                    sns.heatmap(mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin, vmax=vmax)
            if named_on is not None and hasattr(hdata, 'metacells') and named_on in hdata.metacells.columns:
                m_name = hdata.metacells.loc[m_id, named_on]
                ax.set_title(f"{m_id} ({m_name})")
            else:
                ax.set_title(m_id)
            
            # Turn off redundant axis ticks in the multi-panel figure for a clean look
            ax.set_xticks([])
            ax.set_yticks([])
        except Exception as e:
            ax.set_title(f"{m_id}\n(Error)")
            ax.axis('off')
            
    # 4. Hide unused empty subplots
    for j in range(len(m_ids), len(axes)):
        axes[j].axis('off')
        
    # Set the main title
    plt.suptitle(f"{title_prefix} | Region: {chrom}:{start}-{end} @ {resolution//1000}kb", 
                 y=1.02, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()

# ==========================================================
# 3. Structure-enhanced visualization (first-principle O/E correction)
# ==========================================================

from scipy.ndimage import gaussian_filter1d

def _calculate_oe(mat, log2_transform=True, pseudocount=1.0, mask_threshold=0.05):
    """
    Core algorithm for computing the Observed/Expected (O/E) matrix.
    Adds [Gaussian smoothing of the distance-decay curve] and [masking of low-coverage bad bins], which remove the jagged stripes parallel to the diagonal and the blue cross-shaped bands caused by sparse data.
    """
    n = mat.shape[0]
    
    # 1. Bad-bin detection (unmappable bins with extremely low coverage must be masked; otherwise O/E amplifies them into blue cross-shaped stripes)
    cov = np.sum(mat, axis=1) + np.sum(mat, axis=0)
    bad_bins = cov < (np.mean(cov) * mask_threshold)
    
    # 2. Compute the 1D expected distance-decay curve (because of single-cell sparsity, the raw curve fluctuates wildly at long distances if used as is!)
    raw_expected_curve = np.zeros(n)
    for d in range(n):
        diag_val = np.diag(mat, d)
        valid_vals = diag_val[diag_val > 0]
        if len(valid_vals) > 0:
            raw_expected_curve[d] = np.mean(valid_vals)
        else:
            raw_expected_curve[d] = 0.0
            
    # --- Key fix ---
    # Single-cell sparsity makes raw_expected_curve jump up and down at large genomic distances (e.g. one diagonal averages 2 contacts, the next suddenly 0, the one after that 3).
    # Unless this 1D curve is smoothed, the fluctuation projected to 2D turns into [many thin stripes parallel to the main diagonal]!!!
    smoothed_curve = gaussian_filter1d(raw_expected_curve, sigma=3.0)
    smoothed_curve[smoothed_curve < 0] = 0 # prevent negative values after smoothing
            
    expected = np.zeros_like(mat, dtype=float)
    for d in range(n):
        val = smoothed_curve[d]
        np.fill_diagonal(expected[d:], val)
        if d != 0:
            np.fill_diagonal(expected[:, d:], val)
            
    # Compute (O + p) / (E + p) with pseudocount smoothing
    oe_mat = (mat + pseudocount) / (expected + pseudocount)
    
    # 3. Paint the bad bins detected above white (set to 1.0, which becomes 0 after log2 and shows as an unobtrusive white gap in RdBu)
    oe_mat[bad_bins, :] = 1.0
    oe_mat[:, bad_bins] = 1.0
    
    if log2_transform:
        oe_mat = np.log2(oe_mat)
        
    return oe_mat

def plot_metacell_heatmap_enhanced(hdata, metacell_id, chrom, start, end, resolution, balance=True, base_on='pair', cmap='RdBu_r', vmin=-2, vmax=2, save_path=None, dpi=300, **kwargs):
    """
    [Enhanced version] High-resolution Hi-C heatmap of a single cell/metacell with O/E background correction.
    (Keeps the original data loading; adds O/E filtering to remove the red distance-decay haze so TADs and core structures are clearer)
    """
    if base_on == 'pair':
        if 'mcool' not in hdata.metacell_data or metacell_id not in hdata.metacell_data['mcool']:
            raise ValueError(f"Metacell '{metacell_id}' has no mcool record. Please make sure aggregate_metacell_pairs has been run.")
            
        mcool_path = hdata.metacell_data['mcool'][metacell_id]
        try:
            uri = f"{mcool_path}::/resolutions/{resolution}"
            clr = cooler.Cooler(uri)
            mat = clr.matrix(balance=balance).fetch((chrom, start, end))
        except Exception as e:
            raise ValueError(f"Cannot read resolution {resolution} from the mcool file. Make sure the pair pipeline initialized this resolution. Details: {e}")
            
    elif base_on in ['mat', 'mat_redist', 'mat_consensus', 'mat_EM']:
        dict_key = base_on
        mat_store = hdata.metacell_data.get(dict_key, {})
        hic_res = f"hic_{resolution}"
        str_res = hic_res if hic_res in mat_store else str(resolution)
        if dict_key not in hdata.metacell_data or str_res not in hdata.metacell_data[dict_key]:
            raise ValueError(f"No {base_on}-aggregated data found at resolution {resolution}. Please run the corresponding aggregation function first.")

        mcool_dict = hdata.metacell_data[dict_key][str_res]

        # Robust type handling: tolerate an int input when the dict keys are str, or vice versa
        if metacell_id not in mcool_dict and str(metacell_id) in mcool_dict:
            metacell_id = str(metacell_id)
        elif type(metacell_id) is str and metacell_id.isdigit() and int(metacell_id) in mcool_dict:
            metacell_id = int(metacell_id)
            
        if metacell_id not in mcool_dict:
             raise ValueError(f"No mat aggregation record found for metacell '{metacell_id}'. IDs currently in memory: {list(mcool_dict.keys())}")
             
        if chrom not in mcool_dict[metacell_id]:
             raise ValueError(f"No aggregated matrix found for chromosome {chrom}.")
             
        whole_chrom_mat = mcool_dict[metacell_id][chrom]
        start_bin = int(start // resolution)
        end_bin = int(np.ceil(end / resolution))
        
        max_bins = whole_chrom_mat.shape[0]
        start_bin = max(0, start_bin)
        end_bin = min(max_bins, end_bin)
        
        mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin].toarray()
    else:
        raise ValueError("base_on must be 'pair' or 'mat'")

    mat = np.nan_to_num(mat) 
    
    # ======== Core structure enhancement step ========
    # Use O/E matrix correction instead of the original log1p to remove the background that masks structure
    oe_mat = _calculate_oe(mat, log2_transform=True)
    oe_mat = np.nan_to_num(oe_mat)
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal')
    
    # O/E matrix uses a diverging colormap centered at 0 (red = above expected, blue = below expected)
    sns.heatmap(oe_mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin, vmax=vmax, center=0.0)
    
    ax.set_title(f"Metacell (O/E Enhanced): {metacell_id}\n{chrom}:{start}-{end} @ {resolution//1000}kb", pad=15)
    ax.set_xlabel("Genomic Bins")
    ax.set_ylabel("Genomic Bins")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()
    return oe_mat

def plot_cell_of_metacell_heatmap_enhanced(hdata, metacell_id, cell_id, chrom, start, end, resolution, balance=True, base_on='pair', cmap='RdBu_r', vmin=-2, vmax=2, save_path=None, dpi=300, **kwargs):
    """
    [Enhanced version] High-resolution Hi-C heatmap of a single original cell within the given metacell, with O/E background correction.
    """
    mat = None
    if base_on == 'pair':
        cell_name = str(cell_id)
        if isinstance(cell_id, int) or str(cell_id).isdigit():
            idx = int(cell_id)
            import os
            from ..pp.pp_code import _collect_pair_files
            # Same file list and order as preprocessing
            all_files = [os.path.basename(f) for f in _collect_pair_files(hdata.data_dir)]
            if idx < len(all_files):
                cell_name = all_files[idx].split('.pairs')[0]
        
        mcool_path = None
        import os
        search_dirs = [hdata.data_dir, hdata.output_dir]
        for s_dir in search_dirs:
            if not os.path.exists(s_dir): continue
            for root, _, files in os.walk(s_dir):
                for f in files:
                    if f.endswith('.mcool') or f.endswith('.cool'):
                        if cell_name in f or str(cell_id) in f:
                            mcool_path = os.path.join(root, f)
                            break
                if mcool_path: break
            if mcool_path: break
            
        if not mcool_path:
            raise ValueError(f"No .mcool or .cool file found for single cell '{cell_id}'; please make sure the file has been generated or use base_on='mat'.")
            
        try:
            import cooler
            if mcool_path.endswith('.mcool'):
                uri = f"{mcool_path}::/resolutions/{resolution}"
            else:
                uri = f"{mcool_path}::/resolutions/{resolution}"
                if not cooler.fileops.is_multires_file(mcool_path):
                    uri = mcool_path
            clr = cooler.Cooler(uri)
            mat = clr.matrix(balance=balance).fetch((chrom, start, end))
        except Exception as e:
            raise ValueError(f"Cannot read data from file {mcool_path}. Details: {e}")
            
    elif base_on == 'mat' or base_on == 'mat_redist':
        if not hdata.views_mat:
            raise ValueError("hdata.views_mat is empty; please make sure preprocessing has been run.")
        _vk = _resolve_view_key(hdata, resolution, 'views_mat')
        if chrom not in hdata.views_mat[_vk]:
            raise ValueError(f"No views_mat data found for chromosome {chrom}.")
            
        try:
            cell_idx = hdata.obs.index.get_loc(cell_id)
        except KeyError:
            if isinstance(cell_id, int) and cell_id < len(hdata.obs):
                cell_idx = cell_id
            else:
                raise ValueError(f"Cell ID '{cell_id}' is not in hdata.obs.index.")
                
        whole_chrom_mat = hdata.views_mat[_vk][chrom][cell_idx]
        start_bin = int(start // resolution)
        end_bin = int(np.ceil(end / resolution))
        max_bins = whole_chrom_mat.shape[0]
        start_bin = max(0, start_bin)
        end_bin = min(max_bins, end_bin)
        
        import scipy.sparse as sp
        if sp.issparse(whole_chrom_mat):
            mat = whole_chrom_mat.tocsr()[start_bin:end_bin, start_bin:end_bin].toarray()
        else:
            mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin]
    else:
        raise ValueError("base_on must be 'pair' or 'mat'")

    mat = np.nan_to_num(mat) 
    oe_mat = _calculate_oe(mat, log2_transform=True)
    oe_mat = np.nan_to_num(oe_mat)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal')
    
    sns.heatmap(oe_mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin, vmax=vmax, center=0.0)
    
    ax.set_title(f"Metacell (O/E Enhanced): {metacell_id} | Cell: {cell_id}\n{chrom}:{start}-{end} @ {resolution//1000}kb", pad=15)
    ax.set_xlabel("Genomic Bins")
    ax.set_ylabel("Genomic Bins")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()
    return oe_mat

def plot_celltype_heatmaps_enhanced(hdata, cell_type, chrom, start, end, resolution, 
                             balance=True, base_on='pair', ncols=4, 
                             cell_type_col='cell_type', cmap='RdBu_r',
                              vmin=-2, vmax=2, save_path=None, dpi=300):
    """
    [Enhanced version] O/E-corrected Hi-C heatmaps of all metacells of the given cell type (grid panel).
    """
    if not hasattr(hdata, 'metacells') or cell_type_col not in hdata.metacells.columns:
        raise ValueError(f"hdata.metacells has no column '{cell_type_col}'; please check the name of the column that stores cell types.")
        
    target_obs = hdata.metacells[hdata.metacells[cell_type_col] == cell_type]
    m_ids = target_obs.index.tolist()
    
    if not m_ids:
        print(f"No metacell found with cell type '{cell_type}'; please check that the name is correct.")
        return
        
    print(f"Found {len(m_ids)} metacells of type '{cell_type}', rendering heatmaps with distance-decay correction...")
    
    nrows = math.ceil(len(m_ids) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    
    if isinstance(axes, plt.Axes):
        axes = [axes]
    else:
        axes = axes.flatten()
        
    for i, m_id in enumerate(m_ids):
        ax = axes[i]
        ax.set_aspect('equal')
        
        try:
            if base_on == 'pair':
                if m_id not in hdata.metacell_data.get('mcool', {}):
                    ax.set_title(f"{m_id}\n(No mcool data)")
                    ax.axis('off')
                    continue
                mcool_path = hdata.metacell_data['mcool'][m_id]
                uri = f"{mcool_path}::/resolutions/{resolution}"
                clr = cooler.Cooler(uri)
                mat = clr.matrix(balance=balance).fetch((chrom, start, end))
                
            elif base_on in ['mat', 'mat_redist']:
                dict_key = 'mat' if base_on == 'mat' else 'mat_redist'
                mat_store = hdata.metacell_data.get(dict_key, {})
                hic_res = f"hic_{resolution}"
                str_res = hic_res if hic_res in mat_store else str(resolution)
                if dict_key not in hdata.metacell_data or str_res not in hdata.metacell_data[dict_key]:
                    raise ValueError(f"No {base_on}-aggregated data found at this resolution.")
                mcool_dict = hdata.metacell_data[dict_key][str_res]
                if m_id not in mcool_dict or chrom not in mcool_dict[m_id]:
                    ax.set_title(f"{m_id}\n(No mat data)")
                    ax.axis('off')
                    continue
                
                whole_chrom_mat = mcool_dict[m_id][chrom]
                start_bin = int(start // resolution)
                end_bin = int(np.ceil(end / resolution))
                max_bins = whole_chrom_mat.shape[0]
                start_bin, end_bin = max(0, start_bin), min(max_bins, end_bin)
                mat = whole_chrom_mat[start_bin:end_bin, start_bin:end_bin].toarray()
            else:
                raise ValueError("base_on must be 'pair' or 'mat'")

            mat = np.nan_to_num(mat)
            
            # ======== Core enhancement step ========
            oe_mat = _calculate_oe(mat, log2_transform=True)
            oe_mat = np.nan_to_num(oe_mat)

            sns.heatmap(oe_mat, cmap=cmap, cbar=True, ax=ax, vmin=vmin, vmax=vmax, center=0.0)
            
            ax.set_title(m_id)
            ax.set_xticks([])
            ax.set_yticks([])
        except Exception as e:
            ax.set_title(f"{m_id}\n(Error)")
            ax.axis('off')
            
    for j in range(len(m_ids), len(axes)):
        axes[j].axis('off')
        
    plt.suptitle(f"[O/E Enhanced] Cell Type: {cell_type} | Region: {chrom}:{start}-{end} @ {resolution//1000}kb",
                 y=1.02, fontsize=16, fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_celltype_heatmaps_oe(
    hdata,
    cell_type,
    chrom,
    start,
    end,
    resolution,
    balance=False,
    base_on='pair',
    ncols=4,
    cell_type_col='cell_type',
    cmap='RdBu_r',
    vmin=-2.0,
    vmax=2.0,
    fill_diagonal_nan=True,
    oe_pseudocount=1.0,
    oe_mask_threshold=0.05,
    save_path=None,
    dpi=300,
):
    """
    Plot log₂(O/E) Hi-C heatmaps of all metacells of the given cell type (in a grid).

    Same interface as plot_celltype_heatmaps, but plots O/E-normalized matrices:
    - compute Expected per diagonal distance to remove the distance-decay background
    - smooth the decay curve with a Gaussian to avoid stripes parallel to the diagonal from sparse data
    - colors: red = above expected, blue = below expected, white = as expected (=0)

    Parameters
    ----------
    hdata : HData
    cell_type : str
    chrom, start, end, resolution : Genomic region parameters
    balance : bool, default False
        O/E already corrects for distance decay, so matrix balancing is usually unnecessary
    base_on : str
        'pair' / 'mat' / 'mat_redist' / 'mat_consensus' / 'mat_EM'
    ncols : int
    cell_type_col : str
    cmap : str, default 'RdBu_r'
    vmin, vmax : float, default -2.0 / 2.0
        log₂(O/E) color scale range
    fill_diagonal_nan : bool, default True
        Set the main diagonal to NaN after computing O/E (shown as white)
    oe_pseudocount : float
        Pseudocount in the O/E computation to avoid division by zero
    oe_mask_threshold : float
        Masking threshold for low-coverage bins (relative to the mean)
    save_path, dpi
    """
    if not hasattr(hdata, 'metacells') or cell_type_col not in hdata.metacells.columns:
        raise ValueError(f"hdata.metacells has no column '{cell_type_col}'; please check the name of the column that stores cell types.")

    target_obs = hdata.metacells[hdata.metacells[cell_type_col] == cell_type]
    m_ids = target_obs.index.tolist()
    if not m_ids:
        print(f"No metacell found with cell type '{cell_type}'; please check that the name is correct.")
        return

    print(f"Found {len(m_ids)} metacells of type '{cell_type}', rendering O/E heatmaps...")

    nrows = math.ceil(len(m_ids) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))

    if isinstance(axes, plt.Axes):
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, m_id in enumerate(m_ids):
        ax = axes[i]
        try:
            mat = _fetch_metacell_region_matrix(
                hdata, metacell_id=m_id,
                chrom=chrom, start=start, end=end, resolution=resolution,
                base_on=base_on, balance=balance,
            )
            if mat is None:
                ax.set_title(f"{m_id}\n(No data)")
                ax.axis('off')
                continue

            mat = np.nan_to_num(np.asarray(mat, dtype=float))
            oe_mat = _calculate_oe(mat, log2_transform=True,
                                   pseudocount=oe_pseudocount,
                                   mask_threshold=oe_mask_threshold)
            if fill_diagonal_nan:
                np.fill_diagonal(oe_mat, np.nan)
            oe_mat = np.where(np.isnan(oe_mat), 0.0, oe_mat)

            im = ax.matshow(oe_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')
            ax.set_title(str(m_id), fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.xaxis.set_ticks_position('none')
            plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02).ax.tick_params(labelsize=7)

        except Exception:
            ax.set_title(f"{m_id}\n(Error)")
            ax.axis('off')

    for j in range(len(m_ids), len(axes)):
        axes[j].axis('off')

    plt.suptitle(
        f"log₂(O/E) | Cell Type: {cell_type} | {chrom}:{start}-{end} @ {resolution//1000}kb",
        y=1.02, fontsize=14, fontweight='bold',
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_celltype_triangle_heatmaps_oe(
    hdata,
    cell_type,
    chrom,
    start,
    end,
    resolution,
    balance=False,
    base_on='pair',
    ncols=4,
    cell_type_col='cell_type',
    cmap='RdBu_r',
    vmin=-2.0,
    vmax=2.0,
    oe_pseudocount=1.0,
    oe_mask_threshold=0.05,
    ins_window=10,
    ins_normalize=True,
    ins_flank_bins=0,
    ins_cmap='coolwarm',
    ins_vmin=None,
    ins_vmax=None,
    strip_height=0.22,
    strip_gap=0.0,
    save_path=None,
    dpi=300,
):
    """
    Plot upper-triangle log₂(O/E) heatmaps of all metacells of the given cell type, with an insulation score strip underneath.

    Same interface as plot_celltype_triangle_heatmaps, but the heatmaps are O/E-normalized:
    - upper triangle rotated by 45°, main diagonal horizontal
    - colors: red = above expected, blue = below expected, white = as expected
    - bottom strip: insulation score (same as the original function)

    Parameters
    ----------
    hdata : HData
    cell_type : str
    chrom, start, end, resolution : Genomic region parameters
    balance : bool, default False
    base_on : str
        'pair' / 'mat' / 'mat_redist' / 'mat_consensus' / 'mat_EM'
    ncols : int
    cell_type_col : str
    cmap : str, default 'RdBu_r'
    vmin, vmax : float, default -2.0 / 2.0
    oe_pseudocount, oe_mask_threshold : O/E computation parameters
    ins_window, ins_normalize, ins_flank_bins : insulation score parameters
    ins_cmap, ins_vmin, ins_vmax : IS strip parameters
    strip_height, strip_gap : strip height and gap
    save_path, dpi
    """
    if not hasattr(hdata, 'metacells') or cell_type_col not in hdata.metacells.columns:
        raise ValueError(f"hdata.metacells has no column '{cell_type_col}'; please check the name of the column that stores cell types.")

    target_obs = hdata.metacells[hdata.metacells[cell_type_col] == cell_type]
    m_ids = target_obs.index.tolist()
    if not m_ids:
        print(f"No metacell found with cell type '{cell_type}'; please check that the name is correct.")
        return

    print(f"Found {len(m_ids)} metacells of type '{cell_type}', rendering O/E triangle heatmaps...")

    nrows = math.ceil(len(m_ids) / ncols)
    fig = plt.figure(figsize=(ncols * 4.4, nrows * 4.4))
    outer = fig.add_gridspec(nrows, ncols, wspace=0.25, hspace=0.35)

    last_mappable = None
    last_ins_mappable = None

    for i, m_id in enumerate(m_ids):
        r, c = divmod(i, ncols)
        hm_ratio = 4.0
        strip_ratio = max(0.02, float(strip_height))
        inner = outer[r, c].subgridspec(
            2, 1,
            height_ratios=[hm_ratio, strip_ratio],
            hspace=float(strip_gap) * hm_ratio,
        )
        ax_hm = fig.add_subplot(inner[0])
        ax_ins = fig.add_subplot(inner[1], sharex=ax_hm)

        try:
            mat = _fetch_metacell_region_matrix(
                hdata, metacell_id=m_id,
                chrom=chrom, start=start, end=end, resolution=resolution,
                base_on=base_on, balance=balance,
            )
            if mat is None:
                ax_hm.set_title(f"{m_id} (No data)")
                ax_hm.axis('off')
                ax_ins.axis('off')
                continue

            mat = np.nan_to_num(np.asarray(mat, dtype=float))
            oe_mat = _calculate_oe(mat, log2_transform=True,
                                   pseudocount=oe_pseudocount,
                                   mask_threshold=oe_mask_threshold)

            last_mappable = _plot_upper_triangle_rot45(
                ax_hm, oe_mat, cmap=cmap, vmin=vmin, vmax=vmax,
            )
            ax_hm.set_title(str(m_id), fontsize=10)

            n_bins = mat.shape[0]

            # insulation score (computed on the raw mat, as in the original function)
            flank_bins_effective = max(int(ins_flank_bins), int(ins_window))
            if flank_bins_effective > 0:
                ext_start = max(0, int(start - flank_bins_effective * resolution))
                ext_end = int(end + flank_bins_effective * resolution)
                ext_mat = _fetch_metacell_region_matrix(
                    hdata, metacell_id=m_id,
                    chrom=chrom, start=ext_start, end=ext_end, resolution=resolution,
                    base_on=base_on, balance=balance,
                )
                if ext_mat is not None:
                    ext_mat = np.nan_to_num(np.asarray(ext_mat, dtype=float))
                    np.fill_diagonal(ext_mat, 0)
                    ins_ext = compute_insulation_score(ext_mat, window=ins_window, normalize=ins_normalize)
                    start_offset = int((start - ext_start) // resolution)
                    ins = ins_ext[start_offset:start_offset + n_bins]
                else:
                    raw_for_ins = np.nan_to_num(mat.copy())
                    np.fill_diagonal(raw_for_ins, 0)
                    ins = compute_insulation_score(raw_for_ins, window=ins_window, normalize=ins_normalize)
            else:
                raw_for_ins = np.nan_to_num(mat.copy())
                np.fill_diagonal(raw_for_ins, 0)
                ins = compute_insulation_score(raw_for_ins, window=ins_window, normalize=ins_normalize)

            if len(ins) < n_bins:
                ins = np.concatenate([ins, np.full(n_bins - len(ins), np.nan)])
            elif len(ins) > n_bins:
                ins = ins[:n_bins]
            ins = _fill_nan_nearest_1d(ins)

            x_edges = np.arange(n_bins + 1)
            y_edges = np.array([0.0, 1.0])
            last_ins_mappable = ax_ins.pcolormesh(
                x_edges, y_edges, ins[np.newaxis, :],
                shading='flat', cmap=ins_cmap,
                vmin=ins_vmin, vmax=ins_vmax, antialiased=False,
            )
            ax_ins.set_xlim(0, n_bins)
            ax_ins.set_ylim(0, 1)
            ax_ins.margins(x=0, y=0)
            ax_ins.tick_params(axis='x', labelbottom=False)
            ax_ins.set_yticks([])
            ax_ins.spines['top'].set_visible(False)
            ax_ins.spines['right'].set_visible(False)
            ax_ins.spines['left'].set_visible(False)
            ax_ins.set_ylabel('IS', fontsize=8, rotation=0, labelpad=8)

        except Exception:
            ax_hm.set_title(f"{m_id} (Error)")
            ax_hm.axis('off')
            ax_ins.axis('off')

    for j in range(len(m_ids), nrows * ncols):
        rr, cc = divmod(j, ncols)
        ax_empty = fig.add_subplot(outer[rr, cc])
        ax_empty.axis('off')

    if last_mappable is not None:
        cbar = fig.colorbar(last_mappable, ax=fig.axes, shrink=0.45, pad=0.01)
        cbar.set_label('log₂(O/E)', fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    if last_ins_mappable is not None:
        cax_ins = fig.add_axes([0.12, 0.03, 0.35, 0.015])
        cbar_ins = fig.colorbar(last_ins_mappable, cax=cax_ins, orientation='horizontal')
        cbar_ins.ax.tick_params(labelsize=8)
        cbar_ins.set_label('IS', fontsize=8)

    fig.suptitle(
        f"log₂(O/E) Triangle | Cell Type: {cell_type} | {chrom}:{start}-{end} @ {resolution//1000}kb",
        y=1.01, fontsize=14, fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.98])
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_metacell_depth(
    hdata,
    agg='sum',
    cell_type_col='cell_type',
    sort_by='cell_type',
    show_mean_line=True,
    figsize=None,
    palette='tab20',
    save_path=None,
    dpi=300,
):
    """
    Bar plot of the sequencing depth of each metacell, colored by cell type.

    Parameters
    ----------
    hdata : HData
    agg : str
        Aggregation: 'sum' (default, sum of the depths of all cells in the metacell),
        'mean' or 'median'.
    cell_type_col : str
        Column in hdata.metacells that records cell types, default 'cell_type'.
    sort_by : str
        Sort order: 'cell_type' (grouped by cell type, default) or 'depth' (descending depth).
    show_mean_line : bool
        Whether to show a dashed line at the global mean.
    figsize : tuple or None
        Figure size; if None, inferred automatically.
    palette : str
        seaborn/matplotlib palette.
    save_path : str or None
    dpi : int

    Returns
    -------
    mc_df : pd.DataFrame
        DataFrame with the depth and cell type of each metacell.
    """
    import pandas as pd

    if 'depth' not in hdata.obs.columns:
        raise ValueError("hdata.obs has no 'depth' column; please run tessera.pp.process_and_load(hdata) first.")
    if 'metacell' not in hdata.obs.columns:
        raise ValueError("hdata.obs has no 'metacell' column; please make sure metacell assignment has been done.")

    agg_funcs = {'sum': 'sum', 'mean': 'mean', 'median': 'median'}
    if agg not in agg_funcs:
        raise ValueError(f"agg must be 'sum', 'mean' or 'median', got: {agg!r}")

    # Aggregate the depth of each metacell
    mc_depth = hdata.obs.groupby('metacell')['depth'].agg(agg_funcs[agg])
    mc_df = mc_depth.reset_index()
    mc_df.columns = ['metacell', 'depth']

    # Merge cell type information
    has_ct = (hasattr(hdata, 'metacells') and not hdata.metacells.empty
              and cell_type_col in hdata.metacells.columns)
    if has_ct:
        ct_map = hdata.metacells[cell_type_col].to_dict()
        mc_df['cell_type'] = mc_df['metacell'].map(ct_map).fillna('Unknown')
    else:
        mc_df['cell_type'] = 'Unknown'

    # Sort
    if sort_by == 'cell_type':
        mc_df = mc_df.sort_values(['cell_type', 'metacell']).reset_index(drop=True)
    elif sort_by == 'depth':
        mc_df = mc_df.sort_values('depth', ascending=False).reset_index(drop=True)

    # Color mapping
    unique_ct = mc_df['cell_type'].unique().tolist()
    pal = sns.color_palette(palette, n_colors=len(unique_ct))
    color_map = {ct: pal[i] for i, ct in enumerate(unique_ct)}
    bar_colors = [color_map[ct] for ct in mc_df['cell_type']]

    # Figure size
    n = len(mc_df)
    if figsize is None:
        fig_w = max(10, min(40, n * 0.25 + 2))
        figsize = (fig_w, 5)

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(n)
    ax.bar(x, mc_df['depth'].values, color=bar_colors, width=0.8, linewidth=0)

    if show_mean_line:
        mean_val = mc_df['depth'].mean()
        ax.axhline(mean_val, color='black', linestyle='--', linewidth=1.2,
                   label=f'Mean: {mean_val / 1e6:.2f}M')
        ax.legend(fontsize=9)

    # Cell type separator lines and centered labels (only when sort_by='cell_type')
    if has_ct and sort_by == 'cell_type':
        boundaries = [0]
        for k in range(1, n):
            if mc_df['cell_type'].iloc[k] != mc_df['cell_type'].iloc[k - 1]:
                boundaries.append(k)
        boundaries.append(n)

        for b in boundaries[1:-1]:
            ax.axvline(b - 0.5, color='grey', linewidth=0.8, linestyle=':')

        y_top = ax.get_ylim()[1]
        for i in range(len(boundaries) - 1):
            seg_start, seg_end = boundaries[i], boundaries[i + 1]
            center = (seg_start + seg_end - 1) / 2.0
            ct_name = mc_df['cell_type'].iloc[seg_start]
            ax.text(center, y_top * 0.98, ct_name,
                    ha='center', va='top', fontsize=8, color=color_map[ct_name],
                    fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(mc_df['metacell'].astype(str), rotation=90, fontsize=7)
    ax.set_xlabel('Metacell', fontsize=11)
    agg_label = {'sum': 'Total Depth', 'mean': 'Mean Depth', 'median': 'Median Depth'}[agg]
    ax.set_ylabel(agg_label, fontsize=11)
    ax.set_title(f'Metacell Depth ({agg_label})', fontsize=13, fontweight='bold')

    # Legend (cell type color patches)
    if has_ct:
        handles = [plt.Rectangle((0, 0), 1, 1, color=color_map[ct], label=ct)
                   for ct in unique_ct]
        ax.legend(handles=handles, title='Cell Type', loc='upper right',
                  fontsize=8, title_fontsize=9)

    sns.despine(ax=ax)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()
    return mc_df