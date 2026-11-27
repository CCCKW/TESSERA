import os
import json
import gzip
import shutil
import numpy as np
import pandas as pd
import concurrent.futures
from tqdm import tqdm

from ..pp.pp_code import _collect_pair_files

def _merge_single_metacell(args):
    """
    Internal worker: merge the files of a single metacell.
    """
    m_id, indices, all_files, save_dir = args
    target_path = os.path.join(save_dir, f"metacell_{m_id}.pairs")
    
    with open(target_path, 'wb') as f_out:
        header_written = False
        for idx in indices:
            src_path = all_files[int(idx)]  # obs index holds the original cell position (str after read_h5ad)
            is_gz = src_path.endswith('.gz')
            opener = gzip.open(src_path, 'rb') if is_gz else open(src_path, 'rb')
            with opener as f_in:
                if not header_written:
                    shutil.copyfileobj(f_in, f_out)
                    header_written = True
                else:
                    for line in f_in:
                        if not line.startswith(b'#'):
                            f_out.write(line)
    return m_id, target_path

def aggregate_metacell_pairs(hdata, n_jobs=10, force_aggregate=False, 
                             convert_to_cool=False, convert_to_mcool=False,
                             resolution=10000, mcool_resolutions=None, verbose=True):
    """
    Merge pairs files in parallel and register metacell-level information in hdata.
    A state log ensures that allocation and parameters are checked for consistency on reruns.
    """
    if 'metacell' not in hdata.obs:
        raise ValueError("'metacell' labels not found in hdata.obs. Make sure the fitting step has been run.")

    # --- 1. Update the basic info in hdata.metacells (as a fallback) ---
    if 'total_depth' not in hdata.metacells.columns or force_aggregate:
        if verbose: print(">>> Basic attributes not found or refresh forced; computing metacell attributes...")
        meta_stats = hdata.obs.groupby('metacell').agg({
            'depth': ['sum', 'count', 'mean']
        })
        meta_stats.columns = ['total_depth', 'cell_count', 'mean_depth']
        
        if 'label' in hdata.obs.columns:
            def get_dominant(x): return x.value_counts().index[0]
            meta_stats['dominant_label'] = hdata.obs.groupby('metacell')['label'].apply(get_dominant)
            
        if hdata.metacells.empty:
            hdata.metacells = meta_stats
        else:
            for col in meta_stats.columns:
                hdata.metacells[col] = meta_stats[col]

    log_dir = os.path.join(hdata.output_dir, "merge")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "aggr_log.json")
    save_dir = os.path.join(log_dir, "pair")

    # --- 2. State validation (read/compare the log) ---
    current_allocation = {str(k): int(v) for k, v in hdata.obs['metacell'].items()}
    current_params = {
        "resolution": int(resolution),
        "mcool_resolutions": sorted([int(r) for r in mcool_resolutions]) if mcool_resolutions else [],
        "convert_to_cool": bool(convert_to_cool),
        "convert_to_mcool": bool(convert_to_mcool)
    }
    
    # [Core fix] Force-sync hdata.resolutions
    # Prevents downstream modules such as pair2cool from reading the native hdata attribute and ignoring the parameters here
    if mcool_resolutions:
        hdata.resolutions = current_params["mcool_resolutions"]

    allocation_changed = True
    params_changed = True
    saved_state = {}

    if not force_aggregate and os.path.exists(log_path):
        try:
            with open(log_path, 'r') as f:
                saved_state = json.load(f)
            
            saved_pairs = saved_state.get('output_paths', {}).get('pairs', {})
            
            # Check 1: has the cell allocation changed & do all pairs files exist
            if saved_state.get("allocation") == current_allocation and saved_pairs and all(os.path.exists(p) for p in saved_pairs.values()):
                allocation_changed = False
                # Allocation unchanged: restore the existing pairs paths on disk to memory for downstream use
                hdata.metacell_data['pairs'] = {int(k): v for k, v in saved_pairs.items()}
                
                # Also inherit previously existing cool/mcool paths (data at old resolutions should not be lost even if parameters change later)
                if 'cool' in saved_state.get('output_paths', {}):
                    for res, d in saved_state['output_paths']['cool'].items():
                        if res not in hdata.metacell_data['cool']:
                            hdata.metacell_data['cool'][str(res)] = {int(k): v for k, v in d.items()}
                if 'mcool' in saved_state.get('output_paths', {}):
                    # Avoid overwriting existing data in memory
                    for k, v in saved_state['output_paths']['mcool'].items():
                        hdata.metacell_data['mcool'].setdefault(int(k), v)

            # Check 2: have the resolution and other parameters changed
            if saved_state.get("parameters") == current_params:
                params_changed = False

            if not allocation_changed and not params_changed:
                if verbose: print(">>> Allocation mapping and aggregation parameters unchanged and files complete; skipping all regeneration.")

        except Exception as e:
            if verbose: print(f">>> Failed to read or parse the validation log; re-merging: {e}")

    # --- 3. Merge pairs ---
    if allocation_changed:
        if verbose and os.path.exists(log_path) and not force_aggregate:
            print(">>> Allocation changed or rerun forced; re-aggregating and overwriting previous pairs files...")

        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        os.makedirs(save_dir, exist_ok=True)
        
        # Remove all leftover cool files from previous runs
        base_cool_dir = os.path.join(log_dir, "cool")
        if os.path.exists(base_cool_dir):
            shutil.rmtree(base_cool_dir)
            
        pair_paths = {}
        # Same file list and order as preprocessing, so that row i of hdata.obs maps to file i
        all_files = _collect_pair_files(hdata.data_dir)
        
        metacell_groups = hdata.obs.groupby('metacell').groups
        tasks = [(m_id, indices, all_files, save_dir) for m_id, indices in metacell_groups.items()]
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as executor:
            results = list(tqdm(executor.map(_merge_single_metacell, tasks), total=len(tasks), desc="Aggregating Pairs"))
            for m_id, p in results: pair_paths[m_id] = p
    
        hdata.metacell_data['pairs'] = pair_paths
    else:
        if verbose and params_changed and (convert_to_cool or convert_to_mcool):
            print(">>> Cell allocation unchanged; skipping pairs merging. Resolution or other parameters changed; proceeding directly to Cool/MCool conversion...")

    # --- 4. Convert and register Cool/MCool automatically ---
    if (allocation_changed or params_changed) and (convert_to_cool or convert_to_mcool):
        from .pair2cool import pairs_to_cool, cool_to_mcool
        
        old_params = saved_state.get("parameters", {})
        
        if convert_to_cool:
            cool_dir = pairs_to_cool(hdata, resolution=resolution, n_jobs=n_jobs, verbose=verbose)
            if str(resolution) not in hdata.metacell_data['cool']:
                hdata.metacell_data['cool'][str(resolution)] = {}
            for f in os.listdir(cool_dir):
                if f.startswith('metacell_') and f.endswith('.cool'):
                    m_id = int(f.split('_')[1].split('.')[0])
                    hdata.metacell_data['cool'][str(resolution)][m_id] = os.path.join(cool_dir, f)

        if convert_to_mcool:
            mcool_dir = os.path.join(hdata.output_dir, "merge", "mcool")
            
            # --- Core fix: remove old mcool files to force regeneration ---
            old_mcool_res = old_params.get("mcool_resolutions", [])
            curr_mcool_res = current_params["mcool_resolutions"]
            res_changed = old_params.get("resolution") != current_params["resolution"]
            mcool_res_changed = old_mcool_res != curr_mcool_res
            
            if allocation_changed or mcool_res_changed or res_changed or force_aggregate:
                if verbose and not allocation_changed and mcool_res_changed:
                    print(f">>> mcool resolution list changed (new list: {curr_mcool_res}); removing cached old mcool files to force regeneration...")
                
                # 1. Empty the target directory completely, leaving no leftovers from ignored errors
                if os.path.exists(mcool_dir):
                    shutil.rmtree(mcool_dir)
                os.makedirs(mcool_dir, exist_ok=True)
                
                # 2. [Key] Remove any .mcool files that may remain in cool_dir
                # cooler zoomify writes output next to the input file by default; leftover files would make it skip generation
                cool_dir = os.path.join(hdata.output_dir, "merge", "cool")
                if os.path.exists(cool_dir):
                    for f in os.listdir(cool_dir):
                        if f.endswith('.mcool'):
                            try:
                                os.remove(os.path.join(cool_dir, f))
                            except OSError:
                                pass
                                
                # 3. Clear stale path references in memory
                hdata.metacell_data['mcool'] = {}
            # ------------------------------------------------

            cool_to_mcool(hdata, base_resolution=resolution, resolutions=mcool_resolutions, n_jobs=n_jobs, verbose=verbose)
            
            for f in os.listdir(mcool_dir):
                if f.startswith('metacell_') and f.endswith('.mcool'):
                    m_id = int(f.split('_')[1].split('.')[0])
                    hdata.metacell_data['mcool'][m_id] = os.path.join(mcool_dir, f)

    # --- 5. Write the latest state log ---
    if allocation_changed or params_changed:
        current_state = {
            "allocation": current_allocation,
            "parameters": current_params,
            "output_paths": {
                "pairs": hdata.metacell_data.get('pairs', {}),
                "cool": hdata.metacell_data.get('cool', {}),
                "mcool": hdata.metacell_data.get('mcool', {})
            }
        }
        with open(log_path, 'w') as f:
            json.dump(current_state, f, indent=4)

    if verbose: print(f"\n✅ Aggregation complete. Metacell file paths and information stored in hdata.\n{hdata}")

def aggregate_metacell_mat(hdata, force_aggregate=False, verbose=True, truncate=False):
    """
    Batch-aggregate the single-cell sparse matrices of all initialized resolutions directly from hdata.views_mat into metacell-level sparse matrices.
    Independent of the pairs aggregation; results are stored in hdata.metacell_data['mat'][str(resolution)].
    When finished, prints the resolutions available for visualization with base_on='mat'.
    """
    if 'metacell' not in hdata.obs:
        raise ValueError("'metacell' labels not found in hdata.obs. Make sure the fitting step has been run.")

    if not hdata.views_mat:
        raise ValueError("hdata.views_mat is empty; run tessera.pp.process_and_load first.")

    if 'mat' not in hdata.metacell_data:
        hdata.metacell_data['mat'] = {}

    metacell_groups = hdata.obs.groupby('metacell').groups
    chrom_list = hdata.chrom_list

    # Precompute positional indices (independent of resolution; computed only once)
    pos_idx_map = {
        m_id: [hdata.obs.index.get_loc(idx) for idx in indices_list]
        for m_id, indices_list in metacell_groups.items()
    }

    completed_resolutions = []

    for resolution, mat_dict in hdata.views_mat.items():
        str_res = str(resolution)

        if str_res in hdata.metacell_data['mat'] and not force_aggregate:
            if verbose:
                print(f"⏭️  Resolution {resolution} already aggregated, skipping (use force_aggregate=True to rerun).")
            completed_resolutions.append(resolution)
            continue

        # Check chromosome completeness
        missing = [c for c in chrom_list if c not in mat_dict]
        if missing:
            print(f"⚠️  Resolution {resolution} is missing matrices for chromosomes {missing}; skipping this resolution.")
            continue

        hdata.metacell_data['mat'][str_res] = {}
        all_res_dict = hdata.metacell_data['mat'][str_res]

        for m_id, pos_indices in tqdm(pos_idx_map.items(), desc=f"Aggregating @ {resolution}"):
            m_id_dict = {}
            for chrom in chrom_list:
                chrom_mats = mat_dict[chrom]
                sum_mat = chrom_mats[pos_indices[0]].copy()
                for idx in pos_indices[1:]:
                    tmp = chrom_mats[idx].copy()
                    if truncate:
                        non_zero_val = tmp.data
                        if non_zero_val.size > 0:
                            p_5 = np.percentile(non_zero_val, 20)
                            tmp.data[tmp.data < p_5] = 0
                            tmp.eliminate_zeros()
                    sum_mat += tmp

                m_id_dict[chrom] = sum_mat
            all_res_dict[m_id] = m_id_dict

        completed_resolutions.append(resolution)

    if verbose:
        print(f"\n✅ Full aggregation complete!")
        print(f"   Resolutions available for visualization with base_on='mat': {sorted(completed_resolutions)}")
        if completed_resolutions:
            print(f"   Example: tessera.pl.plot_metacell_heatmap(hdata, ..., resolution={sorted(completed_resolutions)[0]}, base_on='mat')")

def aggregate_metacell_mat_consensus(hdata, force_aggregate=False, target_sum=1e5, verbose=True):
    """
    Structural Consensus Aggregation.
    Before summing single-cell matrices into a metacell, apply log1p to each cell to suppress outlier noise,
    and normalize by depth (giving every cell equal structural weight), which highlights the shared topological structure.
    """
    if 'metacell' not in hdata.obs:
        raise ValueError("'metacell' labels not found in hdata.obs.")

    if not hdata.views_mat:
        raise ValueError("hdata.views_mat is empty; run preprocessing first.")

    if 'mat_consensus' not in hdata.metacell_data:
        hdata.metacell_data['mat_consensus'] = {}

    metacell_groups = hdata.obs.groupby('metacell').groups
    chrom_list = hdata.chrom_list
    import scipy.sparse as sp
    import numpy as np

    pos_idx_map = {
        m_id: [hdata.obs.index.get_loc(idx) for idx in indices_list]
        for m_id, indices_list in metacell_groups.items()
    }

    completed_resolutions = []

    for resolution, mat_dict in hdata.views_mat.items():
        str_res = str(resolution)

        if str_res in hdata.metacell_data['mat_consensus'] and not force_aggregate:
            if verbose: print(f"⏭️  Resolution {resolution} consensus already exists, skipping.")
            completed_resolutions.append(resolution)
            continue

        hdata.metacell_data['mat_consensus'][str_res] = {}
        all_res_dict = hdata.metacell_data['mat_consensus'][str_res]

        for m_id, pos_indices in tqdm(pos_idx_map.items(), desc=f"Consensus Aggr @ {resolution}"):
            m_id_dict = {}
            for chrom in chrom_list:
                chrom_mats = mat_dict[chrom]
                
                # Initialize a dense or sparse matrix to hold the accumulated consensus
                first_mat = chrom_mats[pos_indices[0]]
                shape = first_mat.shape
                sum_mat = np.zeros(shape, dtype=np.float32)

                for idx in pos_indices:
                    mat_sc = chrom_mats[idx]
                    if sp.issparse(mat_sc):
                        mat_sc_dense = mat_sc.toarray().astype(np.float32)
                    else:
                        mat_sc_dense = mat_sc.astype(np.float32)
                    
                    # 1. log1p suppresses extreme high-value noise within a single cell
                    mat_sc_log = np.log1p(mat_sc_dense)
                    
                    # 2. Depth normalization, giving every cell an equal "vote" in the final structure
                    total = mat_sc_log.sum()
                    if total > 0:
                        mat_sc_norm = (mat_sc_log / total) * target_sum
                    else:
                        mat_sc_norm = mat_sc_log
                        
                    sum_mat += mat_sc_norm
                
                # Store the consensus (converted back to a sparse csr_matrix here to save memory)
                m_id_dict[chrom] = sp.csr_matrix(sum_mat)
            all_res_dict[m_id] = m_id_dict

        completed_resolutions.append(resolution)

    if verbose:
        print(f"\n✅ Consensus aggregation complete! Resolutions: {sorted(completed_resolutions)}")


def aggregate_metacell_mat_EM(
    hdata,
    n_iter=3,
    temperature=1.0,
    force_aggregate=False,
    verbose=True,
):
    """
    Within-metacell consistency-weighted aggregation (EM / iterative reweighting), sparse-accelerated version.

    Runs several EM iterations within each metacell:

      - E-step: a weighted sum with the current weights gives the prototype P_m
      - M-step: compute the global cosine similarity between each cell matrix and P_m, normalize with softmax, and update the weights

    "Heterogeneous cells" that deviate from the main structure of the metacell are progressively down-weighted, making the final aggregate cleaner.

    Speed optimizations: sparse format is kept throughout and .toarray() is never called.

      - For each chrom, the n_cells cell matrices are vstacked into an (n_cells, B²) CSR sparse matrix
      - E-step: proto_flat = weights @ stacked  (sparse matvec)
      - M-step: dot_products = stacked @ proto_flat  (sparse matvec)
      - Cell norms are precomputed once and reused across all EM iterations

    Parameters
    ----------
    hdata : HData
        HData object; process_and_load and fit must have been run.
    n_iter
        Number of EM iterations; default 3.
    temperature
        Softmax temperature (smaller values give larger differences); default 1.0.
    force_aggregate
        If True, ignore existing results and recompute.
    verbose
        Whether to print progress information.

    Returns
    -------
    None
        The aggregated results (sparse matrices) are stored in
        hdata.metacell_data['mat_EM'][str(resolution)][m_id][chrom],
        in exactly the same format as aggregate_metacell_mat.
    """
    import scipy.sparse as sp

    if 'metacell' not in hdata.obs:
        raise ValueError("'metacell' labels not found in hdata.obs. Make sure the fitting step has been run.")

    if not hdata.views_mat:
        raise ValueError("hdata.views_mat is empty; run tessera.pp.process_and_load first.")

    if 'mat_EM' not in hdata.metacell_data:
        hdata.metacell_data['mat_EM'] = {}

    metacell_groups = hdata.obs.groupby('metacell').groups
    chrom_list = hdata.chrom_list

    # Precompute cell positional indices (independent of resolution; computed only once)
    pos_idx_map = {
        m_id: [hdata.obs.index.get_loc(idx) for idx in indices_list]
        for m_id, indices_list in metacell_groups.items()
    }

    completed_resolutions = []

    for resolution, mat_dict in hdata.views_mat.items():
        str_res = str(resolution)

        if str_res in hdata.metacell_data['mat_EM'] and not force_aggregate:
            if verbose:
                print(f"⏭️  Resolution {resolution} EM aggregation already exists, skipping (use force_aggregate=True to rerun).")
            completed_resolutions.append(resolution)
            continue

        # Check chromosome completeness
        missing = [c for c in chrom_list if c not in mat_dict]
        if missing:
            print(f"⚠️  Resolution {resolution} is missing matrices for chromosomes {missing}; skipping this resolution.")
            continue

        hdata.metacell_data['mat_EM'][str_res] = {}
        all_res_dict = hdata.metacell_data['mat_EM'][str_res]

        for m_id, pos_indices in tqdm(pos_idx_map.items(), desc=f"EM Aggr @ {resolution}"):
            n_cells = len(pos_indices)

            # ============================================================
            # Step 1: precompute stacked CSR sparse matrices & cell norms (done only once)
            # stacked[chrom]: (n_cells, B²) CSR; toarray() is not called, so it stays sparse
            # ============================================================
            stacked = {}     # chrom -> (n_cells, B²) CSR
            bin_shapes = {}  # chrom -> (B, B)
            cell_norms = np.zeros(n_cells, dtype=np.float64)

            for chrom in chrom_list:
                rows = []
                for idx in pos_indices:
                    m = mat_dict[chrom][idx]
                    m_csr = (m if sp.issparse(m) else sp.csr_matrix(m)).astype(np.float64)
                    rows.append(m_csr.reshape(1, -1))   # (1, B²) sparse row
                bin_shapes[chrom] = mat_dict[chrom][pos_indices[0]].shape
                stacked_c = sp.vstack(rows, format='csr')  # (n_cells, B²)
                stacked[chrom] = stacked_c
                # Squared norm of each row: touches only nonzeros, no toarray needed
                cell_norms += np.asarray(stacked_c.power(2).sum(axis=1)).ravel()

            cell_norms = np.sqrt(cell_norms)  # (n_cells,)

            # ============================================================
            # Step 2: EM iterations (fully sparse matvec, no large memory allocations)
            # ============================================================
            weights = np.ones(n_cells, dtype=np.float64) / n_cells

            for _it in range(n_iter):
                # E-step: weights(n_cells,) @ stacked(n_cells,B²) → proto_flat(B²,) dense
                proto_norm_sq = 0.0
                proto_flats = {}
                for chrom in chrom_list:
                    pf = weights @ stacked[chrom]  # scipy sparse matvec, touches only nonzeros
                    proto_flats[chrom] = pf
                    proto_norm_sq += float(np.dot(pf, pf))

                proto_norm = np.sqrt(proto_norm_sq)
                if proto_norm < 1e-12:
                    break

                # M-step: stacked(n_cells,B²) @ proto_flat(B²,) → dot_products(n_cells,)
                dot_products = np.zeros(n_cells, dtype=np.float64)
                for chrom in chrom_list:
                    dot_products += stacked[chrom] @ proto_flats[chrom]

                # softmax reweighting
                safe_norms = np.where(cell_norms < 1e-12, 1.0, cell_norms)
                cosine_sim = dot_products / (safe_norms * proto_norm)
                cosine_sim = np.where(cell_norms < 1e-12, 0.0, cosine_sim)
                logits = cosine_sim / temperature
                logits -= logits.max()
                exp_l = np.exp(logits)
                weights = exp_l / (exp_l.sum() + 1e-12)

            # ============================================================
            # Step 3: final aggregation → reshape back to (B,B), stored as a float32 sparse matrix
            # ============================================================
            m_id_dict = {}
            for chrom in chrom_list:
                pf = weights @ stacked[chrom]  # (B²,) dense
                B = bin_shapes[chrom][0]
                m_id_dict[chrom] = sp.csr_matrix(pf.reshape(B, B), dtype=np.float32)

            all_res_dict[m_id] = m_id_dict

        completed_resolutions.append(resolution)

    if verbose:
        print(f"\n✅ EM aggregation complete! Resolutions: {sorted(completed_resolutions)}")
        if completed_resolutions:
            print(
                f"   Example: tessera.pl.plot_metacell_heatmap(hdata, ..., "
                f"resolution={sorted(completed_resolutions)[0]}, base_on='mat_EM')"
            )
