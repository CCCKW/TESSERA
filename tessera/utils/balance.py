import os
import cooler
import concurrent.futures
from tqdm.auto import tqdm

def is_cooler_balanced(clr, store_name='weight'):
    """
    Check whether a cooler object has already been balanced.
    Prefer the native cooltools method; if it is not installed or raises an error, fall back to checking the columns of bins.
    """
    try:
        import cooltools.lib
        # Compatible with the user-provided cooltools check logic
        return cooltools.lib.is_cooler_balanced(clr)
    except ImportError:
        # Fallback: the most robust native cooler check
        return store_name in clr.bins().columns

def _balance_single_mcool(args):
    """
    Internal worker: balance the given resolution of a single metacell's mcool file.
    """
    m_id, mcool_path, resolution, kwargs = args
    
    # Build the cooler URI for the given resolution
    uri = f"{mcool_path}::/resolutions/{resolution}"
    
    try:
        clr = cooler.Cooler(uri)
        store_name = kwargs.get('store_name', 'weight')
        
        # Skip if already balanced to avoid recomputation
        if not is_cooler_balanced(clr, store_name):
            # Always store the result to disk
            kwargs['store'] = True 
            cooler.balance_cooler(clr, **kwargs)
            return m_id, True, "Success"
        else:
            return m_id, True, "Already balanced"
            
    except Exception as e:
        return m_id, False, str(e)


def balance_metacells(hdata, resolution, n_jobs=10, verbose=True, **balance_kwargs):
    """
    Balance (iterative correction) the mcool files of all metacells in HData in parallel.

    Parameters
    ----------
    hdata : HData
        HData object; metacell_data['mcool'] must already be registered by the aggr module.
    resolution : int
        Resolution to balance (must be present in the mcool files).
    n_jobs : int
        Number of parallel worker processes; default 10.
    verbose : bool
        Whether to show a progress bar.
    **balance_kwargs
        Optional arguments supported by cooler.balance_cooler, all passed through directly:

        - cis_only (bool): balance intra-chromosomal (cis) data only.
        - trans_only (bool): balance inter-chromosomal (trans) data only.
        - ignore_diags (int): number of diagonals (main diagonal and its neighbors) to ignore; default 2.
        - mad_max (int): pre-filtering threshold; drop bins with excessive deviation; default 5.
        - min_nnz (int): pre-filtering threshold; drop bins with too few nonzero elements; default 10.
        - min_count (int): pre-filtering threshold; drop bins with too low marginal sums; default 0.
        - blacklist (list/array): IDs of bad bins to ignore explicitly.
        - rescale_marginals (bool): rescale weights so that row/column sums are 1.0; default True.
        - tol (float): convergence criterion (variance of the marginal sum vector); default 1e-05.
        - max_iters (int): maximum number of iterations.
        - chunksize (int): memory chunk size; increase for speed or on large-memory machines.
        - store_name (str): name of the column that stores the weights; default 'weight'.
    """
    if 'mcool' not in hdata.metacell_data or not hdata.metacell_data['mcool']:
        raise ValueError("No mcool file paths found in hdata. Run the aggregation tool aggregate_metacell_pairs first.")
        
    mcool_dict = hdata.metacell_data['mcool']
    tasks = []
    
    # Build default arguments (aggressive defaults for chunksize and max_iters)
    default_kwargs = {
        'max_iters': 100,
        'chunksize': 1000000000000000, 
        'store_name': 'weight'
    }
    
    # Override with any other balance arguments passed in by the user
    default_kwargs.update(balance_kwargs)
    
    for m_id, mcool_path in mcool_dict.items():
        if os.path.exists(mcool_path):
            tasks.append((m_id, mcool_path, resolution, default_kwargs.copy()))
        else:
            if verbose: 
                print(f"[Warning] mcool file of Metacell {m_id} not found: {mcool_path}")

    if not tasks:
        print("No mcool files to process.")
        return
        
    if verbose:
        print(f"\n>>> Balancing matrices of {len(tasks)} metacells (Resolution: {resolution}, workers: {n_jobs})")
        
    success_count = 0
    # Coolers are independent of each other, so a process pool at the outermost level fully uses all CPU cores
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as executor:
        results = list(tqdm(executor.map(_balance_single_mcool, tasks), 
                            total=len(tasks), 
                            desc=f"Balancing {resolution}", 
                            disable=not verbose))
        
        for m_id, success, msg in results:
            if success:
                success_count += 1
            else:
                if verbose: 
                    print(f"\n[Error] Balancing failed for Metacell {m_id}: {msg}")

    if verbose:
        print(f"✅ Matrix balancing complete! (succeeded/total: {success_count}/{len(tasks)})")