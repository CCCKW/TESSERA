import os
import subprocess
import concurrent.futures
from tqdm import tqdm

def _single_pair_to_cool(args):
    """
    Internal worker: convert a single pairs file to .cool.
    """
    pair_path, cool_path, chrom_sizes, res = args
    cmd = [
        "cooler", "cload", "pairs",
        "-c1", "2", "-p1", "3", "-c2", "4", "-p2", "5",
        f"{chrom_sizes}:{res}",
        "-", 
        cool_path
    ]
    try:
        with open(pair_path, 'rb') as f_in:
            subprocess.run(cmd, stdin=f_in, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[Error] Cool conversion failed for {os.path.basename(pair_path)}: {e.stderr.decode()}")
        return False

def _single_cool_to_mcool(args):
    """
    Internal worker: convert a .cool file to a multi-resolution .mcool file.
    """
    cool_path, mcool_path, resolutions_str = args
    # cooler zoomify command; -r takes a comma-separated list of resolutions
    cmd = [
        "cooler", "zoomify",
        "-r", resolutions_str,
        "-o", mcool_path,
        cool_path
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[Error] MCool conversion failed for {os.path.basename(cool_path)}: {e.stderr.decode()}")
        return False

def pairs_to_cool(hdata, resolution=10000, n_jobs=10, verbose=True):
    """
    Batch-convert the merged metacell pairs files to .cool files at the given resolution.
    """
    pair_dir = os.path.join(hdata.output_dir, "merge", "pair")
    cool_dir = os.path.join(hdata.output_dir, "merge", "cool", str(resolution))
    
    if not os.path.exists(pair_dir):
        raise ValueError(f"Merged pairs directory not found: {pair_dir}")
    if not os.path.exists(cool_dir):
        os.makedirs(cool_dir, exist_ok=True)
        
    pair_files = [f for f in os.listdir(pair_dir) if f.startswith('metacell_') and f.endswith(".pairs")]
    tasks = []
    for f in pair_files:
        pair_path = os.path.join(pair_dir, f)
        cool_path = os.path.join(cool_dir, f.replace(".pairs", ".cool"))
        if not os.path.exists(cool_path):
            tasks.append((pair_path, cool_path, hdata.genome_reference_path, resolution))

    if tasks and verbose:
        print(f"Converting to .cool (resolution: {resolution}, parallel jobs: {n_jobs})...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as executor:
            list(tqdm(executor.map(_single_pair_to_cool, tasks), total=len(tasks), desc=f"Pairs -> Cool {resolution}"))
    
    return cool_dir

def cool_to_mcool(hdata, base_resolution=10000, resolutions=None, n_jobs=10, verbose=True):
    """
    Convert .cool files at a given resolution to multi-resolution .mcool files.

    Parameters
    ----------
    hdata : HData
        HData object.
    base_resolution
        Resolution of the input .cool files.
    resolutions
        Target list of resolutions. If not given, defaults to base_resolution + hdata.resolutions.
    """
    cool_dir = os.path.join(hdata.output_dir, "merge", "cool", str(base_resolution))
    mcool_dir = os.path.join(hdata.output_dir, "merge", "mcool")
    
    if not os.path.exists(cool_dir):
        raise ValueError(f"Base Cool directory does not exist: {cool_dir}")
    if not os.path.exists(mcool_dir):
        os.makedirs(mcool_dir, exist_ok=True)

    # Determine the list of resolutions to generate
    if resolutions is None:
        # Default = 10000 + the resolutions used by the model
        res_set = {base_resolution} | set(hdata.resolutions)
        # Sort and convert to strings
        resolutions = sorted(list(res_set))
    
    res_str = ",".join(map(str, resolutions))
    
    cool_files = [f for f in os.listdir(cool_dir) if f.startswith('metacell_') and f.endswith(".cool")]
    tasks = []
    for f in cool_files:
        cool_path = os.path.join(cool_dir, f)
        mcool_path = os.path.join(mcool_dir, f.replace(".cool", ".mcool"))
        if not os.path.exists(mcool_path):
            tasks.append((cool_path, mcool_path, res_str))

    if not tasks:
        if verbose: print(f"All .mcool files already exist, skipping.")
        return

    if verbose:
        print(f"Converting to .mcool (resolutions: {res_str}, parallel jobs: {n_jobs})...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as executor:
        list(tqdm(executor.map(_single_cool_to_mcool, tasks), total=len(tasks), desc="Cool -> MCool"))

    if verbose:
        print(f"✅ Conversion complete! MCool files saved to: {mcool_dir}")