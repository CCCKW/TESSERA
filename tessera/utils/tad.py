import numpy as np
import scipy.sparse as sp

def compute_insulation_score(matrix, window=10, normalize=True):
    """
    Compute the insulation score (IS) vector for one cell's single-chromosome contact matrix.
    Uses a fast prefix-sum (integral image) algorithm, so tens of thousands of cells can be processed on the fly.

    Parameters
    ----------
    matrix : scipy.sparse.spmatrix or numpy.ndarray
        N x N contact matrix of a single chromosome.
    window : int
        Sliding window size (in bins); a physical distance of 300-500 kb is recommended,
        e.g. window=6-10 at 50 kb resolution.
    normalize : bool
        Whether to apply intra-cell normalization to this cell's insulation scores.

    Returns
    -------
    scores : np.ndarray
        1D insulation score array of length N; positions near both ends are np.nan.
    """
    if sp.issparse(matrix):
        dense_mat = matrix.toarray()
    else:
        dense_mat = np.asarray(matrix)
        
    n = dense_mat.shape[0]
    scores = np.full(n, np.nan, dtype=np.float32)
    
    if n <= 2 * window:
        # Chromosome too short to fit a complete sliding window
        return scores
    
    # Build a 2D prefix-sum integral image, so each sliding-window sum costs O(1)
    # P[i, j] holds the sum of all elements in matrix[0..i-1, 0..j-1]
    P = np.zeros((n + 1, n + 1), dtype=np.float32)
    # Use numpy.cumsum for speed
    P[1:, 1:] = np.cumsum(np.cumsum(dense_mat, axis=0), axis=1)
    
    # Valid sliding indices: i is the center bin, ranging from window to n - window
    valid_i = np.arange(window, n - window)
    
    # Insulation score definition: total interaction strength between the w bins upstream and the w bins downstream of the center bin
    # In the contact map this is the square from (i-window, i) to (i, i+window).
    r1 = valid_i - window
    r2 = valid_i
    c1 = valid_i
    c2 = valid_i + window
    
    # O(1): total contacts in each square from the integral image
    sum_squares = P[r2, c2] - P[r1, c2] - P[r2, c1] + P[r1, c1]
    
    # Store the insulation scores at the corresponding positions
    scores[valid_i] = sum_squares
    
    # --- Intra-cell normalization ---
    if normalize:
        valid_scores = scores[~np.isnan(scores)]
        valid_mean = np.mean(valid_scores)
        
        if valid_mean > 0:
            # Add 1e-5 to avoid division by zero in very low-coverage backgrounds; take the log2 fold change
            scores = np.log2(scores / valid_mean + 1e-5)
        else:
            # Rare edge case: this chromosome has almost no valid contacts
            scores = np.zeros_like(scores)

    return scores


def call_tad_boundaries(insulation_scores, window=5, min_prominence=0.1):
    """
    Detect consensus TAD boundaries (insulation minima) from the normalized 1D insulation score array of a cluster-level pseudobulk.
    Well suited as a preprocessing step for feature selection in hierarchical metacell aggregation.

    Parameters
    ----------
    insulation_scores : np.ndarray
        1D insulation score vector (may contain np.nan).
    window : int
        Detection distance used to find local minima; can be small, e.g. 3-5.
    min_prominence : float
        Prominence threshold: required depth of a boundary minimum relative to the surrounding peaks and background.

    Returns
    -------
    boundaries : np.ndarray
        Original bin indices of the detected TAD boundaries, used to select single-cell features.
    """
    from scipy.signal import find_peaks
    
    # Insulation minima (TAD boundaries) are the peaks of the negated vector
    valid_mask = ~np.isnan(insulation_scores)
    
    # Flip the sign of valid values so that find_peaks can be used
    inv_scores = np.full_like(insulation_scores, np.nan)
    inv_scores[valid_mask] = -insulation_scores[valid_mask]
    
    # Detect local peaks (i.e. sharp, deep insulation minima in the original profile)
    valid_inv_scores = inv_scores[valid_mask]
    peaks, properties = find_peaks(
        valid_inv_scores, 
        distance=window, 
        prominence=min_prominence
    )
    
    # Map back to bin indices (1D) on the full chromosome coordinates
    original_indices = np.where(valid_mask)[0]
    boundaries = original_indices[peaks]
    
    return boundaries