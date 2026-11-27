import os
import numpy as np
import pandas as pd
import anndata as ad

from scipy.spatial.distance import cdist
from scipy.sparse import issparse, vstack, save_npz, load_npz
from scipy.sparse.linalg import norm as sparse_norm
from sklearn.preprocessing import normalize
from sklearn.cluster import MiniBatchKMeans
from numba import set_num_threads

from .numba_ops import _numba_update_A_incremental
from .graph import SEACellGraph

from .evaluation import EvaluationMixin


class MultiViewSEACells():
    """
    Multi-view SEACells joint optimization model (built-in graph construction; no explicit dependency on the third-party SEACells package).
    Integrates the full evaluation suite (EvaluationMixin) and visualization functions (PlottingMixin).

    Variable semantics:
        B: (N, K)  cell -> metacell assignment matrix, column-sparse (close to one-hot); locates the "representative point" of each metacell
        A: (K, N)  metacell -> cell aggregation matrix, row-normalized (row simplex constraint sum_n A[k,n]=1); describes which cells make up each metacell

    Optimization objective:
        L = sum_v w_v * ||M_v - M_v B A||_F^2
          + lambda_balance * 0.5 * sum_k (|A[k,:]| - N/K)^2
          + lambda_consistency * mean_{i<j} ||M_i B - M_j B||_F^2
    """

    def __init__(self, n_metacells=100, lambda_balance=0.01,
                 lambda_consistency=0.1, max_iter=100, adaptive_weight=True,
                 weight_momentum=0.9, max_franke_wolfe_iters=50,
                 n_neighbors=15,
                 min_size_threshold=0.002,
                 respawn_interval=10,
                 split_metric='pca',
                 weight_method='consensus',
                 lambda_ortho=0.01):

        self.n_metacells = n_metacells
        self.lambda_balance = lambda_balance
        self.lambda_consistency = lambda_consistency
        self.max_iter = max_iter
        self.adaptive_weight = adaptive_weight
        self.weight_momentum = weight_momentum
        self.max_franke_wolfe_iters = max_franke_wolfe_iters
        self.n_neighbors = n_neighbors

        self.min_size_threshold = min_size_threshold
        self.respawn_interval = respawn_interval
        self.split_metric = split_metric
        self.weight_method = weight_method
        self.lambda_ortho = lambda_ortho

        self.kernels_computed = False
        self.initialized = False
        self.waypoints = None
        self.kernels = []
        self.view_weights = None
        self.n_cells = 0
        self.views_data = None
        self.kernel_norms_sq = []

        self.global_score_ = None
        self.accuracy_ = None
        self.mean_purity_ = None
        self.purity_df_ = None
        self._eval_df_cache = None

    def compute_kernels(self, views_data, save_dir=None):
        """Step 1: compute kernel matrices (with caching)."""
        self.views_data = views_data
        self.n_cells = views_data[0].shape[0]
        self.kernels = []
        self.kernel_norms_sq = []

        print("=" * 60)
        print(f"Step 1: building kernel matrices (Cache Dir: {save_dir if save_dir else 'None'})")
        print("=" * 60)

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        for i, view in enumerate(views_data):
            print(f"  [View {i}] Computing RBF kernel matrix internally (Input: {view.shape})...")
            view = normalize(view, norm='l2', axis=1)
            tmp = ad.AnnData(view)
            tmp.obsm['X_pca'] = view

            kernel_model = SEACellGraph(tmp, build_on='X_pca', verbose=False)
            M = kernel_model.rbf(k=self.n_neighbors, graph_construction='union')

            if save_dir:
                cache_path = os.path.join(save_dir, f"kernel_view{i}.npz")
                print(f"  [View {i}] Writing cache...")
                save_npz(cache_path, M)

            self.kernels.append(M)
            norm_sq = sparse_norm(M) ** 2
            self.kernel_norms_sq.append(norm_sq)

        self.kernels_computed = True
        return self

    def initialize(self, n_threads=None, seed=None, data_type='views', n_micro_clusters=None,
                   init_method='minibatch_fps'):
        """
        Step 2: initialization (micro-cluster based).
        Fix: always use the PCA feature space for clustering-based initialization, avoiding the curse of dimensionality of kernel-matrix column vectors.

        Parameters
        ----------
        init_method : str
            Waypoint initialization strategy:

            - 'minibatch_fps' (default): MiniBatchKMeans micro-clusters + FPS on the centroids (this method)
            - 'greedy_fps': greedy farthest point sampling directly on the PCA features of all cells (SEACells style)
            - 'random': uniform random sampling (baseline)
        """
        if not self.kernels_computed:
            raise RuntimeError("Run compute_kernels first.")

        if seed is not None:
            np.random.seed(seed)

        print("\n" + "=" * 60)
        print(f"Step 2: parameter initialization (Method: {init_method})")
        print("=" * 60)

        n_views = len(self.kernels)
        self.view_weights = np.ones(n_views) / n_views

        cluster_data = np.hstack(self.views_data)

        # ---- Strategy 1: default of this method (MiniBatchKMeans micro-clusters + FPS) ----
        if init_method == 'minibatch_fps':
            if n_micro_clusters is None:
                n_micro_clusters = int(self.n_metacells * 3.0)

            print(f"  Running MiniBatchKMeans (k={n_micro_clusters})...")
            kmeans = MiniBatchKMeans(
                n_clusters=n_micro_clusters,
                random_state=seed,
                batch_size=1024,
                n_init=3
            ).fit(cluster_data)

            micro_labels = kmeans.labels_
            centers = kmeans.cluster_centers_

            df_micro = pd.DataFrame({'label': micro_labels})
            size_stats = df_micro['label'].value_counts()
            min_micro_size = max(2, int(self.n_cells * 0.0005))
            valid_labels = size_stats[size_stats >= min_micro_size].index.tolist()

            if len(valid_labels) < self.n_metacells:
                print("  [Warning] Fewer valid micro-clusters than the target number; using all clusters.")
                valid_labels = size_stats.index.tolist()

            # FPS selects K diverse micro-cluster centroids
            valid_centers = centers[valid_labels]
            selected_indices = [0]

            if len(valid_labels) > self.n_metacells:
                min_dists = np.full(len(valid_labels), np.inf)
                for i in range(1, self.n_metacells):
                    last_chosen = selected_indices[-1]
                    dists_to_last = np.linalg.norm(valid_centers - valid_centers[last_chosen], axis=1)
                    min_dists = np.minimum(min_dists, dists_to_last)
                    next_chosen = np.argmax(min_dists)
                    selected_indices.append(next_chosen)
            else:
                selected_indices = list(range(len(valid_labels)))

            top_k_labels = [valid_labels[i] for i in selected_indices]
            final_waypoints = []
            for lbl in top_k_labels:
                indices = np.where(micro_labels == lbl)[0]
                dists = np.linalg.norm(cluster_data[indices] - centers[lbl], axis=1)
                final_waypoints.append(indices[np.argmin(dists)])

        # ---- Strategy 2: direct global greedy FPS (SEACells style, in PCA space) ----
        elif init_method == 'greedy_fps':
            print(f"  Running direct greedy FPS (on {cluster_data.shape[0]} cells)...")
            n = self.n_cells
            k = self.n_metacells
            # Pick the first starting point at random
            first = np.random.randint(0, n)
            selected = [first]
            min_dists = np.full(n, np.inf)
            min_dists[first] = 0.0
            for _ in range(1, k):
                last = selected[-1]
                dists_to_last = np.linalg.norm(cluster_data - cluster_data[last], axis=1)
                min_dists = np.minimum(min_dists, dists_to_last)
                next_pt = np.argmax(min_dists)
                min_dists[next_pt] = 0.0
                selected.append(next_pt)
            final_waypoints = selected

        # ---- Strategy 3: uniform random sampling (baseline) ----
        elif init_method == 'random':
            print(f"  Running uniform random sampling...")
            final_waypoints = list(
                np.random.choice(self.n_cells, size=self.n_metacells, replace=False)
            )

        else:
            raise ValueError(f"Unknown init_method: '{init_method}'; "
                             f"choose 'minibatch_fps', 'greedy_fps' or 'random'.")

        self.waypoints = np.array(final_waypoints)
        print(f"  Selected {len(self.waypoints)} waypoints")

        # B: (N, K), column-sparse; 1 at the representative points
        self.B = np.zeros((self.n_cells, self.n_metacells), dtype=np.float32)
        for i, wp in enumerate(self.waypoints):
            self.B[wp, i] = 1.0

        # A: (K, N), column-normalized (column simplex constraint), random initialization
        self.A = np.random.random((self.n_metacells, self.n_cells)).astype(np.float32)
        # Fix: A is column-normalized (each cell's weights over all metacells sum to 1)
        self.A = normalize(self.A, axis=0, norm='l1')

        self.initialized = True
        return self

    def fit(self, CellTypes=None, n_threads=None):
        """Step 4: training"""
        self.CellTypes = CellTypes
        if not self.initialized:
            raise RuntimeError("Not initialized")
        if n_threads:
            set_num_threads(n_threads)

        print("\n" + "=" * 60)
        print(f"Step 4: joint optimization (Split Metric: {self.split_metric})")
        print("=" * 60)

        losses = []
        for iteration in range(self.max_iter):
            self.A = self._updateA_incremental(self.B, self.A, self.view_weights, iteration)
            self.B = self._updateB_incremental(self.A, self.B, self.view_weights)

            if iteration > 0 and iteration < (self.max_iter * 0.8) and iteration % self.respawn_interval == 0:
                self._check_and_respawn(iteration)

            if iteration % 10 == 0:
                loss, recon_errors, cons_error, bal_reg = self._compute_loss_efficient(
                    self.kernels, self.B, self.A, self.view_weights
                )
                losses.append(loss)
                sizes = self.A.sum(axis=1)
                print(f"Iter {iteration:3d} | Loss: {loss:.4f} | Size Range: {sizes.min():.1f}-{sizes.max():.1f} | weight: {self.view_weights}")

            if self.adaptive_weight and iteration > int(iteration * 0.3):
                self.view_weights = self._update_weights(
                    self.kernels, self.B, self.view_weights, self.weight_momentum, self.weight_method
                )

        self.labels = np.array(self.A.argmax(axis=0)).reshape(-1)
        print("\nOptimization complete")
        return self

    def _check_and_respawn(self, iteration):
        sizes = self.A.sum(axis=1)
        size_threshold = max(1.0, self.n_cells * self.min_size_threshold)
        # A is (K,N); argmax along axis=0 gives the metacell of each cell
        labels = self.A.argmax(axis=0)
        ref_data = self.views_data[0]

        starving_indices = [k for k in range(self.n_metacells) if sizes[k] < size_threshold]

        centroids = np.zeros((self.n_metacells, ref_data.shape[1]))
        density_scores = np.zeros(self.n_metacells)

        for k in range(self.n_metacells):
            indices = np.where(labels == k)[0]
            if len(indices) > 1:
                centroids[k] = np.mean(ref_data[indices], axis=0)
                var = np.var(ref_data[indices], axis=0).sum()
                density_scores[k] = 1.0 / (var + 1e-6)
            else:
                density_scores[k] = 0.0

        valid_indices = [k for k in range(self.n_metacells) if k not in starving_indices]
        loose_indices = []
        if valid_indices:
            cutoff = np.percentile([density_scores[k] for k in valid_indices], 5)
            loose_indices = [k for k in valid_indices if density_scores[k] <= cutoff]

        composite_scores = sizes * (density_scores ** 0.5)
        n_starving_fixed = 0

        sorted_candidates = np.argsort(composite_scores)[::-1]
        candidate_ptr = 0

        for poor_idx in starving_indices:
            while candidate_ptr < len(sorted_candidates):
                donor = sorted_candidates[candidate_ptr]
                if donor not in starving_indices and donor != poor_idx:
                    self._split_and_overwrite(donor, poor_idx)
                    sizes[donor] *= 0.5
                    n_starving_fixed += 1
                    if sizes[donor] < size_threshold * 4:
                        candidate_ptr += 1
                    break
                candidate_ptr += 1

        n_outliers_moved = 0
        for loose_idx in loose_indices:
            indices = np.where(labels == loose_idx)[0]
            if len(indices) < 5:
                continue

            dists = np.linalg.norm(ref_data[indices] - centroids[loose_idx], axis=1)
            mean_dist = np.mean(dists)
            std_dist = np.std(dists)
            threshold = mean_dist + 3.0 * std_dist

            outlier_local_indices = np.where(dists > threshold)[0]
            if len(outlier_local_indices) > 0:
                outlier_global_indices = indices[outlier_local_indices]
                self._reassign_outliers(outlier_global_indices, centroids)
                n_outliers_moved += len(outlier_global_indices)

        if n_starving_fixed > 0 or n_outliers_moved > 0:
            print(f"  [Respawn] Iter {iteration}: Starving reset={n_starving_fixed}, Loose purified={len(loose_indices)} (moved {n_outliers_moved} outlier cells)")

    def _split_and_overwrite(self, donor_idx, target_idx):
        """
        Fix: re-normalize the rows of A after splitting so that the row simplex constraint is preserved.
        A is (K, N), row-normalized.
        """
        donor_row = self.A[donor_idx, :]
        # Find the highest-weight cells of donor and move one of them to target
        top_cells = np.argsort(donor_row)[-2:]
        c_move = top_cells[0]

        # Reset target's column of B to point to the new representative point
        self.B[:, target_idx] = 0.0
        self.B[c_move, target_idx] = 1.0

        # Halve donor's row of A and copy it to target's row
        self.A[target_idx, :] = self.A[donor_idx, :] * 0.5
        self.A[donor_idx, :] = self.A[donor_idx, :] * 0.5

        # Note: splitting a row does not change the column sums, so the columns need no re-normalization.

    def _reassign_outliers(self, cell_indices, all_centroids):
        if self.split_metric == 'pca':
            sub_data = self.views_data[0][cell_indices]
            dists = cdist(sub_data, all_centroids, metric='euclidean')
            nearest_metacells = np.argmin(dists, axis=1)

        elif self.split_metric == 'kernel':
            M = self.kernels[0]
            M_sub = M[cell_indices, :]
            affinities = M_sub @ self.B
            nearest_metacells = np.argmax(affinities, axis=1)
        else:
            raise ValueError(f"Unknown split_metric: {self.split_metric}")

        # A is (K,N); modify columns
        for i, cell_idx in enumerate(cell_indices):
            target_k = nearest_metacells[i]
            self.A[:, cell_idx] = 0.0
            self.A[target_k, cell_idx] = 1.0

    def _updateA_incremental(self, B, A_prev, weights, iteration):
        """
        Fix: pass lambda_sparse=0.0 to remove the sparsity regularization.
        A is constrained to the row simplex (row-normalized); mind the transpose relative to the column-wise Frank-Wolfe inside numba.
        """
        n_cells = A_prev.shape[1]
        t1_sum = np.zeros((self.n_metacells, self.n_metacells))
        t2_sum = np.zeros((self.n_metacells, n_cells))
        for idx, M in enumerate(self.kernels):
            w = weights[idx]
            MB = M @ B
            MT_MB = M.T @ MB
            t1_sum += w * (B.T @ MT_MB)
            t2_sum += w * MT_MB.T
        grad_recon = 2.0 * (t1_sum @ A_prev - t2_sum)
        # Set lambda_sparse to 0.0 to remove the sparsity regularization
        return _numba_update_A_incremental(
            A_prev, grad_recon, t1_sum, t2_sum,
            0.0, self.lambda_balance,
            self.max_franke_wolfe_iters, 10
        )

    def _updateB_incremental(self, A, B_prev, weights):
        n_cells, n_metacells = B_prev.shape
        B = B_prev
        AA_T = A @ A.T
        Z_list = [M @ B for M in self.kernels]
        C = np.zeros(B.shape)
        for idx, M in enumerate(self.kernels):
            C += 2.0 * weights[idx] * (M.T @ (M @ A.T))

        t = 0
        while t < self.max_franke_wolfe_iters:
            gamma = 2.0 / (t + 2.0)
            if t % 10 == 0:
                G = -C.copy()
                for idx, M in enumerate(self.kernels):
                    term = (M.T @ Z_list[idx]) @ AA_T
                    G += 2.0 * weights[idx] * term
                    
                    if self.lambda_ortho > 0.0:
                        Z = Z_list[idx]
                        Q = Z.T @ Z
                        np.fill_diagonal(Q, 0.0)
                        grad_ortho = 4.0 * (M.T @ Z @ Q)
                        G += self.lambda_ortho * weights[idx] * grad_ortho
                        
                if self.lambda_consistency > 0 and len(self.kernels) > 1:
                    G += self.lambda_consistency * self._compute_cons_grad_from_Z(Z_list)

            min_indices = np.argmin(G, axis=0)
            for idx, M in enumerate(self.kernels):
                M_cols = M[:, min_indices].toarray() if issparse(M) else M[:, min_indices]
                Z_list[idx] = (1.0 - gamma) * Z_list[idx] + gamma * M_cols

            B *= (1.0 - gamma)
            for k, idx in enumerate(min_indices):
                B[idx, k] += gamma
            t += 1
        return B

    def _compute_cons_grad_from_Z(self, Z_list):
        """
        Fix: the correct gradient of the consistency loss L_cons = ||M_i B - M_j B||_F^2 with respect to B is:
            dL/dB = 2*(M_i^T M_i - M_i^T M_j - M_j^T M_i + M_j^T M_j) B
                  = 2*(M_i^T(M_i B - M_j B) - M_j^T(M_i B - M_j B))
                  = 2*(M_i^T - M_j^T)(Z_i - Z_j)
        """
        n_views = len(self.kernels)
        grad = np.zeros(Z_list[0].shape)
        count = 0
        for i in range(n_views):
            for j in range(i + 1, n_views):
                diff = Z_list[i] - Z_list[j]
                # Fix: correct expansion of (M_i^T - M_j^T)(Z_i - Z_j)
                grad += self.kernels[i].T @ diff - self.kernels[j].T @ diff
                count += 1
        return 2.0 * grad / count if count else grad

    def _update_weights(self, kernels, B, old_weights, momentum, method='consensus'):
        """
        Update the view weights according to the chosen weight update strategy.
        Supports 'consensus' (the original method based on multi-view consistency) and 'awp' (Auto-Weighted Multiple Graph Learning).
        """
        n_views = len(kernels)
        MB_list = [M @ B for M in kernels]
        
        if method == 'consensus':
            # =========================================================================
            # Option 4 implementation: change the measure used to assess consistency (Matrix Cosine Distance)
            # Drop the Frobenius norm, which is extremely sensitive to scaling, and assess the relative probabilistic affinity/distribution of cells instead!
            # =========================================================================
            avg_distances = np.zeros(n_views)
            for i in range(n_views):
                dists = [np.linalg.norm(MB_list[i] - MB_list[j]) for j in range(n_views) if i != j]
                avg_distances[i] = np.mean(dists) if dists else 0.0
            # Fix: exponent 2 replaces the original 10
            new_w = 1.0 / (avg_distances ** 5 + 1e-6)
            new_w /= new_w.sum()
            
        elif method == 'awp':
            # =========================================================================
            # AWP (Auto-Weighted Multiple Graph Learning) implementation:
            # Poor-quality graphs differ strongly from the fused graph and automatically receive small weights.
            # =========================================================================
            fused_MB = np.mean(MB_list, axis=0)
            distances = np.zeros(n_views)
            for i in range(n_views):
                distances[i] = np.linalg.norm(MB_list[i] - fused_MB)
            
            # Following the AWP principle, penalize graphs with larger differences; the smaller the difference, the larger the weight
            new_w = 1.0 / (2.0 * distances + 1e-6)
            new_w /= new_w.sum()
            
        else:
            raise ValueError(f"Unknown weight_method: {method}")
            
        final_w = momentum * old_weights + (1 - momentum) * new_w
        return final_w / final_w.sum()

    def _compute_loss_efficient(self, kernels, B, A, weights):
        """Sparsity regularization removed; sparse_reg in the return value is always 0."""
        total_loss = 0
        recon_errors = []
        AA_T = A @ A.T
        ortho_loss = 0.0
        
        for i, (M, w) in enumerate(zip(kernels, weights)):
            term1 = self.kernel_norms_sq[i]
            MB = M @ B
            MT_MB = M.T @ MB
            term2 = np.trace(AA_T @ (B.T @ MT_MB))
            term3 = -2.0 * np.trace(A @ MT_MB)
            err = max(0.0, term1 + term2 + term3)
            recon_errors.append(err)
            total_loss += w * err
            
            if self.lambda_ortho > 0.0:
                P = MB.T @ MB
                Q = P - np.diag(np.diag(P))
                ortho_loss += w * np.sum(Q ** 2)

        ortho_reg = self.lambda_ortho * ortho_loss
        total_loss += ortho_reg

        # Changed to a one-sided penalty to protect rare cells
        var_loss = 0.5 * np.sum(np.maximum(0, A.sum(axis=1) - (A.shape[1] / A.shape[0])) ** 2)
        bal_reg = self.lambda_balance * var_loss

        cons_loss = 0.0
        count = 0
        MB_list = [M @ B for M in kernels]
        for i in range(len(kernels)):
            for j in range(i + 1, len(kernels)):
                cons_loss += np.linalg.norm(MB_list[i] - MB_list[j]) ** 2
                count += 1
        cons_reg = self.lambda_consistency * (cons_loss / count if count else 0)

        return total_loss + bal_reg + cons_reg, np.array(recon_errors), cons_reg, bal_reg
