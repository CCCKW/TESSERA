import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_overmerging_metrics(cell_to_metacell, true_labels):
    """
    Evaluate whether a metacell partition shows "large and impure" over-merging (hub effect).

    Parameters
    ----------
    cell_to_metacell : array-like
        Length-N array with the metacell ID assigned to each cell.
    true_labels : array-like
        Length-N array with the true cell type of each cell (ground truth).

    Returns
    -------
    dict
        Two metrics in [0, 1], WCOS and HWIS. Values closer to 1 are better; values closer to 0 indicate a more severe problem.
    """
    df = pd.DataFrame({
        'metacell_id': cell_to_metacell,
        'true_label': true_labels
    })
    
    total_cells = len(df)
    
    # Penalty value of each metacell
    penalties = []
    squared_penalties = []
    
    # Iterate over metacells
    for mc_id, group in df.groupby('metacell_id'):
        size = len(group)
        size_fraction = size / total_cells  # fraction of all cells in this metacell (0 to 1)
        
        # Purity of this metacell
        # Purity = fraction of the most frequent true cell type in this metacell
        mode_count = group['true_label'].value_counts().iloc[0]
        purity = mode_count / size
        impurity = 1.0 - purity  # impurity (0 to 1)
        
        # Compute penalty terms
        penalty = size_fraction * impurity
        squared_penalty = (size_fraction ** 2) * impurity
        
        penalties.append(penalty)
        squared_penalties.append(squared_penalty)
        
    # ---------------------------------------------------------
    # Metric 1: WCOS (Worst-Case Overmerging Score)
    # Focuses on the single worst metacell, i.e. the extreme of (largest and most impure).
    # For a metacell with 300 of 700 cells and purity only 0.2, penalty = (300/700) * 0.8 ≈ 0.34
    # WCOS = 1 - 0.34 = 0.66 (a marked drop)
    # ---------------------------------------------------------
    max_penalty = np.max(penalties) if penalties else 0
    wcos = 1.0 - max_penalty
    
    # ---------------------------------------------------------
    # Metric 2: HWIS (Hub-Weighted Impurity Score)
    # Assesses global health. Squaring strongly penalizes uneven size distributions (large metacells are weighted disproportionately).
    # This metric shows whether the algorithm relies on a few "garbage-bin" metacells to absorb hard-to-classify cells.
    # ---------------------------------------------------------
    agg_squared_penalty = np.sum(squared_penalties) if squared_penalties else 0
    hwis = 1.0 - agg_squared_penalty
    
    return {
        "WCOS": float(wcos),
        "HWIS": float(hwis)
    }

class EvaluationMixin:
    """Mixin providing comprehensive model evaluation and the corresponding visualizations (fully decoupled; supports step-by-step calls)."""

    def calculate_metrics(self, cell_types):
        """
        Step 1: compute the core evaluation metrics and cache them as model attributes (computation only, no plotting).

        Parameters
        ----------
        cell_types : array-like
            True cell type labels of the cells.

        Returns
        -------
        purity_df : pandas.DataFrame
            DataFrame containing the purity and size evaluation metrics.
        """
        if not hasattr(self, 'labels'):
            raise RuntimeError("self.labels not found; run fit() first to complete the optimization.")
            
        print("\n" + "=" * 60)
        print("Computing evaluation metrics...")
        print("=" * 60)

        # Build the base DataFrame
        df = pd.DataFrame({'CellType': cell_types, 'Metacell': self.labels})
        
        over_merge = calculate_overmerging_metrics(df['Metacell'], df['CellType'])
        
        wcos = over_merge['WCOS']
        hwis = over_merge['HWIS']
        
        def celltype_frac(x):
            val_counts = x['CellType'].value_counts()
            return val_counts.values[0] / val_counts.values.sum()
            
        def dominant_celltype(x):
            return x['CellType'].value_counts().index[0]

        # Aggregate per metacell
        celltype_fraction = df.groupby("Metacell").apply(celltype_frac)
        celltype_dom = df.groupby("Metacell").apply(dominant_celltype)
        cell_num = df.groupby("Metacell").count()['CellType']

        purity = pd.concat([celltype_dom, celltype_fraction, cell_num], axis=1)
        purity.columns = ['CellType', 'CellType_purity', 'cell_num']

        # Compute penalty factors and baseline adjustment dynamically
        avg_size = purity['cell_num'].mean()
        thre = 2 * avg_size
        
        # 1. Undersize penalty
        purity['w_min'] = 1 - (1 / np.sqrt(purity['cell_num']))
        purity.loc[purity['cell_num'] == 1, 'w_min'] = 0.0 # special case
        
        # 2. Oversize penalty
        excess_ratio = (purity['cell_num'] - thre) / avg_size
        excess_ratio = excess_ratio.clip(lower=0) 
        purity['w_max'] = 1 / (1 + excess_ratio)
        
        # 3. Chance-corrected baseline
        num_unique_types = df['CellType'].nunique()
        baseline = 1.0 / num_unique_types
        purity['P_adj'] = (purity['CellType_purity'] - baseline) / (1 - baseline)
        purity['P_adj'] = purity['P_adj'].clip(lower=0)
        
        # 4. Final core score EP_v2
        purity['EP_v2'] = purity['P_adj'] * purity['w_min'] * purity['w_max']
        
        # Record internal attributes
        self.mean_purity_ = purity['CellType_purity'].mean()
        self.global_score_ = (purity['EP_v2'] * purity['cell_num']).sum() / purity['cell_num'].sum()
        
        # Compute accuracy and map labels for plotting
        hash_meta = purity['CellType'].to_dict()
        df['meta_lb'] = df['Metacell'].map(hash_meta)
        self.accuracy_ = (df['CellType'] == df['meta_lb']).sum() / df.shape[0]

        # Save the results and the caches needed for plotting
        self.purity_df_ = purity
        self._eval_df_cache = df
        self._avg_size_cache = avg_size
        self._thre_cache = thre

        print(f"✅ Metrics computed! ({num_unique_types} cell types found)")
        return self.purity_df_, self._eval_df_cache, self._avg_size_cache, self._thre_cache

    def get_metrics_summary(self):
        """Step 2: print and return the core evaluation metric values (output only, no plotting)."""

        print("-" * 40)
        print(f"Mean Purity (simple mean) : {self.mean_purity_:.4f}")
        print(f"Accuracy                  : {self.accuracy_:.4f}")
        print(f"Global Score (weighted)   : {self.global_score_:.4f}")
        print()
        print("-" * 40)
        
        return {
            'mean_purity': self.mean_purity_,
            'accuracy': self.accuracy_,
            'global_score': self.global_score_
        }

    # ==========================================================
    # The following are standalone step-by-step visualization methods (plot on demand)
    # ==========================================================
