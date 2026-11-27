API reference
=============

.. currentmodule:: tessera

Data container
--------------

.. autosummary::
   :toctree: generated

   HData
   create_hdata_from_adata

Preprocessing: ``tessera.pp``
-----------------------------

.. autosummary::
   :toctree: generated

   pp.process_and_load
   pp.recompute_embedding
   pp.add_omics_view
   pp.cal_is

Tools: ``tessera.tl``
---------------------

Model fitting

.. autosummary::
   :toctree: generated

   tl.recommend_metacell_num
   tl.init_model
   tl.compute_kernels
   tl.initialize_waypoints
   tl.fit

Evaluation

.. autosummary::
   :toctree: generated

   tl.evaluate
   tl.evaluate_metacell

Metacell contact maps

.. autosummary::
   :toctree: generated

   tl.aggregate_metacell_mat
   tl.aggregate_metacell_mat_consensus
   tl.aggregate_metacell_mat_EM
   tl.aggregate_metacell_pairs
   tl.balance_metacells

Plotting: ``tessera.pl``
------------------------

Embeddings and metacell summaries

.. autosummary::
   :toctree: generated

   pl.plot_views
   pl.plot_initialization
   pl.plot_metacells
   pl.plot_metacells2
   pl.plot_specific_metacell
   pl.plot_umap_assignment
   pl.plot_umap_comparison
   pl.plot_metacell_sizes
   pl.plot_metacell_depth
   pl.plot_depth_distribution
   pl.plot_basic_purity
   pl.plot_ep_score

Contact maps

.. autosummary::
   :toctree: generated

   pl.plot_metacell_region
   pl.plot_metacell_heatmap
   pl.plot_metacell_heatmap_enhanced
   pl.plot_cell_of_metacell_heatmap
   pl.plot_cell_of_metacell_heatmap_enhanced
   pl.plot_celltype_heatmaps
   pl.plot_celltype_heatmaps_enhanced
   pl.plot_celltype_heatmaps_oe
   pl.plot_celltype_triangle_heatmaps
   pl.plot_celltype_triangle_heatmaps_oe
   pl.plot_metacell_insulation_strips
