import scanpy as sc
from tessera.core.hdata import HData, _make_view_key, MODALITY_HIC

def create_hdata_from_adata(adata, 
                            data_dir=None, 
                            output_dir=None, 
                            genome_reference_path=None, 
                            chrom_list=None, 
                            resolution=None):
    """
    Create an HData object from an AnnData object.
    Extracts the obs and embedding data from the AnnData object and stores them in HData.
    The view key has the format "hic_<resolution>".
    """
    
    if adata is None:
        raise ValueError("The input AnnData object must not be None")
    if adata.obs is None or adata.obs.empty:
        raise ValueError("The obs of the AnnData object must not be empty")
    if data_dir is None:
        raise ValueError("The data directory (data_dir) must not be empty")
    if output_dir is None:
        raise ValueError("The output directory (output_dir) must not be empty")
    if genome_reference_path is None:
        raise ValueError("The genome reference path (genome_reference_path) must not be empty")
    if chrom_list is None or not chrom_list:
        raise ValueError("The chromosome list (chrom_list) must not be empty")
    if resolution is None or not resolution:
        raise ValueError("The resolution list (resolutions) must not be empty")
    
    hdata = HData(
        data_dir=data_dir,
        output_dir=output_dir,
        genome_reference_path=genome_reference_path,
        chrom_list=chrom_list,
        resolutions=resolution
    )

    res = resolution[0] if isinstance(resolution, list) else resolution
    vk = _make_view_key(MODALITY_HIC, res)

    hdata.views_pca[vk]  = adata.uns.get('X_pca', None)
    hdata.views_umap[vk] = adata.uns.get('X_umap', None)
    hdata.obs = adata.obs.copy()

    return hdata
    