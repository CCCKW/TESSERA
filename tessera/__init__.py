"""
TESSERA: Single-cell multi-view Hi-C data analysis pipeline.
"""

# 1. Expose the core data container (analogous to Scanpy's AnnData)
from .core.hdata import (HData, _make_view_key,
                          MODALITY_HIC, MODALITY_RNA, MODALITY_METH, MODALITY_ATAC)
from .core.create_hdata import create_hdata_from_adata

# 2. Expose the three core operation modules
from . import pp
from . import tl
from . import pl

# 3. Set the version number (optional)
__version__ = "0.1.0"