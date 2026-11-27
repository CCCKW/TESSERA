# Installation

TESSERA requires Python ≥ 3.9 and runs on Linux. It was developed and tested with Python 3.9, numpy 2.0.2,
scipy 1.13.1, pandas 2.3.2, scikit-learn 1.6.1, PyTorch 2.6.0, scanpy 1.10.3, cooler 0.10.4 and cooltools 0.7.1.

## From GitHub

We recommend a fresh conda environment:

```bash
conda create -n tessera python=3.9
conda activate tessera

# Install PyTorch first, choosing the build that matches your CUDA version (https://pytorch.org/get-started/locally/)
pip install torch

git clone https://github.com/CCCKW/TESSERA.git
cd TESSERA
pip install .
```

For development, use an editable install: `pip install -e .`

## Check the installation

```python
import tessera

print(tessera.__version__)
```

## Hardware

The preprocessing step (`tessera.pp.process_and_load`) reads every contact file and builds per-chromosome matrices at
each resolution; it uses `cpu_num` worker processes and can use GPUs (`gpu_num`). As a reference, the Lee et al.
snm3C-seq dataset (4,236 cells, three resolutions) was processed on one node with 20 CPU cores and a 600 GB memory
allocation.

## Building this documentation locally

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
