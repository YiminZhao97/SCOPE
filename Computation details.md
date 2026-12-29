## System Requirements

### Software dependencies

For the tested Linux x86_64 CPU environment, use **CPython 3.12.7**, **pip 24.2**
and [the complete Python dependency list](requirements.txt).
The [installation instructions](README.md#tested-python-environment) include
an end-to-end Palantir and SCOPE test. Selected versions are listed below.

| Package | Version |
|---------|---------|
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scipy | 1.13.1 |
| scikit-learn | 1.5.1 |
| joblib | 1.4.2 |
| matplotlib | 3.9.2 |
| seaborn | 0.13.2 |
| scanpy | 1.11.0 |
| anndata | 0.11.3 |
| torch (PyTorch) | 2.6.0+cpu |
| cvxpy | 1.7.5 |
| palantir | 1.4.4 |
| imageio | 2.33.1 |

### Platforms

- The pinned environment was tested on Ubuntu 24.04, x86_64, CPU.
- Earlier development used macOS (Darwin 26.4.1, Anaconda Python 3.12.7).
- The dataset runs below used Linux on the Fred Hutch SLURM cluster.

## Computational Resources

**Computing partition:** Jobs were run on the Fred Hutch  SLURM partition. Compute nodes are dual-socket **Intel Xeon Gold 6154 @ 3.00 GHz (2 × 18 physical cores, 72 threads per node)**.

Setty dataset: 

- For preprocessing, the scVI was trained using single NVIDIA L40S. The estimated running time is about 5 minutes.
- For running SCOPE, each job was executed on a single node with **3 CPU cores** and **90 GB RAM**, with an estimated runtime of approximately **10 minutes**.

Persad dataset:  

- For preprocessing of RNA modality, the scVI was trained using single NVIDIA L40S. The estimated running time is about 5 minutes.
- For running SCOPE on RNA modality, each job was executed on a single node with **3 CPU cores** and **90 GB RAM**, with an estimated runtime of approximately **10 minutes**.
- For preprocessing of ATAC modality, the PeakVI was trained using single NVIDIA L40S. The estimated running time is about **20 minutes**.
- For running SCOPE on ATAC modality, each job was executed on a single node with **3 CPU cores** and **90 GB RAM**, with an estimated runtime of approximately **10 minutes**.

Weinreb dataset:

- For running SCOPE, each job was executed on a single node with **8 CPU cores** and **160 GB RAM**, using **multi-threaded parallelization across the 8 cores**, with a total runtime of approximately **4 hours**.

Wohlschlegel dataset:

- For running SCOPE on RNA modality, each job was executed on a single node with **3 CPU cores** and **90 GB RAM**, with an estimated runtime of approximately **30 minutes**.
- For preprocessing, the PeakVI was trained using single NVIDIA L40S. The estimated running time is about **30 minutes**.
- For running SCOPE on ATAC modality, each job was executed on a single node with **3 CPU cores** and **90 GB RAM**, with an estimated runtime of approximately **1 hour**.

