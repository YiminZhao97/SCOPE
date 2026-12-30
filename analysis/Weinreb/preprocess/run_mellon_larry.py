import argparse
from pathlib import Path

import numpy as np
import palantir
import mellon
import scanpy as sc
import warnings
from numba.core.errors import NumbaDeprecationWarning

warnings.simplefilter("ignore", category=NumbaDeprecationWarning)

DATA = Path(__file__).resolve().parents[1] / 'data'
parser = argparse.ArgumentParser(description='Estimate Mellon density for the Weinreb dataset')
parser.add_argument('--input_data', type=Path,
                    default=DATA / 'Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir.h5ad')
parser.add_argument('--output_data', type=Path,
                    default=DATA / 'Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir_mellon.h5ad')
args = parser.parse_args()
if not args.input_data.is_file():
    parser.error(f'Missing {args.input_data}. Run run_palantir.ipynb first or specify --input_data.')
ad = sc.read_h5ad(args.input_data)

#dm_res = palantir.utils.run_diffusion_maps(ad, pca_key="X_pca", n_components=20)
model = mellon.DensityEstimator()
log_density = model.fit_predict(ad.obsm["DM_EigenVectors"])

predictor = model.predict

ad.obs["mellon_log_density"] = log_density
ad.obs["mellon_log_density_clipped"] = np.clip(
    log_density, *np.quantile(log_density, [0.05, 1])
)

args.output_data.parent.mkdir(parents=True, exist_ok=True)
ad.write_h5ad(args.output_data)

