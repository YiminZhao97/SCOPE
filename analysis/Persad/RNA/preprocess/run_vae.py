"""Train the Persad RNA VAE on counts for the supplied highly variable genes."""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.utils.data import DataLoader, Subset

RNA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RNA.parents[2] / 'main' / 'VAE'))
from dataset import scdata
from model import VAE, train

INPUT = RNA / 'data' / 'cd34_multiome_rna_palantir_without_cDC_CLP.h5ad'
OUTPUT = RNA / 'data' / 'cd34_multiome_rna_palantir_without_cDC_CLP_vae.h5ad'


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=INPUT)
    parser.add_argument('--output_data', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Filter the Palantir output or specify --input_data.')

    data = ad.read_h5ad(args.input_data)
    mask = data.var['highly_variable'].to_numpy()
    if mask.sum() != 2499:
        parser.error('Use the 2,499 highly variable genes supplied with the Persad RNA counts.')
    counts = csr_matrix(data.layers['counts'][:, mask])
    hvg = ad.AnnData(X=counts, obs=data.obs.copy(), var=data.var.loc[mask].copy())
    hvg.obs['library_size'] = np.asarray(counts.sum(axis=1)).ravel()
    dataset = scdata(hvg)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dims = [dataset.n_genes, dataset.n_genes, 10, [128, 128], [128, 128]]
    model = VAE(dims).to(device)
    n_train = int(len(dataset) * 0.9)
    train_loader = DataLoader(Subset(dataset, range(n_train)), batch_size=128)
    valid_loader = DataLoader(Subset(dataset, range(n_train, len(dataset))), batch_size=128)
    all_data = DataLoader(dataset, batch_size=128)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    train(model, trainloader=train_loader, validloader=valid_loader, device=device,
          patience=20, savepath=str(args.output_data.parent))
    data.obsm['imputed_hvg'] = model.get_RNA_imputation(all_data, device=device)
    data.obsm['vae_latent_space'] = model.get_latent(all_data, device=device)
    data.write_h5ad(args.output_data)


if __name__ == '__main__':
    run()
