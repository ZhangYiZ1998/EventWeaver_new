"""Subclass of the official FrankenMotion TextEmbeddings that loads one fixed text PCA instead of fitting its own.

The official text_part.py fits the PCA on every row of clip.npy (a cache built from all annotation texts of all
splits, val / test included). Here both label arms load the same PCA from the shared normalisation artifact
(shared_norm.py: fitted once on the train texts of both arms); the rest of the class is unchanged.
"""
import hashlib
import json
import os

import numpy as np

from src.data.text_part import TextEmbeddings

PCA_ARRAYS = ('mean_', 'components_', 'explained_variance_', 'explained_variance_ratio_', 'singular_values_')


def fit_rows(embeddings, embeddings_index, embeddings_slice, texts):
    """Fitting texts -> cache rows; a text missing from the cache raises."""
    missing = [t for t in texts if t not in embeddings_index]
    if missing:
        raise KeyError(f'{len(missing)} fitting texts are not in the CLIP cache, e.g. {missing[:5]}')
    rows = []
    for t in texts:
        b, e = embeddings_slice[embeddings_index[t]]
        assert e - b == 1, (t, b, e)
        rows.append(int(b))
    assert len(set(rows)) == len(rows), 'fitting texts map to repeated cache rows'
    return rows


def load_pca_artifact(art_dir):
    """The fixed PCA of the shared normalisation artifact: pca.pkl must equal pca_arrays.npz on the five arrays and
    the npz sha256 must equal the MANIFEST value (any mismatch raises)."""
    import pickle
    import sklearn
    m = json.load(open(os.path.join(art_dir, 'MANIFEST.json')))
    assert sklearn.__version__ == m['sklearn_version'], (sklearn.__version__, m['sklearn_version'])
    npz_path = os.path.join(art_dir, 'pca_arrays.npz')
    got = hashlib.sha256(open(npz_path, 'rb').read()).hexdigest()
    assert got == m['outputs']['pca_arrays.npz'], f'PCA arrays sha differs: {got}'
    arr = np.load(npz_path)
    with open(os.path.join(art_dir, 'pca.pkl'), 'rb') as f:
        model = pickle.load(f)
    for k in PCA_ARRAYS:
        if not np.array_equal(getattr(model, k), arr[k]):
            raise ValueError(f'{k} of pca.pkl differs from pca_arrays.npz')
    return model, m


class TextEmbeddingsSharedPCA(TextEmbeddings):
    def __init__(self, *args, pca: int = 0, pca_artifact: str = None, **kwargs):
        assert pca > 0 and pca_artifact is not None, 'needs pca > 0 and the shared normalisation artifact'
        super().__init__(*args, pca=0, **kwargs)      # parent with pca=0: no fit on all rows
        self.pca = pca
        model, m = load_pca_artifact(pca_artifact)
        assert model.n_components == pca, (model.n_components, pca)
        got = hashlib.sha256(open(os.path.join(self.embeddings_folder, 'clip.npy'), 'rb').read()).hexdigest()
        if got != m['inputs']['clip.npy']:
            raise ValueError('the text cache clip.npy differs from the one the PCA artifact was built with')
        self.pca_components = model
        self.pca_artifact_manifest = m
        print(f'[fm_text] shared PCA from {pca_artifact} (pca_arrays sha {m["outputs"]["pca_arrays.npz"][:12]})')
