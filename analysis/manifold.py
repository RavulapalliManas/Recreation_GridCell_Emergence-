from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import SpectralEmbedding


def pca_projection(embeddings: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    projector = PCA(n_components=n_components, random_state=0)
    projected = projector.fit_transform(embeddings)
    return projected, projector.explained_variance_ratio_


def spectral_projection(embeddings: np.ndarray, n_components: int = 3, n_neighbors: int = 12) -> np.ndarray:
    embedder = SpectralEmbedding(
        n_components=n_components,
        n_neighbors=n_neighbors,
        affinity="nearest_neighbors",
        random_state=0,
    )
    return embedder.fit_transform(embeddings)
