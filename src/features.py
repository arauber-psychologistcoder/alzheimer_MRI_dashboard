"""
Extração de features e agrupamento por imagem-fonte.

Reaproveita integralmente a lógica do notebook de modelagem (M3):
- extrair_features_roi: grid 4x4 sobre a máscara do cérebro (32 features)
- stats_globais: intensidade média/desvio/percentuais claro-escuro (4 features)
- agrupamento por pHash: liga cada imagem "Augmented" à imagem "Original" mais
  semelhante, para que treino/teste sejam separados por imagem-fonte e não por
  imagem individual (mitiga, mas não elimina, o vazamento entre train/test —
  ver limitação no README e no dashboard).
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import cv2
import imagehash
from PIL import Image

ROI_GRID_SIZE = 4
ROI_THRESH = 10
MAX_PHASH_DIST = 12
N_WORKERS = max(1, (os.cpu_count() or 4) - 1)


def extrair_features_roi(filepath, grid_size: int = ROI_GRID_SIZE, thresh: int = ROI_THRESH) -> dict:
    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    mask = img > thresh
    if mask.sum() == 0:
        rows, cols = [0, img.shape[0]], [0, img.shape[1]]
    else:
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
    y0, y1 = rows[0], rows[-1] + 1
    x0, x1 = cols[0], cols[-1] + 1
    brain = img[y0:y1, x0:x1]

    h, w = brain.shape
    ys = np.linspace(0, h, grid_size + 1, dtype=int)
    xs = np.linspace(0, w, grid_size + 1, dtype=int)

    feats = {}
    for i in range(grid_size):
        for j in range(grid_size):
            cell = brain[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            feats[f"roi_{i}_{j}_mean"] = float(cell.mean()) if cell.size else 0.0
            feats[f"roi_{i}_{j}_std"] = float(cell.std()) if cell.size else 0.0
    return feats


def stats_globais(filepath) -> dict:
    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    return {
        "mean_px": float(img.mean()),
        "std_px": float(img.std()),
        "dark_pct": float((img < 50).mean() * 100),
        "bright_pct": float((img > 200).mean() * 100),
    }


def roi_columns(grid_size: int = ROI_GRID_SIZE):
    cols = []
    for i in range(grid_size):
        for j in range(grid_size):
            cols += [f"roi_{i}_{j}_mean", f"roi_{i}_{j}_std"]
    return cols


GLOBAL_COLS = ["mean_px", "std_px", "dark_pct", "bright_pct"]


def _phash_one(path):
    h = imagehash.phash(Image.open(path))
    return int(str(h), 16)


def _phash_array(paths, n_workers: int = N_WORKERS):
    paths = list(paths)
    if n_workers <= 1 or len(paths) < 200:
        return np.array([_phash_one(p) for p in paths], dtype=np.uint64)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        hashes = list(ex.map(_phash_one, paths, chunksize=64))
    return np.array(hashes, dtype=np.uint64)


def _hamming_matrix(a, b, block=500):
    nearest_idx = np.empty(len(a), dtype=np.int32)
    nearest_dist = np.empty(len(a), dtype=np.uint8)
    for start in range(0, len(a), block):
        chunk = a[start:start + block][:, None]
        xor = np.bitwise_xor(chunk, b[None, :])
        dist = np.array([[bin(v).count("1") for v in row] for row in xor])
        nearest_idx[start:start + block] = dist.argmin(axis=1)
        nearest_dist[start:start + block] = dist.min(axis=1)
    return nearest_idx, nearest_dist


def agrupar_por_imagem_fonte(df_orig: pd.DataFrame, df_aug: pd.DataFrame) -> pd.DataFrame:
    """Liga cada imagem Augmented à imagem Original mais próxima via pHash
    (distância de Hamming <= MAX_PHASH_DIST). Cada imagem Original vira seu
    próprio grupo; Augmented sem correspondência clara vira grupo próprio também.
    Retorna df_full com a coluna 'source_group'.
    """
    orig_hashes = _phash_array(df_orig["filepath"])
    aug_hashes = _phash_array(df_aug["filepath"])

    nearest_idx, nearest_dist = _hamming_matrix(aug_hashes, orig_hashes)

    df_orig = df_orig.copy()
    df_aug = df_aug.copy()
    df_orig["source_group"] = np.arange(len(df_orig))
    df_aug["source_group"] = np.where(
        nearest_dist <= MAX_PHASH_DIST, nearest_idx, np.arange(len(df_aug)) + len(df_orig)
    )

    df_full = pd.concat([df_orig, df_aug], ignore_index=True)
    return df_full


def _features_par(filepath):
    feats = extrair_features_roi(filepath)
    feats.update(stats_globais(filepath))
    return feats


def extrair_todas_features(df_full: pd.DataFrame, n_workers: int = N_WORKERS) -> pd.DataFrame:
    """Adiciona as colunas de features ROI e globais a df_full.

    Roda em paralelo (ProcessPoolExecutor) por padrão — em ~6.400 imagens o loop
    serial era o gargalo do pipeline; com N_WORKERS processos isso cai várias vezes.
    """
    filepaths = df_full["filepath"].tolist()

    if n_workers <= 1 or len(filepaths) < 200:
        records = [_features_par(fp) for fp in filepaths]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            records = list(ex.map(_features_par, filepaths, chunksize=64))

    df_feats = pd.DataFrame(records)
    df_full = pd.concat([df_full.reset_index(drop=True), df_feats], axis=1)
    return df_full
