"""
Carregamento do dataset "Augmented Alzheimer MRI Dataset" (Kaggle).

Reaproveita exatamente a lógica dos notebooks de EDA (M2) e modelagem (M3):
- download/cache via kagglehub
- build_df: varre as pastas por classe e monta um DataFrame de imagens
- rótulo binário: NonDemented (0) vs. qualquer grau de demência (1)

Fonte: https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset
Citação: https://doi.org/10.34740/kaggle/dsv/10215637
"""
import os
import sys
from pathlib import Path

import pandas as pd

DATASET_ID = "uraninjo/augmented-alzheimer-mri-dataset"


def download_dataset() -> Path:
    """Baixa (ou reusa o cache local) do dataset via kagglehub e retorna o path raiz."""
    in_colab = "google.colab" in sys.modules
    if in_colab:
        os.system("pip install -q kagglehub")

    import kagglehub

    expected = Path.home() / ".cache" / "kagglehub" / "datasets" / DATASET_ID.replace("/", os.sep)

    if expected.exists() and any(expected.rglob("*.jpg")):
        data_root = sorted(expected.glob("versions/*"))[-1]
    else:
        data_root = Path(kagglehub.dataset_download(DATASET_ID))

    return data_root


def build_df(base_path: Path) -> pd.DataFrame:
    """Varre um diretório organizado em subpastas por classe e monta um DataFrame
    com uma linha por imagem (filepath, classe)."""
    records = []
    for cls_dir in sorted(Path(base_path).iterdir()):
        if cls_dir.is_dir():
            for img_path in cls_dir.glob("*.jpg"):
                records.append({"filepath": str(img_path), "classe": cls_dir.name})
    return pd.DataFrame(records)


def load_raw_datasets(data_root: Path | None = None):
    """Carrega df_orig e df_aug (Original e Augmented) com rótulo binário aplicado.

    label = 0 -> NonDemented
    label = 1 -> qualquer grau de demência (VeryMild/Mild/Moderate Demented)
    """
    if data_root is None:
        data_root = download_dataset()

    base_aug = Path(data_root) / "AugmentedAlzheimerDataset"
    base_orig = Path(data_root) / "OriginalDataset"

    df_orig = build_df(base_orig)
    df_aug = build_df(base_aug)

    df_orig["label"] = (df_orig["classe"] != "NonDemented").astype(int)
    df_aug["label"] = (df_aug["classe"] != "NonDemented").astype(int)

    return df_orig, df_aug
