"""
Treina o modelo final e salva os artefatos usados pelo dashboard (app/app.py):

  models/rf_model.joblib          -> Random Forest treinado
  models/test_predictions.parquet -> features + predições do conjunto de teste
  models/metrics.json             -> métricas do modelo final (para a aba "Panorama Geral")
  models/dataset_summary.json     -> estatísticas do dataset completo (para EDA no dashboard)

Uso:
    python train_model.py

Requer o dataset baixado (via kagglehub, automático no primeiro run — é
necessário ter uma conta Kaggle e o arquivo ~/.kaggle/kaggle.json configurado,
ou definir as variáveis de ambiente KAGGLE_USERNAME / KAGGLE_KEY).
"""
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import load_raw_datasets
from src.features import agrupar_por_imagem_fonte, extrair_todas_features, roi_columns, N_WORKERS
from src.model import split_treino_teste, treinar_modelo_final, avaliar_modelo, FEATURES_FINAL

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def _tempo(t0):
    return f"{time.time() - t0:.1f}s"


def main():
    t0 = time.time()
    print(f"[Passo 1/5] Carregando dataset (download/cache via kagglehub)...", flush=True)
    df_orig, df_aug = load_raw_datasets()
    print(f"  -> Original: {len(df_orig):,} | Augmented: {len(df_aug):,}  ({_tempo(t0)})", flush=True)

    t1 = time.time()
    print("[Passo 2/5] Agrupando por imagem-fonte (pHash, paralelizado em "
          f"{N_WORKERS} processos) para evitar vazamento no split...", flush=True)
    df_full = agrupar_por_imagem_fonte(df_orig, df_aug)
    print(f"  -> {len(df_full):,} imagens | {df_full['source_group'].nunique():,} grupos-fonte  ({_tempo(t1)})", flush=True)

    t2 = time.time()
    n_total = len(df_full)
    print(f"[Passo 3/5] Extraindo features (ROI 4x4 + globais) de {n_total:,} imagens, "
          f"em {N_WORKERS} processos paralelos. Isso é o passo mais pesado — "
          "em ~6.400 imagens costuma levar de 2 a 6 minutos dependendo da máquina.", flush=True)
    df_full = extrair_todas_features(df_full)
    print(f"  -> features extraídas  ({_tempo(t2)})", flush=True)

    t3 = time.time()
    print("[Passo 4/5] Split treino/teste por grupo-fonte e treino do modelo final...", flush=True)
    df_train, df_test = split_treino_teste(df_full)
    modelo = treinar_modelo_final(df_train)
    resultado = avaliar_modelo(modelo, df_test)

    print(f"  -> AUC-ROC (teste): {round(resultado['auc_roc'], 3)} | "
          f"Recall (Demented): {round(resultado['classification_report']['Demented']['recall'], 3)}  ({_tempo(t3)})", flush=True)

    t4 = time.time()
    print("[Passo 5/5] Salvando artefatos em models/ ...", flush=True)
    joblib.dump(modelo, MODELS_DIR / "rf_model.joblib")

    df_test_out = df_test.copy()
    df_test_out["pred"] = resultado["y_pred"]
    df_test_out["proba_demented"] = resultado["y_proba"]
    df_test_out["tipo_erro"] = "Acerto"
    df_test_out.loc[
        (df_test_out["label"] == 1) & (df_test_out["pred"] == 0), "tipo_erro"
    ] = "Falso Negativo"
    df_test_out.loc[
        (df_test_out["label"] == 0) & (df_test_out["pred"] == 1), "tipo_erro"
    ] = "Falso Positivo"
    df_test_out.to_parquet(MODELS_DIR / "test_predictions.parquet", index=False)

    metrics = {
        "auc_roc": float(resultado["auc_roc"]),
        "classification_report": resultado["classification_report"],
        "confusion_matrix": resultado["confusion_matrix"].tolist(),
        "n_train": int(len(df_train)),
        "n_test": int(len(df_test)),
        "features_final": FEATURES_FINAL,
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    dataset_summary = {
        "n_total": int(len(df_full)),
        "n_original": int(len(df_orig)),
        "n_augmented": int(len(df_aug)),
        "n_grupos_fonte": int(df_full["source_group"].nunique()),
        "distribuicao_classe": df_full["classe"].value_counts().to_dict(),
        "distribuicao_label": df_full["label"].value_counts().to_dict(),
    }
    with open(MODELS_DIR / "dataset_summary.json", "w") as f:
        json.dump(dataset_summary, f, indent=2, ensure_ascii=False)

    print(f"  -> artefatos salvos  ({_tempo(t4)})", flush=True)
    print(f"Concluído em {_tempo(t0)}. Artefatos salvos em models/.", flush=True)


if __name__ == "__main__":
    main()
