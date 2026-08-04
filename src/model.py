"""
Split treino/teste por grupo-fonte e treino do modelo final.

Modelo final escolhido no M3: Random Forest (hiperparâmetros default) com as
32 features de ROI (grid 4x4) — foi o experimento com maior AUC-ROC (0,876) e
maior Recall (0,941) entre os três testados, o que importa aqui dado o
objetivo clínico de minimizar falsos negativos.
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .features import roi_columns

FEATURES_FINAL = roi_columns()


def split_treino_teste(df_full: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df_full, groups=df_full["source_group"]))
    df_train = df_full.iloc[train_idx].copy()
    df_test = df_full.iloc[test_idx].copy()

    overlap = set(df_train["source_group"]) & set(df_test["source_group"])
    assert len(overlap) == 0, "Vazamento: grupos-fonte sobrepostos entre treino e teste."

    return df_train, df_test


def treinar_modelo_final(df_train: pd.DataFrame, features=FEATURES_FINAL, seed: int = 42) -> RandomForestClassifier:
    modelo = RandomForestClassifier(random_state=seed)
    modelo.fit(df_train[features], df_train["label"])
    return modelo


def avaliar_modelo(modelo, df_test: pd.DataFrame, features=FEATURES_FINAL) -> dict:
    y_pred = modelo.predict(df_test[features])
    y_proba = modelo.predict_proba(df_test[features])[:, 1]

    report = classification_report(
        df_test["label"], y_pred, target_names=["NonDemented", "Demented"], output_dict=True
    )
    cm = confusion_matrix(df_test["label"], y_pred)
    auc = roc_auc_score(df_test["label"], y_proba)

    return {
        "y_pred": y_pred,
        "y_proba": y_proba,
        "classification_report": report,
        "confusion_matrix": cm,
        "auc_roc": auc,
    }
