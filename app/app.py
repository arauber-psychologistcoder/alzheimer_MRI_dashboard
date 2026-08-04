"""
Dashboard — Padrões de intensidade regional em MRI como preditores de Alzheimer
Projeto Integrado — Especialização em Ciência de Dados (Unimontes)
Ariane Rauber | Gerson Santos

Rodar com:  streamlit run app/app.py
(Requer models/*.joblib e models/*.parquet — gerados por train_model.py)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from PIL import Image

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.model import FEATURES_FINAL

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

st.set_page_config(
    page_title="Alzheimer via MRI — Modelo Interpretável",
    page_icon="🧠",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────────
# Carregamento de artefatos (cache)
# ──────────────────────────────────────────────────────────────────────────

@st.cache_resource
def carregar_modelo():
    return joblib.load(MODELS_DIR / "rf_model.joblib")


@st.cache_data
def carregar_test_predictions():
    return pd.read_parquet(MODELS_DIR / "test_predictions.parquet")


@st.cache_data
def carregar_json(nome):
    with open(MODELS_DIR / nome, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def carregar_explainer(_modelo):
    return shap.TreeExplainer(_modelo)


artefatos_ok = (MODELS_DIR / "rf_model.joblib").exists() and (MODELS_DIR / "test_predictions.parquet").exists()

if not artefatos_ok:
    st.error(
        "Artefatos do modelo não encontrados em `models/`.\n\n"
        "Rode primeiro: `python train_model.py` (requer o dataset baixado via kagglehub — "
        "veja o README para configurar as credenciais do Kaggle)."
    )
    st.stop()

modelo = carregar_modelo()
df_test = carregar_test_predictions()
metrics = carregar_json("metrics.json")
dataset_summary = carregar_json("dataset_summary.json")
explainer = carregar_explainer(modelo)

ROI_MEAN_COLS = [c for c in FEATURES_FINAL if c.endswith("_mean")]
ROI_STD_COLS = [c for c in FEATURES_FINAL if c.endswith("_std")]

# ──────────────────────────────────────────────────────────────────────────
# Cabeçalho + Ato 1 (Problema) + Limitações (visíveis sem rolar)
# ──────────────────────────────────────────────────────────────────────────

st.title("🧠 Padrões de intensidade regional em MRI como preditores de Alzheimer")
st.caption("Classificação binária com Random Forest e explicabilidade via SHAP · Ariane Rauber & Gerson Santos")

col_narr, col_warn = st.columns([1.3, 1])

with col_narr:
    st.markdown(
        "**O problema.** O diagnóstico de Alzheimer ainda depende fortemente de avaliação "
        "clínica especializada — processo demorado e de acesso desigual. Este projeto testa "
        "se padrões de intensidade em regiões da imagem de MRI conseguem discriminar pacientes "
        "com algum grau de demência de controles saudáveis, e explica *quais regiões* pesaram "
        "em cada decisão do modelo."
    )

with col_warn:
    st.warning(
        "⚠️ **Limitação de dados:** o dataset não tem identificador de paciente. O agrupamento "
        "por imagem-fonte (pHash) usado no split é uma heurística, não uma garantia — pode haver "
        "vazamento residual entre treino e teste, o que tende a inflar as métricas abaixo."
    )
    st.warning(
        "⚠️ **Nível da análise:** avaliação em nível de imagem (não de paciente). Trate o AUC-ROC "
        "e o Recall como um teto otimista de desempenho, não como estimativa de generalização real."
    )

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Panorama Geral", "🔎 Predição Individual + SHAP", "🌐 Interpretabilidade Global"])

# ──────────────────────────────────────────────────────────────────────────
# TAB 1 — Panorama Geral (Ato 2: Dados · Ato 3: Modelo)
# ──────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Os dados")
    st.markdown(
        "Fonte: *Augmented Alzheimer MRI Dataset* (Kaggle, derivado do estudo OASIS-1). "
        "Imagens em escala de cinza, 176×208 px, organizadas em 4 classes de gravidade de demência "
        "(agrupadas aqui em rótulo binário: NonDemented vs. Demented)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Imagens (Original)", f"{dataset_summary['n_original']:,}")
    c2.metric("Imagens (Augmented)", f"{dataset_summary['n_augmented']:,}")
    c3.metric("Total", f"{dataset_summary['n_total']:,}")
    c4.metric("Grupos-fonte", f"{dataset_summary['n_grupos_fonte']:,}")

    dist = pd.Series(dataset_summary["distribuicao_classe"]).sort_values(ascending=False)
    st.bar_chart(dist)

    st.subheader("O modelo")
    st.markdown(
        "**Random Forest** (hiperparâmetros default) treinado sobre **32 features de ROI** "
        "(grid 4×4 de intensidade média e desvio-padrão de pixel sobre a máscara do cérebro). "
        "Foi o experimento com melhor AUC-ROC e Recall entre os três testados no M3 — priorizando "
        "Recall porque, clinicamente, um falso negativo (paciente com Alzheimer não detectado) "
        "é mais custoso que um falso positivo."
    )

    rep = metrics["classification_report"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AUC-ROC (teste)", f"{metrics['auc_roc']:.3f}")
    m2.metric("Recall (Demented)", f"{rep['Demented']['recall']:.3f}")
    m3.metric("F1 (Demented)", f"{rep['Demented']['f1-score']:.3f}")
    m4.metric("Precisão (Demented)", f"{rep['Demented']['precision']:.3f}")

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["NonDemented", "Demented"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["NonDemented", "Demented"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predito"); ax.set_ylabel("Real"); ax.set_title("Matriz de Confusão (teste)")
    st.pyplot(fig, use_container_width=False)

# ──────────────────────────────────────────────────────────────────────────
# TAB 2 — Predição Individual + SHAP local
# ──────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("Escolha um caso do conjunto de teste para ver a predição do modelo e a explicação SHAP local.")

    colf1, colf2, colf3 = st.columns([1, 1, 1])
    tipo_filtro = colf1.selectbox(
        "Filtrar por resultado", ["Todos", "Acerto", "Falso Negativo", "Falso Positivo"]
    )
    df_filtrado = df_test if tipo_filtro == "Todos" else df_test[df_test["tipo_erro"] == tipo_filtro]

    if len(df_filtrado) == 0:
        st.info(f"Nenhum caso do tipo '{tipo_filtro}' no conjunto de teste.")
    else:
        if colf2.button("🎲 Sortear caso"):
            st.session_state["idx_caso"] = df_filtrado.sample(1).index[0]
        if "idx_caso" not in st.session_state or st.session_state["idx_caso"] not in df_filtrado.index:
            st.session_state["idx_caso"] = df_filtrado.index[0]

        idx_caso = colf3.selectbox(
            "ou selecione o índice", df_filtrado.index.tolist(),
            index=df_filtrado.index.get_loc(st.session_state["idx_caso"])
            if st.session_state["idx_caso"] in df_filtrado.index else 0,
        )
        st.session_state["idx_caso"] = idx_caso
        row = df_test.loc[idx_caso]

        col_img, col_pred, col_shap = st.columns([1, 1, 2])

        with col_img:
            try:
                st.image(Image.open(row["filepath"]), caption=f"Classe original: {row['classe']}", use_container_width=True)
            except Exception:
                st.info("Imagem não encontrada localmente (path do ambiente de treino).")

        with col_pred:
            st.metric("Predição", "Demented" if row["pred"] == 1 else "NonDemented")
            st.metric("Probabilidade (Demented)", f"{row['proba_demented']:.1%}")
            st.metric("Rótulo real", "Demented" if row["label"] == 1 else "NonDemented")
            cor = {"Acerto": "🟢", "Falso Negativo": "🔴", "Falso Positivo": "🟠"}[row["tipo_erro"]]
            st.markdown(f"{cor} **{row['tipo_erro']}**")

        with col_shap:
            explicacao = explainer(df_test.loc[[idx_caso], FEATURES_FINAL])
            exp_classe1 = shap.Explanation(
                values=explicacao.values[0, :, 1],
                base_values=explicacao.base_values[0, 1],
                data=explicacao.data[0],
                feature_names=FEATURES_FINAL,
            )
            fig_w = plt.figure(figsize=(7, 6))
            shap.plots.waterfall(exp_classe1, max_display=10, show=False)
            st.pyplot(fig_w, use_container_width=True)
            plt.close(fig_w)

# ──────────────────────────────────────────────────────────────────────────
# TAB 3 — Interpretabilidade Global (Ato 4: Limitações revisitadas)
# ──────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown(
        "Importância média (|SHAP|) de cada região sobre uma amostra do conjunto de teste "
        "— quanto maior, mais aquela região pesa nas decisões do modelo, na média."
    )

    amostra_n = min(200, len(df_test))
    amostra = df_test.sample(amostra_n, random_state=42)
    explicacao_global = explainer(amostra[FEATURES_FINAL])
    shap_vals_classe1 = explicacao_global.values[:, :, 1]

    col_bar, col_grid = st.columns(2)

    with col_bar:
        st.markdown("**Ranking de features (top 10)**")
        fig_bar = plt.figure(figsize=(6, 5))
        shap.summary_plot(
            shap_vals_classe1, amostra[FEATURES_FINAL], plot_type="bar", max_display=10, show=False
        )
        st.pyplot(fig_bar, use_container_width=True)
        plt.close(fig_bar)

    with col_grid:
        st.markdown("**Mapa de importância por região do cérebro (grid 4×4)**")
        mean_abs_shap = pd.Series(np.abs(shap_vals_classe1).mean(axis=0), index=FEATURES_FINAL)
        grid = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                grid[i, j] = mean_abs_shap.get(f"roi_{i}_{j}_mean", 0) + mean_abs_shap.get(f"roi_{i}_{j}_std", 0)
        fig_grid, ax = plt.subplots(figsize=(4.5, 4.5))
        im = ax.imshow(grid, cmap="Reds")
        ax.set_xticks([]); ax.set_yticks([])
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=9)
        ax.set_title("Importância SHAP média por célula do grid")
        st.pyplot(fig_grid, use_container_width=True)
        plt.close(fig_grid)

    st.divider()
    with st.expander("📋 Limitações do estudo (revisão completa)"):
        st.warning(
            "**Vazamento residual.** O agrupamento por imagem-fonte via pHash é uma aproximação "
            "heurística — imagens com augmentation mais agressiva podem não ter sido corretamente "
            "agrupadas, deixando vazamento possível entre treino e teste."
        )
        st.warning(
            "**Avaliação em nível de imagem.** Sem identificador de paciente, a validação cruzada "
            "e a avaliação final foram feitas por imagem, não por paciente — isso tende a "
            "superestimar levemente as métricas reportadas."
        )
        st.warning(
            "**Artefatos de augmentation.** Parte dos falsos positivos analisados no M3 apresentava "
            "tonalidade fora do padrão cinza de MRI (rosa/sépia), provável artefato do processo de "
            "aumento de dados, não falha real de discriminação do modelo."
        )
        st.markdown(
            "Fonte dos dados: [Kaggle — Augmented Alzheimer MRI Dataset]"
            "(https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset), "
            "derivado do estudo OASIS-1 (2000–2019)."
        )
