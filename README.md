# Alzheimer via MRI — Modelo Interpretável (Random Forest + SHAP)

**Projeto Integrado — Especialização em Ciência de Dados (Unimontes)**
Orientação: Profa. Dra. Luciana Balieiro Cosme
Autoria: Ariane Rauber | Gerson dos Santos

Dashboard interativo que explica as decisões de um modelo Random Forest treinado para
distinguir, a partir de imagens de MRI, pacientes com algum grau de Alzheimer de
controles saudáveis — com interpretabilidade global e local via SHAP.

## Fonte dos dados

- **Dataset:** [Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset) (Kaggle)
- **Origem:** derivado do estudo OASIS-1 (coleta original 2000–2019), versão augmentada publicada no Kaggle em 2021
- **Licença/acesso:** público, gratuito mediante cadastro no Kaggle — sem restrição para uso em pesquisa
- **Citação:** https://doi.org/10.34740/kaggle/dsv/10215637
- Dataset **público e sem restrição** → este repositório é público, e os dados **não são versionados** (baixados sob demanda via `kagglehub`, conforme boas práticas para dados volumosos).

## Estrutura do repositório

```
.
├── src/
│   ├── data.py        # download/cache do dataset + montagem do DataFrame base
│   ├── features.py     # extração de features (ROI 4x4 + globais) e agrupamento por pHash
│   └── model.py         # split treino/teste por grupo-fonte e modelo final (Random Forest)
├── app/
│   └── app.py           # dashboard Streamlit (3 visões + narrativa + limitações)
├── train_model.py        # pipeline de ponta a ponta: baixa dados, treina e salva artefatos
├── models/                # gerado por train_model.py (não versionado — ver .gitignore)
├── requirements.txt
└── README.md
```

`src/` reaproveita integralmente a lógica desenvolvida nos notebooks do M2 (EDA) e M3
(modelagem): mesma extração de features, mesmo agrupamento por imagem-fonte via pHash
(para reduzir vazamento entre treino e teste) e o mesmo modelo final (Random Forest
default sobre as 32 features de ROI, escolhido no M3 por maior AUC-ROC e Recall).

## Como rodar (reprodutibilidade)

### 1. Pré-requisitos
- Python 3.10+
- Conta no Kaggle com API configurada: baixe seu `kaggle.json` em
  [kaggle.com/settings](https://www.kaggle.com/settings) → "Create New Token" e coloque
  em `~/.kaggle/kaggle.json` (ou defina as variáveis de ambiente `KAGGLE_USERNAME` e
  `KAGGLE_KEY`). O `kagglehub` usa essas credenciais para baixar o dataset automaticamente.

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Treinar o modelo e gerar os artefatos do dashboard
```bash
python train_model.py
```
Isso baixa o dataset (cacheado localmente pelo `kagglehub` após o primeiro download),
extrai as features, treina o Random Forest final e salva em `models/`:
`rf_model.joblib`, `test_predictions.parquet`, `metrics.json`, `dataset_summary.json`.

Tempo estimado: alguns minutos (a extração de features roda em CPU, sem necessidade de GPU).

### 4. Rodar o dashboard
```bash
streamlit run app/app.py
```

## O que o dashboard mostra

1. ** Panorama Geral** — contexto dos dados, distribuição de classes, descrição do
   modelo final e suas métricas (AUC-ROC, Recall, F1, matriz de confusão).
2. **Predição Individual + SHAP** — escolha (ou sorteie) um caso do conjunto de teste,
   veja a imagem, a predição do modelo e o **waterfall SHAP local** explicando quais
   regiões da imagem pesaram na decisão para aquele caso específico.
3. ** Interpretabilidade Global** — ranking de features por importância SHAP média e um
   **mapa de calor 4×4** mostrando quais regiões do cérebro mais influenciam as
   predições do modelo em geral.

As **limitações do estudo** (risco de vazamento por ausência de identificador de
paciente, avaliação em nível de imagem, artefatos de augmentation) ficam visíveis logo
no topo da página, sem necessidade de rolar a tela, e são retomadas em detalhe na aba de
interpretabilidade global.

## Métricas de referência (reportadas no M3, conjunto de teste)

| Métrica | Valor |
|---|---|
| AUC-ROC | 0,876 |
| Recall (Demented) | 0,941 |
| Modelo | Random Forest (default) + 32 features de ROI (grid 4×4) |
| Validação | GroupShuffleSplit + StratifiedGroupKFold (5 folds), agrupado por imagem-fonte |

*(valores exatos podem variar levemente a cada execução de `train_model.py`, dependendo
da versão do dataset baixada e de não-determinismos de I/O; a semente do modelo é fixa)*

## Limitações conhecidas

- O dataset **não possui identificador de paciente** — o agrupamento por imagem-fonte
  (via pHash, distância de Hamming ≤ 12) é uma heurística, não uma garantia, o que pode
  deixar vazamento residual entre treino e teste.
- A validação foi feita **em nível de imagem**, não de paciente, o que tende a
  superestimar levemente as métricas reportadas.
- Parte dos falsos positivos observados no M3 apresentava artefatos visuais do processo
  de *augmentation* (tonalidade fora do padrão cinza de MRI), e não necessariamente
  falha real de discriminação do modelo.

## Uso de Inteligência Artificial

Ferramentas de IA generativa foram usadas como apoio em duas frentes deste projeto:

- **Documentação e comentários no código:** o texto deste README e as docstrings/comentários
  dos módulos em `src/` e `scripts/` foram redigidos com apoio de IA generativa, revisados e
  ajustados manualmente antes da publicação.
- **Criação do dashboard (Streamlit):** a estruturação e a implementação inicial de
  `app/app.py` (páginas, layout, integração com SHAP) contaram com apoio de IA generativa,
  revisadas e testadas manualmente (inclusive em navegador) antes da publicação.
