# Diabetes — classificação (CRISP-DM)

- **Dados:** Diabetes Health Indicators (CDC BRFSS 2015, via Kaggle): 253.680 linhas, 21 variáveis. Alvo `Diabetes_012` (0 = não, 1 = pré-diabetes, 2 = diabetes).
- **Fluxo:** carga → tratamento (duplicados/nulos) → gráficos → split 70/30 → 6 algoritmos (Random Forest, Gradient Boosting, Regressão Logística, Naive Bayes, SVM, MLP) → avaliação → modelo salvo em `diabets-modelo.pickle`.
- **Arquivos:** `projetod.py` (pipeline), `tested.py` (variante), `diabets.csv`.

**Pontos de atenção (próximos passos):** 84,2% das linhas são classe 0, então a **acurácia sozinha engana** (use Recall/F1 por classe); o `SVC` em ~175 mil linhas é muito lento — use amostra ou `LinearSVC`.
