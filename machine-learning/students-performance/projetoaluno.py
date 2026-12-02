import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# -------------------------
# Função para carregar o arquivo CSV
# -------------------------
def carregarArquivo(nomeArquivo):
    print("Carregando arquivo...")
    try:
        dados = pd.read_csv(nomeArquivo)
        print(dados.head())
        print("Colunas:", dados.columns)
        return dados
    except Exception as e:
        print(f"Erro ao carregar o arquivo: {e}")
        return None

# Carrega o dataset
dados = carregarArquivo('StudentsPerformance.csv')

if dados is None:
    exit()

# -------------------------
# Tratamento dos dados
# -------------------------
def tratamentoArquivo(dados):
    print("Tratando dados...")

    print(dados.info())
    print(dados.describe())

    dados = dados.drop_duplicates()
    dados = dados.dropna()

    # Codificação de variáveis categóricas
    for col in dados.columns:
        if dados[col].dtype == 'object':
            le = LabelEncoder()
            dados[col] = le.fit_transform(dados[col])

    print("Shape:", dados.shape)

    return dados

dados = tratamentoArquivo(dados)

# -------------------------
# Função para análise visual dos dados
# -------------------------
def visualizarDados(dados):

    col_matematica = 'math score'
    col_leitura = 'reading score'
    col_escrita = 'writing score'

    dados_plot = dados.copy()

    # Escala 0–10
    dados_plot[col_matematica] /= 10
    dados_plot[col_leitura] /= 10
    dados_plot[col_escrita] /= 10

    # -------------------------
    # Histogramas
    # -------------------------
    for col, cor, titulo in [
        (col_matematica, 'blue', 'Matemática'),
        (col_leitura, 'gold', 'Leitura'),
        (col_escrita, 'red', 'Escrita')
    ]:
        plt.figure()

        n, bins, _ = plt.hist(dados_plot[col], color=cor, rwidth=0.8)

        plt.title(f"Distribuição - {titulo}")
        plt.xlabel("Nota (0 a 10)")
        plt.ylabel("Quantidade de Alunos")

        for i in range(len(n)):
            if n[i] > 0:
                plt.text(
                    (bins[i] + bins[i+1]) / 2,
                    n[i],
                    int(n[i]),
                    ha='center',
                    fontsize=9
                )

        plt.grid(alpha=0.3)
        plt.show()

    # -------------------------
    # Boxplot (CORRIGIDO)
    # -------------------------
    plt.figure()

    box = plt.boxplot(
        [
            dados_plot[col_matematica],
            dados_plot[col_leitura],
            dados_plot[col_escrita]
        ],
        patch_artist=True,
        tick_labels=['Matemática', 'Leitura', 'Escrita'],  # 🔥 corrigido
        flierprops=dict(marker='o', markerfacecolor='white',
                        markeredgecolor='black', markersize=5)
    )

    cores = ['blue', 'gold', 'red']
    for patch, cor in zip(box['boxes'], cores):
        patch.set_facecolor(cor)

    plt.title("Comparação das Notas (Boxplot)")
    plt.ylabel("Notas (0 a 10)")
    plt.grid(alpha=0.3)

    plt.text(
        3.3, 2,
        "⚪ Outliers:\nvalores atípicos",
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.7)
    )

    plt.tight_layout()
    plt.show()

    # -------------------------
    # Scatter
    # -------------------------
    plt.figure()

    plt.scatter(dados_plot[col_matematica], dados_plot[col_leitura],
                color='gold', alpha=0.5, label='Leitura')

    plt.scatter(dados_plot[col_matematica], dados_plot[col_escrita],
                color='red', alpha=0.5, label='Escrita')

    plt.title("Relação entre Matemática, Leitura e Escrita")
    plt.xlabel("Nota de Matemática (0 a 10)", color='blue')
    plt.ylabel("Notas (0 a 10)")

    ax = plt.gca()
    ax.tick_params(axis='x', colors='blue')
    ax.spines['bottom'].set_color('blue')

    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    # -------------------------
    # Gráfico de barras
    # -------------------------
    medias = [
        dados_plot[col_matematica].mean(),
        dados_plot[col_leitura].mean(),
        dados_plot[col_escrita].mean()
    ]

    labels = ['Matemática', 'Leitura', 'Escrita']

    plt.figure()
    plt.bar(labels, medias, color=['blue', 'gold', 'red'])
    plt.title("Média das Notas por Disciplina")
    plt.ylabel("Nota Média (0 a 10)")
    plt.ylim(0, 10)
    plt.grid(axis='y', alpha=0.3)
    plt.show()

    print("\nMédias das disciplinas (0 a 10):")
    print(f"Matemática: {medias[0]:.2f}")
    print(f"Leitura: {medias[1]:.2f}")
    print(f"Escrita: {medias[2]:.2f}")

# Executa análise
visualizarDados(dados)

# -------------------------
# Separação treino/teste
# -------------------------
def separarDados(dados):
    print("Separando treino e teste")

    target = 'math score'

    X = dados.drop(columns=[target])
    y = dados[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    print("Treino:", X_train.shape)
    print("Teste:", X_test.shape)

    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = separarDados(dados)