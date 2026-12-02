import pandas as pd
import numpy as np
import pickle

# ==========================================
# CRISP-DM Fase 2 e 3
# Entendimento e Preparação dos Dados
# ==========================================

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ==========================================
# CRISP-DM Fase 4 - Modelagem
# ==========================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn import svm

# ==========================================
# CRISP-DM Fase 5 - Avaliação
# ==========================================

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

NOMEARQUIVO = "diabets.csv"
NOMEMODELO = "diabets-modelo.pickle"


# ==========================================
# Carregar Dados
# ==========================================


# ==========================================
# Carregar Dados
# ==========================================

def carregarDados(nomeArquivo):

    dados = None

    try:
        dados = pd.read_csv(nomeArquivo)

    except Exception as erro:
        print("Erro ao carregar arquivo:", erro)

    return dados


# ==========================================
# Preparação dos Dados
# ==========================================

def prepararDados(dados):

    print("\n===== Informações da Base =====")
    print(dados.info())

    print("\n===== Primeiros Registros =====")
    print(dados.head())

    print("\n===== Últimos Registros =====")
    print(dados.tail())

    print("\n===== Estatísticas =====")
    print(dados.describe())

    # remover duplicados
    dados.drop_duplicates(inplace=True)

    # remover nulos
    dados.dropna(inplace=True)

    print("\n===== Após Tratamento =====")
    print(dados.info())

    print("\nDimensão da Base:", dados.shape)

    return dados


# ==========================================
# Funções de Gráficos Otimizadas por Tipo
# ==========================================

def graficoBarrasDiabetes(dados):
    plt.figure(figsize=(7, 5))
    contagem = dados["Diabetes_012"].value_counts().sort_index()
    total = contagem.sum()
    
    # Criando rótulos amigáveis para as classes de diabetes
    labels_mapeados = {0: "0 (Sem Diabetes)", 1: "1 (Pré-Diabetes)", 2: "2 (Diabetes)"}
    labels = [labels_mapeados.get(i, str(i)) for i in contagem.index]

    plt.bar(labels, contagem.values, color='#4A90E2', edgecolor='black', alpha=0.8)
    plt.title("Distribuição da Variável Alvo (Diabetes_012)", fontsize=13, fontweight='bold', pad=12)
    plt.ylabel("Quantidade de Pacientes")
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    # Detalhamento descritivo
    maior_classe = contagem.idxmax()
    pct_maior = (contagem[maior_classe] / total) * 100
    texto_descritivo = (
        f"Detalhes do Gráfico (Diabetes_012):\n"
        f"• Total de registros na base: {total} pacientes.\n"
        f"• A classe mais frequente é a '{labels_mapeados[maior_classe]}', representando {pct_maior:.1f}% da base.\n"
        f"• Nota: O gráfico indica se a base está desbalanceada para o treinamento dos modelos."
    )
    plt.figtext(0.1, 0.02, texto_descritivo, fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f9f9f9", edgecolor="#ccc"))
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.show()


def graficoBoxplotBMI(dados):
    plt.figure(figsize=(8, 5))
    plt.boxplot(dados["BMI"], vert=False, patch_artist=True, 
                boxprops=dict(facecolor="#50E3C2", color="black"),
                flierprops=dict(marker='o', markerfacecolor='red', markersize=5, linestyle='none'))
    
    plt.title("Boxplot do BMI (Índice de Massa Corporal)", fontsize=13, fontweight='bold', pad=44)
    plt.xlabel("Valores de BMI")
    plt.yticks([])
    plt.grid(axis='x', linestyle='--', alpha=0.5)

    # Cálculos estatísticos
    mediana = dados["BMI"].median()
    q1 = dados["BMI"].quantile(0.25)
    q3 = dados["BMI"].quantile(0.75)
    limite_superior = q3 + 1.5 * (q3 - q1)
    outliers = dados[dados["BMI"] > limite_superior].shape[0]

    texto_descritivo = (
        f"Detalhes do Gráfico (BMI):\n"
        f"• A mediana do BMI da amostra é {mediana:.1f}.\n"
        f"• Metade central dos pacientes (25% a 75%) possui BMI entre {q1:.1f} e {q3:.1f}.\n"
        f"• Foram detectados {outliers} pacientes com BMI considerado extremo (pontos vermelhos à direita)."
    )
    plt.figtext(0.1, 0.02, texto_descritivo, fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f9f9f9", edgecolor="#ccc"))
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.show()


def graficoHistogramaIdade(dados):
    plt.figure(figsize=(8, 5))
    plt.hist(dados["Age"], bins=13, color='#F5A623', edgecolor='black', alpha=0.8, rwidth=0.8)
    
    plt.title("Distribuição por Faixa Etária (Age)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Código da Faixa Etária (1 a 13)")
    plt.ylabel("Frequência de Pacientes")
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    media_idade = dados["Age"].mean()
    texto_descritivo = (
        f"Detalhes do Gráfico (Age):\n"
        f"• A distribuição mostra a concentração de registros ao longo das faixas etárias codificadas.\n"
        f"• O valor médio do código de idade na base é {media_idade:.1f}.\n"
        f"• Concentrações à direita indicam uma população amostrada predominantemente mais velha."
    )
    plt.figtext(0.1, 0.02, texto_descritivo, fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f9f9f9", edgecolor="#ccc"))
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.show()


def graficoPizzaPressao(dados):
    plt.figure(figsize=(6, 5))
    contagem = dados["HighBP"].value_counts().sort_index()
    
    labels = ["0 (Pressão Normal)", "1 (Pressão Alta)"]
    cores = ['#B8E986', '#D0021B']
    
    plt.pie(contagem.values, labels=labels, autopct='%1.1f%%', startangle=90, colors=cores,
            wedgeprops=dict(edgecolor='black', linewidth=1, alpha=0.8))
    
    plt.title("Proporção de Pacientes com Pressão Alta (HighBP)", fontsize=13, fontweight='bold', pad=12)

    texto_descritivo = (
        f"Detalhes do Gráfico (HighBP):\n"
        f"• Mostra a divisão percentual exata de hipertensos na base de dados.\n"
        f"• Hipertensão (Pressão Alta) é um dos principais fatores de risco correlacionados ao diabetes."
    )
    plt.figtext(0.1, 0.02, texto_descritivo, fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f9f9f9", edgecolor="#ccc"))
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    plt.show()


# ==========================================
# Visualização Central
# ==========================================

def visualizarDados(dados):
    graficoBarrasDiabetes(dados)
    graficoBoxplotBMI(dados)
    graficoHistogramaIdade(dados)
    graficoPizzaPressao(dados)


# ==========================================
# Separação Treino/Teste
# ==========================================

def separarDados(dados):

    print("\nSeparando dados de treino e teste")

    Y = dados["Diabetes_012"]

    X = dados.drop(
        ["Diabetes_012"],
        axis=1
    )

    x_train, x_test, y_train, y_test = train_test_split(
        X,
        Y,
        test_size=0.30,
        random_state=42,
        stratify=Y
    )

    return x_train, x_test, y_train, y_test


# ==========================================
# Treinamento
# ==========================================

def treinarModelo(x_train, y_train):

    listaModelos = []

    listaAlgoritmos = [

        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        LogisticRegression(
            max_iter=1000
        ),

        GaussianNB(),

        svm.SVC(),

        GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        ),

        MLPClassifier(
            solver='lbfgs',
            alpha=1e-5,
            hidden_layer_sizes=(15,),
            max_iter=1000,
            random_state=42
        )
    ]

    for algoritmo in listaAlgoritmos:

        try:

            algoritmo.fit(
                x_train,
                y_train
            )

            listaModelos.append(
                algoritmo
            )

            print(
                algoritmo.__class__.__name__,
                "treinado com sucesso"
            )

        except Exception as erro:

            print(
                algoritmo.__class__.__name__,
                erro
            )

    return listaModelos


# ==========================================
# Avaliação
# ==========================================

def avaliarListaModelos(
        listaModelos,
        x_test,
        y_test):

    melhorModelo = None
    melhorAcuracia = 0

    for modelo in listaModelos:

        y_pred = modelo.predict(x_test)

        acuracia = accuracy_score(
            y_test,
            y_pred
        )

        print(
            modelo.__class__.__name__,
            "Acurácia:",
            round(acuracia,4)
        )

        if acuracia > melhorAcuracia:

            melhorAcuracia = acuracia
            melhorModelo = modelo

    print(
        "\nMelhor modelo:",
        melhorModelo.__class__.__name__
    )

    print(
        "Melhor acurácia:",
        round(melhorAcuracia,4)
    )

    return melhorModelo


# ==========================================
# Persistência
# ==========================================

def salvarModelo(nomeModelo, modelo):

    with open(nomeModelo, 'wb') as arquivo:

        pickle.dump(
            modelo,
            arquivo
        )


def carregarModelo(nomeModelo):

    with open(nomeModelo, 'rb') as arquivo:

        modelo = pickle.load(
            arquivo
        )

    return modelo


# ==========================================
# Validação
# ==========================================

def validacaoModelo(
        modelo,
        x_validacao,
        y_validacao):

    y_pred = modelo.predict(
        x_validacao
    )

    print("\n===== MATRIZ DE CONFUSÃO =====")

    print(
        confusion_matrix(
            y_validacao,
            y_pred
        )
    )

    print("\n===== RELATÓRIO =====")

    print(
        classification_report(
            y_validacao,
            y_pred
        )
    )


# ==========================================
# Fluxo Principal
# ==========================================

dados = carregarDados(
    NOMEARQUIVO
)

if dados is not None:

    dados = prepararDados(
        dados
    )

    visualizarDados(
        dados
    )

    x_train, x_test, y_train, y_test = separarDados(
        dados
    )

    listaModelos = treinarModelo(
        x_train,
        y_train
    )

    modelo = avaliarListaModelos(
        listaModelos,
        x_test,
        y_test
    )

    salvarModelo(
        NOMEMODELO,
        modelo
    )

    modeloCarregado = carregarModelo(
        NOMEMODELO
    )

    validacaoModelo(
        modeloCarregado,
        x_test,
        y_test
    )
