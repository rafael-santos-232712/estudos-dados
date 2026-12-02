# ==========================================
# CRISP-DM Fase 1 - Entendimento do Negócio
# Classificação de Diabetes
# ==========================================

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
# Boxplot
# ==========================================

def gerarBoxplot(dados):

    plt.figure(figsize=(10,5))

    plt.boxplot([
        dados["BMI"],
        dados["MentHlth"],
        dados["PhysHlth"]
    ])

    plt.xticks(
        [1,2,3],
        ["BMI","MentHlth","PhysHlth"]
    )

    plt.title("Boxplot das Variáveis")
    plt.ylabel("Valores")
    plt.show()


# ==========================================
# Visualização
# ==========================================

def visualizarDados(dados):

    dados["Diabetes_012"].hist()
    plt.title("Distribuição Diabetes")
    plt.show()

    dados["BMI"].hist()
    plt.title("Distribuição BMI")
    plt.show()

    dados["Age"].hist()
    plt.title("Distribuição Idade")
    plt.show()

    dados["HighBP"].hist()
    plt.title("Distribuição Pressão Alta")
    plt.show()

    gerarBoxplot(dados)

    graficoBarras(dados)


# ==========================================
# Gráfico de Barras
# ==========================================

def graficoBarras(dados):

    contagem = dados["Diabetes_012"].value_counts()

    plt.figure(figsize=(6,4))

    plt.bar(
        contagem.index.astype(str),
        contagem.values
    )

    plt.title("Quantidade por Classe Diabetes")
    plt.xlabel("Classe")
    plt.ylabel("Quantidade")

    plt.show()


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