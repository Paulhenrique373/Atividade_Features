import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================================
# 1. GERAÇÃO DA BASE DE DADOS
# ==========================================

np.random.seed(42)

dados = pd.DataFrame({
    "horas_estudo": np.random.randint(1, 6, 50),
    "exercicios": np.random.randint(10, 100, 50),
    "frequencia": np.random.randint(60, 100, 50),
    "participacao": np.random.randint(1, 10, 50),
})

dados["nota_anterior"] = (
    dados["horas_estudo"] * 1.5
    + np.random.normal(0, 1, 50)
)

print("DADOS:")
print(dados.head())


# ==========================================
# 2. ANÁLISE DE CORRELAÇÃO
# ==========================================

correlacao = dados.corr()

print("\nMATRIZ DE CORRELAÇÃO:")
print(correlacao.round(2))

print("\nCORRELAÇÕES ALTAS:")

for coluna1 in correlacao.columns:
    for coluna2 in correlacao.columns:
        if coluna1 != coluna2:
            valor = correlacao.loc[coluna1, coluna2]

            if abs(valor) >= 0.7:
                print(
                    f"{coluna1} x {coluna2}: "
                    f"{valor:.2f}"
                )


# ==========================================
# 3. REDUÇÃO DE COLINEARIDADE
# ==========================================

# A variável nota_anterior possui
# forte relação com horas_estudo.
# Por isso, vamos removê-la.

dados_reduzidos = dados.drop(
    columns=["nota_anterior"]
)

print("\nVARIÁVEIS APÓS A REDUÇÃO:")
print(dados_reduzidos.head())


# ==========================================
# 4. CRIAÇÃO DE NOVA FEATURE
# ==========================================

dados_reduzidos["engajamento_total"] = (
    dados_reduzidos["frequencia"]
    + dados_reduzidos["participacao"]
)

print("\nNOVA FEATURE:")
print(
    dados_reduzidos[
        [
            "frequencia",
            "participacao",
            "engajamento_total"
        ]
    ].head()
)


# ==========================================
# 5. APLICAÇÃO DO PCA
# ==========================================

variaveis = [
    "horas_estudo",
    "exercicios",
    "frequencia",
    "participacao",
    "engajamento_total"
]

X = dados_reduzidos[variaveis]

# Padronização
scaler = StandardScaler()
X_padronizado = scaler.fit_transform(X)

# PCA
pca = PCA()
X_pca = pca.fit_transform(X_padronizado)

print("\nVARIÂNCIA EXPLICADA:")

for i, variancia in enumerate(
    pca.explained_variance_ratio_
):
    print(
        f"Componente {i + 1}: "
        f"{variancia * 100:.2f}%"
    )

print("\nVARIÂNCIA ACUMULADA:")

print(
    np.cumsum(
        pca.explained_variance_ratio_
    ) * 100
)


# ==========================================
# 6. RESULTADO DO PCA
# ==========================================

dados_pca = pd.DataFrame(
    X_pca,
    columns=[
        f"Componente_{i + 1}"
        for i in range(X_pca.shape[1])
    ]
)

print("\nDADOS APÓS PCA:")
print(dados_pca.head())


# ==========================================
# 7. CONCLUSÃO
# ==========================================

print("\nCONCLUSÃO:")

print(
    "A análise identificou correlação entre "
    "horas de estudo e nota anterior."
)

print(
    "A variável nota_anterior foi removida "
    "para diminuir informações redundantes."
)

print(
    "Também foi criada a feature "
    "engajamento_total."
)

print(
    "O PCA foi utilizado para reduzir a "
    "dimensionalidade dos dados."
)