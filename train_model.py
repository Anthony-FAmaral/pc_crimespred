# -*- coding: utf-8 -*-
"""Treinamento Supervisionado + Não Supervisionado"""

import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# ============================================================
# 🔹 1. Leitura dos dados
# ============================================================
df = pd.read_csv("ocorrencias_pc.csv", encoding="utf-8")
df["data_ocorrencia"] = pd.to_datetime(df["data_ocorrencia"])
df["ano"] = df["data_ocorrencia"].dt.year
df["mes"] = df["data_ocorrencia"].dt.month

# ============================================================
# 🔹 2. TREINAMENTO SUPERVISIONADO
# ============================================================

# Agrupa para criar target
df_target = df.groupby(["ano", "mes", "bairro", "tipo_crime"]).size().reset_index(name="quantidade_crimes")

# One-hot encoding nas categorias
df_features = pd.get_dummies(df_target, columns=["bairro", "tipo_crime"], drop_first=True)

# X e y
X = df_features.drop(columns=["quantidade_crimes"])
y = df_features["quantidade_crimes"]

# Normalização numérica
num_features = ["ano", "mes"]
scaler = StandardScaler()
X[num_features] = scaler.fit_transform(X[num_features])

# Split treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Modelos
lr_model = LinearRegression()
rf_model = RandomForestRegressor(random_state=42)

lr_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Avaliação
def avaliar(nome, modelo):
    y_pred = modelo.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n🔹 {nome}")
    print(f"MAE: {mae:.2f} | MSE: {mse:.2f} | R²: {r2:.4f}")
    return r2

r2_lr = avaliar("Linear Regression", lr_model)
r2_rf = avaliar("Random Forest", rf_model)

# Escolher o melhor
melhor_modelo = rf_model if r2_rf > r2_lr else lr_model
melhor_nome = "RandomForestRegressor" if r2_rf > r2_lr else "LinearRegression"

# Salvar modelo supervisionado
joblib.dump(melhor_modelo, "model_supervised.pkl")
meta_supervised = {
    "tipo": "supervisionado",
    "modelo": melhor_nome,
    "num_features": num_features,
    "categorical_columns": [col for col in X.columns if col not in num_features],
    "target_name": "quantidade_crimes"
}
with open("columns_supervised.json", "w", encoding="utf-8") as f:
    json.dump(meta_supervised, f, ensure_ascii=False, indent=2)

print(f"\n✅ Modelo supervisionado salvo: {melhor_nome}")

# ============================================================
# 🔹 3. TREINAMENTO NÃO SUPERVISIONADO (K-Means)
# ============================================================

colunas_modelo = ["descricao_modus_operandi", "arma_utilizada", "quantidade_vitimas", "quantidade_suspeitos"]
df_cluster = df[colunas_modelo].dropna()

# Colunas categóricas e numéricas
cat_cols = ["descricao_modus_operandi", "arma_utilizada"]
num_cols = ["quantidade_vitimas", "quantidade_suspeitos"]

# Pré-processamento
preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', StandardScaler(), num_cols)
])

X_cluster = preprocessor.fit_transform(df_cluster)

# KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_cluster)

# Métricas de avaliação
X_dense = X_cluster.toarray()
silhouette = silhouette_score(X_dense, clusters)
calinski = calinski_harabasz_score(X_dense, clusters)
davies = davies_bouldin_score(X_dense, clusters)

print("\n🔸 Avaliação KMeans:")
print(f"Silhouette: {silhouette:.4f} | Calinski: {calinski:.4f} | Davies: {davies:.4f}")

# Salvar modelo não supervisionado
joblib.dump(kmeans, "model_unsupervised.pkl")
meta_unsupervised = {
    "tipo": "nao_supervisionado",
    "modelo": "KMeans",
    "n_clusters": 3,
    "metrics": {
        "silhouette": silhouette,
        "calinski_harabasz": calinski,
        "davies_bouldin": davies
    },
    "categorical_columns": cat_cols,
    "numeric_columns": num_cols
}
with open("columns_unsupervised.json", "w", encoding="utf-8") as f:
    json.dump(meta_unsupervised, f, ensure_ascii=False, indent=2)

print("\n✅ Modelo não supervisionado salvo com sucesso!")

# ============================================================
# 🔹 Resumo final
# ============================================================
print("\n🏁 Treinamento concluído com sucesso!")
print("Arquivos gerados:")
print("  - model_supervised.pkl / columns_supervised.json")
print("  - model_unsupervised.pkl / columns_unsupervised.json")
