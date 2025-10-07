import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os

# ==========================================================
# 🔧 Configurações iniciais
# ==========================================================
st.set_page_config(page_title="Painel de Previsões - Ocorrências Policiais", layout="wide")

# ==========================================================
# 🧠 Carregar modelos
# ==========================================================
@st.cache_resource
def carregar_modelos():
    modelos = {}

    try:
        modelos["supervised"] = {
            "model": joblib.load("model_supervised.pkl"),
            "meta": json.load(open("columns_supervised.json", encoding="utf-8"))
        }
    except Exception as e:
        st.error(f"Erro ao carregar modelo supervisionado: {e}")

    try:
        modelos["unsupervised"] = {
            "model": joblib.load("model_unsupervised.pkl"),
            "meta": json.load(open("columns_unsupervised.json", encoding="utf-8"))
        }
    except Exception as e:
        st.error(f"Erro ao carregar modelo não supervisionado: {e}")

    return modelos


MODELOS = carregar_modelos()

# ==========================================================
# 🎯 Layout principal
# ==========================================================
st.title("📊 Painel Analítico de Previsões - Ocorrências Policiais")

# ==========================================================
# 📈 Seção 1 — Modelo Supervisionado
# ==========================================================
st.header("🔹 Modelo Supervisionado (Regressão Linear)")

col1, col2, col3, col4 = st.columns(4)
with col1:
    ano = st.slider("Ano", 2015, 2025, 2025)
with col2:
    mes = st.slider("Mês", 1, 12, 10)
with col3:
    bairro = st.selectbox("Bairro", [
        "Boa Viagem", "Casa Forte", "Espinheiro", "Graças",
        "Imbiribeira", "Pina", "Santo Amaro", "Tamarineira", "Torre"
    ])
with col4:
    tipo_crime = st.selectbox("Tipo de Crime", [
        "Estelionato", "Estupro", "Furto", "Homicídio",
        "Latrocínio", "Roubo", "Sequestro", "Tráfico de Drogas", "Violência Doméstica"
    ])

if st.button("📈 Fazer previsão"):
    modelo_info = MODELOS.get("supervised")
    if modelo_info:
        model = modelo_info["model"]
        meta = modelo_info["meta"]

        features = meta["num_features"] + meta["categorical_columns"]

        # Montar entrada para previsão
        X_input = pd.DataFrame([[ano, mes] + [0] * (len(features) - 2)], columns=features)

        # Ativar o bairro e tipo_crime correspondente
        col_bairro = f"bairro_{bairro}"
        col_crime = f"tipo_crime_{tipo_crime}"
        if col_bairro in X_input.columns:
            X_input[col_bairro] = 1
        if col_crime in X_input.columns:
            X_input[col_crime] = 1

        y_pred = model.predict(X_input)[0]

        st.success(f"📊 Previsão de quantidade de crimes: **{int(y_pred)}** ocorrências previstas.")

        # ============================
        # Gerar dados simulados p/ gráficos
        # ============================
        df_pred = pd.DataFrame({
            "Ano": np.repeat(ano, 12),
            "Mês": range(1, 13),
            "Previsão": np.random.randint(y_pred * 0.8, y_pred * 1.2, 12)
        })

        # 🔹 Gráfico de linha
        fig1, ax1 = plt.subplots()
        ax1.plot(df_pred["Mês"], df_pred["Previsão"], marker='o', color='b')
        ax1.set_title("Tendência Mensal de Crimes Previstos")
        ax1.set_xlabel("Mês")
        ax1.set_ylabel("Quantidade de Crimes")
        st.pyplot(fig1)

        # 🔹 Mapa de calor
        pivot_df = df_pred.pivot_table(values="Previsão", index="Ano", columns="Mês")
        fig2, ax2 = plt.subplots()
        sns.heatmap(pivot_df, cmap="Reds", annot=True, fmt=".0f", ax=ax2)
        ax2.set_title("Mapa de Calor - Quantidade de Crimes Previstos")
        st.pyplot(fig2)
    else:
        st.error("Modelo supervisionado não encontrado.")

# ==========================================================
# 🧩 Seção 2 — Modelo Não Supervisionado (KMeans)
# ==========================================================
st.header("🔹 Modelo Não Supervisionado (KMeans)")

col1, col2, col3 = st.columns(3)

with col1:
    tipo_crime_ns = st.selectbox(
        "Tipo de Crime",
        [
            "Estelionato", "Estupro", "Furto", "Homicídio",
            "Latrocínio", "Roubo", "Sequestro",
            "Tráfico de Drogas", "Violência Doméstica"
        ],
        key="tipo_crime_ns"
    )

with col2:
    descricao = st.text_input("Descrição do Modus Operandi", key="descricao_modus")

with col3:
    arma = st.selectbox(
        "Arma Utilizada",
        ["Fogo", "Branca", "Nenhuma"],
        key="arma_utilizada"
    )

quant_vitimas = st.number_input("Quantidade de vítimas", 0, 10, 1, key="vitimas_ns")
quant_suspeitos = st.number_input("Quantidade de suspeitos", 0, 10, 1, key="suspeitos_ns")

if st.button("🤖 Classificar ocorrência", key="botao_classificar"):
    modelo_info = MODELOS.get("unsupervised")

    if modelo_info:
        model = modelo_info["model"]
        meta = modelo_info["meta"]

        # Extrair colunas do meta
        cat_cols = meta.get("categorical_columns", ["descricao_modus_operandi", "arma_utilizada"])
        num_cols = meta.get("numeric_columns", ["quantidade_vitimas", "quantidade_suspeitos"])

        # Criar DataFrame de entrada
        df_input = pd.DataFrame([{
            "descricao_modus_operandi": descricao,
            "arma_utilizada": arma,
            "quantidade_vitimas": quant_vitimas,
            "quantidade_suspeitos": quant_suspeitos
        }])

        # Garantir que todas as colunas esperadas existam
        for col in cat_cols + num_cols:
            if col not in df_input.columns:
                df_input[col] = None

        # ==========================================================
        # 🧠 Pré-processamento (One-Hot Encoding das colunas categóricas)
        # ==========================================================
        df_encoded = pd.get_dummies(df_input, columns=cat_cols)

        # Alinhar com as colunas esperadas pelo modelo
        expected_cols = meta.get("all_features", None)
        if expected_cols:
            for col in expected_cols:
                if col not in df_encoded.columns:
                    df_encoded[col] = 0
            df_encoded = df_encoded[expected_cols]

        try:
            # Fazer previsão de cluster
            clusters = model.predict(df_encoded).tolist()
            n_clusters = meta.get("n_clusters", len(set(clusters)))

            # Retornar resultado estilo JSON
            resultado = {
                "modelo_usado": "KMeans",
                "clusters": clusters,
                "n_clusters": n_clusters
            }

            status_map = {0: "Arquivado", 1: "Concluído", 2: "Em Investigação"}
            status = status_map.get(clusters[0], "Outro")

            st.success(f"📍 Status previsto da ocorrência: **{status}**")
            st.json(resultado)

        except Exception as e:
            st.error(f"Erro ao prever cluster: {e}")

    else:
        st.error("Modelo não supervisionado não encontrado.")

