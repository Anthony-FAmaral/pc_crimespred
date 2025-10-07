import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify
import os

# ============================================================
# Inicializa o aplicativo Flask
# ============================================================
app = Flask(__name__)

# ============================================================
# Função para carregar modelos e metadados
# ============================================================
def carregar_modelos():
    modelos = {}

    # --- Modelo Supervisionado ---
    try:
        modelos["supervised"] = {
            "model": joblib.load("model_supervised.pkl"),
            "meta": json.load(open("columns_supervised.json", encoding="utf-8"))
        }
        print("✅ Modelo supervisionado carregado com sucesso.")
    except Exception as e:
        print(f"⚠️ Erro ao carregar modelo supervisionado: {e}")
        modelos["supervised"] = None

    # --- Modelo Não Supervisionado ---
    try:
        modelos["unsupervised"] = {
            "model": joblib.load("model_unsupervised.pkl"),
            "meta": json.load(open("columns_unsupervised.json", encoding="utf-8"))
        }
        print("✅ Modelo não supervisionado carregado com sucesso.")
    except Exception as e:
        print(f"⚠️ Erro ao carregar modelo não supervisionado: {e}")
        modelos["unsupervised"] = None

    return modelos

# ============================================================
# Carregar ambos os modelos ao iniciar
# ============================================================
MODELOS = carregar_modelos()

# ============================================================
# Endpoint de verificação
# ============================================================
@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "modelos_disponiveis": list(k for k, v in MODELOS.items() if v)
    })

# ============================================================
# Endpoint de predição (supervisionado)
# ============================================================
@app.post("/predict/supervised")
def predict_supervised():
    modelo_info = MODELOS.get("supervised")
    if not modelo_info:
        return jsonify(error="Modelo supervisionado não carregado."), 500

    model = modelo_info["model"]
    meta = modelo_info["meta"]
    features = meta.get("num_features", []) + meta.get("categorical_columns", [])

    data = request.get_json(silent=True) or {}
    instances = data.get("instances")
    if not instances:
        return jsonify(error="Envie JSON com a chave 'instances'."), 400

    X = pd.DataFrame(instances, columns=features)

    try:
        y_pred = model.predict(X).tolist()
        return jsonify({
            "modelo_usado": meta.get("modelo"),
            "predictions": y_pred,
            "target_name": meta.get("target_name", "quantidade_crimes")
        })
    except Exception as e:
        return jsonify(error=f"Erro na previsão: {str(e)}"), 500

# ============================================================
# Endpoint de clusterização (não supervisionado)
# ============================================================
@app.post("/predict/unsupervised")
def predict_unsupervised():
    modelo_info = MODELOS.get("unsupervised")
    if not modelo_info:
        return jsonify(error="Modelo não supervisionado não carregado."), 500

    model = modelo_info["model"]
    meta = modelo_info["meta"]
    cat_cols = meta.get("categorical_columns", [])
    num_cols = meta.get("numeric_columns", [])

    data = request.get_json(silent=True) or {}
    instances = data.get("instances")
    if not instances:
        return jsonify(error="Envie JSON com a chave 'instances'."), 400

    df_input = pd.DataFrame(instances)

    # ⚙️ Garantir que as colunas esperadas existam
    for col in cat_cols + num_cols:
        if col not in df_input.columns:
            df_input[col] = None

    try:
        # Apenas valores numéricos para o KMeans (pré-processados no treino)
        X_input = df_input[num_cols]
        clusters = model.predict(X_input).tolist()
        return jsonify({
            "modelo_usado": "KMeans",
            "clusters": clusters,
            "n_clusters": meta.get("n_clusters", 3)
        })
    except Exception as e:
        return jsonify(error=f"Erro na clusterização: {str(e)}"), 500

# ============================================================
# Executa a aplicação
# ============================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
