from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"

modelo = tf.keras.models.load_model(
    PROJECT_DIR / "modelo" / "fruitcheck_efficientnetb0.keras", compile=False
)
topo = modelo.layers[-1]

X_val = np.load(CARAC / "efficientnetb0_validacao_X.npy")
y_val = np.load(CARAC / "validacao_y.npy")

probabilidades = topo.predict(X_val, batch_size=512, verbose=0)
confianca = probabilidades.max(axis=1)
certo = probabilidades.argmax(axis=1) == y_val

linhas = []
for limiar in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    aceites = confianca >= limiar
    linhas.append({
        "limiar": limiar,
        "imagens_aceites_%": aceites.mean() * 100,
        "accuracy_nas_aceites_%": certo[aceites].mean() * 100,
        "corretas_rejeitadas_%": (certo & ~aceites).sum() / certo.sum() * 100,
        "erros_rejeitados_%": (~certo & ~aceites).sum() / (~certo).sum() * 100,
    })

print(pd.DataFrame(linhas).round(2).to_string(index=False))

