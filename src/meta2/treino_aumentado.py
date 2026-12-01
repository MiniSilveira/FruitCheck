import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
AUG = PROJECT_DIR / "data" / "caracteristicas_aumentadas"
RES = PROJECT_DIR / "resultados_meta3"

ARQ = "efficientnetb0"
CONFIG = {
    "unidades": 384,
    "learning_rate": 0.0008515010971986128,
    "dropout": 0.4322320163868234,
    "batch_size": 128,
}
EPOCAS_MAX = 30
PACIENCIA = 5
LIMIAR = 0.80
SEMENTES = [42, 43, 44]


def construir(num_features, num_classes):
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(num_features,)),
        tf.keras.layers.Dense(CONFIG["unidades"], activation="relu"),
        tf.keras.layers.Dropout(CONFIG["dropout"]),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss="sparse_categorical_crossentropy",
    )
    return modelo


def metricas(modelo, X, y):
    prob = modelo.predict(X, batch_size=512, verbose=0)
    previsao = prob.argmax(axis=1)
    aceites = prob.max(axis=1) >= LIMIAR
    certo = previsao == y
    return {
        "f1_macro": float(f1_score(y, previsao, average="macro")),
        "accuracy": float(accuracy_score(y, previsao)),
        "aceites_pct": float(aceites.mean() * 100),
        "accuracy_aceites_pct": float(certo[aceites].mean() * 100) if aceites.any() else float("nan"),
    }


def main():
    X_tr = np.load(CARAC / f"{ARQ}_treino_X.npy")
    y_tr = np.load(CARAC / "treino_y.npy")
    X_val = np.load(CARAC / f"{ARQ}_validacao_X.npy")
    y_val = np.load(CARAC / "validacao_y.npy")
    X_pert = np.load(AUG / f"{ARQ}_validacao_pert_X.npy")

    ficheiros = sorted(AUG.glob(f"{ARQ}_treino_aug*_X.npy"))
    if not ficheiros:
        raise FileNotFoundError("Nao ha copias aumentadas em " + str(AUG))
    X_aug = [np.load(f) for f in ficheiros]
    for X in X_aug:
        if X.shape != X_tr.shape:
            raise ValueError("Uma copia aumentada nao tem a mesma forma que o treino limpo.")
    if len(X_pert) != len(y_val):
        raise ValueError("A validacao perturbada nao tem o mesmo numero de imagens que a validacao.")

    num_classes = int(max(y_tr.max(), y_val.max())) + 1
    variantes = {
        "base": (X_tr, y_tr),
        "aumentado": (
            np.concatenate([X_tr] + X_aug),
            np.tile(y_tr, 1 + len(X_aug)),
        ),
    }
    print("Copias aumentadas:", [f.name for f in ficheiros])
    for nome, (X, y) in variantes.items():
        print(f"{nome}: {len(X)} amostras de treino")
    print("O conjunto de teste nao e usado neste script.")

    linhas = []
    for nome, (X, y) in variantes.items():
        for semente in SEMENTES:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(semente)
            modelo = construir(X.shape[1], num_classes)
            paragem = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=PACIENCIA, restore_best_weights=True
            )
            hist = modelo.fit(
                X, y,
                validation_data=(X_val, y_val),
                epochs=EPOCAS_MAX,
                batch_size=CONFIG["batch_size"],
                callbacks=[paragem],
                verbose=0,
            )
            epocas = len(hist.history["val_loss"])
            for conjunto, Xc in [("validacao_limpa", X_val), ("validacao_perturbada", X_pert)]:
                linha = {"variante": nome, "semente": semente, "conjunto": conjunto, "epocas": epocas}
                linha.update(metricas(modelo, Xc, y_val))
                linhas.append(linha)
            print(f"{nome} semente {semente}: {epocas} epocas")

    tabela = pd.DataFrame(linhas)
    RES.mkdir(exist_ok=True)
    tabela.to_csv(RES / "aumento_dados.csv", index=False)

    colunas = ["f1_macro", "accuracy", "aceites_pct", "accuracy_aceites_pct"]
    resumo = tabela.groupby(["conjunto", "variante"])[colunas].agg(["mean", "std"]).round(4)
    resumo.to_csv(RES / "aumento_dados_resumo.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nResumo (media e desvio das sementes):")
    print(resumo.to_string())


if __name__ == "__main__":
    main()