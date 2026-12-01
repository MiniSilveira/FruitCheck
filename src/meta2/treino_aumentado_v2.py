from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
AUG1 = PROJECT_DIR / "data" / "caracteristicas_aumentadas"
AUG2 = PROJECT_DIR / "data" / "caracteristicas_aumentadas_v2"
RES = PROJECT_DIR / "resultados_meta3"

ARQ = "efficientnetb0"
COPIAS = 2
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

MAX_QUEDA_LIMPA = 0.005
MIN_GANHO_PERTURBADA = 0.01
MARGEM_V2_SOBRE_V1 = 0.005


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


def carregar_copias(pasta):
    copias = [np.load(pasta / f"{ARQ}_treino_aug{k}_X.npy") for k in range(COPIAS)]
    pert = np.load(pasta / f"{ARQ}_validacao_pert_X.npy")
    return copias, pert


def main():
    X_tr = np.load(CARAC / f"{ARQ}_treino_X.npy")
    y_tr = np.load(CARAC / "treino_y.npy")
    X_val = np.load(CARAC / f"{ARQ}_validacao_X.npy")
    y_val = np.load(CARAC / "validacao_y.npy")

    copias1, pert1 = carregar_copias(AUG1)
    copias2, pert2 = carregar_copias(AUG2)
    for X in copias1 + copias2:
        if X.shape != X_tr.shape:
            raise ValueError("Uma copia aumentada nao tem a mesma forma que o treino limpo.")
    if len(pert1) != len(y_val) or len(pert2) != len(y_val):
        raise ValueError("Uma validacao perturbada nao tem o mesmo numero de imagens que a validacao.")

    num_classes = int(max(y_tr.max(), y_val.max())) + 1
    variantes = {
        "base": (X_tr, y_tr),
        "v1": (np.concatenate([X_tr] + copias1), np.tile(y_tr, 1 + COPIAS)),
        "v2": (np.concatenate([X_tr] + copias2), np.tile(y_tr, 1 + COPIAS)),
    }
    conjuntos = [
        ("validacao_limpa", X_val),
        ("pert_v1", pert1),
        ("pert_v2", pert2),
    ]
    for nome, (X, _) in variantes.items():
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
            for conjunto, Xc in conjuntos:
                linha = {"variante": nome, "semente": semente, "conjunto": conjunto, "epocas": epocas}
                linha.update(metricas(modelo, Xc, y_val))
                linhas.append(linha)
            print(f"{nome} semente {semente}: {epocas} epocas")

    tabela = pd.DataFrame(linhas)
    RES.mkdir(exist_ok=True)
    tabela.to_csv(RES / "aumento_dados_v2.csv", index=False)

    colunas = ["f1_macro", "accuracy", "aceites_pct", "accuracy_aceites_pct"]
    resumo = tabela.groupby(["conjunto", "variante"])[colunas].agg(["mean", "std"]).round(4)
    resumo.to_csv(RES / "aumento_dados_v2_resumo.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nResumo (media e desvio das sementes):")
    print(resumo.to_string())

    medias = tabela.groupby(["variante", "conjunto"])["f1_macro"].mean().unstack()
    base_limpa = medias.loc["base", "validacao_limpa"]
    base_robustez = (medias.loc["base", "pert_v1"] + medias.loc["base", "pert_v2"]) / 2

    print("\nRegra de decisao (fixada antes de ver os resultados):")
    elegiveis = {}
    for v in ["v1", "v2"]:
        queda = base_limpa - medias.loc[v, "validacao_limpa"]
        robustez = (medias.loc[v, "pert_v1"] + medias.loc[v, "pert_v2"]) / 2
        ganho = robustez - base_robustez
        ok = (queda <= MAX_QUEDA_LIMPA) and (ganho >= MIN_GANHO_PERTURBADA)
        print(
            f"  {v}: queda na validacao limpa {queda * 100:.2f} pp | "
            f"ganho medio nas perturbadas {ganho * 100:.2f} pp | elegivel: {ok}"
        )
        if ok:
            elegiveis[v] = robustez

    if not elegiveis:
        print("Nenhuma variante e elegivel. Mantem-se o modelo atual.")
    else:
        escolhida = max(elegiveis, key=elegiveis.get)
        if escolhida == "v2" and "v1" in elegiveis:
            if elegiveis["v2"] - elegiveis["v1"] < MARGEM_V2_SOBRE_V1:
                escolhida = "v1"
        print(f"Variante escolhida pela regra: {escolhida}")


if __name__ == "__main__":
    main()
