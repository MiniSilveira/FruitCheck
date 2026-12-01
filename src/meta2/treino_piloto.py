# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 19:33:12 2026

@author: minis
"""


import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.metrics import f1_score

import tensorflow as tf

from dados import (
    carregar_treino_validacao,
    criar_dataset,
    BATCH_SIZE
)
from modelo_b import construir_modelo_b


PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTADOS = PROJECT_DIR / "resultados_meta2"

SEED = 42
EPOCAS = 5
TAXA_APRENDIZAGEM = 0.001
DROPOUT = 0.5


if __name__ == "__main__":
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    treino_df, validacao_df, class_names = (
        carregar_treino_validacao()
    )

    treino_ds = criar_dataset(
        treino_df,
        class_names,
        baralhar=True
    )

    validacao_ds = criar_dataset(
        validacao_df,
        class_names
    )

    modelo = construir_modelo_b(
        num_classes=len(class_names),
        taxa_aprendizagem=TAXA_APRENDIZAGEM,
        dropout=DROPOUT
    )

    print(f"\nAvaliação preliminar: {EPOCAS} épocas")
    print("Imagens de treino:", len(treino_df))
    print("Imagens de validação:", len(validacao_df))
    print("Batch size:", BATCH_SIZE)
    print("Número de classes:", len(class_names))
    print("Número de parâmetros:", modelo.count_params())
    print("O conjunto de teste não será utilizado.\n")

    inicio = perf_counter()

    historico = modelo.fit(
        treino_ds,
        validation_data=validacao_ds,
        epochs=EPOCAS,
        verbose=1
        )

    tempo_segundos = perf_counter() - inicio

    inicio_previsoes = perf_counter()

    probabilidades = modelo.predict(
        validacao_ds,
        verbose=1
        )

    class_to_id = {
        nome: indice
        for indice, nome in enumerate(class_names)
        }

    y_true = np.array([
        class_to_id[classe]
        for classe in validacao_df["class"]
        ])

    y_pred = np.argmax(probabilidades, axis=1)

    f1_macro = float(
       f1_score(
           y_true,
           y_pred,
           labels=range(len(class_names)),
           average="macro",
           zero_division=0
           )
       )

    valor_objetivo = 1.0 - f1_macro

    tempo_previsoes = perf_counter() - inicio_previsoes
    tempo_avaliacao = tempo_segundos + tempo_previsoes

    registo = {
        "f1_macro_validacao": f1_macro,
        "valor_objetivo": valor_objetivo,
        "tempo_previsao_metricas_segundos": tempo_previsoes,
        "tempo_treino_e_avaliacao_segundos": tempo_avaliacao,
        "tipo_experiencia": "treino_piloto",
        "data": datetime.now().isoformat(),
        "seed": SEED,
        "epocas": EPOCAS,
        "batch_size": BATCH_SIZE,
        "taxa_aprendizagem_inicial": TAXA_APRENDIZAGEM,
        "dropout": DROPOUT,
        "imagens_treino": len(treino_df),
        "imagens_validacao": len(validacao_df),
        "class_names": class_names,
        "numero_parametros": modelo.count_params(),
        "tensorflow": tf.__version__,
        "tempo_fit_segundos": tempo_segundos,
        "historico": {
            nome: [float(valor) for valor in valores]
            for nome, valores in historico.history.items()
        }
    }

    RESULTADOS.mkdir(parents=True, exist_ok=True)

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destino = RESULTADOS / (
        f"treino_piloto_{identificador}.json"
    )

    with destino.open("w", encoding="utf-8") as ficheiro:
        json.dump(
            registo,
            ficheiro,
            ensure_ascii=False,
            indent=4
        )

    print("\nTreino-piloto concluído.")
    print(f"Tempo do fit: {tempo_segundos:.2f} segundos")
    print(f"Tempo do fit: {tempo_segundos / 60:.2f} minutos")
    print(f"\nF1 macro de validação: {f1_macro:.4f}")
    print(f"Valor objetivo: {valor_objetivo:.4f}")
    print(
        "Tempo de treino e avaliação: "
        f"{tempo_avaliacao / 60:.2f} minutos"
        )
    print(f"\nMétricas no final de {EPOCAS} épocas:")
    print(f"\nF1 macro de validação: {f1_macro:.4f}")
    print(f"Valor objetivo: {valor_objetivo:.4f}")
    print(
        "Tempo de treino e avaliação: "
        f"{tempo_avaliacao / 60:.2f} minutos"
        )

    for nome, valores in historico.history.items():
        print(f"{nome}: {valores[-1]:.4f}")

    print("\nRegisto guardado em:", destino)
    print("Não foram guardados pesos do modelo.")
    print("O conjunto de teste não foi utilizado.")