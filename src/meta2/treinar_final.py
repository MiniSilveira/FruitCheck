# -*- coding: utf-8 -*-


import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from dados import (
    carregar_treino_validacao,
    criar_dataset,
    BATCH_SIZE,
    DIVISOES,
)
from modelo_b import construir_modelo_b


PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTADOS = PROJECT_DIR / "resultados_meta2"

SEED = 42
MAX_EPOCAS = 30

CONFIGURACOES = {
    "referencia": {
        "taxa_aprendizagem": 0.001,
        "dropout": 0.5,
    },
    "PSO": {
        "taxa_aprendizagem": 0.0005125686885000912,
        "dropout": 0.2,
    },
    "FA": {
        "taxa_aprendizagem": 0.0002700695142097069,
        "dropout": 0.20919029494610156,
    },
}


def guardar_json(destino, dados):
    temporario = destino.with_suffix(".tmp")
    with temporario.open("w", encoding="utf-8") as ficheiro:
        json.dump(
            dados,
            ficheiro,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )
    temporario.replace(destino)


def executar(configuracao):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    treino_df, validacao_df, class_names = (
        carregar_treino_validacao()
    )

    treino_ds = criar_dataset(
        treino_df, class_names, baralhar=True
    )
    validacao_ds = criar_dataset(validacao_df, class_names)

    parametros = CONFIGURACOES[configuracao]

    modelo = construir_modelo_b(
        num_classes=len(class_names),
        **parametros,
    )

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    pasta = RESULTADOS / (
        f"treino_final_{configuracao.lower()}_{identificador}"
    )
    pasta.mkdir(parents=True, exist_ok=False)

    checkpoint = pasta / "melhor_modelo.keras"
    destino_registo = pasta / "registo.json"

    registo = {
        "configuracao": configuracao,
        "estado": "em_execucao",
        "data_inicio": datetime.now().isoformat(),
        "seed": SEED,
        "max_epocas": MAX_EPOCAS,
        "batch_size": BATCH_SIZE,
        **parametros,
        "imagens_treino": len(treino_df),
        "imagens_validacao": len(validacao_df),
        "class_names": class_names,
        "numero_parametros": modelo.count_params(),
        "tensorflow": tf.__version__,
        "teste_utilizado": False,
        "selecao_modelo": "menor_val_loss",
        "callbacks": {
            "early_stopping": {
                "monitor": "val_loss",
                "patience": 5,
                "restore_best_weights": True,
            },
            "reduce_lr_on_plateau": {
                "monitor": "val_loss",
                "factor": 0.5,
                "patience": 3,
                "min_lr": 1e-6,
            },
        },
        "sha256_divisoes": {
            nome: hashlib.sha256(
                (DIVISOES / nome).read_bytes()
            ).hexdigest()
            for nome in ("train.csv", "val.csv")
        },
    }

    guardar_json(destino_registo, registo)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(pasta / "historico.csv")
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    print("\nConfiguração:", configuracao, flush=True)
    print("Hiperparâmetros:", parametros, flush=True)
    print("Resultados:", pasta, flush=True)
    print("O conjunto de teste não será utilizado.", flush=True)

    inicio = perf_counter()

    try:
        historico = modelo.fit(
            treino_ds,
            validation_data=validacao_ds,
            epochs=MAX_EPOCAS,
            callbacks=callbacks,
            verbose=2,
        )

        valores = {
            nome: [float(v) for v in lista]
            for nome, lista in historico.history.items()
        }

        for lista in valores.values():
            if not np.isfinite(lista).all():
                raise ValueError("O treino produziu métricas não finitas.")

        if not checkpoint.is_file():
            raise RuntimeError("Não foi guardado um modelo válido.")

        registo.update({
            "estado": "concluido",
            "epocas_realizadas": len(valores["loss"]),
            "melhor_epoca_val_loss": (
                int(np.argmin(valores["val_loss"])) + 1
            ),
            "menor_val_loss": min(valores["val_loss"]),
            "melhor_val_accuracy_no_historico": max(
                valores["val_accuracy"]
            ),
            "modelo_selecionado": checkpoint.name,
        })

        guardar_json(pasta / "historico.json", valores)

    except KeyboardInterrupt:
        registo["estado"] = "interrompido"
        raise

    except Exception as erro:
        registo["estado"] = "erro"
        registo["mensagem_erro"] = repr(erro)
        raise

    finally:
        registo["tempo_treino_segundos"] = (
            perf_counter() - inicio
        )
        registo["data_fim"] = datetime.now().isoformat()
        guardar_json(destino_registo, registo)

    print("\nTreino concluído.")
    print("Modelo selecionado:", checkpoint)
    print("Épocas realizadas:", registo["epocas_realizadas"])
    print(
        "Melhor época pela val_loss:",
        registo["melhor_epoca_val_loss"],
    )
    print(
        "Tempo em minutos:",
        round(registo["tempo_treino_segundos"] / 60, 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configuracao",
        choices=list(CONFIGURACOES),
        required=True,
    )
    parser.add_argument(
        "--executar",
        action="store_true",
    )
    argumentos = parser.parse_args()

    print("Configuração:", argumentos.configuracao)
    print("Parâmetros:", CONFIGURACOES[argumentos.configuracao])
    print("Máximo de épocas:", MAX_EPOCAS)

    if argumentos.executar:
        executar(argumentos.configuracao)
    else:
        print("Modo de verificação: nenhum treino iniciado.")
        print("Acrescenta --executar para começar.")