# -*- coding: utf-8 -*-

import argparse
import gc
import itertools
import json
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import SwarmPackagePy

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
RESULTADOS = PROJECT_DIR / "resultados_meta3"
ARQUITETURA = "efficientnetb0"

SEED_PESQUISA = 42
SEED_TREINO = 42
POPULACAO = 4
MAX_ITERACOES = 100
LIMITE_AVALIACOES = 36
EPOCAS_MAX = 30
PACIENCIA = 5

UNIDADES_MIN, UNIDADES_MAX, UNIDADES_PASSO = 64, 512, 32
LR_MIN, LR_MAX = 1e-4, 1e-2
DROPOUT_MIN, DROPOUT_MAX = 0.1, 0.6
BATCHES = [32, 64, 128]

GRELHA = {
    "unidades": [128, 384],
    "learning_rate": [1e-4, 1e-3, 1e-2],
    "dropout": [0.1, 0.35, 0.6],
    "batch_size": [32, 128],
}


class OrcamentoEsgotado(Exception):
    pass


def descodificar(posicao):
    posicao = np.asarray(posicao, dtype=float)
    if posicao.shape != (4,) or not np.isfinite(posicao).all():
        raise ValueError("Posição candidata inválida.")

    c = np.clip(posicao, 0.0, 1.0)

    unidades = (UNIDADES_MIN + c[0] * (UNIDADES_MAX - UNIDADES_MIN))
    unidades = int(round(unidades / UNIDADES_PASSO)) * UNIDADES_PASSO

    learning_rate = float(
        10 ** (np.log10(LR_MIN) + c[1] * (np.log10(LR_MAX) - np.log10(LR_MIN)))
    )
    dropout = float(DROPOUT_MIN + c[2] * (DROPOUT_MAX - DROPOUT_MIN))
    batch = BATCHES[min(int(c[3] * len(BATCHES)), len(BATCHES) - 1)]

    return {
        "unidades": unidades,
        "learning_rate": learning_rate,
        "dropout": dropout,
        "batch_size": batch,
    }


def carregar_dados():
    X_tr = np.load(CARAC / f"{ARQUITETURA}_treino_X.npy")
    X_val = np.load(CARAC / f"{ARQUITETURA}_validacao_X.npy")
    y_tr = np.load(CARAC / "treino_y.npy")
    y_val = np.load(CARAC / "validacao_y.npy")

    if len(X_tr) != len(y_tr) or len(X_val) != len(y_val):
        raise ValueError("Características e rótulos com tamanhos diferentes.")

    return X_tr, y_tr, X_val, y_val, int(y_tr.max()) + 1


def avaliar_configuracao(config, dados):
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, f1_score

    X_tr, y_tr, X_val, y_val, num_classes = dados

    estado_python = random.getstate()
    estado_numpy = np.random.get_state()
    modelo = None

    try:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED_TREINO)

        inicio = perf_counter()

        modelo = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(X_tr.shape[1],)),
            tf.keras.layers.Dense(config["unidades"], activation="relu"),
            tf.keras.layers.Dropout(config["dropout"]),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ])
        modelo.compile(
            optimizer=tf.keras.optimizers.Adam(config["learning_rate"]),
            loss="sparse_categorical_crossentropy",
        )

        paragem = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PACIENCIA,
            restore_best_weights=True,
        )

        inicio_fit = perf_counter()
        hist = modelo.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=EPOCAS_MAX,
            batch_size=config["batch_size"],
            callbacks=[paragem],
            verbose=0,
        )
        tempo_fit = perf_counter() - inicio_fit

        val_loss = [float(v) for v in hist.history["val_loss"]]
        if not np.isfinite(val_loss).all():
            raise ValueError("O treino produziu métricas não finitas.")

        probabilidades = modelo.predict(X_val, batch_size=512, verbose=0)
        if not np.isfinite(probabilidades).all():
            raise ValueError("As previsões contêm valores não finitos.")

        y_pred = np.argmax(probabilidades, axis=1)
        f1_macro = float(f1_score(
            y_val, y_pred,
            labels=range(num_classes),
            average="macro",
            zero_division=0,
        ))

        return {
            **config,
            "f1_macro_validacao": f1_macro,
            "accuracy_validacao": float(accuracy_score(y_val, y_pred)),
            "valor_objetivo": 1.0 - f1_macro,
            "epocas_treinadas": len(val_loss),
            "melhor_epoca": int(np.argmin(val_loss)) + 1,
            "tempo_fit_segundos": tempo_fit,
            "tempo_avaliacao_segundos": perf_counter() - inicio,
            "parametros_topo": int(modelo.count_params()),
        }

    finally:
        modelo = None
        tf.keras.backend.clear_session()
        gc.collect()
        random.setstate(estado_python)
        np.random.set_state(estado_numpy)


def executar_pesquisa(algoritmo):
    import tensorflow as tf

    dados = carregar_dados()

    identificador = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pasta = RESULTADOS / f"pesquisa_{algoritmo.lower()}_{identificador}"
    pasta.mkdir(parents=True, exist_ok=False)
    destino = pasta / "pesquisa.json"

    registo = {
        "algoritmo": algoritmo,
        "estado": "em_execucao",
        "data_inicio": datetime.now().isoformat(),
        "arquitetura_base": ARQUITETURA,
        "seed_pesquisa": SEED_PESQUISA,
        "seed_treino": SEED_TREINO,
        "populacao": POPULACAO,
        "max_iteracoes": MAX_ITERACOES,
        "limite_avaliacoes": LIMITE_AVALIACOES,
        "epocas_maximas": EPOCAS_MAX,
        "paciencia": PACIENCIA,
        "espaco_pesquisa": {
            "unidades": [UNIDADES_MIN, UNIDADES_MAX, UNIDADES_PASSO],
            "learning_rate": [LR_MIN, LR_MAX, "logaritmica"],
            "dropout": [DROPOUT_MIN, DROPOUT_MAX],
            "batch_size": BATCHES,
        },
        "metrica": "1 - f1_macro_validacao",
        "imagens_treino": int(len(dados[0])),
        "imagens_validacao": int(len(dados[2])),
        "tensorflow": tf.__version__,
        "chamadas_tentadas": 0,
        "avaliacoes_novas": 0,
        "resultados_reutilizados": 0,
        "melhor_avaliacao": None,
        "avaliacoes": [],
    }

    cache = {}
    inicio_pesquisa = perf_counter()

    def guardar_registo():
        registo["tempo_pesquisa_segundos"] = perf_counter() - inicio_pesquisa
        temporario = destino.with_suffix(".tmp")
        with temporario.open("w", encoding="utf-8") as f:
            json.dump(registo, f, ensure_ascii=False, indent=4, allow_nan=False)
        temporario.replace(destino)

        if registo["avaliacoes"]:
            (
                pd.DataFrame(registo["avaliacoes"])
                .drop(columns=["posicao_proposta"], errors="ignore")
                .to_csv(pasta / "avaliacoes.csv", index=False)
            )

    def avaliar_controlado(config, posicao=None):
        registo["chamadas_tentadas"] += 1
        chave = tuple(config.values())

        if chave in cache:
            registo["resultados_reutilizados"] += 1
            return cache[chave]

        if registo["avaliacoes_novas"] >= LIMITE_AVALIACOES:
            raise OrcamentoEsgotado()

        numero = registo["avaliacoes_novas"] + 1
        print(f"\n[{algoritmo}] Avaliação {numero}/{LIMITE_AVALIACOES}", flush=True)
        print(
            f"Unidades: {config['unidades']} | "
            f"LR: {config['learning_rate']:.6f} | "
            f"Dropout: {config['dropout']:.3f} | "
            f"Batch: {config['batch_size']}",
            flush=True,
        )

        resultado = avaliar_configuracao(config, dados)
        resultado["avaliacao"] = numero
        resultado["posicao_proposta"] = (
            None if posicao is None
            else np.asarray(posicao, dtype=float).tolist()
        )

        registo["avaliacoes"].append(resultado)
        registo["avaliacoes_novas"] += 1
        cache[chave] = resultado["valor_objetivo"]

        melhor = registo["melhor_avaliacao"]
        if melhor is None or resultado["valor_objetivo"] < melhor["valor_objetivo"]:
            registo["melhor_avaliacao"] = resultado.copy()

        guardar_registo()

        print(
            f"F1 macro: {resultado['f1_macro_validacao']:.4f} | "
            f"Épocas: {resultado['epocas_treinadas']} | "
            f"Tempo: {resultado['tempo_avaliacao_segundos']:.1f}s",
            flush=True,
        )
        return resultado["valor_objetivo"]

    def objetivo_swarm(posicao):
        return avaliar_controlado(descodificar(posicao), posicao)

    guardar_registo()

    random.seed(SEED_PESQUISA)
    np.random.seed(SEED_PESQUISA)

    print("\nPesquisa iniciada:", algoritmo, flush=True)
    print("Resultados:", destino, flush=True)
    print("O conjunto de teste não será utilizado.", flush=True)

    try:
        if algoritmo == "PSO":
            SwarmPackagePy.pso(POPULACAO, objetivo_swarm, 0, 1, 4, MAX_ITERACOES)

        elif algoritmo == "FA":
            SwarmPackagePy.fa(
                POPULACAO, objetivo_swarm, 0, 1, 4, MAX_ITERACOES,
                1, 1, 1, 0.1, 0, 0.1,
            )

        elif algoritmo == "RANDOM":
            gerador = np.random.default_rng(SEED_PESQUISA)
            while registo["avaliacoes_novas"] < LIMITE_AVALIACOES:
                objetivo_swarm(gerador.random(4))

        elif algoritmo == "GRID":
            combinacoes = list(itertools.product(*GRELHA.values()))
            if len(combinacoes) > LIMITE_AVALIACOES:
                raise ValueError("A grelha excede o orçamento de avaliações.")
            for valores in combinacoes:
                avaliar_controlado(dict(zip(GRELHA.keys(), valores)))

    except OrcamentoEsgotado:
        registo["estado"] = "concluida_por_orcamento"

    except KeyboardInterrupt:
        registo["estado"] = "interrompida"
        guardar_registo()
        raise

    except Exception as erro:
        registo["estado"] = "erro"
        registo["mensagem_erro"] = repr(erro)
        guardar_registo()
        raise

    else:
        registo["estado"] = (
            "concluida_por_orcamento"
            if registo["avaliacoes_novas"] == LIMITE_AVALIACOES
            else "terminou_antes_do_orcamento"
        )

    guardar_registo()

    print("\nEstado:", registo["estado"])
    print("Avaliações novas:", registo["avaliacoes_novas"])
    print("Resultados reutilizados:", registo["resultados_reutilizados"])

    melhor = registo["melhor_avaliacao"]
    if melhor is not None:
        print("\nMelhor configuração avaliada:")
        for chave in ("unidades", "learning_rate", "dropout", "batch_size"):
            print(f"{chave}: {melhor[chave]}")
        print("F1 macro:", melhor["f1_macro_validacao"])

    print("\nRegisto completo:", destino)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algoritmo",
        choices=["PSO", "FA", "GRID", "RANDOM"],
        required=True,
    )
    parser.add_argument("--executar", action="store_true")
    argumentos = parser.parse_args()

    print("Algoritmo:", argumentos.algoritmo)
    print("Arquitetura base:", ARQUITETURA)
    print("Configurações novas:", LIMITE_AVALIACOES)
    print("Épocas máximas:", EPOCAS_MAX, "| paciência:", PACIENCIA)
    print("População (swarm):", POPULACAO)
    print("Objetivo: minimizar 1 - F1 macro de validação")

    if argumentos.executar:
        executar_pesquisa(argumentos.algoritmo)
    else:
        print("\nModo de verificação: nenhum treino foi iniciado.")
        print("Acrescenta --executar para iniciar a pesquisa.")