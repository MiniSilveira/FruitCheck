
# -*- coding: utf-8 -*-

import argparse
import gc
import json
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import SwarmPackagePy


PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTADOS = PROJECT_DIR / "resultados_meta2"

SEED_PESQUISA = 42
SEED_TREINO = 42

POPULACAO = 4
MAX_ITERACOES = 100
LIMITE_AVALIACOES = 20
EPOCAS = 5

LR_MIN = 0.0001
LR_MAX = 0.003
DROPOUT_MIN = 0.2
DROPOUT_MAX = 0.6


class OrcamentoEsgotado(Exception):
    pass


def descodificar(posicao):
    posicao = np.asarray(posicao, dtype=float)

    if posicao.shape != (2,) or not np.isfinite(posicao).all():
        raise ValueError("Posição candidata inválida.")

    coordenadas = np.clip(posicao, 0.0, 1.0)

    taxa_aprendizagem = float(
        10 ** (
            np.log10(LR_MIN) +
            coordenadas[0] *
            (np.log10(LR_MAX) - np.log10(LR_MIN))
        )
    )

    dropout = float(
        DROPOUT_MIN +
        coordenadas[1] * (DROPOUT_MAX - DROPOUT_MIN)
    )

    return taxa_aprendizagem, dropout


def avaliar_configuracao(
    taxa_aprendizagem,
    dropout,
    treino_df,
    validacao_df,
    class_names
):
    import tensorflow as tf

    from sklearn.metrics import f1_score
    from dados import criar_dataset
    from modelo_b import construir_modelo_b

    estado_python = random.getstate()
    estado_numpy = np.random.get_state()

    modelo = None
    historico = None

    try:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED_TREINO)

        inicio = perf_counter()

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
            taxa_aprendizagem=taxa_aprendizagem,
            dropout=dropout
        )

        inicio_fit = perf_counter()

        historico = modelo.fit(
            treino_ds,
            validation_data=validacao_ds,
            epochs=EPOCAS,
            verbose=2
        )

        tempo_fit = perf_counter() - inicio_fit

        valores_historico = {
            nome: [float(valor) for valor in valores]
            for nome, valores in historico.history.items()
        }

        if len(valores_historico["loss"]) != EPOCAS:
            raise RuntimeError("O treino não completou as épocas previstas.")

        for valores in valores_historico.values():
            if not np.isfinite(valores).all():
                raise ValueError("O treino produziu métricas não finitas.")

        probabilidades = modelo.predict(
            validacao_ds,
            verbose=0
        )

        if not np.isfinite(probabilidades).all():
            raise ValueError("As previsões contêm valores não finitos.")

        class_to_id = {
            nome: indice
            for indice, nome in enumerate(class_names)
        }

        y_true = np.array([
            class_to_id[classe]
            for classe in validacao_df["class"]
        ])

        y_pred = np.argmax(probabilidades, axis=1)

        if len(y_pred) != len(y_true):
            raise ValueError("O número de previsões não corresponde à validação.")

        f1_macro = float(
            f1_score(
                y_true,
                y_pred,
                labels=range(len(class_names)),
                average="macro",
                zero_division=0
            )
        )

        return {
            "taxa_aprendizagem": taxa_aprendizagem,
            "dropout": dropout,
            "f1_macro_validacao": f1_macro,
            "valor_objetivo": 1.0 - f1_macro,
            "tempo_fit_segundos": tempo_fit,
            "tempo_avaliacao_segundos": perf_counter() - inicio,
            "numero_parametros": modelo.count_params(),
            "historico": valores_historico
        }

    finally:
        historico = None
        modelo = None
        tf.keras.backend.clear_session()
        gc.collect()

        random.setstate(estado_python)
        np.random.set_state(estado_numpy)


def executar_pesquisa(algoritmo):
    import tensorflow as tf

    from dados import (
        carregar_treino_validacao,
        BATCH_SIZE
    )

    treino_df, validacao_df, class_names = (
        carregar_treino_validacao()
    )

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    pasta = RESULTADOS / (
        f"pesquisa_{algoritmo.lower()}_{identificador}"
    )
    pasta.mkdir(parents=True, exist_ok=False)

    destino = pasta / "pesquisa.json"

    registo = {
        "algoritmo": algoritmo,
        "estado": "em_execucao",
        "data_inicio": datetime.now().isoformat(),
        "seed_pesquisa": SEED_PESQUISA,
        "seed_treino": SEED_TREINO,
        "populacao": POPULACAO,
        "max_iteracoes": MAX_ITERACOES,
        "limite_avaliacoes": LIMITE_AVALIACOES,
        "epocas_por_configuracao": EPOCAS,
        "batch_size": BATCH_SIZE,
        "intervalo_taxa_aprendizagem": [LR_MIN, LR_MAX],
        "escala_taxa_aprendizagem": "logaritmica",
        "intervalo_dropout": [DROPOUT_MIN, DROPOUT_MAX],
        "tratamento_limites": "projecao_em_0_1",
        "metrica": "1 - f1_macro_validacao",
        "selecao_pesos": "fim_da_quinta_epoca",
        "callbacks_de_treino": [],
        "imagens_treino": len(treino_df),
        "imagens_validacao": len(validacao_df),
        "class_names": class_names,
        "tensorflow": tf.__version__,
        "chamadas_tentadas": 0,
        "avaliacoes_novas": 0,
        "resultados_reutilizados": 0,
        "melhor_avaliacao": None,
        "avaliacoes": []
    }

    cache = {}
    inicio_pesquisa = perf_counter()

    def guardar_registo():
        registo["tempo_pesquisa_segundos"] = (
            perf_counter() - inicio_pesquisa
        )

        temporario = destino.with_suffix(".tmp")

        with temporario.open("w", encoding="utf-8") as ficheiro:
            json.dump(
                registo,
                ficheiro,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        temporario.replace(destino)

    def objetivo_controlado(posicao):
        registo["chamadas_tentadas"] += 1

        taxa_aprendizagem, dropout = descodificar(posicao)
        chave = (taxa_aprendizagem, dropout)

        if chave in cache:
            registo["resultados_reutilizados"] += 1
            return cache[chave]

        if registo["avaliacoes_novas"] >= LIMITE_AVALIACOES:
            raise OrcamentoEsgotado()

        numero = registo["avaliacoes_novas"] + 1

        print(
            f"\n[{algoritmo}] "
            f"Avaliação {numero}/{LIMITE_AVALIACOES}",
            flush=True
        )
        print(
            f"Learning rate: {taxa_aprendizagem:.8f} | "
            f"Dropout: {dropout:.6f}",
            flush=True
        )

        resultado = avaliar_configuracao(
            taxa_aprendizagem,
            dropout,
            treino_df,
            validacao_df,
            class_names
        )

        resultado["avaliacao"] = numero
        resultado["posicao_proposta"] = (
            np.asarray(posicao, dtype=float).tolist()
        )

        registo["avaliacoes"].append(resultado)
        registo["avaliacoes_novas"] += 1

        cache[chave] = resultado["valor_objetivo"]

        melhor = registo["melhor_avaliacao"]

        if (
            melhor is None or
            resultado["valor_objetivo"] <
            melhor["valor_objetivo"]
        ):
            registo["melhor_avaliacao"] = resultado.copy()

        guardar_registo()

        print(
            f"F1 macro: "
            f"{resultado['f1_macro_validacao']:.4f} | "
            f"Objetivo: {resultado['valor_objetivo']:.4f}",
            flush=True
        )
        print("Avaliação guardada em:", destino, flush=True)

        return resultado["valor_objetivo"]

    guardar_registo()

    random.seed(SEED_PESQUISA)
    np.random.seed(SEED_PESQUISA)

    print("\nPesquisa iniciada:", algoritmo, flush=True)
    print("Resultados:", destino, flush=True)
    print("O conjunto de teste não será utilizado.", flush=True)

    try:
        if algoritmo == "PSO":
            SwarmPackagePy.pso(POPULACAO,objetivo_controlado,0,1,2,MAX_ITERACOES)

        else:
            SwarmPackagePy.fa(POPULACAO,objetivo_controlado,0,1,2,MAX_ITERACOES,1,1,1,0.1,0,0.1)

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
        print("Learning rate:", melhor["taxa_aprendizagem"])
        print("Dropout:", melhor["dropout"])
        print("F1 macro:", melhor["f1_macro_validacao"])

    print("\nRegisto completo:", destino)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--algoritmo",
        choices=["PSO", "FA"],
        required=True
    )

    parser.add_argument(
        "--executar",
        action="store_true"
    )

    argumentos = parser.parse_args()

    print("Algoritmo:", argumentos.algoritmo)
    print("Configurações novas:", LIMITE_AVALIACOES)
    print("Épocas por configuração:", EPOCAS)
    print("População:", POPULACAO)
    print("Learning rate:", LR_MIN, "a", LR_MAX)
    print("Dropout:", DROPOUT_MIN, "a", DROPOUT_MAX)
    print("Objetivo: minimizar 1 - F1 macro de validação")

    if argumentos.executar:
        executar_pesquisa(argumentos.algoritmo)
    else:
        print("\nModo de verificação: nenhum treino foi iniciado.")
        print("Acrescenta --executar para iniciar a pesquisa.")