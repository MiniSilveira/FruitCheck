# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 19:07:22 2026

@author: minis
"""


from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
DIVISOES = PROJECT_DIR / "data" / "splits"
BASE_CAMINHOS = PROJECT_DIR / "src"


def resolver_caminho(valor):
    caminho = Path(str(valor).replace("\\", "/"))

    if not caminho.is_absolute():
        caminho = BASE_CAMINHOS / caminho

    return caminho.resolve()


def verificar_conjunto(nome):
    df = pd.read_csv(DIVISOES / nome)

    caminhos = [
        resolver_caminho(valor)
        for valor in df["path"]
    ]

    inexistentes = [
        caminho
        for caminho in caminhos
        if not caminho.is_file()
    ]

    caminhos_normalizados = [
        str(caminho).casefold()
        for caminho in caminhos
    ]

    print(f"\n--- {nome} ---")
    print("Imagens:", len(caminhos))
    print("Ficheiros não encontrados:", len(inexistentes))
    print(
        "Caminhos repetidos no conjunto:",
        len(caminhos_normalizados) -
        len(set(caminhos_normalizados))
    )

    print("\nExemplo de caminho resolvido:")
    print(caminhos[0])

    if inexistentes:
        print("\nPrimeiros ficheiros não encontrados:")

        for caminho in inexistentes[:5]:
            print(caminho)

    return set(caminhos_normalizados)


if __name__ == "__main__":
    caminhos_treino = verificar_conjunto("train.csv")
    caminhos_validacao = verificar_conjunto("val.csv")

    comuns = caminhos_treino & caminhos_validacao

    print(
        "\nCaminhos comuns entre treino e validação:",
        len(comuns)
    )

    for caminho in sorted(comuns)[:5]:
        print(caminho)

    print(
        "\nEsta verificação compara caminhos, "
        "não o conteúdo visual das imagens."
    )
    print("Nenhum ficheiro foi alterado.")