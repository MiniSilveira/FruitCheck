# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 18:52:53 2026

@author: minis
"""


import pandas as pd
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
DIVISOES = PROJECT_DIR / "data" / "splits"


def verificar_csv(nome):
    caminho_csv = DIVISOES / nome

    if not caminho_csv.is_file():
        raise FileNotFoundError(
            f"CSV não encontrado: {caminho_csv}"
        )

    df = pd.read_csv(caminho_csv)

    colunas_obrigatorias = {"path", "class"}

    if not colunas_obrigatorias.issubset(df.columns):
        raise ValueError(
            f"{nome}: faltam colunas obrigatórias. "
            f"Colunas encontradas: {df.columns.tolist()}"
        )

    print(f"\n--- {nome} ---")
    print("Número de imagens:", len(df))
    print("Número de classes:", df["class"].nunique())
    print("Valores em falta:")
    print(df[["path", "class"]].isna().sum())

    print("\nPrimeiros três registos:")
    print(df[["path", "class"]].head(3).to_string(index=False))

    print("\nDistribuição por classe:")
    print(df["class"].value_counts().sort_index().to_string())

    return df


if __name__ == "__main__":
    print("Raiz do projeto:", PROJECT_DIR)

    treino = verificar_csv("train.csv")
    validacao = verificar_csv("val.csv")

    classes_treino = set(treino["class"].dropna())
    classes_validacao = set(validacao["class"].dropna())

    print(
        "\nClasses iguais no treino e na validação:",
        classes_treino == classes_validacao
    )

    print("\nNão foi realizado nenhum treino.")