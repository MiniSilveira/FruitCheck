# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 03:03:08 2026

@author: minis
"""

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
pastas = sorted(
    (PROJECT_DIR / "resultados_meta2").glob("avaliacao_final_*")
)

if not pastas:
    raise FileNotFoundError("Não foi encontrada uma pasta de avaliação.")

pasta = pastas[-1]
print("Pasta:", pasta)

for nome in ("referencia", "PSO", "FA"):
    ficheiro = pasta / f"matriz_confusao_{nome}.csv"
    matriz = pd.read_csv(ficheiro, index_col=0)

    erros = []

    for i, classe_real in enumerate(matriz.index):
        for j, classe_prevista in enumerate(matriz.columns):
            quantidade = int(matriz.iloc[i, j])

            if i != j and quantidade > 0:
                erros.append(
                    (quantidade, classe_real, classe_prevista)
                )

    print(f"\nMODELO: {nome}")

    for quantidade, real, prevista in sorted(
        erros, reverse=True
    )[:10]:
        print(
            f"{quantidade} imagens — "
            f"Real: {real} — Prevista: {prevista}"
        )