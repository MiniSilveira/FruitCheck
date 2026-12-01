# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 21:43:44 2026

@author: minis
"""

from pathlib import Path
import pandas as pd

diretoria = Path("../data/Fruit And Vegetable Diseases Dataset")
extensoes_imagem = {".jpg", ".jpeg", ".png"}

classes = []
contagens = []

pastas_com_imagens = sorted(
    pasta
    for pasta in diretoria.iterdir()
    if pasta.is_dir()
)

for pasta in pastas_com_imagens:
    ficheiros_imagem = [
        ficheiro
        for ficheiro in pasta.iterdir()
        if ficheiro.is_file()
        and ficheiro.suffix.lower() in extensoes_imagem
    ]
    classes.append(pasta.name)
    contagens.append(len(ficheiros_imagem))

df = pd.DataFrame({
    "classe": classes,
    "imagens": contagens
})

print(df.to_string(index=False))

print("\nTotal de imagens:", df["imagens"].sum())
print("Número de classes:", len(df))
print("Média por classe:", df["imagens"].mean())
print("Mínimo por classe:", df["imagens"].min())
print("Máximo por classe:", df["imagens"].max())

df.to_csv(
    "../data/contagem_classes.csv",
    index=False
)

print("\nFicheiro contagem_classes.csv criado.")