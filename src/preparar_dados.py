# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 18:53:24 2026

@author: minis
"""

import csv
import random
from pathlib import Path

diretoria = Path("../data/Fruit And Vegetable Diseases Dataset")
pasta_saida = Path("../data/splits")
pasta_saida.mkdir(parents=True, exist_ok=True)
extensoes_imagem = {".jpg", ".jpeg", ".png"}


random.seed(42)

linhas = {
    "train.csv": [],
    "val.csv": [],
    "test.csv": []
}

for pasta in sorted(diretoria.iterdir()):
    if not pasta.is_dir():
        continue

    imagens = [
        ficheiro
        for ficheiro in pasta.iterdir()
        if ficheiro.is_file()
        and ficheiro.suffix.lower() in extensoes_imagem
    ]

    random.shuffle(imagens)

    fim_treino = int(len(imagens) * 0.70)
    fim_validacao = fim_treino + int(len(imagens) * 0.15)

    grupos = {
        "train.csv": imagens[:fim_treino],
        "val.csv": imagens[fim_treino:fim_validacao],
        "test.csv": imagens[fim_validacao:]
    }

    for nome, ficheiros in grupos.items():
        linhas[nome].extend(
            [str(ficheiro), pasta.name]
            for ficheiro in ficheiros
        )

    print(
        f"{pasta.name}: "
        f"treino={len(grupos['train.csv'])}, "
        f"validação={len(grupos['val.csv'])}, "
        f"teste={len(grupos['test.csv'])}"
    )

for nome, conteudo in linhas.items():
    with open(
        pasta_saida / nome,
        "w",
        newline="",
        encoding="utf-8"
    ) as ficheiro:
        escritor = csv.writer(ficheiro)
        escritor.writerow(["path", "class"])
        escritor.writerows(conteudo)

print("\nDivisão concluída sem copiar imagens.")
print(f"Treino: {len(linhas['train.csv'])} imagens")
print(f"Validação: {len(linhas['val.csv'])} imagens")
print(f"Teste: {len(linhas['test.csv'])} imagens")