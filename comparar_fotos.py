import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

PASTAS = ["modelo", "modelo_aumentado"]
LIMIAR = 0.80
RECORTES = (1.0, 0.8, 0.6, 0.4)


def carregar_pasta(pasta):
    ficheiros = sorted(Path(pasta).glob("*.keras"))
    if not ficheiros:
        return None
    modelo = tf.keras.models.load_model(ficheiros[0], compile=False)
    classes = json.loads((Path(pasta) / "classes.json").read_text(encoding="utf-8"))
    return modelo, classes


def prever(modelo, img):
    m = tf.image.resize(np.asarray(img, dtype=np.float32), (224, 224))
    return modelo(tf.expand_dims(m, 0), training=False).numpy()[0]


def recorte_central(img, f):
    largura, altura = img.size
    nl, na = int(largura * f), int(altura * f)
    x, y = (largura - nl) // 2, (altura - na) // 2
    return img.crop((x, y, x + nl, y + na))


modelos = {pasta: carregar_pasta(pasta) for pasta in PASTAS}
for pasta, conteudo in modelos.items():
    if conteudo is None:
        print(f"Aviso: nao ha modelo em {pasta}")

for caminho in sys.argv[1:]:
    img = ImageOps.exif_transpose(Image.open(caminho)).convert("RGB")
    print(caminho)
    for f in RECORTES:
        recorte = recorte_central(img, f)
        partes = []
        for pasta, conteudo in modelos.items():
            if conteudo is None:
                continue
            modelo, classes = conteudo
            p = prever(modelo, recorte)
            i = int(p.argmax())
            estado = "aceite" if p[i] >= LIMIAR else "rejeitada"
            partes.append(f"{pasta}: {classes[i]} {p[i]:.1%} ({estado})")
        print(f"  recorte {f:.0%} | " + " | ".join(partes))
