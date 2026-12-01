import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

modelo = tf.keras.models.load_model("modelo/fruitcheck_efficientnetb0.keras", compile=False)
classes = json.loads(Path("modelo/classes.json").read_text(encoding="utf-8"))

def prever(img):
    m = tf.image.resize(np.asarray(img, dtype=np.float32), (224, 224))
    return modelo(tf.expand_dims(m, 0), training=False).numpy()[0]

def recorte_central(img, f):
    l, a = img.size
    nl, na = int(l * f), int(a * f)
    x, y = (l - nl) // 2, (a - na) // 2
    return img.crop((x, y, x + nl, y + na))

for caminho in sys.argv[1:]:
    img = ImageOps.exif_transpose(Image.open(caminho)).convert("RGB")
    print(caminho)
    for f in (1.0, 0.8, 0.6, 0.4):
        p = prever(recorte_central(img, f))
        i = int(p.argmax())
        print(f"  recorte {f:.0%}: {classes[i]} {p[i]:.1%}")