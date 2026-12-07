"""Clasificador de imágenes: ResNet50 con los pesos del Avance 2 (float16, repartidos en partes)."""
import glob
import io
import json
import os
import threading

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_META = os.path.join(BASE, "modelos", "clases_imagenes.json")
PREFIJO_PESOS = os.path.join(BASE, "modelos", "pesos_resnet50_fp16_parte")


class VisionNoDisponible(Exception):
    """El modelo visual no pudo cargarse (faltan archivos, TensorFlow o memoria)."""


class ClasificadorImagenes:
    def __init__(self, ruta_meta=RUTA_META, prefijo=PREFIJO_PESOS):
        try:
            import tensorflow as tf
            from tensorflow import keras
        except Exception as e:
            raise VisionNoDisponible(f"TensorFlow no está disponible: {e}") from e
        self.tf, self.keras = tf, keras
        with open(ruta_meta, encoding="utf-8") as f:
            meta = json.load(f)
        self.clases, self.coleccion, self.img = meta["clases"], meta["coleccion"], int(meta.get("img", 224))
        partes = sorted(glob.glob(prefijo + "*.npz"))
        if not partes:
            raise VisionNoDisponible("No se encontraron los archivos de pesos (modelos/pesos_resnet50_fp16_parte*.npz).")
        pesos = []
        for ruta in partes:
            with np.load(ruta) as z:
                pesos += [z[f"arr_{k}"].astype("float32") for k in range(len(z.files))]
        self.base = keras.applications.ResNet50(include_top=False, weights=None, input_shape=(self.img, self.img, 3))
        n = len(self.base.get_weights())
        if len(pesos) != n + 2:
            raise VisionNoDisponible(f"Los pesos no coinciden con la arquitectura ({len(pesos)} arreglos; se esperaban {n + 2}).")
        self.base.set_weights(pesos[:n])
        self.kernel, self.bias = pesos[n], pesos[n + 1]
        self._lock = threading.Lock()

    def preparar(self, imagen):
        """Mismo tratamiento que en el entrenamiento: RGB sobre fondo blanco, proporción conservada y relleno blanco."""
        tf = self.tf
        im = Image.open(io.BytesIO(imagen)) if isinstance(imagen, (bytes, bytearray)) else imagen
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            fondo = Image.new("RGBA", im.size, (255, 255, 255, 255))
            fondo.alpha_composite(im)
            im = fondo
        im = im.convert("RGB")
        im.thumbnail((1024, 1024))
        x = tf.convert_to_tensor(np.asarray(im), dtype=tf.float32)
        x = tf.image.resize(x, (self.img, self.img), preserve_aspect_ratio=True)
        x = tf.image.resize_with_crop_or_pad(x - 255.0, self.img, self.img) + 255.0
        return x.numpy()

    def predecir(self, imagen):
        """Devuelve el vector de probabilidades en el orden de self.clases."""
        x = self.preparar(imagen)[None]
        x = self.keras.applications.resnet50.preprocess_input(x.copy())
        with self._lock:
            feat = self.base(x, training=False).numpy().mean(axis=(1, 2))
        z = feat @ self.kernel + self.bias
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return p[0]
