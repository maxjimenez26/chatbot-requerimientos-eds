"""Clasificador de intenciones (texto): preprocesamiento + modelo E5 (TF-IDF y SVM lineal) del Avance 2."""
import os
import sys

import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
RUTA_MODELO = os.path.join(BASE, "modelos", "modelo_intenciones.joblib")


class ClasificadorIntenciones:
    def __init__(self, ruta_modelo=RUTA_MODELO):
        import preprocesamiento_texto as pt          # debe importarse antes de cargar el modelo
        self.pt = pt
        self.modelo = joblib.load(ruta_modelo)
        self.clases = [str(c) for c in self.modelo.classes_]

    def clasificar(self, texto):
        prep = self.pt.preprocesar(texto)
        fila = pd.DataFrame({"texto_procesado": [prep["texto_final"]], "normalizado": [prep["normalizado"]]})
        puntajes = self.modelo.decision_function(fila)[0]
        i = int(np.argmax(puntajes))
        return {"intencion": self.clases[i], "puntaje": round(float(puntajes[i]), 2),
                "idioma": prep["idioma"], "normalizado": prep["normalizado"], "raices": prep["texto_final"]}
