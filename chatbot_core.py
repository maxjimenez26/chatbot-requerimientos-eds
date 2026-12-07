"""Chatbot de reglas del Avance 1, cargado SIN modificar desde el notebook del repositorio.

El notebook `chatbot_eds_ejecutado.ipynb` contiene el código validado del Avance 1 (17 de 17 turnos).
Aquí se ejecutan sus celdas 1 a 4 (base, lenguaje, mensajes y respuestas) y la definición de TESTS (celda 6),
y se expone el resultado como un objeto con los mismos nombres de funciones (respond, new_state, etc.).
"""
import json
import os
import types

BASE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(BASE, "chatbot_eds_ejecutado.ipynb")
KB = os.path.join(BASE, "knowledge_base.json")


def cargar_chatbot():
    """Devuelve un objeto con RECORDS, BY_ID, respond, new_state, say, one_line, NOTE, norm, detect_lang, PRIO y TESTS."""
    with open(NOTEBOOK, encoding="utf-8") as f:
        nb = json.load(f)
    celdas = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # celda 1: la base se lee con ruta absoluta (el notebook la pedía con files.upload en Colab)
    celdas[1] = celdas[1].replace('KB_PATH = "knowledge_base.json"', "KB_PATH = r'%s'" % KB)
    ns = {"__name__": "chatbot_eds"}
    for k in (1, 2, 3, 4):
        exec(celdas[k], ns)
    exec(celdas[6].split("def ejecutar_pruebas")[0], ns)          # solo define TESTS
    nombres = ["RECORDS", "BY_ID", "COLLECTIONS", "respond", "new_state", "say", "one_line", "NOTE",
               "norm", "detect_lang", "PRIO", "TESTS"]
    return types.SimpleNamespace(**{n: ns[n] for n in nombres})
