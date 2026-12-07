"""Pruebas funcionales, de errores, de latencia y de carga ligera de la API (generan las evidencias del proyecto).

Uso en Colab (con la API ya encendida):      python pruebas_funcionales.py --url http://127.0.0.1:5000
Uso arrancando la API dentro del script:      python pruebas_funcionales.py --embebido
Opcional: carpeta con fotos de prueba (el nombre indica la clase real: "clip 1.jpg", "grommet 2.png", "otro taza.jpg").
"""
import argparse
import glob
import io
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
from cliente import ApiError, ClienteApi  # noqa: E402

PREFIJOS = {"clip": "clip_retainer", "retainer": "clip_retainer", "grommet": "grommet", "conector": "conector",
            "connector": "conector", "terminal": "terminal", "fusible": "fusible", "fuse": "fusible", "otro": "otro"}
FILAS = []


def reg(categoria, prueba, esperado, obtenido, ok, ms=None):
    FILAS.append({"categoria": categoria, "prueba": prueba, "esperado": esperado, "obtenido": obtenido,
                  "resultado": "OK" if ok else "FALLO", "ms": None if ms is None else round(ms, 1)})


def p95(v):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(0.95 * len(v)))], 1)


def imagen_sintetica(lado=300):
    buf = io.BytesIO()
    Image.effect_noise((lado, lado), 80).convert("RGB").save(buf, "JPEG")
    return buf.getvalue()


def prueba_salud(cli):
    t = time.perf_counter()
    h = cli.health(cargar=True)
    ms = (time.perf_counter() - t) * 1000
    reg("Salud", "GET /health: servicio y componentes", "status ok; texto listo", f"{h['status']}; {h['componentes']}",
        h["status"] == "ok" and h["componentes"]["texto"] == "listo", ms)
    reg("Salud", "Modelo visual cargado", "vision listo", h["componentes"]["vision"], h["componentes"]["vision"] == "listo")
    return h["componentes"]["vision"] == "listo"


def prueba_conversaciones(cli):
    try:
        import chatbot_core
        tests = chatbot_core.cargar_chatbot().TESTS
    except Exception as e:
        reg("Conversaciones", "Carga de las 12 conversaciones del Avance 1", "carga", f"{type(e).__name__}: {e}", False)
        return
    for nombre, turnos in tests:
        sid = f"test-{nombre}"
        for texto, esperada in turnos:
            t = time.perf_counter()
            try:
                r = cli.chat(sid, texto=texto)
                ok, obt = r["intencion"] == esperada, r["intencion"]
            except ApiError as e:
                ok, obt = False, f"ApiError {e.codigo}"
            reg("Conversaciones", f"{nombre}: {texto}", esperada, obt, ok, (time.perf_counter() - t) * 1000)


def prueba_agente_texto(cli):
    for texto, accion in [("Clasifica esta imagen", "pedir_imagen"), ("Can you identify this part from a photo?", "pedir_imagen"),
                          ("Quiero identificar una pieza", "pedir_imagen"), ("¿Cuál es el clima hoy?", "responder_reglas")]:
        r = cli.chat("agente-1", texto=texto)
        reg("Agente", f"Decisión ante: {texto}", accion, r["accion"], r["accion"] == accion, r["ms_total"])
    r = cli.chat("agente-2", texto="Clasifica esta imagen")
    reg("Agente", "Fase tras pedir imagen", "esperando_imagen", r["fase"], r["fase"] == "esperando_imagen")


def prueba_errores():
    url = ARGS_URL
    casos = [
        ("POST /chat sin datos", lambda: requests.post(url + "/chat", json={}), 400, "entrada_vacia"),
        ("POST /chat con 600 caracteres", lambda: requests.post(url + "/chat", json={"texto": "a" * 600}), 400, "texto_muy_largo"),
        ("POST /chat con archivo que no es imagen", lambda: requests.post(url + "/chat", data={"texto": ""},
                                                                         files={"imagen": ("x.jpg", b"esto no es una imagen")}), 415, "formato_no_valido"),
        ("POST /classify_image sin archivo", lambda: requests.post(url + "/classify_image"), 400, "falta_imagen"),
        ("POST /classify_image con imagen de 6 MB", lambda: requests.post(url + "/classify_image",
                                                                          files={"imagen": ("g.jpg", b"0" * (6 * 1024 * 1024))}), 413, None),
        ("POST /intent con texto vacío", lambda: requests.post(url + "/intent", json={"texto": ""}), 400, "texto_vacio"),
        ("GET /ruta_inexistente", lambda: requests.get(url + "/ruta_inexistente"), 404, "no_encontrado"),
        ("GET /chat (método incorrecto)", lambda: requests.get(url + "/chat"), 405, "metodo_no_permitido"),
    ]
    for nombre, f, http, codigo in casos:
        t = time.perf_counter()
        try:
            r = f()
            cod = r.json().get("error") if r.headers.get("content-type", "").startswith("application/json") else None
            ok = r.status_code == http and (codigo is None or cod == codigo)
            obt = f"{r.status_code} {cod}"
        except Exception as e:
            ok, obt = False, type(e).__name__
        reg("Errores", nombre, f"{http} {codigo or ''}".strip(), obt, ok, (time.perf_counter() - t) * 1000)


def prueba_imagenes(cli, carpeta, hay_vision):
    rutas = sorted(glob.glob(os.path.join(carpeta, "*.*")))
    rutas = [r for r in rutas if r.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not hay_vision:
        reg("Imágenes", "Clasificación de imágenes", "modelo disponible", "modelo visual no cargado", False)
        return
    if not rutas:
        print(f"(No hay fotos en '{carpeta}': se omite la evaluación con fotos reales; se prueba con una imagen sintética.)")
        datos = imagen_sintetica()
        r = cli.classify_image(datos, "sintetica.jpg")
        reg("Imágenes", "Imagen sintética: responde con clase, confianza y nivel", "respuesta completa", r["nivel"],
            {"clase", "confianza", "nivel", "top3"} <= set(r))
        return
    for ruta in rutas:
        nombre = os.path.basename(ruta).lower()
        real = next((v for k, v in PREFIJOS.items() if re.search(rf"(?<![a-z]){k}", nombre)), None)
        with open(ruta, "rb") as f:
            datos = f.read()
        t = time.perf_counter()
        try:
            r = cli.classify_image(datos, os.path.basename(ruta))
        except ApiError as e:
            reg("Imágenes", os.path.basename(ruta), real, f"ApiError {e.codigo}", False)
            continue
        ms = (time.perf_counter() - t) * 1000
        if real == "otro":
            reg("Imágenes", f"{os.path.basename(ruta)} (objeto ajeno)", "nivel no alto", f"{r['clase']} {r['confianza']:.2f} ({r['nivel']})",
                r["nivel"] != "alta", ms)
        else:
            reg("Imágenes", f"{os.path.basename(ruta)} (real: {real})", real, f"{r['clase']} {r['confianza']:.2f} ({r['nivel']})",
                r["clase"] == real, ms)
    # flujo completo del agente: imagen -> confirmar -> registros
    sid = "flujo-imagen"
    r = cli.chat(sid, texto="Clasifica esta imagen")
    with open(rutas[0], "rb") as f:
        r = cli.chat(sid, imagen=f.read(), nombre=os.path.basename(rutas[0]))
    if r["nivel"] == "alta":
        r2 = cli.chat(sid, texto="sí")
        reg("Agente", "Imagen con confianza alta -> confirmación -> registros con ID", "confirmado y DEMO- en la respuesta",
            f"{r2['accion']}", r2["accion"] == "confirmado" and "DEMO-" in r2["respuesta"])
    else:
        reg("Agente", "Imagen sin confianza alta -> no muestra registros", "sin registros", r["accion"],
            r["accion"] == "pedir_otra_imagen" and "DEMO-" not in r["respuesta"])


def prueba_latencia_y_carga(cli, hay_vision):
    lat = []
    for i in range(30):
        t = time.perf_counter()
        cli.chat("lat", texto="¿Qué requerimiento aplica para clips?")
        lat.append((time.perf_counter() - t) * 1000)
    reg("Desempeño", "Latencia /chat (texto), 30 solicitudes", "p95 < 1500 ms", f"media {statistics.mean(lat):.0f} ms; p95 {p95(lat)} ms", p95(lat) < 1500)
    if hay_vision:
        datos, lat_i = imagen_sintetica(), []
        for i in range(10):
            t = time.perf_counter()
            cli.classify_image(datos)
            lat_i.append((time.perf_counter() - t) * 1000)
        reg("Desempeño", "Latencia /classify_image, 10 solicitudes", "p95 < 3000 ms", f"media {statistics.mean(lat_i):.0f} ms; p95 {p95(lat_i)} ms", p95(lat_i) < 3000)

    def una(i):
        try:
            cli.chat(f"carga-{i % 8}", texto="What design rules apply to grommets?")
            return True
        except ApiError:
            return False
    t = time.perf_counter()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(una, range(40)))
    dur = time.perf_counter() - t
    reg("Escalabilidad", "Carga ligera: 8 usuarios simultáneos, 40 solicitudes", "100 % exitosas",
        f"{sum(res)}/{len(res)} exitosas; {len(res) / dur:.1f} solicitudes/s", all(res), dur * 1000)


def main():
    global ARGS_URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--embebido", action="store_true")
    ap.add_argument("--puerto", type=int, default=5055)
    ap.add_argument("--imagenes", default=os.path.join(BASE, "pruebas_imagenes"))
    a = ap.parse_args()
    if a.embebido or not a.url:
        import api
        api.iniciar_en_hilo("127.0.0.1", a.puerto)
        ARGS_URL = f"http://127.0.0.1:{a.puerto}"
    else:
        ARGS_URL = a.url.rstrip("/")
    cli = ClienteApi(ARGS_URL)
    hay_vision = prueba_salud(cli)
    prueba_conversaciones(cli)
    prueba_agente_texto(cli)
    prueba_errores()
    prueba_imagenes(cli, a.imagenes, hay_vision)
    prueba_latencia_y_carga(cli, hay_vision)
    df = pd.DataFrame(FILAS)
    pd.set_option("display.max_colwidth", 70, "display.width", 200)
    print(df.to_string(index=False))
    resumen = df.groupby("categoria")["resultado"].apply(lambda s: f"{(s == 'OK').sum()}/{len(s)} OK")
    print("\nResumen por categoría:\n", resumen.to_string())
    print(f"\nTotal: {(df.resultado == 'OK').sum()}/{len(df)} pruebas OK")
    df.to_csv("evidencias_pruebas.csv", index=False, encoding="utf-8-sig")
    with open("evidencias_metricas_api.json", "w", encoding="utf-8") as f:
        json.dump(cli.metrics(), f, ensure_ascii=False, indent=2)
    print("Archivos generados: evidencias_pruebas.csv, evidencias_metricas_api.json")


if __name__ == "__main__":
    main()
