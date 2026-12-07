"""API REST (Flask) del asistente: servicios de inferencia de texto, imagen y agente.

Endpoints:  GET /health   GET /metrics   POST /intent   POST /classify_image   POST /chat   POST /reset
Ejecución:  python api.py --port 5000
"""
import argparse
import collections
import io
import logging
import os
import sys
import threading
import time
import uuid

from flask import Flask, jsonify, request
from PIL import Image
from werkzeug.exceptions import HTTPException

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

VERSION = "1.0"
MAX_BYTES = 5 * 1024 * 1024
MAX_TEXTO = 500
RUTAS = ("/health", "/metrics", "/intent", "/classify_image", "/chat", "/reset")
log = logging.getLogger("api_eds")


def configurar_logs():
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    log.addHandler(h)
    try:
        os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)
        fh = logging.FileHandler(os.path.join(BASE, "logs", "api.log"), encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    except OSError:
        pass


class ErrorApi(Exception):
    def __init__(self, http, codigo, mensaje):
        super().__init__(mensaje)
        self.http, self.codigo, self.mensaje = http, codigo, mensaje


class Monitor:
    """Registro básico de solicitudes: latencia por endpoint, códigos HTTP, intenciones y confianza de imagen."""

    def __init__(self):
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.lat = collections.defaultdict(list)
        self.codigos = collections.Counter()
        self.intenciones = collections.Counter()
        self.confianzas = []
        self.niveles = collections.Counter()
        self.errores = collections.deque(maxlen=20)

    def registrar(self, endpoint, ms, codigo):
        with self.lock:
            self.lat[endpoint].append(ms)
            self.codigos[str(codigo)] += 1
            if codigo >= 400:
                self.errores.append({"hora": time.strftime("%H:%M:%S"), "endpoint": endpoint, "codigo": codigo})

    def registrar_resultado(self, res):
        with self.lock:
            if res.get("intencion"):
                self.intenciones[res["intencion"]] += 1
            if res.get("confianza") is not None:
                self.confianzas.append(res["confianza"])
            if res.get("nivel"):
                self.niveles[res["nivel"]] += 1

    def resumen(self):
        with self.lock:
            def p95(v):
                v = sorted(v)
                return round(v[min(len(v) - 1, int(0.95 * len(v)))], 1)
            total = sum(self.codigos.values())
            err = sum(n for c, n in self.codigos.items() if int(c) >= 400)
            return {"uptime_s": round(time.time() - self.t0), "solicitudes": total,
                    "tasa_error": round(err / total, 3) if total else 0.0, "codigos": dict(self.codigos),
                    "latencia_ms": {e: {"n": len(v), "media": round(sum(v) / len(v), 1), "p95": p95(v), "max": round(max(v), 1)}
                                    for e, v in self.lat.items() if v},
                    "intenciones": dict(self.intenciones), "niveles_imagen": dict(self.niveles),
                    "confianza_media_imagen": round(sum(self.confianzas) / len(self.confianzas), 3) if self.confianzas else None,
                    "ultimos_errores": list(self.errores)}


class Sesiones:
    def __init__(self, maximo=300):
        self.d = collections.OrderedDict()
        self.lock = threading.Lock()
        self.maximo = maximo

    def obtener(self, sid, crear):
        with self.lock:
            if sid not in self.d:
                self.d[sid] = crear()
                while len(self.d) > self.maximo:
                    self.d.popitem(last=False)
            self.d.move_to_end(sid)
            return self.d[sid]

    def borrar(self, sid):
        with self.lock:
            self.d.pop(sid, None)


class Servicios:
    """Carga perezosa de los componentes; el texto sigue funcionando aunque el modelo visual no esté disponible."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lock_vision = threading.Lock()
        self.bot = self.intenciones = self._vision = self._agente = None
        self.error_texto = self.error_vision = None

    def agente(self):
        with self._lock:
            if self._agente is None:
                try:
                    import chatbot_core
                    import intenciones as mod_int
                    from agente import AgenteEDS
                    self.bot = chatbot_core.cargar_chatbot()
                    self.intenciones = mod_int.ClasificadorIntenciones()
                    self._agente = AgenteEDS(self.bot, self.intenciones, self.vision,
                                             os.path.join(BASE, "modelos", "clases_imagenes.json"))
                    self.error_texto = None
                except Exception as e:
                    self.error_texto = f"{type(e).__name__}: {e}"
                    raise ErrorApi(503, "texto_no_disponible", f"El servicio de texto no pudo iniciar ({self.error_texto}).")
            return self._agente

    def vision(self):
        from vision import ClasificadorImagenes, VisionNoDisponible
        with self._lock_vision:
            if self._vision is None:
                try:
                    self._vision = ClasificadorImagenes()
                    self.error_vision = None
                except VisionNoDisponible as e:
                    self.error_vision = str(e)
                    raise
                except Exception as e:
                    self.error_vision = f"{type(e).__name__}: {e}"
                    raise VisionNoDisponible(self.error_vision) from e
            return self._vision

    def estado(self):
        def est(obj, err):
            return "listo" if obj is not None else (f"error: {err}" if err else "sin cargar")
        return {"texto": est(self._agente, self.error_texto), "vision": est(self._vision, self.error_vision)}

    def precalentar(self):
        def tarea():
            for f in (self.agente, self.vision):
                try:
                    f()
                except Exception as e:
                    log.warning("Precarga incompleta: %s", e)
        threading.Thread(target=tarea, daemon=True).start()


def _leer_imagen(archivo):
    datos = archivo.read()
    if not datos:
        raise ErrorApi(400, "imagen_vacia", "El archivo de imagen está vacío.")
    if len(datos) > MAX_BYTES:
        raise ErrorApi(413, "imagen_muy_grande", "La imagen pesa más de 5 MB. Usa una más ligera.")
    try:
        Image.open(io.BytesIO(datos)).verify()
        im = Image.open(io.BytesIO(datos))
        im.load()
    except Exception:
        raise ErrorApi(415, "formato_no_valido", "El archivo no es una imagen válida (usa JPG, PNG o WEBP).")
    if min(im.size) < 32:
        raise ErrorApi(422, "imagen_muy_pequena", "La imagen es demasiado pequeña (mínimo 32 píxeles de lado).")
    return im


def crear_app(servicios=None, monitor=None):
    configurar_logs()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 512 * 1024
    app.json.ensure_ascii = False
    svc = servicios or Servicios()
    mon = monitor or Monitor()
    ses = Sesiones()
    app.extensions["servicios"], app.extensions["monitor"] = svc, mon

    @app.before_request
    def _inicio():
        request._t0 = time.perf_counter()

    @app.after_request
    def _fin(resp):
        ms = (time.perf_counter() - getattr(request, "_t0", time.perf_counter())) * 1000
        ruta = request.path if request.path in RUTAS else "otras"
        mon.registrar(ruta, ms, resp.status_code)
        log.info("%s %s -> %s (%.0f ms)", request.method, request.path, resp.status_code, ms)
        return resp

    def error(http, codigo, mensaje):
        return jsonify({"error": codigo, "mensaje": mensaje}), http

    @app.errorhandler(ErrorApi)
    def _e_api(e):
        return error(e.http, e.codigo, e.mensaje)

    @app.errorhandler(404)
    def _e404(e):
        return error(404, "no_encontrado", "La ruta no existe.")

    @app.errorhandler(405)
    def _e405(e):
        return error(405, "metodo_no_permitido", "Método no permitido para esta ruta.")

    @app.errorhandler(413)
    def _e413(e):
        return error(413, "solicitud_muy_grande", "La solicitud supera el tamaño permitido (5 MB).")

    @app.errorhandler(HTTPException)
    def _ehttp(e):
        return error(e.code or 500, "error_http", e.description or "Error en la solicitud.")

    @app.errorhandler(Exception)
    def _e500(e):
        from vision import VisionNoDisponible
        if isinstance(e, VisionNoDisponible):
            return error(503, "vision_no_disponible",
                         "El clasificador de imágenes no está disponible por ahora; el chat de texto sigue funcionando.")
        log.exception("Error no controlado")
        return error(500, "error_interno", "Ocurrió un error inesperado. Inténtalo de nuevo.")

    def _texto_valido(texto):
        texto = (texto or "").strip()
        if not texto:
            raise ErrorApi(400, "texto_vacio", "Escribe un mensaje.")
        if len(texto) > MAX_TEXTO:
            raise ErrorApi(400, "texto_muy_largo", f"El mensaje supera {MAX_TEXTO} caracteres.")
        return texto

    @app.get("/health")
    def health():
        if request.args.get("cargar") == "1":
            for f in (svc.agente, svc.vision):
                try:
                    f()
                except Exception:
                    pass
        return jsonify({"status": "ok", "version": VERSION, "uptime_s": round(time.time() - mon.t0),
                        "componentes": svc.estado()})

    @app.get("/metrics")
    def metrics():
        return jsonify(mon.resumen())

    @app.post("/intent")
    def intent():
        datos = request.get_json(silent=True) or {}
        texto = _texto_valido(datos.get("texto"))
        svc.agente()
        return jsonify(svc.intenciones.clasificar(texto))

    @app.post("/classify_image")
    def classify_image():
        archivo = request.files.get("imagen")
        if archivo is None:
            raise ErrorApi(400, "falta_imagen", "Envía la imagen en el campo 'imagen' (multipart/form-data).")
        im = _leer_imagen(archivo)
        agente = svc.agente()
        probs = svc.vision().predecir(im)
        orden = sorted(range(len(probs)), key=lambda i: -probs[i])
        top3 = [{"clase": agente.clases[i], "probabilidad": round(float(probs[i]), 4)} for i in orden[:3]]
        p1 = float(probs[orden[0]])
        nivel = "alta" if p1 >= 0.90 else "media" if p1 >= 0.60 else "baja"
        mon.registrar_resultado({"confianza": p1, "nivel": nivel})
        return jsonify({"clase": agente.clases[orden[0]], "confianza": round(p1, 4), "nivel": nivel, "top3": top3})

    @app.post("/chat")
    def chat():
        if request.is_json:
            datos = request.get_json(silent=True) or {}
            texto, sid, archivo = datos.get("texto"), datos.get("session_id"), None
        else:
            texto, sid, archivo = request.form.get("texto"), request.form.get("session_id"), request.files.get("imagen")
        texto = (texto or "").strip()
        tiene_imagen = archivo is not None and bool(archivo.filename)
        if not texto and not tiene_imagen:
            raise ErrorApi(400, "entrada_vacia", "Escribe un mensaje o sube una imagen.")
        if texto:
            texto = _texto_valido(texto)
        imagen = _leer_imagen(archivo) if tiene_imagen else None
        sid = sid or uuid.uuid4().hex
        agente = svc.agente()
        st = ses.obtener(sid, agente.nuevo_estado)
        partes, res = [], None
        if texto:
            res = agente.paso(st, texto=texto)
            partes.append(res["respuesta"])
            mon.registrar_resultado(res)
        if imagen is not None:
            res = agente.paso(st, imagen=imagen)
            partes.append(res["respuesta"])
            mon.registrar_resultado(res)
        res = dict(res)
        res["respuesta"] = "\n\n".join(partes)
        res["session_id"] = sid
        return jsonify(res)

    @app.post("/reset")
    def reset():
        datos = request.get_json(silent=True) or {}
        ses.borrar(datos.get("session_id", ""))
        return jsonify({"status": "ok"})

    return app


def iniciar_en_hilo(host="127.0.0.1", puerto=8765, servicios=None):
    """Arranca la API dentro del mismo proceso (la usa Streamlit Community Cloud)."""
    from werkzeug.serving import make_server
    app = crear_app(servicios)
    app.extensions["servicios"].precalentar()
    srv = make_server(host, puerto, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    app = crear_app()
    app.extensions["servicios"].precalentar()
    app.run(host=a.host, port=a.port, threaded=True)
