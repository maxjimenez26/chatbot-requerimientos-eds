"""Cliente HTTP de la API REST (lo usan la interfaz de Streamlit y las pruebas)."""
import requests


class ApiError(Exception):
    def __init__(self, mensaje, codigo=None, http=None):
        super().__init__(mensaje)
        self.mensaje, self.codigo, self.http = mensaje, codigo, http


class ClienteApi:
    def __init__(self, base_url, timeout=90):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _pedir(self, metodo, ruta, **kw):
        try:
            r = requests.request(metodo, self.base + ruta, timeout=kw.pop("timeout", self.timeout), **kw)
        except requests.exceptions.Timeout:
            raise ApiError("El servicio tardó demasiado en responder. Inténtalo de nuevo.", "timeout")
        except requests.exceptions.ConnectionError:
            raise ApiError("No se pudo conectar con el servicio. Revisa que la API esté encendida.", "sin_conexion")
        try:
            datos = r.json()
        except ValueError:
            raise ApiError(f"Respuesta inesperada del servicio (HTTP {r.status_code}).", "respuesta_invalida", r.status_code)
        if r.status_code >= 400:
            raise ApiError(datos.get("mensaje", "Error del servicio."), datos.get("error"), r.status_code)
        return datos

    def health(self, cargar=False):
        return self._pedir("GET", "/health", params={"cargar": "1"} if cargar else None, timeout=180 if cargar else 20)

    def metrics(self):
        return self._pedir("GET", "/metrics", timeout=20)

    def intent(self, texto):
        return self._pedir("POST", "/intent", json={"texto": texto})

    def classify_image(self, datos, nombre="foto.jpg"):
        return self._pedir("POST", "/classify_image", files={"imagen": (nombre, datos)})

    def chat(self, session_id, texto=None, imagen=None, nombre="foto.jpg"):
        if imagen is not None:
            return self._pedir("POST", "/chat", data={"session_id": session_id, "texto": texto or ""},
                               files={"imagen": (nombre, imagen)})
        return self._pedir("POST", "/chat", json={"session_id": session_id, "texto": texto})

    def reset(self, session_id):
        return self._pedir("POST", "/reset", json={"session_id": session_id}, timeout=20)
