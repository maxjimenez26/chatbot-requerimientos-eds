# Asistente multimodal de requerimientos y design rules de arneses (EDS)

Proyecto final (MBIA2602). Aplicación web que combina **procesamiento de lenguaje natural**, **visión por computadora** y un **agente inteligente híbrido**.
**Los datos son sintéticos y de uso académico.**

## Componentes

| Archivo | Función |
| --- | --- |
| `app.py` | Interfaz web (Streamlit): chat, carga de imagen, confirmación, monitoreo |
| `api.py` | API REST (Flask): `/chat`, `/intent`, `/classify_image`, `/health`, `/metrics`, `/reset` |
| `agente.py` | Agente híbrido (capa reactiva, deliberativa y de seguridad) |
| `chatbot_core.py` + `chatbot_eds_ejecutado.ipynb` + `knowledge_base.json` | Chatbot de reglas del Avance 1 y su base de conocimiento (70 registros) |
| `intenciones.py` + `preprocesamiento_texto.py` + `modelos/modelo_intenciones.joblib` | Clasificador de intenciones (TF-IDF + SVM) |
| `vision.py` + `modelos/clases_imagenes.json` + `modelos/pesos_resnet50_fp16_parteN.npz` | Clasificador de imágenes (ResNet50, 5 clases) |
| `cliente.py` | Cliente HTTP de la API |
| `pruebas_funcionales.py` | Pruebas funcionales, de errores, de latencia y de carga ligera |
| `despliegue_colab.ipynb` | Despliegue alterno: API + Streamlit en Colab con Cloudflare Tunnel |

## Cómo usarlo

**Streamlit Community Cloud (URL pública estable):** crear la app desde este repositorio con archivo principal `app.py`
y Python 3.12. Sin configuración adicional arranca una API integrada en el mismo proceso.

**Colab + Cloudflare Tunnel:** abrir `despliegue_colab.ipynb` y ejecutar las celdas en orden.

## API REST

| Método y ruta | Descripción |
| --- | --- |
| `POST /chat` | Turno del agente (JSON con `texto` o multipart con `imagen`); devuelve respuesta, intención, acción y detalle |
| `POST /intent` | Intención del texto (modelo E5) |
| `POST /classify_image` | Clase, confianza y nivel de una imagen (campo `imagen`) |
| `GET /health` | Estado del servicio y de los componentes |
| `GET /metrics` | Latencia por endpoint, errores, intenciones y confianza de imágenes |
| `POST /reset` | Reinicia la sesión |

Errores controlados: 400 (entrada vacía o texto largo), 413 (archivo mayor a 5 MB), 415 (no es imagen), 422 (imagen muy pequeña), 503 (modelo no disponible).

## Pruebas

`python pruebas_funcionales.py --embebido` (o `--url http://127.0.0.1:5000`). Genera `evidencias_pruebas.csv`.

## Limitaciones

El clasificador de imágenes puede fallar con fotos distintas de las de entrenamiento, aun con confianza alta; por eso el agente pide confirmar la pieza antes de mostrar registros.
