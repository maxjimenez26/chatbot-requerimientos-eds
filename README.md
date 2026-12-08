# Asistente EDS: chatbot multimodal de requerimientos y design rules de arneses eléctricos

Proyecto Final · MBIA2602 · Autor: **Max Jiménez**

Asistente conversacional que combina **texto e imagen** para consultar requerimientos y *design rules* de arneses eléctricos, e identificar por foto el tipo de componente (clip o retainer, grommet, conector, terminal o fusible). Integra tres componentes de IA: un **chatbot NLP**, un **clasificador visual** y un **agente inteligente híbrido** que los coordina. Todos los datos son **sintéticos** y el uso es **exclusivamente académico**.

---

## 1. Demo en línea

| Recurso | Enlace |
| --- | --- |
| **Aplicación (URL principal, Streamlit Community Cloud)** | https://asistente-eds-max.streamlit.app/ |
| **Video de demostración (7 minutos)** | [Ver video de demostración](https://drive.google.com/file/d/1Sc8ISJjjpdilaa6COlP5gNePSK-ZYsFW/view?usp=sharing) |
| Código fuente | https://github.com/maxjimenez26/chatbot-requerimientos-eds |
| Despliegue de respaldo (Colab + Cloudflare Tunnel) | Se genera al ejecutar `despliegue_colab.ipynb`. La URL `trycloudflare.com` es temporal y cambia en cada ejecución |

> Streamlit pone a dormir las aplicaciones sin actividad. Si al abrir el enlace aparece un botón para reactivarla, púlsalo y espera uno o dos minutos. La primera carga del modelo de imágenes tarda un poco más.

### Videos complementarios

Grabaciones de pantalla cortas de funciones específicas, alojadas en Google Drive (acceso de solo lectura para quien tenga el enlace).

| # | Qué muestra | Enlace |
| --- | --- | --- |
| 01 | Conversación y carga de archivos | [Ver video 01](https://drive.google.com/file/d/1CA9XnDmmahpvTq6kxYCgYiXe4Lr0Dwwe/view?usp=drive_link) |
| 02 | Reconocimiento de un componente en una foto | [Ver video 02](https://drive.google.com/file/d/1zE5oqtwfMrq9jAqSKaG-QSPulDyVyPji/view?usp=sharing) |
| 03 | Una imagen que no es un componente: el sistema no la reconoce | [Ver video 03](https://drive.google.com/file/d/1IHW4kA8B_Zuxu9_k8bIxLBWbiCc-0c2c/view?usp=sharing) |
| 04 | Prueba de la conversación en inglés | [Ver video 04](https://drive.google.com/file/d/1JOXHRFqXNxiDKMteFHvsTTES6ZDppZLB/view?usp=sharing) |
| 05 | Prueba de conversación en español | [Ver video 05](https://drive.google.com/file/d/1SIJSKQQQczwJUF_ZnjO5_2w9bajMpI56/view?usp=sharing) |

---

## 2. Qué hace

- **Consulta por texto** (español e inglés): busca requerimientos y design rules por tema (por ejemplo, "¿Qué requerimiento aplica para clips?"), por ID (por ejemplo, `DEMO-RQT-012`) y por relación entre registros.
- **Preguntas sobre autor y desviaciones**: responde quién es el autor de un registro y cómo se solicita una desviación.
- **Identificación por foto**: clasifica la imagen en una de 5 clases y calcula la confianza de la predicción.
- **Confirmación humana antes de mostrar registros**: si la confianza es alta, el agente pregunta "¿es correcta?" antes de mostrar los registros de la colección relacionada.
- **Rechazo de lo que no reconoce**: con confianza baja o media el agente no muestra registros. Pide otra foto y explica qué piezas sí reconoce.
- **Manejo de temas fuera de alcance**: ante una pregunta ajena (por ejemplo, el clima) responde que no es su tema y recuerda qué puede consultar.
- **Monitoreo**: pestaña con métricas de uso y latencia (servicio `/metrics`), y pestaña *Acerca de* con el aviso ético.

Base de conocimiento: **70 registros** organizados en **10 colecciones** (`knowledge_base.json`), todos sintéticos.

---

## 3. Arquitectura

![Arquitectura final del asistente](evidencias/15_diagrama_arquitectura_final.png)

Esquema equivalente en texto:

```
Usuario (navegador o celular)
        │
        ▼
┌──────────────────────┐        HTTP / JSON        ┌───────────────────────────┐
│  Streamlit  (app.py) │ ────────────────────────► │  API Flask  (api.py)      │
│  interfaz de chat    │ ◄──────────────────────── │  /health /metrics /chat   │
│  y carga de fotos    │                           │  /classify_image /intent  │
└──────────────────────┘                           └─────────────┬─────────────┘
        │  (modo "API integrada":                                │
        │   la interfaz arranca la API en un hilo                ▼
        │   del mismo proceso, sin red externa)     chatbot_core.py (núcleo común)
        └──────────────────────────────────►        ├─ intenciones.py   clasificador de intenciones (texto)
                                                    ├─ agente.py        agente híbrido (reactivo + deliberativo)
                                                    ├─ vision.py        clasificador de imágenes (ResNet50)
                                                    └─ knowledge_base.json  70 registros, 10 colecciones
```

**Módulos**

| Módulo | Función |
| --- | --- |
| `app.py` | Interfaz Streamlit: chat, ejemplos rápidos, carga de foto, botones de confirmación, monitoreo y aviso ético |
| `api.py` | Servicio REST en Flask con validación de entradas, sesiones, monitoreo y errores controlados |
| `cliente.py` | Cliente que usa la interfaz para hablar con la API (remota o integrada) |
| `chatbot_core.py` | Núcleo común: chatbot de reglas y base de conocimiento |
| `intenciones.py` | Clasificador de intenciones de texto (13 intenciones) con scikit-learn |
| `preprocesamiento_texto.py` | Normalización del texto antes de clasificar |
| `agente.py` | Agente híbrido: capa reactiva, capa deliberativa (plan de identificación de pieza con memoria) y capa de seguridad |
| `vision.py` | Carga el modelo ResNet50 (transferencia de aprendizaje) y clasifica la foto |

**Modos de conexión.** La interfaz funciona en **modo "API integrada"** (por defecto, ideal para Streamlit Community Cloud) o conectada a una **API remota** mediante la variable de entorno `API_URL` o el campo de la barra lateral.

### El agente híbrido

![Flujo de decisión del agente](evidencias/16_diagrama_flujo_agente.png)

| Capa | Qué hace |
| --- | --- |
| Reactiva | Responde de inmediato con el chatbot de reglas y la base (saludos, IDs, temas, atributos, desviaciones) |
| Deliberativa | Persigue el objetivo "identificar una pieza" con un plan y memoria del diálogo: pedir foto, clasificar, evaluar confianza, pedir confirmación y mostrar los registros de la colección |
| Seguridad | Umbrales de confianza y confirmación de la persona antes de mostrar registros técnicos |

### Flujo ante una foto

1. La persona pide identificar una pieza ("Clasifica esta imagen"). El agente cambia a la fase `esperando_imagen`.
2. Sube la foto y pulsa **Analizar imagen**.
3. El modelo devuelve la clase, la confianza y las probabilidades principales.
4. Según la confianza máxima:

| Confianza | Nivel | Respuesta del agente |
| --- | --- | --- |
| 0.90 o más | Alta | Propone la clase y pide confirmación (fase `confirmar`) |
| 0.60 a menos de 0.90 | Media | Responde "No estoy seguro", indica las dos clases más probables y no muestra registros |
| Menos de 0.60 | Baja | Indica que no pudo identificar el componente, enumera las piezas que reconoce y pide otra foto |

5. En la fase `confirmar`:
   - **Sí** (o la persona nombra la pieza): muestra los tres registros más relevantes de la colección y guarda el primero como contexto.
   - **No**: no muestra registros y pide otra foto o que indique la pieza.
   - **Otra cosa**: abandona el plan y trata el mensaje como una consulta nueva.

---

## 4. Estructura del repositorio

```
chatbot-requerimientos-eds/
├── app.py                        # Interfaz Streamlit
├── api.py                        # API REST (Flask)
├── cliente.py                    # Cliente de la API
├── chatbot_core.py               # Núcleo del chatbot
├── intenciones.py                # Clasificador de intenciones
├── preprocesamiento_texto.py     # Normalización de texto
├── agente.py                     # Agente híbrido
├── vision.py                     # Clasificador de imágenes
├── pruebas_funcionales.py        # Batería de pruebas automáticas
├── knowledge_base.json           # Base de conocimiento sintética
├── modelos/
│   ├── pesos_resnet50_fp16_parte*.npz   # Pesos del modelo de imágenes (fp16, divididos)
│   ├── modelo_intenciones.joblib        # Modelo de intenciones
│   └── clases_imagenes.json             # Nombres de las 5 clases
├── despliegue_colab.ipynb        # Despliegue de respaldo (Colab + Cloudflare Tunnel)
├── chatbot_eds_ejecutado.ipynb   # Cuaderno de desarrollo ejecutado
├── evidencias/                   # Capturas, diagramas y resultados de pruebas
├── requirements.txt
└── README.md
```

**Sobre los pesos del modelo.** El modelo ResNet50 original pesa unos 200 MB, por encima del límite de GitHub. Para publicarlo se guardan los pesos en precisión media (fp16) comprimidos y divididos en varios archivos `.npz`. `vision.py` los reúne y reconstruye la red al arrancar.

---

## 5. Ejecución local

Requisitos: **Python 3.12** (recomendado) y Git.

```bash
git clone https://github.com/maxjimenez26/chatbot-requerimientos-eds.git
cd chatbot-requerimientos-eds
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

`requirements.txt` fija `scikit-learn==1.6.1` (la versión con la que se guardó el modelo de intenciones) y usa `tensorflow-cpu` entre 2.16 y 2.20.

**Opción A: solo la interfaz (modo "API integrada")**

```bash
streamlit run app.py
```

**Opción B: API y interfaz por separado**

```bash
# Terminal 1: API Flask
python api.py --port 5000

# Terminal 2: interfaz apuntando a la API
# Linux/macOS:  API_URL=http://127.0.0.1:5000 streamlit run app.py
# PowerShell:   $env:API_URL="http://127.0.0.1:5000"; streamlit run app.py
```

Comprobación rápida de la API: abrir `http://127.0.0.1:5000/health`. Debe responder `status: ok` con los componentes `texto` y `vision` en `listo`.

---

## 6. API REST

| Método y ruta | Función |
| --- | --- |
| `GET /health` | Estado del servicio y de los componentes (`texto`, `vision`), tiempo en línea y versión. Con `?cargar=1` fuerza la carga de los modelos |
| `GET /metrics` | Resumen de solicitudes, códigos, latencias (media, p95 y máximo), intenciones y niveles de confianza |
| `POST /chat` | Conversación: recibe texto, imagen o ambos, con `session_id`, y devuelve la respuesta del agente |
| `POST /classify_image` | Clasifica una imagen y devuelve clase, confianza, nivel y probabilidades |
| `POST /intent` | Devuelve la intención detectada para un texto |
| `POST /reset` | Borra la sesión de una conversación |

**Errores controlados** (todos devuelven un JSON con `error` y `mensaje`):

| Situación | Respuesta |
| --- | --- |
| `/chat` sin texto ni imagen | 400 `entrada_vacia` |
| Mensaje de más de 500 caracteres | 400 `texto_muy_largo` |
| `/intent` con texto vacío | 400 `texto_vacio` |
| `/classify_image` sin archivo | 400 `falta_imagen` |
| Archivo de imagen vacío | 400 `imagen_vacia` |
| Imagen de más de 5 MB | 413 `imagen_muy_grande` o `solicitud_muy_grande` |
| Archivo que no es imagen | 415 `formato_no_valido` |
| Imagen de menos de 32 píxeles | 422 `imagen_muy_pequena` |
| Modelo de texto o de imágenes no disponible | 503 `texto_no_disponible` o `vision_no_disponible` (el texto sigue funcionando si falla la visión) |
| Ruta inexistente | 404 `no_encontrado` |
| Método no permitido | 405 `metodo_no_permitido` |
| Error inesperado | 500 `error_interno` |

---

## 7. Despliegue

### 7.1 Streamlit Community Cloud (principal)

1. Entrar a https://share.streamlit.io/ con la cuenta de GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repositorio `maxjimenez26/chatbot-requerimientos-eds`, rama `main`, archivo `app.py`.
4. En *Advanced settings* elegir **Python 3.12**.
5. Desplegar. La primera construcción tarda varios minutos porque instala TensorFlow.

Streamlit actualiza la aplicación automáticamente con cada cambio en la rama `main`. En este modo, la interfaz arranca la API en un hilo del mismo proceso (puerto interno 8765).

### 7.2 Respaldo: Google Colab + Cloudflare Tunnel

`despliegue_colab.ipynb` clona el repositorio, enciende la API Flask y la interfaz Streamlit, y las publica con **Cloudflare Tunnel** (`cloudflared`, sin cuenta ni token). Se ejecutan las celdas en orden y la celda de la interfaz imprime la URL pública. Esa URL es temporal: deja de funcionar al cerrar o reiniciar la sesión de Colab.

---

## 8. Pruebas y resultados

La batería `pruebas_funcionales.py` ejecuta pruebas automáticas contra la API y genera `evidencias_pruebas.csv` y `evidencias_metricas_api.json`.

```bash
# Con la API en marcha (puerto 5000)
python pruebas_funcionales.py --url http://127.0.0.1:5000
```

Para evaluar con fotos, coloca imágenes en `pruebas_imagenes/` e incluye la clase al inicio del nombre (`clip 1.jpg`, `grommet 2.png`, `conector 3.jpg`, `terminal 1.jpg`, `fusible 1.png`). Las que empiezan por `otro` representan objetos ajenos, que el sistema no debe mostrar como componentes.

### Resultado de la corrida final: 79 de 86 pruebas OK

| Categoría | Resultado | Qué verifica |
| --- | --- | --- |
| Salud | 2/2 | `/health` y modelo visual cargado |
| Conversaciones | 17/17 | 12 conversaciones (español e inglés) con la intención esperada |
| Agente | 6/6 | Decisión ante peticiones de imagen, respuesta con reglas, cambio de fase y rechazo sin confianza alta |
| Errores | 8/8 | Entradas vacías, texto largo, archivo no válido, imagen de 6 MB, rutas y métodos incorrectos |
| Desempeño | 2/2 | Latencia de texto y de imagen dentro de los umbrales |
| Escalabilidad | 1/1 | Carga ligera con usuarios simultáneos |
| Imágenes | 43/50 | 45 componentes y 5 objetos ajenos (ver abajo) |

La batería actual no prueba el ciclo de confirmación del agente (respuestas sí, no, pieza indicada y cambio de tema); está en el plan de mejoras.

### Prueba con imágenes (50 imágenes)

Se probaron 45 imágenes de componentes (10 clip o retainer, 13 conector, 6 fusible, 8 grommet y 8 terminal) y 5 objetos que no son componentes (botella de agua, cartera, laptop, mochila y mouse).

| Criterio | Resultado |
| --- | --- |
| Clasificador solo, componentes | 43 de 45 correctos (exactitud 0.956, F1 macro 0.954) |
| Errores del clasificador | 2 imágenes de grommet (confianza 0.82 y 0.57) |
| Confianza alta (0.90 o más) | 35 predicciones, **las 35 correctas** |
| Objetos ajenos | Ninguno llegó a confianza alta (0.46 a 0.74); el agente no muestra registros |
| Registros equivocados mostrados | **0 de 50 imágenes** |
| Rechazos innecesarios | 8 de 45 componentes bien clasificados tuvieron confianza media o baja y se pidió otra foto |

**Cómo leer el resultado.** El script marca como fallo cualquier clase asignada a un objeto ajeno, porque el modelo no tiene una clase "ninguna". Por eso los 7 fallos de la categoría Imágenes son los 5 objetos y los 2 errores de grommet. En el sistema completo, todos ellos quedaron por debajo de la confianza alta y el agente no mostró registros. Con solo dos errores, esto no garantiza que la confianza sea un indicador fiable en general, por lo que se mantiene la confirmación humana.

### Desempeño medido

| Medida | Resultado | Umbral definido |
| --- | --- | --- |
| Latencia `/chat` (30 solicitudes) | media 8 ms, p95 8.6 ms | p95 menor a 1500 ms |
| Latencia `/classify_image` (10 solicitudes) | media 466 ms, p95 496.3 ms | p95 menor a 3000 ms |
| Carga ligera (8 usuarios simultáneos, 40 solicitudes) | 40/40 exitosas, 139.0 solicitudes por segundo | 100 % exitosas |

Estas mediciones se tomaron en un entorno de Colab con CPU. En otros entornos los tiempos pueden variar.

### Métricas de los modelos

| Componente y conjunto | Muestra | Exactitud | F1 macro |
| --- | --- | --- | --- |
| Intenciones, prueba | 104 frases | 0.769 | 0.753 |
| Intenciones, conjunto externo | 78 frases | 0.846 | 0.844 |
| Imágenes, prueba (partición principal) | 32 imágenes | 0.938 | 0.946 |
| Imágenes, cinco particiones (promedio ± desviación estándar) | 32 imágenes por partición | 0.869 ± 0.034 | 0.867 ± 0.038 |
| Imágenes, corrida final (componentes) | 45 imágenes | 0.956 | 0.954 |

---

## 9. Evidencias

Los archivos están en la carpeta `evidencias/`.

### Interfaz en Streamlit Community Cloud

**Aplicación cargada** (modo API integrada, texto e imágenes listos)

![App cargada](evidencias/01_app_cargada.png)

**Consultas de texto en español y en inglés**

![Chat de texto](evidencias/22_chat_texto_es_en.png)

**Conversación en español**

![Conversación](evidencias/02_test_conversacion.png)

**Conversación en inglés**

![Prueba en inglés](evidencias/03_test_ingles.png)

**Imagen reconocida: el agente pide confirmación y, al confirmar, muestra los registros**

![Confirmación y registros](evidencias/23_imagen_confirmacion_registros.png)

![Imagen reconocida](evidencias/04_imagen_reconocida_confirmacion.png)

![Registros de la colección](evidencias/05_imagen_reconocida_registros.png)

**Imagen que no es un componente: confianza baja, el agente no la reconoce y no muestra registros**

![Objeto rechazado](evidencias/24_objeto_rechazado_baja_confianza.png)

![Imagen rechazada](evidencias/06_imagen_rechazada.png)

### Capturas de despliegue

**Aplicaciones en Streamlit Community Cloud** (repositorio, rama `main`, archivo `app.py`)

![Panel de Streamlit](evidencias/17_streamlit_panel_apps.png)

**Aplicación desplegada**

![App desplegada](evidencias/18_streamlit_app_desplegada.png)

**Configuración: URL de la app y Python 3.12**

![Configuración](evidencias/25_streamlit_settings_python.png)

**Registros de la aplicación** (instalación de dependencias, actualización y llamadas a `/health` y `/metrics`)

![Registros](evidencias/20_streamlit_logs.png)

**Repositorio de GitHub**

![Repositorio](evidencias/21_github_repositorio.png)

![app.py en GitHub](evidencias/19_github_app_py.png)

### Despliegue de respaldo (Colab + Cloudflare Tunnel)

**Consulta de texto desde el celular a través del túnel**

![Consulta desde el celular](evidencias/07_cloudflare_consulta_clips.jpg)

**Confianza media: el agente indica que no está seguro y no muestra registros**

![Confianza media](evidencias/08_cloudflare_confianza_media.jpg)

**URL pública de la aplicación generada en Colab**

![URL pública](evidencias/09_colab_url_publica.png)

**API pública respondiendo en `/health`**

![Salud de la API](evidencias/10_colab_api_health.png)

### Corrida de pruebas con imágenes

![Corrida 1](evidencias/11_corrida_pruebas_1.png)
![Corrida 2](evidencias/12_corrida_pruebas_2.png)
![Corrida 3](evidencias/13_corrida_pruebas_3.png)
![Corrida 4](evidencias/14_corrida_pruebas_4.png)

### Resultados de pruebas

- [`evidencias_pruebas.csv`](evidencias/evidencias_pruebas.csv): resultado de cada una de las 86 pruebas.
- [`evidencias_metricas_api.json`](evidencias/evidencias_metricas_api.json): métricas de uso, latencia y niveles de confianza (salida de `/metrics`).

---

## 10. Limitaciones y uso responsable

- **Datos sintéticos.** Los registros no corresponden a documentos oficiales. Cualquier decisión de ingeniería debe verificarse en la fuente oficial. La interfaz lo recuerda en cada consulta.
- **El clasificador de imágenes puede equivocarse, aun con confianza alta.** En el Avance 2 hubo errores con confianza de hasta 1.00 con fotos nuevas, y un objeto ajeno puede ser clasificado como un componente. Por eso el agente **pide confirmación humana** antes de mostrar registros y rechaza las predicciones de confianza baja o media.
- **Cinco clases solamente.** Clip o retainer, grommet, conector, terminal y fusible. Cualquier otra pieza queda fuera del alcance del modelo.
- **Sensibilidad a la foto.** El rendimiento depende de que la pieza esté centrada, bien iluminada y sin otros objetos. Con fotos propias solo 1 de 6 llegó a confianza alta en la corrida final, y el modelo aprendió parte de su criterio del estilo de fondo de las imágenes de entrenamiento.
- **Privacidad.** Las imágenes se procesan en memoria y **no se guardan**. No cargues fotos con información personal o confidencial.
- **Escala.** La API integrada usa el servidor de desarrollo de Werkzeug con hilos, guarda hasta 300 sesiones y el monitoreo en memoria, y se reinicia con la aplicación. Es adecuada para el uso académico, no para producción.
- **Alcance de la conversación.** El asistente consulta únicamente la base sintética incluida. No genera requerimientos nuevos ni sustituye la revisión de un ingeniero.

---

## 11. Créditos

Proyecto académico desarrollado por **Max Jiménez** para el curso **MBIA2602 · Proyecto Final**. Construido con Python, Streamlit, Flask, scikit-learn, TensorFlow/Keras (ResNet50) y Cloudflare Tunnel.
