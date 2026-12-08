# Asistente EDS: chatbot multimodal de requerimientos y design rules de arneses eléctricos

Proyecto Final · MBIA2602 · Autor: **Max Jiménez**

Asistente conversacional que combina **texto e imagen** para consultar requerimientos y *design rules* de arneses eléctricos, e identificar por foto el tipo de componente (clip o retainer, grommet, conector, terminal o fusible). Integra tres componentes de IA: un **chatbot NLP**, un **clasificador visual** (ResNet50) y un **agente inteligente** que coordina a ambos. Todos los datos son **sintéticos** y el uso es **exclusivamente académico**.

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
- **Confirmación humana antes de mostrar registros**: si la confianza es alta, el agente pregunta "¿es correcta?" antes de mostrar los registros de la colección relacionada. Si la usuaria responde que no, o indica otra pieza, el agente se ajusta.
- **Rechazo de lo que no reconoce**: con confianza baja o media el agente no muestra registros. Pide otra foto y explica qué piezas sí reconoce.
- **Manejo de temas fuera de alcance**: ante una pregunta ajena (por ejemplo, el clima) responde que no es su tema y recuerda qué puede consultar.
- **Monitoreo**: pestaña con métricas de uso y latencia, y pestaña *Acerca de* con el aviso ético.

Base de conocimiento: **70 registros** organizados en **10 colecciones** (`knowledge_base.json`), todos sintéticos.

---

## 3. Arquitectura

![Arquitectura final](evidencias/15_diagrama_arquitectura_final.png)

**Módulos**

| Módulo | Función |
| --- | --- |
| `app.py` | Interfaz Streamlit: chat, ejemplos rápidos, carga de foto, botones de confirmación, monitoreo y aviso ético |
| `api.py` | Servicio REST en Flask con validación de entradas y errores controlados |
| `cliente.py` | Cliente que usa la interfaz para hablar con la API (remota o integrada) |
| `chatbot_core.py` | Núcleo común: une intención, agente, visión y base de conocimiento |
| `intenciones.py` | Clasificador de intenciones de texto (13 intenciones) con scikit-learn |
| `preprocesamiento_texto.py` | Normalización del texto antes de clasificar |
| `agente.py` | Política del agente: decide si responder con reglas, pedir imagen, confirmar o rechazar |
| `vision.py` | Carga el modelo ResNet50 (transferencia de aprendizaje) y clasifica la foto |

**Modos de conexión.** La interfaz funciona en **modo "API integrada"** (por defecto, ideal para Streamlit Community Cloud) o conectada a una **API remota** mediante la variable de entorno `API_URL` o el campo de la barra lateral.

### Flujo del agente ante una foto

![Flujo del agente](evidencias/16_diagrama_flujo_agente.png)

| Confianza | Nivel | Respuesta del agente |
| --- | --- | --- |
| 0.90 o más | Alta | Propone la clase y pide confirmación (botones *Sí, es correcta* / *No es correcta*). Al confirmar, muestra los registros de la colección relacionada |
| 0.60 a menos de 0.90 | Media | Responde "No estoy seguro", indica las dos clases más probables y no muestra registros |
| Menos de 0.60 | Baja | Indica que no pudo identificar el componente, enumera las piezas que reconoce y pide otra foto |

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
├── agente.py                     # Lógica del agente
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

**Sobre los pesos del modelo.** El modelo ResNet50 original pesa unos 200 MB, por encima del límite de GitHub. Para publicarlo se guardan los pesos en precisión media (fp16) comprimidos y divididos en varios archivos `.npz`. `vision.py` los reúne y reconstruye la red al arrancar. La reducción se verificó comparando las predicciones con las del modelo original.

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
| `POST /chat` | Conversación: recibe el mensaje (texto y, opcionalmente, una imagen) y devuelve la respuesta del agente |
| `POST /classify_image` | Clasifica una imagen y devuelve clase, confianza, nivel y probabilidades |
| `POST /intent` | Devuelve la intención detectada para un texto |

**Errores controlados** (todos devuelven un JSON con un código legible):

| Situación | Respuesta |
| --- | --- |
| `/chat` sin datos | 400 `entrada_vacia` |
| `/chat` con texto demasiado largo | 400 `texto_muy_largo` |
| `/chat` con un archivo que no es imagen | 415 `formato_no_valido` |
| `/classify_image` sin archivo | 400 `falta_imagen` |
| Imagen demasiado grande (más de 5 MB) | 413 `solicitud_muy_grande` |
| `/intent` con texto vacío | 400 `texto_vacio` |
| Ruta inexistente | 404 `no_encontrado` |
| Método no permitido | 405 `metodo_no_permitido` |

---

## 7. Despliegue

### 7.1 Streamlit Community Cloud (principal)

1. Entrar a https://share.streamlit.io/ con la cuenta de GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repositorio `maxjimenez26/chatbot-requerimientos-eds`, rama `main`, archivo `app.py`.
4. En *Advanced settings* elegir **Python 3.12**.
5. Desplegar. La primera construcción tarda de 5 a 15 minutos porque instala TensorFlow.

Streamlit actualiza la aplicación automáticamente con cada cambio en la rama `main`.

### 7.2 Respaldo: Google Colab + Cloudflare Tunnel

`despliegue_colab.ipynb` clona el repositorio, enciende la API Flask y la interfaz Streamlit, y las publica con **Cloudflare Tunnel** (`cloudflared`, sin cuenta ni token). Se ejecutan las celdas en orden y la celda de la interfaz imprime la URL pública. Esa URL es temporal: deja de funcionar al cerrar o reiniciar la sesión de Colab.

---

## 8. Pruebas y resultados

La batería `pruebas_funcionales.py` ejecuta pruebas automáticas contra la API y genera `evidencias_pruebas.csv` y `evidencias_metricas_api.json`.

```bash
# Con la API en marcha (puerto 5000)
python pruebas_funcionales.py --url http://127.0.0.1:5000
```

Para evaluar con fotos, coloca imágenes en `pruebas_imagenes/` e incluye la clase en el nombre (`clip 1.jpg`, `grommet 2.png`, `conector 3.jpg`, `terminal 1.jpg`, `fusible 1.png`). Las que no corresponden a una clase representan objetos ajenos.

### Resultado de la última ejecución: 79 de 86 pruebas OK

| Categoría | Resultado | Qué verifica |
| --- | --- | --- |
| Salud | 2/2 | `/health` y modelo visual cargado |
| Conversaciones | 17/17 | 12 conversaciones (español e inglés) con la intención esperada |
| Agente | 6/6 | Decisión ante peticiones de imagen, fase y rechazo sin confianza alta |
| Errores | 8/8 | Entradas vacías, texto largo, archivo no válido, imagen de 6 MB, rutas y métodos incorrectos |
| Imágenes | 43/50 | 50 imágenes: 45 de componentes y 5 objetos ajenos |
| Desempeño | 2/2 | Latencia de texto y de imagen dentro de los umbrales |
| Escalabilidad | 1/1 | Carga ligera con usuarios simultáneos |

**Cómo leer los 7 fallos de imágenes.** Cinco son objetos ajenos (botella, cartera, laptop, mochila y mouse): el modelo solo conoce cinco clases y les asignó una con confianza de 0.46 a 0.74. El script los marca como fallo porque espera "ninguna clase", pero **ninguno alcanzó confianza alta**, por lo que el agente no muestra registros en ningún caso. Los otros dos son errores reales de clasificación de grommet (0.82 media y 0.57 baja), que el agente también frena. Con el criterio del agente (un objeto ajeno pasa si no alcanza confianza alta), el resultado sería 84 de 86.

### Resultados con imágenes

| Grupo | Imágenes | Exactitud de clase | Confianza alta | Media | Baja |
| --- | --- | --- | --- | --- | --- |
| Imágenes nuevas de internet | 39 | 0.974 (38/39) | 34 | 3 | 2 |
| Fotos propias | 6 | 0.833 (5/6) | 1 | 5 | 0 |
| **Componentes (total)** | **45** | **0.956 (43/45)** | **35** | **8** | **2** |
| Objetos ajenos | 5 | No aplica | 0 | 4 | 1 |

- Las **35 predicciones con confianza alta fueron correctas**: el agente no propuso una clase equivocada en las 50 imágenes.
- Se identificaron automáticamente 35 de 45 componentes (77.8 %). Con las fotos propias, solo 1 de 6 alcanzó confianza alta.
- No se registró el tipo de fondo de las fotos y no se comparó por huella visual con las imágenes del entrenamiento. Son muestras pequeñas.

### Desempeño medido

| Medida | Resultado | Umbral definido |
| --- | --- | --- |
| Latencia `/chat` (30 solicitudes) | media 8 ms, p95 8.6 ms | p95 menor a 1500 ms |
| Latencia `/classify_image` (10 solicitudes) | media 466 ms, p95 496.3 ms | p95 menor a 3000 ms |
| Carga ligera (8 usuarios simultáneos, 40 solicitudes) | 40/40 exitosas, 139 solicitudes por segundo | 100 % exitosas |

Estas mediciones se tomaron en un entorno de Colab con CPU. En otros entornos los tiempos pueden variar.

### Métricas de los modelos (desarrollo)

| Componente y conjunto | Muestra | Exactitud | F1 macro |
| --- | --- | --- | --- |
| Intenciones, prueba | 104 frases | 0.769 | 0.753 |
| Intenciones, conjunto externo | 78 frases | 0.846 | 0.844 |
| Imágenes, prueba (partición principal) | 32 imágenes | 0.938 | 0.946 |
| Imágenes, cinco particiones (promedio ± desviación estándar) | 32 imágenes por partición | 0.869 ± 0.034 | 0.867 ± 0.038 |

---

## 9. Evidencias

Los archivos están en la carpeta `evidencias/`.

### Aplicación en Streamlit Community Cloud

**Aplicación cargada** (modo API integrada, texto e imágenes listos)

![App cargada](evidencias/01_app_cargada.png)

**Conversación en español**

![Conversación](evidencias/02_test_conversacion.png)

**Conversación en inglés**

![Prueba en inglés](evidencias/03_test_ingles.png)

**Imagen reconocida: el agente pide confirmación antes de mostrar registros**

![Imagen reconocida](evidencias/04_imagen_reconocida_confirmacion.png)

**Tras confirmar, muestra los registros de la colección relacionada**

![Registros de la colección](evidencias/05_imagen_reconocida_registros.png)

**Imagen que no es un componente: el agente no la reconoce y lo explica**

![Imagen rechazada](evidencias/06_imagen_rechazada.png)

### Despliegue de respaldo (Colab + Cloudflare Tunnel)

**Consulta de texto desde el celular a través del túnel**

![Consulta desde el celular](evidencias/07_cloudflare_consulta_clips.jpg)

**Confianza media: el agente indica que no está seguro y no muestra registros**

![Confianza media](evidencias/08_cloudflare_confianza_media.jpg)

**URL pública de la aplicación generada en Colab**

![URL pública](evidencias/09_colab_url_publica.png)

**API pública respondiendo en `/health`**

![Salud de la API](evidencias/10_colab_api_health.png)

### Corrida de pruebas automáticas (86 pruebas)

![Corrida de pruebas 1](evidencias/11_corrida_pruebas_1.png)

![Corrida de pruebas 2](evidencias/12_corrida_pruebas_2.png)

![Corrida de pruebas 3](evidencias/13_corrida_pruebas_3.png)

![Corrida de pruebas 4](evidencias/14_corrida_pruebas_4.png)

### Resultados de pruebas

- [`evidencias_pruebas.csv`](evidencias/evidencias_pruebas.csv): resultado de cada una de las 86 pruebas.
- [`evidencias_metricas_api.json`](evidencias/evidencias_metricas_api.json): métricas de latencia, carga, niveles de confianza y errores.

---

## 10. Limitaciones y uso responsable

- **Datos sintéticos.** Los registros no corresponden a documentos oficiales. Cualquier decisión de ingeniería debe verificarse en la fuente oficial. La interfaz lo recuerda en cada consulta.
- **El clasificador de imágenes puede equivocarse, aun con confianza alta.** En pruebas anteriores con fotos nuevas hubo errores con confianza de 0.95 a 1.00, y un objeto ajeno puede ser clasificado como un componente. Por eso el agente **pide confirmación humana** antes de mostrar registros y rechaza las predicciones de confianza baja o media.
- **Cinco clases solamente.** Clip o retainer, grommet, conector, terminal y fusible. Cualquier otra pieza queda fuera del alcance del modelo y solo la frena el umbral de confianza.
- **Sensibilidad a la foto.** El rendimiento depende de que la pieza esté centrada, bien iluminada y sin otros objetos. Con fotos propias la cobertura de confianza alta fue baja (1 de 6).
- **Privacidad.** Las imágenes se procesan en memoria y **no se guardan**. No cargues fotos con información personal o confidencial.
- **Alcance de la conversación.** El asistente consulta únicamente la base sintética incluida. No genera requerimientos nuevos ni sustituye la revisión de un ingeniero.

---

## 11. Créditos

Proyecto académico desarrollado por **Max Jiménez** para el curso **MBIA2602 · Proyecto Final**. Construido con Python, Streamlit, Flask, scikit-learn, TensorFlow/Keras (ResNet50) y Cloudflare Tunnel.
