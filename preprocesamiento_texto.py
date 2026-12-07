"""Preprocesamiento de texto del asistente (Avance 2). Datos sintéticos, uso académico."""
import re, unicodedata
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.stem.snowball import SnowballStemmer
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords


def sin_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


ID_RE = re.compile(r"demo[\s\-_]?(?:dr|rqt)[\s\-_]?\d{1,3}")        # DEMO-DR-007, demo rqt 012...
TOKENIZADOR = RegexpTokenizer(r"[a-z0-9]+")
STEMMER = {"es": SnowballStemmer("spanish"), "en": SnowballStemmer("english")}

STOP_COMPLETA = {"es": {sin_acentos(w) for w in stopwords.words("spanish")},
                 "en": set(stopwords.words("english"))}
# Palabras que se CONSERVAN: negaciones y palabras interrogativas (marcan el tipo de pregunta)
CONSERVAR = {"es": {"no", "sin", "ni", "que", "quien", "quienes", "como", "cual", "cuales", "cuando", "donde"},
             "en": {"no", "not", "nor", "what", "who", "whom", "which", "how", "when", "where", "why"}}
STOP = {i: STOP_COMPLETA[i] - CONSERVAR[i] for i in ("es", "en")}

# Palabras propias de cada idioma (stopwords no compartidas) y pistas del dominio, para detectar el idioma
SOLO = {"es": STOP_COMPLETA["es"] - STOP_COMPLETA["en"], "en": STOP_COMPLETA["en"] - STOP_COMPLETA["es"]}
PISTAS = {"es": {"hola", "buenas", "gracias", "ayuda", "adios", "chao", "temas", "categorias", "colecciones", "relacionados", "desviacion", "excepcion", "pieza", "imagen", "foto", "regla", "reglas", "requerimiento", "requerimientos", "clasifica", "identifica", "autor", "prioridad", "obligatorio"},
          "en": {"hello", "hi", "hey", "thanks", "thank", "bye", "goodbye", "help", "topics", "categories", "collections", "related", "deviation", "waiver", "exception", "part", "image", "photo", "picture", "rule", "rules", "requirement", "requirements", "classify", "identify", "author", "priority", "mandatory", "howdy", "greetings"}}


def normalizar(texto):
    """Minúsculas, sin acentos, identificadores -> 'idtoken', sin signos ni espacios dobles."""
    t = sin_acentos(texto.lower())
    t = ID_RE.sub(" idtoken ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenizar(texto_normalizado):
    return TOKENIZADOR.tokenize(texto_normalizado)


def quitar_stopwords(tokens, idioma, conservar=True):
    lista = STOP[idioma] if conservar else STOP_COMPLETA[idioma]
    filtrados = [w for w in tokens if w not in lista]
    return filtrados if filtrados else tokens          # si la frase solo tenía stopwords, se conservan


def aplicar_stemming(tokens, idioma):
    return [w if w == "idtoken" else STEMMER[idioma].stem(w) for w in tokens]


def detectar_idioma(texto):
    tokens = tokenizar(normalizar(texto))
    es = sum(w in SOLO["es"] or w in PISTAS["es"] for w in tokens) + 2 * bool(re.search(r"[¿¡ñáéíóú]", texto.lower()))
    en = sum(w in SOLO["en"] or w in PISTAS["en"] for w in tokens)
    return "es" if es >= en else "en"


def preprocesar(texto, idioma=None, prefijo=True, usar_stopwords=True, usar_stemming=True, conservar=True):
    """Devuelve el resultado de cada etapa. Con prefijo=True, cada raíz lleva el idioma (es_/en_)."""
    idioma = idioma or detectar_idioma(texto)
    normalizado = normalizar(texto)
    tokens = tokenizar(normalizado)
    sin_stop = quitar_stopwords(tokens, idioma, conservar) if usar_stopwords else tokens
    raices = aplicar_stemming(sin_stop, idioma) if usar_stemming else sin_stop
    final = [w if w == "idtoken" else (f"{idioma}_{w}" if prefijo else w) for w in raices]
    return {"idioma": idioma, "normalizado": normalizado, "tokens": tokens,
            "sin_stopwords": sin_stop, "raices": raices, "texto_final": " ".join(final)}
