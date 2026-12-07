"""Agente inteligente HÍBRIDO del asistente de arneses (EDS).

Capas:
  1. Reactiva: estímulo -> respuesta inmediata del chatbot de reglas (saludos, IDs, temas, atributos, desviaciones).
  2. Deliberativa: objetivo "identificar una pieza" con un plan de varios pasos y memoria del diálogo:
        pedir foto -> clasificar -> evaluar confianza -> pedir confirmación -> mostrar registros de la colección.
  3. Seguridad: umbrales de confianza y confirmación del usuario antes de mostrar registros técnicos.
Herramientas: clasificador de intenciones (texto), clasificador visual (ResNet50) y base de conocimiento (chatbot).
"""
import json
import re
import time

import numpy as np

UMBRAL_ALTO, UMBRAL_BAJO = 0.90, 0.60

NOMBRES = {"clip_retainer": {"es": "clip o retainer", "en": "clip or retainer"},
           "grommet": {"es": "grommet (pasacable)", "en": "grommet"},
           "conector": {"es": "conector", "en": "connector"},
           "terminal": {"es": "terminal", "en": "terminal"},
           "fusible": {"es": "fusible", "en": "fuse"}}
PALABRAS_CLASE = {"clip_retainer": {"clip", "clips", "retainer", "retainers"},
                  "grommet": {"grommet", "grommets", "pasacable", "pasacables"},
                  "conector": {"conector", "conectores", "connector", "connectors"},
                  "terminal": {"terminal", "terminales", "terminals"},
                  "fusible": {"fusible", "fusibles", "fuse", "fuses"}}
SI = {"si", "correcto", "correcta", "yes", "correct", "ok", "exacto", "afirmativo", "claro", "yep", "right"}
NO = {"no", "incorrecto", "incorrecta", "nope", "wrong", "incorrect", "negativo"}

MSG = {
 "ask": {"es": "Claro. Sube una foto del componente (clip o retainer, grommet, conector, terminal o fusible).",
         "en": "Sure. Upload a photo of the component (clip or retainer, grommet, connector, terminal or fuse)."},
 "confirm": {"es": "Identifiqué el componente como: {c} (confianza {p:.0%}). Antes de mostrarte registros, confirma: ¿es correcto? Responde sí o no (o dime qué pieza es).",
             "en": "I identified the component as: {c} (confidence {p:.0%}). Before showing records, please confirm: is it correct? Reply yes or no (or tell me what the part is)."},
 "shown": {"es": "Perfecto. Colección relacionada: {col}.", "en": "Great. Related collection: {col}."},
 "manual": {"es": "Gracias. Tomo {c} como la pieza. Colección relacionada: {col}.",
            "en": "Thanks. I take {c} as the part. Related collection: {col}."},
 "records": {"es": "Registros de esa colección ({n}):", "en": "Records in that collection ({n}):"},
 "rejected": {"es": "Entendido, no mostraré registros de esa pieza. Sube otra foto o dime qué pieza es (clip o retainer, grommet, conector, terminal o fusible).",
              "en": "Understood, I will not show records for that part. Upload another photo or tell me what the part is (clip or retainer, grommet, connector, terminal or fuse)."},
 "maybe": {"es": "No estoy seguro. Lo más probable es {c} ({p:.0%}), seguido de {c2} ({p2:.0%}). Sube otra foto o dime qué pieza es; por ahora no te muestro registros.",
           "en": "I am not sure. The most likely is {c} ({p:.0%}), followed by {c2} ({p2:.0%}). Upload another photo or tell me what the part is; I am not showing records for now."},
 "low": {"es": "No pude identificar el componente con suficiente confianza (máximo {p:.0%}). Sube otra foto con la pieza centrada, bien iluminada y sin otros objetos. Solo reconozco clip o retainer, grommet, conector, terminal y fusible.",
         "en": "I could not identify the component with enough confidence (max {p:.0%}). Upload another photo with the part centered, well lit and alone. I only recognize clip or retainer, grommet, connector, terminal and fuse."},
 "aviso": {"es": "La clasificación de imágenes es una ayuda y puede equivocarse, aun con confianza alta.",
           "en": "Image classification is an aid and can be wrong, even with high confidence."},
}


class AgenteEDS:
    def __init__(self, chatbot, intenciones, proveedor_vision, ruta_meta):
        self.bot = chatbot
        self.intenciones = intenciones
        self.vision = proveedor_vision               # función que devuelve el clasificador visual (carga perezosa)
        with open(ruta_meta, encoding="utf-8") as f:
            meta = json.load(f)
        self.clases, self.coleccion = meta["clases"], meta["coleccion"]

    # ---- memoria del agente (estado de la sesión) ----
    def nuevo_estado(self):
        st = self.bot.new_state()
        st.update({"fase": "inicio", "candidato": None, "confianza": None})
        return st

    # ---- ciclo percibir -> decidir -> actuar ----
    def paso(self, st, texto=None, imagen=None):
        t0 = time.perf_counter()
        herramientas = []

        def usar(nombre, fn, *args):
            t = time.perf_counter()
            try:
                return fn(*args)
            finally:
                herramientas.append({"herramienta": nombre, "ms": round((time.perf_counter() - t) * 1000, 1)})

        if imagen is not None:
            res = self._percibir_imagen(st, imagen, usar)
        else:
            res = self._percibir_texto(st, texto, usar)
        res.update({"herramientas": herramientas, "ms_total": round((time.perf_counter() - t0) * 1000, 1),
                    "fase": st["fase"], "idioma": st["lang"]})
        return res

    # ---- percepción de texto ----
    def _percibir_texto(self, st, texto, usar):
        t = self.bot.norm(texto)
        st["lang"] = L = self.bot.detect_lang(t, st["lang"])
        if st["fase"] == "confirmar":                                  # plan en curso: esperar la confirmación
            res = self._resolver_confirmacion(st, t)
            if res:
                return res
            st["fase"], st["candidato"] = "inicio", None               # el usuario cambió de tema: se abandona el plan
        ml = usar("clasificador_intenciones", self.intenciones.clasificar, texto)
        if ml["intencion"] == "I13":                                   # objetivo: identificar una pieza
            st["fase"] = "esperando_imagen"
            return {"respuesta": MSG["ask"][L], "intencion": "I13", "accion": "pedir_imagen",
                    "puntaje_ml": ml["puntaje"], "nivel": None, "confianza": None, "top3": None}
        intencion, respuesta = usar("chatbot_reglas", self.bot.respond, texto, st)   # capa reactiva
        return {"respuesta": respuesta, "intencion": intencion, "accion": "responder_reglas",
                "puntaje_ml": ml["puntaje"], "nivel": None, "confianza": None, "top3": None}

    def _clase_en_texto(self, palabras):
        for clase, claves in PALABRAS_CLASE.items():
            if set(palabras) & claves:
                return clase
        return None

    def _resolver_confirmacion(self, st, t):
        palabras = re.findall(r"[a-z0-9]+", t)
        cand, L = st["candidato"], st["lang"]
        dicha = self._clase_en_texto(palabras)
        if dicha:                                                       # el usuario nombra la pieza
            accion = "confirmado" if dicha == cand else "corregido_por_usuario"
            return self._mostrar_registros(st, dicha, accion, "manual" if dicha != cand else "shown")
        if palabras and len(palabras) <= 4 and palabras[0] in SI:
            return self._mostrar_registros(st, cand, "confirmado", "shown")
        if palabras and len(palabras) <= 4 and palabras[0] in NO:
            st["fase"], st["candidato"] = "esperando_imagen", None
            return {"respuesta": MSG["rejected"][L], "intencion": "I13", "accion": "rechazado_por_usuario",
                    "nivel": None, "confianza": None, "top3": None}
        return None

    def registros_de(self, clase):
        col = self.coleccion[clase]
        return col, sorted([r for r in self.bot.RECORDS if r["collection"] == col],
                           key=lambda r: (r["precedence"], self.bot.PRIO[r["priority"]], r["id"]))

    def _mostrar_registros(self, st, clase, accion, clave):
        L = st["lang"]
        col, regs = self.registros_de(clase)
        st["last_id"] = regs[0]["id"]                                   # permite "¿qué otros están relacionados?"
        st["fase"], st["candidato"] = "inicio", None
        out = (MSG[clave][L].format(col=col, c=NOMBRES[clase][L]) + "\n" + MSG["records"][L].format(n=len(regs)) + "\n"
               + "\n".join(self.bot.one_line(r) for r in regs[:3]))
        if len(regs) > 3:
            out += "\n" + self.bot.say("more", L, n=len(regs) - 3)
        out += "\n" + self.bot.NOTE[L] + "\n" + MSG["aviso"][L]
        return {"respuesta": out, "intencion": "I13", "accion": accion, "nivel": None, "confianza": None,
                "top3": None, "clase": clase, "coleccion": col}

    # ---- percepción de imagen ----
    def _percibir_imagen(self, st, imagen, usar):
        L = st["lang"]
        clasificador = self.vision()                                    # puede lanzar VisionNoDisponible
        probs = usar("clasificador_visual", clasificador.predecir, imagen)
        orden = np.argsort(probs)[::-1]
        top3 = [(self.clases[i], round(float(probs[i]), 4)) for i in orden[:3]]
        c1, p1, c2, p2 = self.clases[orden[0]], float(probs[orden[0]]), self.clases[orden[1]], float(probs[orden[1]])
        base = {"intencion": "I13", "confianza": round(p1, 4), "top3": top3, "clase": c1}
        if p1 >= UMBRAL_ALTO:                                           # alta: se pide confirmar antes de mostrar registros
            st.update({"fase": "confirmar", "candidato": c1, "confianza": p1})
            base.update(respuesta=MSG["confirm"][L].format(c=NOMBRES[c1][L], p=p1), accion="pedir_confirmacion", nivel="alta")
        elif p1 >= UMBRAL_BAJO:                                         # media: no se muestran registros
            st.update({"fase": "esperando_imagen", "candidato": None})
            base.update(respuesta=MSG["maybe"][L].format(c=NOMBRES[c1][L], p=p1, c2=NOMBRES[c2][L], p2=p2),
                        accion="pedir_otra_imagen", nivel="media")
        else:                                                           # baja
            st.update({"fase": "esperando_imagen", "candidato": None})
            base.update(respuesta=MSG["low"][L].format(p=p1), accion="pedir_otra_imagen", nivel="baja")
        return base
