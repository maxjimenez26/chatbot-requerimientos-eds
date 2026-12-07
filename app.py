"""Interfaz web (Streamlit) del asistente multimodal de arneses (EDS).

Usa la API REST (Flask). Si no se configura una API remota, arranca una API integrada en el mismo proceso,
de modo que la aplicación funciona completa en Streamlit Community Cloud con una sola URL pública.
"""
import os
import sys
import uuid

import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
from cliente import ApiError, ClienteApi  # noqa: E402

st.set_page_config(page_title="Asistente de arneses (EDS)", page_icon="🔌", layout="wide")
PUERTO_INTEGRADO = 8765
EJEMPLOS = ["Hola", "¿Qué requerimiento aplica para clips?", "What design rules apply to grommets?",
            "Dame información de DEMO-RQT-012", "Clasifica esta imagen"]


@st.cache_resource(show_spinner="Iniciando los servicios de IA…")
def iniciar_api_integrada():
    import api
    try:
        api.iniciar_en_hilo("127.0.0.1", PUERTO_INTEGRADO)
    except OSError:
        pass                                    # el puerto ya estaba en uso: la API integrada ya corre
    return f"http://127.0.0.1:{PUERTO_INTEGRADO}"


def url_configurada():
    url = os.environ.get("API_URL", "")
    if not url:
        try:
            url = st.secrets.get("API_URL", "")
        except Exception:
            url = ""
    return str(url).strip()


def resolver_cliente(url_manual=""):
    """Devuelve (cliente, modo, url, aviso). Prefiere la API remota; si falla usa la integrada."""
    url, aviso = (url_manual or url_configurada()), None
    if url:
        cli = ClienteApi(url)
        try:
            cli.health()
            return cli, "API remota", url, None
        except ApiError as e:
            aviso = f"No se pudo usar la API remota ({e.mensaje}). Se usa la API integrada."
    base = iniciar_api_integrada()
    return ClienteApi(base), "API integrada", base, aviso


# ------------------------------ estado de la sesión ------------------------------
if "sid" not in st.session_state:
    st.session_state.sid = uuid.uuid4().hex
    st.session_state.mensajes = []
    st.session_state.uploader_key = 0
    st.session_state.cliente_info = resolver_cliente()
cli, modo, url_api, aviso_api = st.session_state.cliente_info


def enviar(texto=None, imagen=None, nombre="foto.jpg"):
    st.session_state.mensajes.append({"rol": "user", "texto": texto or "📷 (imagen enviada)", "imagen": imagen})
    try:
        r = cli.chat(st.session_state.sid, texto=texto, imagen=imagen, nombre=nombre)
        st.session_state.mensajes.append({"rol": "assistant", "texto": r["respuesta"], "meta": r})
    except ApiError as e:
        st.session_state.mensajes.append({"rol": "assistant", "texto": f"⚠️ {e.mensaje}", "meta": {}, "error": True})


# ------------------------------ barra lateral ------------------------------
with st.sidebar:
    st.title("🔌 Asistente EDS")
    st.caption("Requerimientos y design rules de arneses eléctricos. **Datos sintéticos, uso académico.**")
    st.markdown(f"**Modo:** {modo}")
    if aviso_api:
        st.warning(aviso_api)
    try:
        comp = cli.health()["componentes"]
        st.markdown(f"Texto: **{comp['texto']}**  \nImágenes: **{comp['vision']}**")
    except ApiError as e:
        st.error(e.mensaje)
    with st.expander("Conectar a una API remota (opcional)"):
        manual = st.text_input("URL de la API (por ejemplo, de Cloudflare Tunnel)", value="")
        if st.button("Conectar") and manual.strip():
            st.session_state.cliente_info = resolver_cliente(manual.strip())
            st.rerun()
    if st.button("🗑️ Reiniciar conversación"):
        try:
            cli.reset(st.session_state.sid)
        except ApiError:
            pass
        st.session_state.sid = uuid.uuid4().hex
        st.session_state.mensajes = []
        st.rerun()

entrada = st.chat_input("Escribe tu consulta (español o inglés)…")
if entrada:
    with st.spinner("Procesando…"):
        enviar(texto=entrada)

tab_chat, tab_mon, tab_info = st.tabs(["💬 Asistente", "📊 Monitoreo", "ℹ️ Acerca de"])

# ------------------------------ pestaña del asistente ------------------------------
with tab_chat:
    st.subheader("Consulta requerimientos o identifica una pieza por foto")
    cols = st.columns(len(EJEMPLOS))
    for i, ej in enumerate(EJEMPLOS):
        if cols[i].button(ej, key=f"ej{i}", use_container_width=True):
            with st.spinner("Procesando…"):
                enviar(texto=ej)
            st.rerun()

    if not st.session_state.mensajes:
        st.info("Escribe una pregunta, usa un ejemplo o sube la foto de un componente "
                "(clip o retainer, grommet, conector, terminal o fusible).")
    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"]):
            if m.get("imagen"):
                st.image(m["imagen"], width=220)
            if m.get("error"):
                st.error(m["texto"])
            elif m["rol"] == "assistant":
                st.text(m["texto"])
            else:
                st.write(m["texto"])
            meta = m.get("meta") or {}
            if meta.get("top3"):
                st.caption("Probabilidades: " + " | ".join(f"{c}: {p:.0%}" for c, p in meta["top3"]))
            if meta:
                with st.expander("Detalle técnico del agente"):
                    st.json({k: meta.get(k) for k in ("intencion", "accion", "nivel", "confianza", "fase", "idioma",
                                                      "ms_total", "herramientas") if meta.get(k) is not None})

    ultimo = st.session_state.mensajes[-1] if st.session_state.mensajes else None
    if ultimo and (ultimo.get("meta") or {}).get("fase") == "confirmar":
        st.markdown("**¿La pieza identificada es correcta?**")
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("✅ Sí, es correcta"):
            with st.spinner("Consultando registros…"):
                enviar(texto="sí")
            st.rerun()
        if b2.button("❌ No es correcta"):
            enviar(texto="no")
            st.rerun()

    with st.expander("📷 Subir foto del componente", expanded=True):
        archivo = st.file_uploader("JPG, PNG o WEBP (máximo 5 MB)", type=["jpg", "jpeg", "png", "webp"],
                                   key=f"up{st.session_state.uploader_key}")
        if archivo is not None:
            st.image(archivo, width=220)
            if st.button("🔍 Analizar imagen"):
                with st.spinner("Analizando la imagen…"):
                    enviar(imagen=archivo.getvalue(), nombre=archivo.name)
                st.session_state.uploader_key += 1
                st.rerun()
        st.caption("Para mejores resultados: pieza centrada, bien iluminada y sin otros objetos. "
                   "Las imágenes no se guardan.")

# ------------------------------ pestaña de monitoreo ------------------------------
with tab_mon:
    st.subheader("Monitoreo del servicio")
    if st.button("🔄 Actualizar métricas"):
        st.rerun()
    try:
        met = cli.metrics()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Solicitudes", met["solicitudes"])
        c2.metric("Tasa de error", f"{met['tasa_error']:.1%}")
        c3.metric("Tiempo activo (s)", met["uptime_s"])
        c4.metric("Confianza media (imagen)", met["confianza_media_imagen"] if met["confianza_media_imagen"] is not None else "—")
        if met["latencia_ms"]:
            st.markdown("**Latencia por endpoint (ms)**")
            st.dataframe(pd.DataFrame(met["latencia_ms"]).T.rename(columns={"n": "solicitudes"}), use_container_width=True)
        if met["intenciones"]:
            st.markdown("**Intenciones atendidas**")
            st.bar_chart(pd.Series(met["intenciones"]))
        if met["niveles_imagen"]:
            st.markdown("**Niveles de confianza de las imágenes**")
            st.bar_chart(pd.Series(met["niveles_imagen"]))
        if met["ultimos_errores"]:
            st.markdown("**Últimos errores registrados**")
            st.dataframe(pd.DataFrame(met["ultimos_errores"]), use_container_width=True)
        st.caption(f"Códigos HTTP: {met['codigos']}")
    except ApiError as e:
        st.error(e.mensaje)

# ------------------------------ pestaña informativa ------------------------------
with tab_info:
    st.subheader("Acerca del sistema")
    st.markdown("""
**Componentes:** chatbot de reglas (Avance 1), clasificador de intenciones (TF-IDF + SVM), clasificador de imágenes
(ResNet50 con transferencia de aprendizaje) y un **agente híbrido** que los coordina.

**Cómo funciona una consulta con foto:** el agente pide la foto, la clasifica, evalúa la confianza, **te pide confirmar**
la pieza y solo entonces muestra los registros de la colección relacionada, con su identificador.

**Límites y uso responsable**
- Los registros son **sintéticos**, de uso académico. Verifica siempre en la fuente oficial.
- El clasificador de imágenes puede equivocarse, **aun con confianza alta**, sobre todo con fotos distintas de las de
  entrenamiento (por ejemplo, con otros fondos). Revisa la pieza antes de usar un resultado.
- Las imágenes se procesan en memoria y no se almacenan.
- No introduzcas información confidencial.
""")
