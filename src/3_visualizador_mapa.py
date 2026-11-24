import os
import sys
import numpy as np
import pandas as pd
import folium
import streamlit as st
from streamlit_folium import st_folium


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.rutas_dinamicas import (
    cargar_sistema_enrutamiento,
    preparar_prediccion_corte,
    dijkstra_dinamico_estocastico,
    evaluar_ruta_en_realidad,
    seleccionar_par_nodos_extremos,
    formatear_tiempo_simulacion,
)

st.set_page_config(
    page_title="Enrutamiento Espacio-Temporal IA | ACECOM",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Cargando grafo vial, serie histórica y modelo Random Forest (200 árboles) en RAM...")
def obtener_sistema_cacheado() -> dict:
    """Carga los artefactos en memoria una sola vez durante toda la sesión."""
    sistema = cargar_sistema_enrutamiento()
    G = sistema["G"]
    num_aristas = sistema["est"]["num_aristas"]

    
    geometrias = [[] for _ in range(num_aristas)]
    for u, v, k, data in G.edges(keys=True, data=True):
        eid = int(data["edge_id"])
        if "geometry" in data:
            coords = [(float(lat), float(lon)) for lon, lat in data["geometry"].coords]
        else:
            coords = [
                (float(G.nodes[u]["y"]), float(G.nodes[u]["x"])),
                (float(G.nodes[v]["y"]), float(G.nodes[v]["x"])),
            ]
        geometrias[eid] = coords

    
    nodos_ids = np.array([int(n) for n in G.nodes], dtype=np.int64)
    nodos_lats = np.array([float(d["y"]) for _, d in G.nodes(data=True)], dtype=np.float64)
    nodos_lons = np.array([float(d["x"]) for _, d in G.nodes(data=True)], dtype=np.float64)

    sistema["geometrias"] = geometrias
    sistema["nodos_ids"] = nodos_ids
    sistema["nodos_lats"] = nodos_lats
    sistema["nodos_lons"] = nodos_lons
    return sistema


@st.cache_data(show_spinner=False)
def obtener_prediccion_cacheada(_sistema: dict, t_corte: int, pasos_futuros: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Cachea la predicción multi-paso del Random Forest para el instante t_corte."""
    return preparar_prediccion_corte(_sistema, t_corte=t_corte, pasos_futuros=pasos_futuros)


def encontrar_nodo_mas_cercano(sistema: dict, lat: float, lon: float) -> int:
    """Ajusta una coordenada (lat, lon) clicada en el mapa al nodo más cercano del grafo."""
    cos_lat = np.cos(np.radians(lat))
    dlat = sistema["nodos_lats"] - lat
    dlon = (sistema["nodos_lons"] - lon) * cos_lat
    dist2 = dlat * dlat + dlon * dlon
    idx_min = int(np.argmin(dist2))
    return int(sistema["nodos_ids"][idx_min])


def clasificar_estado_via(ratio_vel: float) -> tuple[str, float, str]:
    """
    Calibra el color de la vía según el ratio velocidad_predicha / velocidad_flujo_libre:
      - Verde (Fluido): >= 65% de v_libre
      - Naranja (Moderado): 40% - 64% de v_libre
      - Rojo (Cuello de botella crítico): < 40% de v_libre
    """
    if ratio_vel < 0.40:
        return "#d90429", 4.6, "Cuello de Botella Crítico"
    elif ratio_vel < 0.65:
        return "#f77f00", 3.2, "Congestión Moderada"
    else:
        return "#2b9348", 2.1, "Flujo Fluido"


def construir_rutas_predefinidas(G) -> dict[str, tuple[int, int]]:
    """Genera pares de nodos de referencia en puntos cardinales opuestos de la red."""
    nodos_coords = [(int(n), float(d["x"]), float(d["y"])) for n, d in G.nodes(data=True)]
    so_ne = sorted(nodos_coords, key=lambda item: item[1] + item[2])
    no_se = sorted(nodos_coords, key=lambda item: item[1] - item[2])
    centro = sorted(
        nodos_coords,
        key=lambda item: (item[1] - (-118.2518)) ** 2 + (item[2] - 34.0488) ** 2,
    )

    return {
        "Personalizada (Clic directo en mapa)": (so_ne[5][0], so_ne[-6][0]),
        "Corredor Suroeste -> Noreste (Largo)": (so_ne[5][0], so_ne[-6][0]),
        "Corredor Noroeste -> Sureste (Transversal)": (no_se[5][0], no_se[-6][0]),
        "Centro Downtown -> Noreste (Medio)": (centro[0][0], so_ne[-8][0]),
    }


def main():
    sistema = obtener_sistema_cacheado()
    G = sistema["G"]
    num_aristas = sistema["est"]["num_aristas"]
    vel_libre_vec = sistema["vel_libre_vec"]
    longitud_vec = sistema["longitud_vec"]
    calles_lista = sistema["calles_lista"]
    geometrias = sistema["geometrias"]

    rutas_preset = construir_rutas_predefinidas(G)
    origen_default, destino_default = seleccionar_par_nodos_extremos(G)

    
    if "nodo_origen" not in st.session_state:
        st.session_state.nodo_origen = origen_default
    if "nodo_destino" not in st.session_state:
        st.session_state.nodo_destino = destino_default
    if "siguiente_punto" not in st.session_state:
        st.session_state.siguiente_punto = "A"
    if "ultimo_click" not in st.session_state:
        st.session_state.ultimo_click = None
    if "preset_anterior" not in st.session_state:
        st.session_state.preset_anterior = "Personalizada (Clic directo en mapa)"

    
    st.sidebar.title("Control de Simulación IA")
    st.sidebar.caption("Random Forest Espacio-Temporal + Dijkstra Estocástico")

    st.sidebar.subheader("1. Reloj de Simulación (Días 25–28)")
    opciones_dias = {
        "Día 25 (Jueves - Laboral)": 24,
        "Día 26 (Viernes - Punta Alta)": 25,
        "Día 27 (Sábado - Fin de Semana)": 26,
        "Día 28 (Domingo - Fin de Semana)": 27,
    }
    dia_label = st.sidebar.selectbox("Día de prueba oculto:", list(opciones_dias.keys()), index=1)
    dia_offset = opciones_dias[dia_label]

    
    etiquetas_horas = [f"{(i * 5) // 60:02d}:{(i * 5) % 60:02d}" for i in range(288)]
    hora_str = st.sidebar.select_slider(
        "Hora de salida (t₀):",
        options=etiquetas_horas,
        value="17:15",
    )
    paso_del_dia = etiquetas_horas.index(hora_str)
    t_corte = (dia_offset * 288) + paso_del_dia
    etiqueta_corte_completa = formatear_tiempo_simulacion(t_corte)

    horizonte_visual_min = st.sidebar.radio(
        "Capa de tráfico mostrada en mapa:",
        options=[0, 10, 20],
        format_func=lambda m: f"t₀ + {m:02d} min ({'Inicio' if m == 0 else 'Proyección IA'})",
        horizontal=True,
    )
    h_visual_idx = horizonte_visual_min // 5

    st.sidebar.subheader("2. Parámetros de Decisión")
    lambda_riesgo = st.sidebar.slider(
        "Aversión al riesgo / incertidumbre (λ):",
        min_value=0.0,
        max_value=3.0,
        value=1.5,
        step=0.1,
        help="Penaliza tramos donde los 200 árboles del bosque presentan alta varianza (σ).",
    )

    st.sidebar.subheader("3. Selección de Origen (A) y Destino (B)")
    preset_sel = st.sidebar.selectbox(
        "Ruta predefinida:",
        options=list(rutas_preset.keys()),
        index=0,
    )
    if preset_sel != st.session_state.preset_anterior:
        st.session_state.preset_anterior = preset_sel
        if preset_sel != "Personalizada (Clic directo en mapa)":
            o_pre, d_pre = rutas_preset[preset_sel]
            st.session_state.nodo_origen = o_pre
            st.session_state.nodo_destino = d_pre
            st.session_state.siguiente_punto = "A"

    col_btn1, col_btn2 = st.sidebar.columns(2)
    if col_btn1.button("Reiniciar puntos", use_container_width=True):
        st.session_state.nodo_origen = origen_default
        st.session_state.nodo_destino = destino_default
        st.session_state.siguiente_punto = "A"
        st.session_state.ultimo_click = None
        st.rerun()

    if col_btn2.button("Invertir A ↔ B", use_container_width=True):
        st.session_state.nodo_origen, st.session_state.nodo_destino = (
            st.session_state.nodo_destino,
            st.session_state.nodo_origen,
        )
        st.rerun()

    siguiente_txt = "Punto A (Origen)" if st.session_state.siguiente_punto == "A" else "Punto B (Destino)"
    st.sidebar.info(
        f"**Origen (A):** Nodo `{st.session_state.nodo_origen}`\n\n"
        f"**Destino (B):** Nodo `{st.session_state.nodo_destino}`\n\n"
        f"Próximo clic en el mapa fijará: **{siguiente_txt}**"
    )

    
    vel_media_h, vel_std_h = obtener_prediccion_cacheada(sistema, t_corte=t_corte, pasos_futuros=12)

    origen = st.session_state.nodo_origen
    destino = st.session_state.nodo_destino

    res_ia = dijkstra_dinamico_estocastico(
        adyacencia=sistema["adyacencia"],
        longitud_vec=longitud_vec,
        vel_media_h=vel_media_h,
        vel_std_h=vel_std_h,
        origen=origen,
        destino=destino,
        lambda_riesgo=lambda_riesgo,
    )

    
    vel_estatica = np.repeat(sistema["vel_matriz"][t_corte - 1 : t_corte], repeats=12, axis=0)
    std_cero = np.zeros_like(vel_estatica)
    res_estatico = dijkstra_dinamico_estocastico(
        adyacencia=sistema["adyacencia"],
        longitud_vec=longitud_vec,
        vel_media_h=vel_estatica,
        vel_std_h=std_cero,
        origen=origen,
        destino=destino,
        lambda_riesgo=0.0,
    )

    
    real_ia_min = (
        evaluar_ruta_en_realidad(res_ia["ruta_aristas"], longitud_vec, sistema["vel_matriz"], t_corte)
        if res_ia["encontrada"]
        else float("inf")
    )
    real_estatico_min = (
        evaluar_ruta_en_realidad(res_estatico["ruta_aristas"], longitud_vec, sistema["vel_matriz"], t_corte)
        if res_estatico["encontrada"]
        else float("inf")
    )

    
    st.title("Enrutamiento Dependiente del Tiempo con Predicción Espacio-Temporal")
    st.caption(
        f"Corte activo: **{etiqueta_corte_completa}** (Pasado visible: `t < {t_corte}` | Futuro `t ≥ {t_corte}` oculto para el modelo)"
    )

    if res_ia["encontrada"]:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            label=f"Ruta Dinámica IA (λ={lambda_riesgo:.1f})",
            value=f"{res_ia['tiempo_estimado_min']:.2f} min",
            delta=f"±{res_ia['incertidumbre_total_min']:.2f} min incertidumbre",
            delta_color="off",
        )
        m2.metric(
            label="Ruta Estática (Sin IA)",
            value=f"{res_estatico['tiempo_estimado_min']:.2f} min",
            delta=f"Real oculto: {real_estatico_min:.2f} min",
            delta_color="off",
        )
        ahorro_real = real_estatico_min - real_ia_min
        m3.metric(
            label="Tiempo Real Oculto (Ruta IA)",
            value=f"{real_ia_min:.2f} min",
            delta=f"{ahorro_real:+.2f} min vs. Estática" if abs(ahorro_real) >= 0.01 else "Trayectoria equivalente",
            delta_color="normal",
        )
        error_pred = abs(res_ia["tiempo_estimado_min"] - real_ia_min)
        m4.metric(
            label="Error Predicción Viaje",
            value=f"{error_pred:.2f} min",
            delta=f"{len(res_ia['ruta_aristas'])} tramos evaluados",
            delta_color="off",
        )
    else:
        st.error(f"No existe camino dirigido entre el Nodo {origen} y el Nodo {destino}. Selecciona otro destino en el mapa.")

    
    vel_capa = vel_media_h[h_visual_idx]
    std_capa = vel_std_h[h_visual_idx]
    ratios_capa = vel_capa / np.maximum(vel_libre_vec, 1.0)

    n_verde = int(np.sum(ratios_capa >= 0.65))
    n_naranja = int(np.sum((ratios_capa >= 0.40) & (ratios_capa < 0.65)))
    n_rojo = int(np.sum(ratios_capa < 0.40))

    st.markdown(
        f"**Estado de la red en `t₀ + {horizonte_visual_min:02d} min`:** "
        f"<span style='color:#2b9348; font-weight:700;'>■ Fluido (≥65% v_libre): {n_verde}</span> &nbsp;|&nbsp; "
        f"<span style='color:#f77f00; font-weight:700;'>■ Moderado (40–64%): {n_naranja}</span> &nbsp;|&nbsp; "
        f"<span style='color:#d90429; font-weight:700;'>■ Cuello de botella (<40%): {n_rojo}</span> &nbsp;|&nbsp; "
        f"<span style='color:#00509d; font-weight:700;'>━ Ruta IA</span> &nbsp;|&nbsp; "
        f"<span style='color:#6a0dad; font-weight:700;'>┅ Ruta Estática</span>",
        unsafe_allow_html=True,
    )

    centro_la = [34.0488, -118.2518]
    mapa = folium.Map(
        location=centro_la,
        zoom_start=15,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Street Map",
        control=False,
    )

    
    for eid in range(num_aristas):
        coords = geometrias[eid]
        if not coords:
            continue

        ratio_v = float(ratios_capa[eid])
        v_hat = float(vel_capa[eid])
        s_v = float(std_capa[eid])
        color, grosor, estado_txt = clasificar_estado_via(ratio_v)

        folium.PolyLine(
            locations=coords,
            color=color,
            weight=grosor,
            opacity=0.68,
            tooltip=(
                f"<b>{calles_lista[eid]}</b> (Tramo {eid})<br>"
                f"Estado: {estado_txt} ({ratio_v * 100:.0f}% de v_libre)<br>"
                f"Velocidad IA: {v_hat:.1f} ± {s_v:.1f} km/h"
            ),
        ).add_to(mapa)

    
    rutas_difieren = res_ia["encontrada"] and res_estatico["encontrada"] and (
        res_ia["ruta_aristas"] != res_estatico["ruta_aristas"]
    )
    if rutas_difieren:
        for eid in res_estatico["ruta_aristas"]:
            coords = geometrias[eid]
            if coords:
                folium.PolyLine(
                    locations=coords,
                    color="#6a0dad",
                    weight=5.5,
                    opacity=0.85,
                    dash_array="10, 8",
                    tooltip=f"<b>Ruta Estática (Sin IA):</b> {calles_lista[eid]}",
                ).add_to(mapa)

    
    if res_ia["encontrada"]:
        for idx_tramo, tramo in enumerate(res_ia["detalle_tramos"], start=1):
            eid = tramo["edge_id"]
            coords = geometrias[eid]
            if not coords:
                continue
            h_usado = min(tramo["bloque_horizonte_min"] // 5, vel_media_h.shape[0] - 1)
            v_hat = float(vel_media_h[h_usado, eid])
            s_v = float(vel_std_h[h_usado, eid])

            folium.PolyLine(
                locations=coords,
                color="#00509d",
                weight=7.5,
                opacity=0.95,
                tooltip=(
                    f"<b>RUTA IA — Tramo {idx_tramo}</b><br>"
                    f"Vía: {calles_lista[eid]}<br>"
                    f"Llegada: t₀ + {tramo['bloque_horizonte_min']:02d} min<br>"
                    f"Velocidad IA: {v_hat:.1f} ± {s_v:.1f} km/h<br>"
                    f"Duración: {tramo['t_tramo_min']:.2f} ± {tramo['sigma_t_min']:.2f} min"
                ),
            ).add_to(mapa)

    
    coord_a = (float(G.nodes[origen]["y"]), float(G.nodes[origen]["x"]))
    coord_b = (float(G.nodes[destino]["y"]), float(G.nodes[destino]["x"]))

    folium.Marker(
        location=coord_a,
        tooltip=f"Origen (A) - Nodo {origen}",
        icon=folium.Icon(color="blue", icon="play", prefix="fa"),
    ).add_to(mapa)

    folium.Marker(
        location=coord_b,
        tooltip=f"Destino (B) - Nodo {destino}",
        icon=folium.Icon(color="black", icon="flag-checkered", prefix="fa"),
    ).add_to(mapa)

    map_output = st_folium(
        mapa,
        width=None,
        height=540,
        returned_objects=["last_clicked"],
        key="mapa_interactivo_acecom",
    )

    
    if map_output and map_output.get("last_clicked"):
        click_actual = (
            round(float(map_output["last_clicked"]["lat"]), 6),
            round(float(map_output["last_clicked"]["lng"]), 6),
        )
        if click_actual != st.session_state.ultimo_click:
            st.session_state.ultimo_click = click_actual
            nodo_cercano = encontrar_nodo_mas_cercano(sistema, click_actual[0], click_actual[1])
            if st.session_state.siguiente_punto == "A":
                st.session_state.nodo_origen = nodo_cercano
                st.session_state.siguiente_punto = "B"
            else:
                st.session_state.nodo_destino = nodo_cercano
                st.session_state.siguiente_punto = "A"
            st.rerun()

    
    if res_ia["encontrada"] and res_ia["detalle_tramos"]:
        st.subheader("Desglose Secuencial del Reloj Dinámico (Tramo a Tramo)")
        filas_tabla = []
        minuto_salida_base = paso_del_dia * 5

        for idx_tramo, tramo in enumerate(res_ia["detalle_tramos"], start=1):
            eid = tramo["edge_id"]
            offset_min = tramo["bloque_horizonte_min"]
            h_usado = min(offset_min // 5, vel_media_h.shape[0] - 1)

            v_hat = float(vel_media_h[h_usado, eid])
            s_v = float(vel_std_h[h_usado, eid])
            ratio_pct = (v_hat / max(float(vel_libre_vec[eid]), 1.0)) * 100.0

            min_reloj = (minuto_salida_base + offset_min) % 1440
            hora_reloj_str = f"{min_reloj // 60:02d}:{min_reloj % 60:02d}"

            filas_tabla.append({
                "Tramo": idx_tramo,
                "Calle / Vía": calles_lista[eid],
                "Bloque Reloj": f"t₀ + {offset_min:02d} min",
                "Hora Llegada": hora_reloj_str,
                "Vel. Predicha (km/h)": round(v_hat, 1),
                "Incertidumbre (±km/h)": round(s_v, 1),
                "Flujo vs. Libre (%)": f"{ratio_pct:.0f}%",
                "Duración (min)": round(tramo["t_tramo_min"], 3),
            })

        df_tramos = pd.DataFrame(filas_tabla)
        st.dataframe(df_tramos, use_container_width=True, hide_index=True, height=280)


if __name__ == "__main__":
    main()