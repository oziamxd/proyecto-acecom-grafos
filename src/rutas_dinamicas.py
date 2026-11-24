import os
import sys
import time
import heapq
import joblib
import numpy as np
import pandas as pd
import osmnx as ox


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.modelo_espaciotemporal import construir_estructuras_vecindad, predecir_horizonte_lotes


def formatear_tiempo_simulacion(t_idx: int) -> str:
    """Convierte un índice de paso (5 min) en etiqueta legible de Día y Hora (HH:MM)."""
    pasos_por_dia = 288
    dia_num = (t_idx // pasos_por_dia) + 1
    dias_nombre = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    nombre_dia = dias_nombre[(t_idx // pasos_por_dia) % 7]
    minuto_dia = (t_idx % pasos_por_dia) * 5
    horas = minuto_dia // 60
    minutos = minuto_dia % 60
    return f"Día {dia_num} ({nombre_dia}) {horas:02d}:{minutos:02d}"


def cargar_sistema_enrutamiento() -> dict:
    """Carga grafo, metadatos, serie histórica y modelo entrenado en memoria."""
    ruta_grafo = "data/red_vial_LA.graphml"
    ruta_meta = "data/metadatos_aristas.parquet"
    ruta_serie = "data/serie_trafico_28d.parquet"
    ruta_modelo = "data/modelo_rf.joblib"

    for ruta in [ruta_grafo, ruta_meta, ruta_serie, ruta_modelo]:
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"Falta el archivo requerido: '{ruta}'. Verifica los Pasos 1 y 2.")

    G = ox.load_graphml(ruta_grafo)
    df_meta = pd.read_parquet(ruta_meta, engine="pyarrow").sort_values("edge_id").reset_index(drop=True)
    df_serie = pd.read_parquet(ruta_serie, engine="pyarrow")
    modelo = joblib.load(ruta_modelo)

    est = construir_estructuras_vecindad(df_meta)
    num_aristas = est["num_aristas"]
    total_pasos = len(df_serie) // num_aristas
    vel_matriz = df_serie["velocidad_kmh"].to_numpy(dtype=np.float32).reshape((total_pasos, num_aristas))

    
    adyacencia = {int(n): [] for n in G.nodes}
    longitud_vec = df_meta["longitud_m"].to_numpy(dtype=np.float32)
    vel_libre_vec = df_meta["vel_libre_kmh"].to_numpy(dtype=np.float32)
    calles_lista = df_meta["calle"].tolist()

    for row in df_meta.itertuples(index=False):
        u = int(row.u)
        v = int(row.v)
        eid = int(row.edge_id)
        if u not in adyacencia:
            adyacencia[u] = []
        adyacencia[u].append({
            "destino": v,
            "edge_id": eid,
            "key": int(row.key),
            "longitud_m": float(row.longitud_m),
            "calle": str(row.calle),
        })

    return {
        "G": G,
        "df_meta": df_meta,
        "vel_matriz": vel_matriz,
        "modelo": modelo,
        "est": est,
        "adyacencia": adyacencia,
        "longitud_vec": longitud_vec,
        "vel_libre_vec": vel_libre_vec,
        "calles_lista": calles_lista,
        "total_pasos": total_pasos,
    }


def preparar_prediccion_corte(
    sistema: dict,
    t_corte: int,
    pasos_futuros: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Aplica aislamiento temporal estricto (< t_corte) y ejecuta la inferencia autorregresiva
    por lotes para el horizonte futuro [t_corte, t_corte + 5m, ..., t_corte + (pasos_futuros-1)*5m].
    """
    if t_corte < 3 or t_corte >= sistema["total_pasos"]:
        raise ValueError(f"t_corte={t_corte} fuera de rango válido [3, {sistema['total_pasos'] - 1}].")

    
    historia_observada = sistema["vel_matriz"][:t_corte]

    vel_media_h, vel_std_h = predecir_horizonte_lotes(
        modelo=sistema["modelo"],
        est=sistema["est"],
        vel_historica_hasta_corte=historia_observada,
        t_corte=t_corte,
        pasos_futuros=pasos_futuros,
    )
    return vel_media_h, vel_std_h


def dijkstra_dinamico_estocastico(
    adyacencia: dict,
    longitud_vec: np.ndarray,
    vel_media_h: np.ndarray,
    vel_std_h: np.ndarray,
    origen: int,
    destino: int,
    lambda_riesgo: float = 0.0,
) -> dict:
    """
    Algoritmo de Dijkstra Dependiente del Tiempo y Estocástico.
    - Mantiene un reloj simulado independiente (tiempo_acumulado_min) por cada rama explorada.
    - Evalúa w(e_k, t_llegada) = t_viaje_min(e_k, h) + lambda_riesgo * sigma_t(e_k, h),
      donde h = min(int(tiempo_acumulado_min // 5), pasos_futuros - 1).
    """
    pasos_futuros = vel_media_h.shape[0]

    
    cola = [(0.0, 0.0, 0.0, origen)]
    mejor_costo = {origen: 0.0}
    mejor_tiempo = {origen: 0.0}
    predecesores = {}  

    nodos_expandidos = 0

    while cola:
        costo_actual, tiempo_actual_min, incert_actual_min, u = heapq.heappop(cola)

        if costo_actual > mejor_costo.get(u, float("inf")):
            continue

        nodos_expandidos += 1

        if u == destino:
            break

        
        h_idx = min(int(tiempo_actual_min // 5.0), pasos_futuros - 1)

        for arista in adyacencia.get(u, []):
            v = arista["destino"]
            eid = arista["edge_id"]
            dist_km = float(longitud_vec[eid]) / 1000.0

            v_hat = max(float(vel_media_h[h_idx, eid]), 5.0)
            sigma_v = float(vel_std_h[h_idx, eid])

            
            t_tramo_min = (dist_km / v_hat) * 60.0

            
            sigma_t_min = t_tramo_min * (sigma_v / v_hat)

            
            peso_dinamico = t_tramo_min + (lambda_riesgo * sigma_t_min)

            nuevo_costo = costo_actual + peso_dinamico
            nuevo_tiempo = tiempo_actual_min + t_tramo_min
            nueva_incert = incert_actual_min + sigma_t_min

            if nuevo_costo < mejor_costo.get(v, float("inf")):
                mejor_costo[v] = nuevo_costo
                mejor_tiempo[v] = nuevo_tiempo
                predecesores[v] = (u, eid, h_idx, t_tramo_min, sigma_t_min)
                heapq.heappush(cola, (nuevo_costo, nuevo_tiempo, nueva_incert, v))

    if destino not in mejor_costo:
        return {
            "encontrada": False,
            "ruta_nodos": [],
            "ruta_aristas": [],
            "tiempo_estimado_min": float("inf"),
            "costo_objetivo": float("inf"),
            "incertidumbre_total_min": 0.0,
            "nodos_expandidos": nodos_expandidos,
            "detalle_tramos": [],
        }

    
    ruta_nodos = [destino]
    ruta_aristas = []
    detalle_tramos = []
    incert_total = 0.0

    actual = destino
    while actual != origen:
        u_prev, eid, h_usado, t_tramo, sigma_t = predecesores[actual]
        ruta_nodos.append(u_prev)
        ruta_aristas.append(eid)
        incert_total += sigma_t
        detalle_tramos.append({
            "u": u_prev,
            "v": actual,
            "edge_id": eid,
            "bloque_horizonte_min": h_usado * 5,
            "t_tramo_min": round(t_tramo, 4),
            "sigma_t_min": round(sigma_t, 4),
        })
        actual = u_prev

    ruta_nodos.reverse()
    ruta_aristas.reverse()
    detalle_tramos.reverse()

    return {
        "encontrada": True,
        "ruta_nodos": ruta_nodos,
        "ruta_aristas": ruta_aristas,
        "tiempo_estimado_min": float(mejor_tiempo[destino]),
        "costo_objetivo": float(mejor_costo[destino]),
        "incertidumbre_total_min": float(incert_total),
        "nodos_expandidos": nodos_expandidos,
        "detalle_tramos": detalle_tramos,
    }


def evaluar_ruta_en_realidad(
    ruta_aristas: list[int],
    longitud_vec: np.ndarray,
    vel_matriz: np.ndarray,
    t_corte: int,
) -> float:
    """
    Auditoría post-hoc (solo para validación experimental): calcula cuánto habría tardado
    realmente una ruta siguiendo las velocidades verdaderas ocultas en vel_matriz[t_corte:].
    """
    tiempo_real_acumulado = 0.0
    max_t = vel_matriz.shape[0] - 1

    for eid in ruta_aristas:
        paso_offset = int(tiempo_real_acumulado // 5.0)
        t_real = min(t_corte + paso_offset, max_t)
        v_real = max(float(vel_matriz[t_real, eid]), 5.0)
        dist_km = float(longitud_vec[eid]) / 1000.0
        tiempo_real_acumulado += (dist_km / v_real) * 60.0

    return tiempo_real_acumulado


def seleccionar_par_nodos_extremos(G) -> tuple[int, int]:
    """Selecciona dos nodos conectados en extremos opuestos del mapa (Suroeste -> Noreste)."""
    nodos_coords = [(int(n), float(d["x"]), float(d["y"])) for n, d in G.nodes(data=True)]
    
    nodos_ordenados = sorted(nodos_coords, key=lambda item: item[1] + item[2])
    origen = nodos_ordenados[5][0]
    destino = nodos_ordenados[-6][0]
    return origen, destino


def ejecutar_benchmark_terminal():
    print("=== PASO 3: DIJKSTRA DEPENDIENTE DEL TIEMPO Y ESTOCÁSTICO (CON IA) ===")
    t0 = time.time()

    print("1. Cargando artefactos del sistema (grafo, datos .parquet y Random Forest)...")
    sistema = cargar_sistema_enrutamiento()
    G = sistema["G"]
    print(f"   -> Carga completada en {time.time() - t0:.2f}s ({len(G.nodes)} nodos, {len(G.edges)} aristas).")

    
    pasos_por_dia = 288
    t_corte = (24 * pasos_por_dia) + (17 * 12) + 3  # Paso 7119
    etiqueta_corte = formatear_tiempo_simulacion(t_corte)

    origen, destino = seleccionar_par_nodos_extremos(G)
    print(f"2. Configurando escenario de prueba:")
    print(f"   -> Instante de corte (Presente): {etiqueta_corte} (t_idx={t_corte})")
    print(f"   -> Datos visibles para el modelo: t = 0 .. {t_corte - 1} (Futuro t >= {t_corte} OCULTO)")
    print(f"   -> Trayecto evaluado: Nodo {origen} -> Nodo {destino}")

    
    t_inf = time.time()
    vel_media_h, vel_std_h = preparar_prediccion_corte(sistema, t_corte=t_corte, pasos_futuros=12)
    print(f"3. Horizonte futuro (60 min) predicho en {(time.time() - t_inf) * 1000:.1f} ms.")

    
    vel_estatica = np.repeat(sistema["vel_matriz"][t_corte - 1 : t_corte], repeats=12, axis=0)
    std_cero = np.zeros_like(vel_estatica)
    res_estatico = dijkstra_dinamico_estocastico(
        adyacencia=sistema["adyacencia"],
        longitud_vec=sistema["longitud_vec"],
        vel_media_h=vel_estatica,
        vel_std_h=std_cero,
        origen=origen,
        destino=destino,
        lambda_riesgo=0.0,
    )

    
    t_dijk = time.time()
    res_ia_det = dijkstra_dinamico_estocastico(
        adyacencia=sistema["adyacencia"],
        longitud_vec=sistema["longitud_vec"],
        vel_media_h=vel_media_h,
        vel_std_h=vel_std_h,
        origen=origen,
        destino=destino,
        lambda_riesgo=0.0,
    )
    ms_dijkstra = (time.time() - t_dijk) * 1000.0

    
    res_ia_estoc = dijkstra_dinamico_estocastico(
        adyacencia=sistema["adyacencia"],
        longitud_vec=sistema["longitud_vec"],
        vel_media_h=vel_media_h,
        vel_std_h=vel_std_h,
        origen=origen,
        destino=destino,
        lambda_riesgo=2.0,
    )

    
    real_estatico = evaluar_ruta_en_realidad(
        res_estatico["ruta_aristas"], sistema["longitud_vec"], sistema["vel_matriz"], t_corte
    )
    real_ia_det = evaluar_ruta_en_realidad(
        res_ia_det["ruta_aristas"], sistema["longitud_vec"], sistema["vel_matriz"], t_corte
    )
    real_ia_estoc = evaluar_ruta_en_realidad(
        res_ia_estoc["ruta_aristas"], sistema["longitud_vec"], sistema["vel_matriz"], t_corte
    )

    print("\n4. RESULTADOS COMPARATIVOS DE ENRUTAMIENTO:")
    print("-" * 82)
    print(f"{'Estrategia':<36} | {'Tramos':<6} | {'T. Predicho':<12} | {'Incertid.':<10} | {'T. Real Oculto':<14}")
    print("-" * 82)
    print(
        f"{'A. Dijkstra Estático (Foto t-1)':<36} | "
        f"{len(res_estatico['ruta_aristas']):<6} | "
        f"{res_estatico['tiempo_estimado_min']:>8.2f} min | "
        f"{'0.00 min':<10} | "
        f"{real_estatico:>10.2f} min"
    )
    print(
        f"{'B. Dijkstra Dinámico IA (lambda=0.0)':<36} | "
        f"{len(res_ia_det['ruta_aristas']):<6} | "
        f"{res_ia_det['tiempo_estimado_min']:>8.2f} min | "
        f"{res_ia_det['incertidumbre_total_min']:>6.2f} min | "
        f"{real_ia_det:>10.2f} min"
    )
    print(
        f"{'C. Dijkstra Estocástico IA (lambda=2.0)':<36} | "
        f"{len(res_ia_estoc['ruta_aristas']):<6} | "
        f"{res_ia_estoc['tiempo_estimado_min']:>8.2f} min | "
        f"{res_ia_estoc['incertidumbre_total_min']:>6.2f} min | "
        f"{real_ia_estoc:>10.2f} min"
    )
    print("-" * 82)
    print(f"   -> Tiempo de cómputo de Dijkstra Dinámico: {ms_dijkstra:.2f} ms ({res_ia_det['nodos_expandidos']} nodos expandidos).")

    
    print("\n5. Traza del reloj dinámico (primeros 5 tramos de la Ruta IA):")
    calles = sistema["calles_lista"]
    for idx, tramo in enumerate(res_ia_det["detalle_tramos"][:5], start=1):
        nombre_calle = calles[tramo["edge_id"]]
        print(
            f"   Tramo {idx}: {nombre_calle[:28]:<28} | Bloque reloj: +{tramo['bloque_horizonte_min']:02d} min | "
            f"Duración: {tramo['t_tramo_min']:.3f} min (±{tramo['sigma_t_min']:.3f} min)"
        )

    print("\n=== PASO 3 COMPLETADO EXITOSAMENTE ===")


if __name__ == "__main__":
    ejecutar_benchmark_terminal()