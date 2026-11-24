import os
import json
import time
import numpy as np
import pandas as pd
import osmnx as ox


def generar_serie_espaciotemporal_28d():
    inicio_tiempo = time.time()
    print("=== PASO 1: INGESTA Y SIMULACIÓN ESPACIO-TEMPORAL (28 DÍAS / .PARQUET) ===")

    ruta_grafo = "data/red_vial_LA.graphml"
    os.makedirs("data", exist_ok=True)

    
    if os.path.exists(ruta_grafo):
        print(f"1. Cargando topología vial existente desde '{ruta_grafo}'...")
        G = ox.load_graphml(ruta_grafo)
    else:
        print("1. Descargando topología vial real de Los Ángeles (Downtown LA)...")
        centro_la = (34.0488, -118.2518)
        G = ox.graph_from_point(centro_la, dist=1500, network_type="drive")
        G = ox.add_edge_speeds(G)
        G = ox.add_edge_travel_times(G)

    num_nodos = len(G.nodes)
    num_aristas = len(G.edges)
    print(f"   -> Red cargada: {num_nodos} nodos y {num_aristas} aristas dirigidas.")

    
    print("2. Indexando sensores virtuales y construyendo matrices de adyacencia...")
    aristas_ordenadas = list(G.edges(keys=True, data=True))
    aristas_por_origen = {n: [] for n in G.nodes}
    aristas_por_destino = {n: [] for n in G.nodes}

    for edge_id, (u, v, k, data) in enumerate(aristas_ordenadas):
        data["edge_id"] = edge_id
        aristas_por_origen[u].append(edge_id)
        aristas_por_destino[v].append(edge_id)

    
    ox.save_graphml(G, filepath=ruta_grafo)

    metadatos = []
    vecinos_entrantes = []
    vecinos_salientes = []

    vel_libre_vec = np.zeros(num_aristas, dtype=np.float32)
    vulnerabilidad_vec = np.zeros(num_aristas, dtype=np.float32)

    rng = np.random.default_rng(seed=42)

    for edge_id, (u, v, k, data) in enumerate(aristas_ordenadas):
        longitud_m = float(data.get("length", 100.0))
        vel_libre = float(data.get("speed_kph", 40.0))
        tipo_via = str(data.get("highway", "unclassified"))
        calle = str(data.get("name", "Vía local"))

        entrantes = [eid for eid in aristas_por_destino[u] if eid != edge_id]
        salientes = [eid for eid in aristas_por_origen[v] if eid != edge_id]

        vecinos_entrantes.append(entrantes)
        vecinos_salientes.append(salientes)

        grado_entrada = len(entrantes)
        grado_salida = len(salientes)

        es_arteria = any(t in tipo_via for t in ["motorway", "trunk", "primary", "secondary"])
        factor_estructural = 1.38 if es_arteria else 0.72
        factor_cruce = 1.0 + 0.08 * min(grado_entrada + grado_salida, 6)
        ruido_sensor = float(rng.uniform(0.85, 1.25))

        vel_libre_vec[edge_id] = vel_libre
        vulnerabilidad_vec[edge_id] = factor_estructural * factor_cruce * ruido_sensor

        metadatos.append({
            "edge_id": np.int32(edge_id),
            "u": np.int64(u),
            "v": np.int64(v),
            "key": np.int32(k),
            "calle": calle,
            "tipo_via": tipo_via,
            "es_arteria": np.int8(es_arteria),
            "longitud_m": np.float32(round(longitud_m, 2)),
            "vel_libre_kmh": np.float32(round(vel_libre, 2)),
            "grado_entrada": np.int16(grado_entrada),
            "grado_salida": np.int16(grado_salida),
            "vecinos_entrantes": json.dumps(entrantes),
            "vecinos_salientes": json.dumps(salientes),
        })

    df_metadatos = pd.DataFrame(metadatos)
    ruta_meta_parquet = "data/metadatos_aristas.parquet"
    df_metadatos.to_parquet(ruta_meta_parquet, engine="pyarrow", index=False)

    
    max_ent = max((len(x) for x in vecinos_entrantes), default=1)
    max_sal = max((len(x) for x in vecinos_salientes), default=1)

    idx_ent = np.full((num_aristas, max_ent), num_aristas, dtype=np.int32)
    mask_ent = np.zeros((num_aristas, max_ent), dtype=np.float32)
    idx_sal = np.full((num_aristas, max_sal), num_aristas, dtype=np.int32)
    mask_sal = np.zeros((num_aristas, max_sal), dtype=np.float32)

    for eid in range(num_aristas):
        for j, nid in enumerate(vecinos_entrantes[eid]):
            idx_ent[eid, j] = nid
            mask_ent[eid, j] = 1.0
        for j, nid in enumerate(vecinos_salientes[eid]):
            idx_sal[eid, j] = nid
            mask_sal[eid, j] = 1.0

    denom_ent = np.maximum(mask_ent.sum(axis=1), 1.0)
    denom_sal = np.maximum(mask_sal.sum(axis=1), 1.0)

    
    dias = 28
    pasos_por_dia = 288
    total_pasos = dias * pasos_por_dia  # 8,064 pasos

    print(f"3. Simulando {dias} días ({total_pasos} pasos x {num_aristas} aristas = {total_pasos * num_aristas:,} registros)...")
    velocidades = np.zeros((total_pasos, num_aristas), dtype=np.float32)
    velocidades[0] = vel_libre_vec * rng.uniform(0.95, 1.0, size=num_aristas).astype(np.float32)

    
    pesos_dia_semana = np.array([1.00, 1.02, 1.04, 1.06, 1.12, 0.52, 0.42], dtype=np.float32)

    for t in range(1, total_pasos):
        dia_absoluto = t // pasos_por_dia
        dia_semana = dia_absoluto % 7
        minuto_dia = (t % pasos_por_dia) * 5
        hora_decimal = minuto_dia / 60.0

        es_fin_semana = dia_semana >= 5
        mult_dia = pesos_dia_semana[dia_semana]

        if not es_fin_semana:
            
            punta_manana = np.exp(-0.5 * ((hora_decimal - 8.25) / 1.35) ** 2)
            punta_tarde = np.exp(-0.5 * ((hora_decimal - 17.75) / 1.65) ** 2)
            valle_mediodia = 0.28 * np.exp(-0.5 * ((hora_decimal - 13.0) / 2.8) ** 2)
            intensidad_global = mult_dia * (0.68 * punta_manana + 0.88 * punta_tarde + valle_mediodia)
        else:
            
            tarde_recreativa = np.exp(-0.5 * ((hora_decimal - 14.5) / 3.2) ** 2)
            noche_sabado = 0.45 * np.exp(-0.5 * ((hora_decimal - 20.5) / 2.0) ** 2) if dia_semana == 5 else 0.0
            intensidad_global = mult_dia * (0.75 * tarde_recreativa + noche_sabado)

        
        vel_previa = velocidades[t - 1]
        ratio_cong = np.append(1.0 - (vel_previa / vel_libre_vec), np.float32(0.0))

        cong_adelante = (ratio_cong[idx_sal] * mask_sal).sum(axis=1) / denom_sal
        cong_atras = (ratio_cong[idx_ent] * mask_ent).sum(axis=1) / denom_ent
        efecto_propagacion = np.float32(0.28) * cong_adelante + np.float32(0.12) * cong_atras

        caida_total = np.clip(
            np.float32(intensidad_global) * vulnerabilidad_vec * np.float32(0.42) + efecto_propagacion,
            np.float32(0.0),
            np.float32(0.84)
        )
        ruido_paso = rng.normal(0.0, 0.022, size=num_aristas).astype(np.float32)
        vel_objetivo = vel_libre_vec * np.clip(np.float32(1.0) - caida_total + ruido_paso, np.float32(0.14), np.float32(1.0))

        
        vel_suavizada = np.float32(0.65) * vel_previa + np.float32(0.35) * vel_objetivo
        delta_max = vel_libre_vec * np.float32(0.16)
        vel_nueva = np.clip(vel_suavizada, vel_previa - delta_max, vel_previa + delta_max)

        velocidades[t] = np.clip(vel_nueva, np.float32(5.0), vel_libre_vec)

    
    print("4. Empaquetando registros en formato columna .parquet (pyarrow)...")
    t_col = np.repeat(np.arange(total_pasos, dtype=np.int32), num_aristas)
    dia_col = ((t_col // pasos_por_dia) % 7).astype(np.int8)
    minuto_col = ((t_col % pasos_por_dia) * 5).astype(np.int16)
    edge_col = np.tile(np.arange(num_aristas, dtype=np.int32), total_pasos)
    vel_col = velocidades.ravel()

    df_serie = pd.DataFrame({
        "t_idx": t_col,
        "dia_semana": dia_col,
        "minuto_dia": minuto_col,
        "edge_id": edge_col,
        "velocidad_kmh": vel_col,
    })

    ruta_parquet = "data/serie_trafico_28d.parquet"
    df_serie.to_parquet(ruta_parquet, engine="pyarrow", compression="snappy", index=False)

    peso_disco_mb = os.path.getsize(ruta_parquet) / (1024 ** 2)
    duracion = time.time() - inicio_tiempo
    print(f"   -> Metadatos guardados en '{ruta_meta_parquet}'.")
    print(f"   -> Dataset guardado en '{ruta_parquet}' ({len(df_serie):,} filas | Tamaño en disco: {peso_disco_mb:.2f} MB).")
    print(f"=== PASO 1 COMPLETADO EN {duracion:.2f} SEGUNDOS ===")


if __name__ == "__main__":
    generar_serie_espaciotemporal_28d()