import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def construir_estructuras_vecindad(df_meta: pd.DataFrame) -> dict:
    """Precalcula matrices indexadas en NumPy para promediar vecinos en O(1) vectorizado."""
    df_meta = df_meta.sort_values("edge_id").reset_index(drop=True)
    num_aristas = len(df_meta)

    vecinos_ent = [json.loads(x) for x in df_meta["vecinos_entrantes"]]
    vecinos_sal = [json.loads(x) for x in df_meta["vecinos_salientes"]]

    max_ent = max((len(x) for x in vecinos_ent), default=1)
    max_sal = max((len(x) for x in vecinos_sal), default=1)

    idx_ent = np.full((num_aristas, max_ent), num_aristas, dtype=np.int32)
    mask_ent = np.zeros((num_aristas, max_ent), dtype=np.float32)
    idx_sal = np.full((num_aristas, max_sal), num_aristas, dtype=np.int32)
    mask_sal = np.zeros((num_aristas, max_sal), dtype=np.float32)

    for eid in range(num_aristas):
        for j, nid in enumerate(vecinos_ent[eid]):
            idx_ent[eid, j] = nid
            mask_ent[eid, j] = 1.0
        for j, nid in enumerate(vecinos_sal[eid]):
            idx_sal[eid, j] = nid
            mask_sal[eid, j] = 1.0

    denom_ent = np.maximum(mask_ent.sum(axis=1), 1.0).astype(np.float32)
    denom_sal = np.maximum(mask_sal.sum(axis=1), 1.0).astype(np.float32)

    
    tiene_ent = (mask_ent.sum(axis=1) > 0).astype(np.float32)
    tiene_sal = (mask_sal.sum(axis=1) > 0).astype(np.float32)

    return {
        "num_aristas": num_aristas,
        "edge_id": df_meta["edge_id"].to_numpy(dtype=np.float32),
        "es_arteria": df_meta["es_arteria"].to_numpy(dtype=np.float32),
        "longitud_m": df_meta["longitud_m"].to_numpy(dtype=np.float32),
        "vel_libre_kmh": df_meta["vel_libre_kmh"].to_numpy(dtype=np.float32),
        "grado_entrada": df_meta["grado_entrada"].to_numpy(dtype=np.float32),
        "grado_salida": df_meta["grado_salida"].to_numpy(dtype=np.float32),
        "idx_ent": idx_ent,
        "mask_ent": mask_ent,
        "denom_ent": denom_ent,
        "tiene_ent": tiene_ent,
        "idx_sal": idx_sal,
        "mask_sal": mask_sal,
        "denom_sal": denom_sal,
        "tiene_sal": tiene_sal,
    }


def calcular_velocidad_vecinos_paso(vel_paso: np.ndarray, est: dict) -> tuple[np.ndarray, np.ndarray]:
    """Calcula la velocidad media de vecinos entrantes y salientes para un instante t dado."""
    vel_pad = np.append(vel_paso, np.float32(0.0))

    prom_ent = (vel_pad[est["idx_ent"]] * est["mask_ent"]).sum(axis=1) / est["denom_ent"]
    prom_sal = (vel_pad[est["idx_sal"]] * est["mask_sal"]).sum(axis=1) / est["denom_sal"]

    prom_ent = est["tiene_ent"] * prom_ent + (np.float32(1.0) - est["tiene_ent"]) * vel_paso
    prom_sal = est["tiene_sal"] * prom_sal + (np.float32(1.0) - est["tiene_sal"]) * vel_paso
    return prom_ent, prom_sal


def construir_dataset_supervisado(vel_matriz: np.ndarray, est: dict, t_inicio: int, t_fin: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Construye matriz X (float32) y vector y (float32) para el rango temporal [t_inicio, t_fin).
    Requiere t_inicio >= 3 para disponer de lags t-5, t-10 y t-15 min.
    """
    num_pasos = t_fin - t_inicio
    E = est["num_aristas"]
    total_filas = num_pasos * E
    num_features = 15

    X = np.empty((total_filas, num_features), dtype=np.float32)
    y = np.empty(total_filas, dtype=np.float32)

    pasos_por_dia = 288
    dos_pi = np.float32(2.0 * np.pi)

    for idx_rel, t in enumerate(range(t_inicio, t_fin)):
        inicio_fila = idx_rel * E
        fin_fila = inicio_fila + E

        dia_semana = np.float32((t // pasos_por_dia) % 7)
        minuto_dia = np.float32((t % pasos_por_dia) * 5)

        sin_min = np.sin(dos_pi * minuto_dia / np.float32(1440.0))
        cos_min = np.cos(dos_pi * minuto_dia / np.float32(1440.0))
        sin_dia = np.sin(dos_pi * dia_semana / np.float32(7.0))
        cos_dia = np.cos(dos_pi * dia_semana / np.float32(7.0))

        v_lag5 = vel_matriz[t - 1]
        v_lag10 = vel_matriz[t - 2]
        v_lag15 = vel_matriz[t - 3]
        v_ent_lag5, v_sal_lag5 = calcular_velocidad_vecinos_paso(v_lag5, est)

        X[inicio_fila:fin_fila, 0] = est["edge_id"]
        X[inicio_fila:fin_fila, 1] = est["es_arteria"]
        X[inicio_fila:fin_fila, 2] = est["longitud_m"]
        X[inicio_fila:fin_fila, 3] = est["vel_libre_kmh"]
        X[inicio_fila:fin_fila, 4] = est["grado_entrada"]
        X[inicio_fila:fin_fila, 5] = est["grado_salida"]
        X[inicio_fila:fin_fila, 6] = sin_min
        X[inicio_fila:fin_fila, 7] = cos_min
        X[inicio_fila:fin_fila, 8] = sin_dia
        X[inicio_fila:fin_fila, 9] = cos_dia
        X[inicio_fila:fin_fila, 10] = v_lag5
        X[inicio_fila:fin_fila, 11] = v_lag10
        X[inicio_fila:fin_fila, 12] = v_lag15
        X[inicio_fila:fin_fila, 13] = v_ent_lag5
        X[inicio_fila:fin_fila, 14] = v_sal_lag5

        y[inicio_fila:fin_fila] = vel_matriz[t]

    return X, y


def predecir_horizonte_lotes(
    modelo: RandomForestRegressor,
    est: dict,
    vel_historica_hasta_corte: np.ndarray,
    t_corte: int,
    pasos_futuros: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inferencia autorregresiva por lotes para [t_corte, t_corte + 5m, ..., t_corte + (pasos_futuros-1)*5m].
    - vel_historica_hasta_corte: matriz con forma (t_corte, E) que contiene SOLO datos pasados (< t_corte).
    - Retorna (vel_media, vel_std), ambas matrices de forma (pasos_futuros, E) en float32.
    """
    if vel_historica_hasta_corte.shape[0] < 3:
        raise ValueError("Se requieren al menos 3 pasos previos (15 min) antes de t_corte.")

    E = est["num_aristas"]
    pasos_por_dia = 288
    dos_pi = np.float32(2.0 * np.pi)

    
    v_t_menos_3 = vel_historica_hasta_corte[-3].astype(np.float32).copy()
    v_t_menos_2 = vel_historica_hasta_corte[-2].astype(np.float32).copy()
    v_t_menos_1 = vel_historica_hasta_corte[-1].astype(np.float32).copy()

    vel_media_horizonte = np.zeros((pasos_futuros, E), dtype=np.float32)
    vel_std_horizonte = np.zeros((pasos_futuros, E), dtype=np.float32)

    X_lote = np.empty((E, 15), dtype=np.float32)
    X_lote[:, 0] = est["edge_id"]
    X_lote[:, 1] = est["es_arteria"]
    X_lote[:, 2] = est["longitud_m"]
    X_lote[:, 3] = est["vel_libre_kmh"]
    X_lote[:, 4] = est["grado_entrada"]
    X_lote[:, 5] = est["grado_salida"]

    n_arboles = len(modelo.estimators_)
    predicciones_arboles = np.empty((n_arboles, E), dtype=np.float32)

    for h in range(pasos_futuros):
        t_obj = t_corte + h
        dia_semana = np.float32((t_obj // pasos_por_dia) % 7)
        minuto_dia = np.float32((t_obj % pasos_por_dia) * 5)

        X_lote[:, 6] = np.sin(dos_pi * minuto_dia / np.float32(1440.0))
        X_lote[:, 7] = np.cos(dos_pi * minuto_dia / np.float32(1440.0))
        X_lote[:, 8] = np.sin(dos_pi * dia_semana / np.float32(7.0))
        X_lote[:, 9] = np.cos(dos_pi * dia_semana / np.float32(7.0))
        X_lote[:, 10] = v_t_menos_1
        X_lote[:, 11] = v_t_menos_2
        X_lote[:, 12] = v_t_menos_3

        v_ent, v_sal = calcular_velocidad_vecinos_paso(v_t_menos_1, est)
        X_lote[:, 13] = v_ent
        X_lote[:, 14] = v_sal

        
        for idx_arbol, arbol in enumerate(modelo.estimators_):
            predicciones_arboles[idx_arbol] = arbol.predict(X_lote)

        media_paso = np.mean(predicciones_arboles, axis=0, dtype=np.float32)
        std_paso = np.std(predicciones_arboles, axis=0, dtype=np.float32)

        
        media_paso = np.clip(media_paso, np.float32(5.0), est["vel_libre_kmh"])

        vel_media_horizonte[h] = media_paso
        vel_std_horizonte[h] = std_paso

        
        v_t_menos_3 = v_t_menos_2
        v_t_menos_2 = v_t_menos_1
        v_t_menos_1 = media_paso

    return vel_media_horizonte, vel_std_horizonte


def entrenar_y_guardar_modelo():
    t0_total = time.time()
    print("=== PASO 2: INGENIERÍA ESPACIO-TEMPORAL Y RANDOM FOREST (200 ÁRBOLES) ===")

    ruta_meta = "data/metadatos_aristas.parquet"
    ruta_serie = "data/serie_trafico_28d.parquet"

    if not os.path.exists(ruta_meta) or not os.path.exists(ruta_serie):
        raise FileNotFoundError("No se encontraron los archivos .parquet. Ejecuta primero 'src/1_ingesta_datos.py'.")

    print("1. Cargando metadatos y serie temporal desde .parquet...")
    df_meta = pd.read_parquet(ruta_meta, engine="pyarrow")
    df_serie = pd.read_parquet(ruta_serie, engine="pyarrow")

    est = construir_estructuras_vecindad(df_meta)
    E = est["num_aristas"]
    total_pasos = len(df_serie) // E

    
    vel_matriz = df_serie["velocidad_kmh"].to_numpy(dtype=np.float32).reshape((total_pasos, E))
    del df_serie

    
    pasos_por_dia = 288
    t_split = 24 * pasos_por_dia  

    print(f"2. Particionamiento temporal estricto (Cero Data Leakage):")
    print(f"   -> Entrenamiento (Pasado): Días 1 a 24 (pasos 3..{t_split - 1})")
    print(f"   -> Validación/Simulación (Futuro): Días 25 a 28 (pasos {t_split}..{total_pasos - 1})")

    t_feat = time.time()
    X_train, y_train = construir_dataset_supervisado(vel_matriz, est, t_inicio=3, t_fin=t_split)
    X_test, y_test = construir_dataset_supervisado(vel_matriz, est, t_inicio=t_split, t_fin=total_pasos)
    ram_train_gb = (X_train.nbytes + y_train.nbytes) / (1024 ** 3)
    print(f"   -> Matrices construidas en {time.time() - t_feat:.2f}s | X_train: {X_train.shape} ({ram_train_gb:.2f} GB) | X_test: {X_test.shape}")

    print("3. Entrenando RandomForestRegressor (n_estimators=200, max_depth=18, n_jobs=-1)...")
    t_train = time.time()
    modelo = RandomForestRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=5,
        max_features=0.7,
        n_jobs=-1,
        random_state=42,
    )
    modelo.fit(X_train, y_train)
    print(f"   -> Entrenamiento completado en {time.time() - t_train:.2f} segundos.")

    
    del X_train, y_train

    print("4. Evaluando precisión en conjunto de prueba futuro (Días 25 a 28)...")
    y_pred = modelo.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"   -> MAE (Error Absoluto Medio): {mae:.3f} km/h")
    print(f"   -> RMSE (Raíz del Error Cuadrático Medio): {rmse:.3f} km/h")

    
    t_corte_demo = t_split + (17 * 12) + 6  # Día 25, 17:30
    t_inf = time.time()
    vel_media_h, vel_std_h = predecir_horizonte_lotes(
        modelo=modelo,
        est=est,
        vel_historica_hasta_corte=vel_matriz[:t_corte_demo],
        t_corte=t_corte_demo,
        pasos_futuros=10,
    )
    print(f"   -> Prueba de inferencia por lotes (10 pasos futuros x {E} aristas): {(time.time() - t_inf)*1000:.1f} ms")
    print(f"      Velocidad media predicha (+15 min): {vel_media_h[3].mean():.2f} km/h | Incertidumbre media (std): ±{vel_std_h[3].mean():.2f} km/h")

    ruta_modelo = "data/modelo_rf.joblib"
    print(f"5. Serializando modelo entrenado en '{ruta_modelo}'...")
    joblib.dump(modelo, ruta_modelo, compress=3)
    peso_modelo_mb = os.path.getsize(ruta_modelo) / (1024 ** 2)

    print(f"   -> Modelo guardado ({peso_modelo_mb:.2f} MB).")
    print(f"=== PASO 2 COMPLETADO EN {time.time() - t0_total:.2f} SEGUNDOS ===")


if __name__ == "__main__":
    entrenar_y_guardar_modelo()