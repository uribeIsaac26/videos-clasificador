"""
Reporte CSV por imagen, resumen en pantalla y modo --calibrar (R11, R12).
Nunca se escriben embeddings faciales; el nombre del archivo usa el id del tag.
"""
import csv
import os
from dataclasses import asdict, fields
from datetime import datetime

import numpy as np

from albumes import config
from albumes.agrupacion import vector_ropa
from albumes.entidades import ResultadoImagen


def escribir_reporte(resultados, tag_id, carpeta=config.CARPETA_SALIDAS) -> str:
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, f"albumes_tag{tag_id}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    columnas = [f.name for f in fields(ResultadoImagen)]
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        for r in sorted(resultados, key=lambda r: (r.album == "", r.album, r.orden if r.orden is not None else 0)):
            fila = asdict(r)
            if fila["similitud_album"] is not None:
                fila["similitud_album"] = round(fila["similitud_album"], 4)
            escritor.writerow(fila)
    return ruta


def imprimir_resumen(resumen: dict) -> None:
    print("\n" + "=" * 60)
    print(f"RESUMEN — tag {resumen['etiqueta_tag']}" + ("  [DRY-RUN: nada se escribio en la BD]" if resumen["dry_run"] else ""))
    print("=" * 60)
    filas = [
        ("Imagenes candidatas", resumen["candidatas"]),
        ("Errores de lectura", resumen["errores"]),
        ("Con persona / con cara / con pose", f"{resumen['con_persona']} / {resumen['con_cara']} / {resumen['con_pose']}"),
        ("Sin persona (sueltas)", resumen["sin_persona"]),
        ("Albumes nuevos", f"{resumen['albumes_nuevos']} ({resumen['imagenes_en_nuevos']} imagenes)"),
        ("Agregadas a albumes pendientes", resumen["agregadas_pendientes"]),
        ("Agregadas a albumes confirmados (pendientes de aceptar)", resumen["agregadas_confirmados"]),
        ("Sueltas (sin grupo)", resumen["sueltas"]),
        ("En album de sueltas (total / entraron / salieron)",
         f"{resumen.get('en_sueltas', 0)} / {resumen.get('entraron_sueltas', 0)} / {resumen.get('salieron_sueltas', 0)}"),
        ("Uniones bloqueadas por caras distintas", resumen["vetos"]),
        ("Omitidas (ya estaban en otro album)", resumen["omitidas"]),
        ("Tiempo", f"{resumen['segundos']:.0f} s"),
    ]
    for nombre, valor in filas:
        print(f"  {nombre:<58} {valor}")
    if resumen.get("reporte"):
        print(f"\n  Reporte: {resumen['reporte']}")


def _histograma(valores, minimo, maximo, cubetas=20, ancho=40):
    conteos, bordes = np.histogram(valores, bins=cubetas, range=(minimo, maximo))
    tope = max(int(conteos.max()), 1)
    for c, b in zip(conteos, bordes[:-1]):
        print(f"    {b:5.2f} | {'#' * int(round(c / tope * ancho)):<{ancho}} {c}")


def _percentiles(nombre, valores):
    p = np.percentile(valores, [5, 25, 50, 75, 95])
    print(f"  {nombre}: p5={p[0]:.3f}  p25={p[1]:.3f}  p50={p[2]:.3f}  p75={p[3]:.3f}  p95={p[4]:.3f}  (n={len(valores)})")


def mostrar_calibracion(ids, memoria, umbrales) -> None:
    """Distribuciones para elegir umbrales: ropa con el vecino mas cercano y similitud entre caras."""
    con_persona = [i for i in ids if i in memoria and memoria[i].tiene_persona]
    print("\n" + "=" * 60)
    print("CALIBRACION (no se escribe nada en la BD)")
    print("=" * 60)
    print(f"  Imagenes con persona: {len(con_persona)}")
    print(f"  Umbrales actuales: ropa={umbrales.ropa}  ropa_con_cara={umbrales.ropa_con_cara}  "
          f"cara_misma={umbrales.cara_misma}  cara_distinta={umbrales.cara_distinta}")

    if len(con_persona) >= 2:
        ropa = np.stack([vector_ropa(memoria[i]) for i in con_persona])
        mejores = []
        for inicio in range(0, len(ropa), config.BLOQUE_FILAS):
            fin = min(inicio + config.BLOQUE_FILAS, len(ropa))
            sims = ropa[inicio:fin] @ ropa.T
            sims[np.arange(fin - inicio), np.arange(inicio, fin)] = -np.inf
            mejores.extend(sims.max(axis=1).tolist())
        print("\n  Ropa: similitud con la imagen mas parecida")
        _percentiles("ropa", mejores)
        _histograma(mejores, 0.5, 1.0)
        print("  → Fotos de la misma sesion suelen quedar en la parte alta; UMBRAL_ROPA deberia caer por debajo de ese pico.")

    con_cara = [i for i in con_persona if memoria[i].tiene_cara]
    print(f"\n  Imagenes con cara: {len(con_cara)}")
    if len(con_cara) >= 2:
        if len(con_cara) > config.MAX_MUESTRA_CARAS:
            rng = np.random.default_rng(config.SEMILLA)
            con_cara = list(rng.choice(con_cara, size=config.MAX_MUESTRA_CARAS, replace=False))
            print(f"  (muestra aleatoria de {config.MAX_MUESTRA_CARAS} caras, semilla {config.SEMILLA})")
        caras = np.stack([np.asarray(memoria[i].cara, dtype=np.float32) for i in con_cara])
        sims = caras @ caras.T
        pares = sims[np.triu_indices(len(caras), k=1)]
        print("  Caras: similitud entre todos los pares")
        _percentiles("caras", pares)
        _histograma(pares, -0.2, 1.0, cubetas=24)
        print("  → Suele haber dos picos (personas distintas abajo, misma persona arriba): "
              "UMBRAL_CARA_DISTINTA va al final del pico bajo y UMBRAL_CARA_MISMA al inicio del alto.")
