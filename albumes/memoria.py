"""
Cache de senales por image.id en memoria_imagenes.pkl (R2.5, R10, R-1, R-2, R-5).
Escritura atomica (.tmp + os.replace) y checkpoint cada GUARDAR_CADA imagenes nuevas.
Los embeddings faciales solo viven en este archivo local (gitignored).
"""
import os
import pickle
import shutil
from collections import Counter

from tqdm import tqdm

from albumes import config
from albumes.entidades import SenalesImagen
from albumes.lectura import ErrorLectura, abrir_imagen, ruta_absoluta

FORMATO = "senales_imagenes"


def cargar_memoria(ruta=config.MEMORIA_FILE) -> dict:
    """{image_id: SenalesImagen}. Si el archivo es incompatible o esta corrupto, se respalda y se empieza vacio."""
    if not os.path.exists(ruta):
        return {}
    try:
        with open(ruta, "rb") as f:
            datos = pickle.load(f)
        if datos.get("formato") != FORMATO or datos.get("version") != config.VERSION_SENALES:
            raise ValueError("version distinta")
        return datos["senales"]
    except Exception as e:  # corrupto o de otra version: nunca se borra sin respaldo
        respaldo = ruta + ".bak"
        shutil.copy2(ruta, respaldo)
        print(f"  ⚠ {ruta} no se pudo usar ({e}); respaldado en {respaldo}, se recalcula")
        return {}


def guardar_memoria(memoria: dict, ruta=config.MEMORIA_FILE) -> None:
    tmp = ruta + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"formato": FORMATO, "version": config.VERSION_SENALES, "senales": memoria}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, ruta)


def _vigente(senales: SenalesImagen, image_path: str) -> bool:
    return senales.image_path == image_path and senales.version == config.VERSION_SENALES


def sincronizar(memoria: dict, imagenes: list, extractor, ruta=config.MEMORIA_FILE):
    """
    Calcula las senales de las imagenes que faltan (o cuyo image_path cambio).
    imagenes: [{"id": int, "image_path": str}]. Devuelve {image_id: motivo} de las que fallaron;
    esas no se guardan y se reintentan en la proxima corrida. KeyboardInterrupt guarda y se relanza.
    """
    pendientes = [img for img in imagenes
                  if img["id"] not in memoria or not _vigente(memoria[img["id"]], img["image_path"])]
    errores = {}
    if not pendientes:
        return errores

    print(f"Extrayendo senales de {len(pendientes)} imagen(es) nuevas ({len(imagenes) - len(pendientes)} en cache)...")
    extractor.cargar_modelos()
    nuevas = 0
    try:
        for img in tqdm(pendientes, unit="img"):
            try:
                imagen = abrir_imagen(ruta_absoluta(img["image_path"]))
                memoria[img["id"]] = extractor.extraer(imagen, img["id"], img["image_path"])
                imagen.close()
            except ErrorLectura as e:
                errores[img["id"]] = str(e)
                continue
            except Exception as e:  # fallo de inferencia: no detiene el lote (R-3)
                errores[img["id"]] = f"error de analisis ({type(e).__name__}: {str(e)[:120]})"
                continue
            nuevas += 1
            if nuevas % config.GUARDAR_CADA == 0:
                guardar_memoria(memoria, ruta)
    except KeyboardInterrupt:
        guardar_memoria(memoria, ruta)
        print(f"\nInterrumpido: {nuevas} imagen(es) nuevas guardadas en {ruta}; la proxima corrida continua.")
        raise
    guardar_memoria(memoria, ruta)
    imprimir_errores(errores, len(pendientes))
    return errores


def imprimir_errores(errores: dict, total: int) -> None:
    """Resumen de fallos por motivo; se reintentan en la proxima corrida."""
    if not errores:
        return
    print(f"  ⚠ {len(errores)} de {total} imagen(es) no se pudieron analizar (se reintentan en la proxima corrida):")
    for motivo, cantidad in Counter(errores.values()).most_common(5):
        print(f"     {cantidad:>5} × {motivo}")
