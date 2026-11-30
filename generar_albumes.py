"""
Genera albumes de imagenes por sesion (misma persona + misma ropa) para un tag tipo IMAGE y los ordena
por continuidad de pose. Los albumes quedan PENDIENTE en image_album / image_album_member para revisarlos
en el frontend (/gallery/albums).

Uso:
    python generar_albumes.py <tag>                 # crea/actualiza albumes
    python generar_albumes.py <tag> --dry-run       # solo reporte, no escribe en la BD
    python generar_albumes.py <tag> --calibrar      # distribuciones para elegir umbrales
"""
import argparse
import sys
import time

from albumes import config
from albumes.agrupacion import (
    agrupar_sesiones, asignar_a_existentes, cohesion, elegir_portada, similitudes_miembros,
)
from albumes.entidades import CONFIRMADO, GrupoPropuesto, ResultadoImagen, Umbrales
from albumes.memoria import cargar_memoria, sincronizar
from albumes.orden import insertar_en_secuencia, ordenar_por_pose
from albumes.persistencia import (
    actualizar_album_existente, conectar_db, crear_album, obtener_albumes_existentes,
    obtener_album_sueltas, obtener_imagenes_candidatas, obtener_tag_imagen, sincronizar_album_sueltas,
)
from albumes.reporte import escribir_reporte, imprimir_resumen, mostrar_calibracion
from albumes.sueltas import planificar_sueltas


def _insertar_conservando_sin_senales(activos, memoria, nuevas):
    """
    Album CONFIRMADO: inserta las nuevas en la mejor posicion (R7.5). Los miembros sin senales en cache
    (p. ej. archivo borrado) conservan su lugar; las nuevas se ubican respecto de los que si tienen senales.
    """
    con_senales = [i for i in activos if i in memoria]
    resultado = insertar_en_secuencia(con_senales, nuevas, memoria)
    completa = list(activos)
    for pos, x in enumerate(resultado):
        if x not in nuevas:
            continue
        siguiente = next((y for y in resultado[pos + 1:] if y not in nuevas), None)
        completa.insert(completa.index(siguiente) if siguiente is not None else len(completa), x)
    return completa


def _sincronizar_sueltas(conexion, tag_id, nombre_tag, resultados, errores, dry_run, resumen):
    """
    Album de sueltas (titulo = nombre del tag): queda con todas las imagenes que no entraron a ningun album
    (suelta + sin_persona) y conserva las que fallaron en el analisis si ya estaban (FRS-4, FRS-5).
    Se ejecuta despues de escribir los albumes normales.
    """
    album = obtener_album_sueltas(conexion, tag_id)
    filas_sueltas = [r for r in resultados if r.accion in ("suelta", "sin_persona")]
    finales = {r.image_id for r in filas_sueltas}
    if album:
        finales |= {i for i in errores if i in set(album["activos_en_orden"])}
    actuales = album["activos_en_orden"] if album else []
    orden_final, entran, salen = planificar_sueltas(actuales, finales)

    album_id = album["id"] if album else None
    if not dry_run and (entran or salen or (album is None and orden_final)):
        try:
            album_id, entran, salen = sincronizar_album_sueltas(conexion, tag_id, nombre_tag, album, orden_final)
        except Exception as e:  # R9.5: no invalida los albumes ya escritos
            print(f"  ⚠ No se pudo actualizar el album de sueltas: {e}")
            return

    etiqueta = str(album_id) if album_id is not None else "sueltas"
    posicion = {image_id: i for i, image_id in enumerate(orden_final)}
    for fila in filas_sueltas:
        fila.accion = "en_sueltas"
        fila.album = etiqueta
        fila.orden = posicion.get(fila.image_id)
    resumen["en_sueltas"] = len(orden_final)
    resumen["entraron_sueltas"] = len(entran)
    resumen["salieron_sueltas"] = len(salen)


def _fila(image_id, memoria, accion, **extra):
    s = memoria.get(image_id)
    return ResultadoImagen(
        image_id=image_id,
        accion=accion,
        tiene_persona=bool(s and s.tiene_persona),
        tiene_cara=bool(s and s.tiene_cara),
        tiene_pose=bool(s and s.tiene_pose),
        **extra,
    )


def generar_albumes(tag_name, umbrales=None, min_album=config.MIN_ALBUM, dry_run=False, calibrar=False,
                    anonimizar=False, incluir_rechazadas=False):
    """Flujo completo (business-logic-model.md). Devuelve el resumen, o None si el tag no existe."""
    inicio = time.time()
    umbrales = umbrales or Umbrales()
    conexion = conectar_db()
    try:
        tag = obtener_tag_imagen(conexion, tag_name)
        if tag is None:
            print("El tag no existe o no es de tipo IMAGE.")
            return None
        tag_id, nombre_tag = tag
        etiqueta = f"#{tag_id}" if anonimizar else tag_name

        candidatas = obtener_imagenes_candidatas(conexion, tag_id, incluir_rechazadas)
        albumes, imagenes_miembros = obtener_albumes_existentes(conexion, tag_id)
        print(f"Tag {etiqueta}: {len(candidatas)} imagen(es) candidatas, {len(albumes)} album(es) existentes")
        if not candidatas and not calibrar:
            print("Nada que procesar.")
            return {"candidatas": 0}

        from albumes.senales import ExtractorSenales  # importa torch/modelos solo si hay trabajo

        memoria = cargar_memoria()
        imagenes = candidatas + imagenes_miembros
        errores = sincronizar(memoria, imagenes, ExtractorSenales())
        if imagenes and len(errores) == len(imagenes):
            print("Ninguna imagen se pudo analizar; revisa los motivos de arriba (BASE_PATH, formatos, dependencias).")
            return {"errores": len(errores)}

        if calibrar:
            mostrar_calibracion([c["id"] for c in candidatas] + [m["id"] for m in imagenes_miembros],
                                memoria, umbrales)
            return {"calibracion": True}

        resultados = []
        ids_ok = [c["id"] for c in candidatas if c["id"] in memoria]
        for c in candidatas:
            if c["id"] not in memoria:
                resultados.append(_fila(c["id"], memoria, "error_lectura",
                                        motivo=errores.get(c["id"], "sin senales")))
        sin_persona = [i for i in ids_ok if not memoria[i].tiene_persona]
        con_persona = [i for i in ids_ok if memoria[i].tiene_persona]
        resultados += [_fila(i, memoria, "sin_persona", motivo="no se detecto persona") for i in sin_persona]

        # R6: imagenes nuevas sobre albumes existentes, luego R5: sesiones nuevas con el resto
        asignaciones, restantes, vetadas = asignar_a_existentes(con_persona, albumes, memoria, umbrales)
        grupos, sueltas, n_vetos = agrupar_sesiones(restantes, memoria, umbrales, min_album)

        resumen = {
            "etiqueta_tag": etiqueta, "dry_run": dry_run, "candidatas": len(candidatas), "errores": len(errores),
            "con_persona": len(con_persona), "con_cara": sum(memoria[i].tiene_cara for i in con_persona),
            "con_pose": sum(memoria[i].tiene_pose for i in con_persona), "sin_persona": len(sin_persona),
            "albumes_nuevos": 0, "imagenes_en_nuevos": 0, "agregadas_pendientes": 0,
            "agregadas_confirmados": 0, "sueltas": len(sueltas), "vetos": n_vetos, "omitidas": 0,
            "en_sueltas": 0, "entraron_sueltas": 0, "salieron_sueltas": 0,
        }

        for image_id, motivo in sueltas.items():
            if image_id in vetadas:
                motivo = "vetada por cara"
            resultados.append(_fila(image_id, memoria, "suelta", motivo=motivo))

        # Albumes existentes que reciben imagenes nuevas
        por_id = {a.album_id: a for a in albumes}
        for album_id, nuevas_con_puntaje in asignaciones.items():
            album = por_id[album_id]
            nuevas = {i: p for i, p in nuevas_con_puntaje}
            activos = album.ids_activos
            if album.estado == CONFIRMADO:
                secuencia = _insertar_conservando_sin_senales(activos, memoria, list(nuevas))   # R7.5
                accion = "agregado_confirmado"
            else:
                con_senales = [i for i in activos if i in memoria] + list(nuevas)
                secuencia = ordenar_por_pose(con_senales, memoria) + [i for i in activos if i not in memoria]  # R7.4
                accion = "agregado_pendiente"

            insertadas, omitidas = list(nuevas), []
            if not dry_run:
                try:
                    insertadas, omitidas = actualizar_album_existente(conexion, album_id, secuencia, nuevas)
                except Exception as e:  # R9.5: se reporta y se sigue con los demas albumes
                    print(f"  ⚠ No se pudo actualizar el album {album_id}: {e}")
                    insertadas, omitidas = [], list(nuevas)
            secuencia = [i for i in secuencia if i not in omitidas]
            for image_id in insertadas:
                resultados.append(_fila(image_id, memoria, accion, album=str(album_id),
                                        orden=secuencia.index(image_id), similitud_album=nuevas[image_id]))
            for image_id in omitidas:
                resultados.append(_fila(image_id, memoria, "omitida_ya_en_album", album=str(album_id)))
            clave = "agregadas_confirmados" if album.estado == CONFIRMADO else "agregadas_pendientes"
            resumen[clave] += len(insertadas)
            resumen["omitidas"] += len(omitidas)

        # Albumes nuevos
        for numero, ids_grupo in enumerate(grupos, start=1):
            grupo = GrupoPropuesto(
                image_ids=ordenar_por_pose(ids_grupo, memoria),
                portada_id=elegir_portada(ids_grupo, memoria),
                cohesion=cohesion(ids_grupo, memoria),
                similitudes=similitudes_miembros(ids_grupo, memoria),
            )
            etiqueta_album, omitidas = f"nuevo-{numero}", []
            if not dry_run:
                try:
                    album_id, omitidas = crear_album(conexion, tag_id, grupo, min_album)
                except Exception as e:
                    print(f"  ⚠ No se pudo crear el album {etiqueta_album}: {e}")
                    album_id, omitidas = None, []
                    for image_id in grupo.image_ids:
                        resultados.append(_fila(image_id, memoria, "suelta", motivo="error al guardar album"))
                    continue
                if album_id is None:
                    for image_id in grupo.image_ids:
                        accion = "omitida_ya_en_album" if image_id in omitidas else "suelta"
                        motivo = "" if image_id in omitidas else "album quedo muy pequeno"
                        resultados.append(_fila(image_id, memoria, accion, motivo=motivo))
                    resumen["omitidas"] += len(omitidas)
                    continue
                etiqueta_album = str(album_id)
            miembros = [i for i in grupo.image_ids if i not in omitidas]
            for orden, image_id in enumerate(miembros):
                resultados.append(_fila(image_id, memoria, "nuevo_album", album=etiqueta_album, orden=orden,
                                        similitud_album=grupo.similitudes.get(image_id)))
            for image_id in omitidas:
                resultados.append(_fila(image_id, memoria, "omitida_ya_en_album"))
            resumen["albumes_nuevos"] += 1
            resumen["imagenes_en_nuevos"] += len(miembros)
            resumen["omitidas"] += len(omitidas)

        _sincronizar_sueltas(conexion, tag_id, nombre_tag, resultados, errores, dry_run, resumen)

        resumen["reporte"] = escribir_reporte(resultados, tag_id)
        resumen["segundos"] = time.time() - inicio
        imprimir_resumen(resumen)
        return resumen
    finally:
        conexion.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Agrupa en albumes las imagenes de un tag tipo IMAGE (misma persona + misma ropa) "
                    "y las ordena por continuidad de pose.")
    parser.add_argument("tag", help="nombre del tag tipo IMAGE")
    parser.add_argument("--umbral-ropa", type=float, default=config.UMBRAL_ROPA,
                        help=f"similitud de ropa para unir fotos sin cara que coincida (default {config.UMBRAL_ROPA})")
    parser.add_argument("--umbral-ropa-cara", type=float, default=config.UMBRAL_ROPA_CON_CARA,
                        help=f"similitud de ropa cuando las caras coinciden (default {config.UMBRAL_ROPA_CON_CARA})")
    parser.add_argument("--umbral-cara-misma", type=float, default=config.UMBRAL_CARA_MISMA,
                        help=f"similitud facial para considerar misma persona (default {config.UMBRAL_CARA_MISMA})")
    parser.add_argument("--umbral-cara-distinta", type=float, default=config.UMBRAL_CARA_DISTINTA,
                        help=f"por debajo, personas distintas: nunca se unen (default {config.UMBRAL_CARA_DISTINTA})")
    parser.add_argument("--min-album", type=int, default=config.MIN_ALBUM,
                        help=f"imagenes minimas por album (default {config.MIN_ALBUM})")
    parser.add_argument("--dry-run", action="store_true", help="no escribe en la BD, solo genera el reporte")
    parser.add_argument("--calibrar", action="store_true",
                        help="muestra distribuciones de similitud de ropa y caras para elegir umbrales; no agrupa")
    parser.add_argument("--anonimizar", action="store_true", help="muestra el tag como #id en pantalla")
    parser.add_argument("--incluir-rechazadas", action="store_true",
                        help="vuelve a considerar imagenes de albumes rechazados")
    args = parser.parse_args(argv)

    if args.umbral_cara_distinta > args.umbral_cara_misma:
        parser.error("--umbral-cara-distinta no puede ser mayor que --umbral-cara-misma")
    if args.min_album < 2:
        parser.error("--min-album debe ser al menos 2")

    umbrales = Umbrales(
        cara_misma=args.umbral_cara_misma,
        cara_distinta=args.umbral_cara_distinta,
        ropa=args.umbral_ropa,
        ropa_con_cara=args.umbral_ropa_cara,
    )
    try:
        resumen = generar_albumes(
            args.tag, umbrales=umbrales, min_album=args.min_album, dry_run=args.dry_run,
            calibrar=args.calibrar, anonimizar=args.anonimizar, incluir_rechazadas=args.incluir_rechazadas,
        )
    except KeyboardInterrupt:
        sys.exit(130)
    if resumen is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
