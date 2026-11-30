"""
Acceso a MySQL para albumes (R1, R9). Las tablas image_album / image_album_member las crea el backend
(JPA, ddl-auto: update): este modulo no crea tablas.

Membresia activa = miembro no RECHAZADO dentro de un album no RECHAZADO.
Una transaccion por album; antes de escribir se re-verifica que cada imagen siga libre.
"""
import os

import mysql.connector

from albumes.entidades import AlbumExistente, MiembroExistente, PENDIENTE, RECHAZADO

_ACTIVA = (
    "SELECT 1 FROM image_album_member m JOIN image_album a ON a.id = m.album_id "
    "WHERE m.image_id = i.id AND m.estado <> 'RECHAZADO' AND a.estado <> 'RECHAZADO'"
)
_EN_RECHAZADO = (
    "SELECT 1 FROM image_album_member m JOIN image_album a ON a.id = m.album_id "
    "WHERE m.image_id = i.id AND a.estado = 'RECHAZADO'"
)


def conectar_db():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", 3306)),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_DATABASE"),
    )


def obtener_tag_imagen(conexion, nombre):
    """id del tag tipo IMAGE con ese nombre, o None (R1.1)."""
    cursor = conexion.cursor()
    try:
        cursor.execute("SELECT id FROM tag WHERE name = %s AND type = 'IMAGE' ORDER BY id LIMIT 1", (nombre,))
        fila = cursor.fetchone()
        return fila[0] if fila else None
    finally:
        cursor.close()


def obtener_imagenes_candidatas(conexion, tag_id, incluir_rechazadas=False):
    """[{"id", "image_path"}] con el tag y sin membresia activa (R1.2, R1.3)."""
    sql = (
        "SELECT i.id, i.image_path FROM image i "
        "JOIN image_tag it ON it.image_id = i.id "
        f"WHERE it.tag_id = %s AND NOT EXISTS ({_ACTIVA})"
    )
    if not incluir_rechazadas:
        sql += f" AND NOT EXISTS ({_EN_RECHAZADO})"
    sql += " ORDER BY i.id"
    cursor = conexion.cursor()
    try:
        cursor.execute(sql, (tag_id,))
        return [{"id": fila[0], "image_path": fila[1]} for fila in cursor.fetchall()]
    finally:
        cursor.close()


def obtener_albumes_existentes(conexion, tag_id):
    """
    Albumes no rechazados del tag con sus miembros (R1.4).
    Devuelve (albumes [AlbumExistente], imagenes_miembros [{"id", "image_path"}] de miembros activos).
    """
    cursor = conexion.cursor()
    try:
        cursor.execute(
            "SELECT id, estado FROM image_album WHERE tag_id = %s AND estado <> 'RECHAZADO' ORDER BY id",
            (tag_id,),
        )
        albumes = {fila[0]: AlbumExistente(album_id=fila[0], estado=fila[1]) for fila in cursor.fetchall()}
        if not albumes:
            return [], []
        marcadores = ", ".join(["%s"] * len(albumes))
        cursor.execute(
            "SELECT m.album_id, m.image_id, m.orden, m.estado, i.image_path "
            "FROM image_album_member m JOIN image i ON i.id = m.image_id "
            f"WHERE m.album_id IN ({marcadores}) ORDER BY m.album_id, m.orden",
            tuple(albumes),
        )
        imagenes = {}
        for album_id, image_id, orden, estado, image_path in cursor.fetchall():
            album = albumes[album_id]
            if estado == RECHAZADO:
                album.rechazados.add(image_id)
            else:
                album.miembros_activos.append(MiembroExistente(image_id=image_id, orden=orden, estado=estado))
                imagenes[image_id] = {"id": image_id, "image_path": image_path}
        for album in albumes.values():
            album.miembros_activos.sort(key=lambda m: (m.orden is None, m.orden if m.orden is not None else 0))
        return list(albumes.values()), list(imagenes.values())
    finally:
        cursor.close()


def _con_membresia_activa(cursor, image_ids):
    if not image_ids:
        return set()
    marcadores = ", ".join(["%s"] * len(image_ids))
    cursor.execute(
        "SELECT DISTINCT m.image_id FROM image_album_member m JOIN image_album a ON a.id = m.album_id "
        f"WHERE m.image_id IN ({marcadores}) AND m.estado <> 'RECHAZADO' AND a.estado <> 'RECHAZADO'",
        tuple(image_ids),
    )
    return {fila[0] for fila in cursor.fetchall()}


def crear_album(conexion, tag_id, grupo, min_album):
    """
    Crea un album PENDIENTE con sus miembros (R9.3). Devuelve (album_id o None, omitidas [image_id]).
    Si tras quitar las imagenes que ya entraron a otro album quedan < min_album, no se crea.
    """
    cursor = conexion.cursor()
    try:
        conexion.start_transaction()
        ocupadas = _con_membresia_activa(cursor, grupo.image_ids)
        ids = [i for i in grupo.image_ids if i not in ocupadas]
        omitidas = [i for i in grupo.image_ids if i in ocupadas]
        if len(ids) < min_album:
            conexion.rollback()
            return None, omitidas
        portada = grupo.portada_id if grupo.portada_id in ids else ids[0]
        cursor.execute(
            "INSERT INTO image_album (tag_id, titulo, portada_image_id, estado, cohesion, date_creation) "
            "VALUES (%s, NULL, %s, %s, %s, NOW())",
            (tag_id, portada, PENDIENTE, float(grupo.cohesion)),
        )
        album_id = cursor.lastrowid
        cursor.executemany(
            "INSERT INTO image_album_member (album_id, image_id, orden, similitud, estado, date_creation) "
            "VALUES (%s, %s, %s, %s, %s, NOW())",
            [(album_id, image_id, orden, float(grupo.similitudes.get(image_id, 0.0)), PENDIENTE)
             for orden, image_id in enumerate(ids)],
        )
        conexion.commit()
        return album_id, omitidas
    except Exception:
        conexion.rollback()
        raise
    finally:
        cursor.close()


def actualizar_album_existente(conexion, album_id, secuencia, nuevas):
    """
    Agrega miembros PENDIENTE a un album existente y reescribe el orden de todos sus miembros activos
    segun `secuencia` (R9.4). nuevas: {image_id: similitud}. Devuelve (insertadas, omitidas).
    """
    cursor = conexion.cursor()
    try:
        conexion.start_transaction()
        ocupadas = _con_membresia_activa(cursor, list(nuevas))
        omitidas = [i for i in nuevas if i in ocupadas]
        insertadas = [i for i in nuevas if i not in ocupadas]
        secuencia = [i for i in secuencia if i not in ocupadas]
        if insertadas:
            cursor.executemany(
                "INSERT INTO image_album_member (album_id, image_id, orden, similitud, estado, date_creation) "
                "VALUES (%s, %s, NULL, %s, %s, NOW())",
                [(album_id, i, float(nuevas[i]), PENDIENTE) for i in insertadas],
            )
        cursor.executemany(
            "UPDATE image_album_member SET orden = %s WHERE album_id = %s AND image_id = %s",
            [(orden, album_id, image_id) for orden, image_id in enumerate(secuencia)],
        )
        conexion.commit()
        return insertadas, omitidas
    except Exception:
        conexion.rollback()
        raise
    finally:
        cursor.close()
