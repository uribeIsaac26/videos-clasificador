"""
Acceso a MySQL para albumes (R1, R9). Las tablas image_album / image_album_member las crea el backend
(JPA, ddl-auto: update): este modulo no crea tablas.

Membresia activa = miembro no RECHAZADO dentro de un album no RECHAZADO que no sea de sueltas.
Album de sueltas = album cuyo titulo es el nombre de su propio tag; sus imagenes se re-evaluan siempre.
Una transaccion por album; antes de escribir se re-verifica que cada imagen siga libre.
"""
import os

import mysql.connector

from albumes.entidades import AlbumExistente, CONFIRMADO, MiembroExistente, PENDIENTE, RECHAZADO

# Condicion sobre el alias `a` (image_album) que reconoce el album de sueltas de su tag
_ES_SUELTAS = "(a.titulo IS NOT NULL AND a.titulo = (SELECT t.name FROM tag t WHERE t.id = a.tag_id))"
_NO_SUELTAS = f"NOT {_ES_SUELTAS}"

_ACTIVA = (
    "SELECT 1 FROM image_album_member m JOIN image_album a ON a.id = m.album_id "
    f"WHERE m.image_id = i.id AND m.estado <> 'RECHAZADO' AND a.estado <> 'RECHAZADO' AND {_NO_SUELTAS}"
)
# Albumes rechazados que no son de sueltas: rechazar el de sueltas = "empezar de nuevo" (DS7)
_EN_RECHAZADO = (
    "SELECT 1 FROM image_album_member m JOIN image_album a ON a.id = m.album_id "
    f"WHERE m.image_id = i.id AND a.estado = 'RECHAZADO' AND {_NO_SUELTAS}"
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
    """(id, nombre exacto en la BD) del tag tipo IMAGE, o None (R1.1)."""
    cursor = conexion.cursor()
    try:
        cursor.execute("SELECT id, name FROM tag WHERE name = %s AND type = 'IMAGE' ORDER BY id LIMIT 1", (nombre,))
        fila = cursor.fetchone()
        return (fila[0], fila[1]) if fila else None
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
            "SELECT a.id, a.estado FROM image_album a "
            f"WHERE a.tag_id = %s AND a.estado <> 'RECHAZADO' AND {_NO_SUELTAS} ORDER BY a.id",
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


def _iniciar_transaccion(conexion):
    """
    Con autocommit apagado, los SELECT previos dejan abierta una transaccion implicita y
    start_transaction() falla con "Transaction already in progress": se cierra antes (solo eran lecturas).
    """
    if conexion.in_transaction:
        conexion.commit()
    conexion.start_transaction()


def _con_membresia_activa(cursor, image_ids):
    if not image_ids:
        return set()
    marcadores = ", ".join(["%s"] * len(image_ids))
    cursor.execute(
        "SELECT DISTINCT m.image_id FROM image_album_member m JOIN image_album a ON a.id = m.album_id "
        f"WHERE m.image_id IN ({marcadores}) AND m.estado <> 'RECHAZADO' AND a.estado <> 'RECHAZADO' "
        f"AND {_NO_SUELTAS}",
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
        _iniciar_transaccion(conexion)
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
        _iniciar_transaccion(conexion)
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


# ---------------------------------------------------------------------------
# Album de sueltas (FRS-1, FRS-5)
# ---------------------------------------------------------------------------
def obtener_album_sueltas(conexion, tag_id):
    """
    Album de sueltas no rechazado del tag, o None:
    {"id", "estado", "portada_id", "activos_en_orden": [image_id], "filas": {image_id: estado}}.
    Si hay mas de uno se usa el de menor id.
    """
    cursor = conexion.cursor()
    try:
        cursor.execute(
            "SELECT a.id, a.estado, a.portada_image_id FROM image_album a "
            f"WHERE a.tag_id = %s AND a.estado <> 'RECHAZADO' AND {_ES_SUELTAS} ORDER BY a.id",
            (tag_id,),
        )
        albumes = cursor.fetchall()
        if not albumes:
            return None
        if len(albumes) > 1:
            print(f"  ⚠ Hay {len(albumes)} albumes de sueltas para este tag; se usa el {albumes[0][0]}")
        album_id, estado, portada_id = albumes[0]
        cursor.execute(
            "SELECT image_id, estado, orden FROM image_album_member WHERE album_id = %s",
            (album_id,),
        )
        filas, activos = {}, []
        for image_id, estado_m, orden in cursor.fetchall():
            filas[image_id] = estado_m
            if estado_m != RECHAZADO:
                activos.append((orden if orden is not None else 10 ** 9, image_id))
        return {
            "id": album_id,
            "estado": estado,
            "portada_id": portada_id,
            "activos_en_orden": [i for _, i in sorted(activos)],
            "filas": filas,
        }
    finally:
        cursor.close()


def sincronizar_album_sueltas(conexion, tag_id, titulo, album, orden_final):
    """
    Deja el album de sueltas con exactamente `orden_final` (ya calculado con planificar_sueltas), en una
    transaccion. Crea el album si no existe; lo elimina si queda vacio. Las imagenes que entretanto
    entraron a otro album se omiten. Devuelve (album_id o None, entran, salen).
    """
    cursor = conexion.cursor()
    try:
        _iniciar_transaccion(conexion)
        ocupadas = _con_membresia_activa(cursor, list(orden_final))
        orden_final = [i for i in orden_final if i not in ocupadas]
        activos = set(album["activos_en_orden"]) if album else set()
        entran = [i for i in orden_final if i not in activos]
        salen = [i for i in (album["activos_en_orden"] if album else []) if i not in set(orden_final)]

        if album is None:
            if not orden_final:
                conexion.rollback()
                return None, [], []
            cursor.execute(
                "INSERT INTO image_album (tag_id, titulo, portada_image_id, estado, cohesion, date_creation) "
                "VALUES (%s, %s, %s, %s, NULL, NOW())",
                (tag_id, titulo, orden_final[0], PENDIENTE),
            )
            album_id = cursor.lastrowid
            cursor.executemany(
                "INSERT INTO image_album_member (album_id, image_id, orden, similitud, estado, date_creation) "
                "VALUES (%s, %s, %s, NULL, %s, NOW())",
                [(album_id, image_id, orden, PENDIENTE) for orden, image_id in enumerate(orden_final)],
            )
            conexion.commit()
            return album_id, entran, salen

        album_id = album["id"]
        if not orden_final:
            cursor.execute("DELETE FROM image_album_member WHERE album_id = %s", (album_id,))
            cursor.execute("DELETE FROM image_album WHERE id = %s", (album_id,))
            conexion.commit()
            return None, entran, salen

        if salen:
            cursor.executemany(
                "DELETE FROM image_album_member WHERE album_id = %s AND image_id = %s",
                [(album_id, i) for i in salen],
            )
        estado_nuevas = CONFIRMADO if album["estado"] == CONFIRMADO else PENDIENTE   # DS6
        reactivar = [i for i in entran if i in album["filas"]]        # filas RECHAZADO de "Quitar" (DS5)
        insertar = [i for i in entran if i not in album["filas"]]
        if reactivar:
            cursor.executemany(
                "UPDATE image_album_member SET estado = %s WHERE album_id = %s AND image_id = %s",
                [(estado_nuevas, album_id, i) for i in reactivar],
            )
        if insertar:
            cursor.executemany(
                "INSERT INTO image_album_member (album_id, image_id, orden, similitud, estado, date_creation) "
                "VALUES (%s, %s, NULL, NULL, %s, NOW())",
                [(album_id, i, estado_nuevas) for i in insertar],
            )
        cursor.executemany(
            "UPDATE image_album_member SET orden = %s WHERE album_id = %s AND image_id = %s",
            [(orden, album_id, image_id) for orden, image_id in enumerate(orden_final)],
        )
        if album["portada_id"] not in orden_final:
            cursor.execute("UPDATE image_album SET portada_image_id = %s WHERE id = %s", (orden_final[0], album_id))
        conexion.commit()
        return album_id, entran, salen
    except Exception:
        conexion.rollback()
        raise
    finally:
        cursor.close()
