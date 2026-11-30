"""
Agrupacion en sesiones (R3-R6, R8). Funciones puras sobre {image_id: SenalesImagen}: sin BD ni modelos.

- Caras: MISMA (refuerza), DISTINTA (veta, nunca se unen), DUDOSA/SIN_DATO (decide la ropa).
- Union por ropa; la escena solo desempata.
- Kruskal con veto: dos grupos se unen solo si ningun par de caras entre ellos es DISTINTA, asi una foto
  sin cara nunca sirve de puente entre dos personas.
"""
import numpy as np

from albumes import config
from albumes.entidades import Umbrales

MISMA, DISTINTA, DUDOSA, SIN_DATO = "MISMA", "DISTINTA", "DUDOSA", "SIN_DATO"


def _f32(v):
    return np.asarray(v, dtype=np.float32)


def vector_ropa(senales):
    """Ropa; si la imagen no tiene persona se usa la escena (solo pasa con miembros ya existentes)."""
    return _f32(senales.ropa if senales.ropa is not None else senales.escena)


def relacion_cara(a, b, umbrales: Umbrales) -> str:
    if not (a.tiene_cara and b.tiene_cara):
        return SIN_DATO
    s = float(_f32(a.cara) @ _f32(b.cara))
    if s >= umbrales.cara_misma:
        return MISMA
    if s < umbrales.cara_distinta:
        return DISTINTA
    return DUDOSA


def _relacion_con_caras(cara, matriz_caras, umbrales: Umbrales) -> str:
    """Relacion de una cara contra varias: DISTINTA si alguna lo es (veto), si no MISMA si alguna lo es."""
    if cara is None or matriz_caras is None or len(matriz_caras) == 0:
        return SIN_DATO
    sims = matriz_caras @ _f32(cara)
    if (sims < umbrales.cara_distinta).any():
        return DISTINTA
    if (sims >= umbrales.cara_misma).any():
        return MISMA
    return DUDOSA


# ---------------------------------------------------------------------------
# R6 — asignacion a albumes existentes
# ---------------------------------------------------------------------------
def asignar_a_existentes(candidatas, albumes, memoria, umbrales: Umbrales):
    """
    candidatas: [image_id] con persona. albumes: [AlbumExistente].
    Devuelve (asignaciones {album_id: [(image_id, puntaje)]}, restantes [image_id], vetadas {image_id}).
    """
    preparados = []
    for album in albumes:
        ids = [i for i in album.ids_activos if i in memoria]
        if not ids:
            continue
        ropa = np.stack([vector_ropa(memoria[i]) for i in ids])
        con_cara = [memoria[i] for i in ids if memoria[i].tiene_cara]
        caras = np.stack([_f32(s.cara) for s in con_cara]) if con_cara else None
        escena = np.mean(np.stack([_f32(memoria[i].escena) for i in ids]), axis=0)
        preparados.append((album, ropa, caras, escena))

    asignaciones, restantes, vetadas = {}, [], set()
    for image_id in candidatas:
        x = memoria[image_id]
        ropa_x = vector_ropa(x)
        mejor = None  # (puntaje, desempate_escena, album_id)
        for album, ropa, caras, escena in preparados:
            if image_id in album.rechazados:
                continue
            relacion = _relacion_con_caras(x.cara if x.tiene_cara else None, caras, umbrales)
            if relacion == DISTINTA:
                vetadas.add(image_id)
                continue
            sims = np.sort(ropa @ ropa_x)[::-1][:3]
            puntaje = float(sims.mean())
            umbral = umbrales.ropa_con_cara if relacion == MISMA else umbrales.ropa
            if puntaje < umbral:
                continue
            desempate = float(escena @ _f32(x.escena))
            candidato = (puntaje, desempate, album.album_id)
            if mejor is None or candidato[:2] > mejor[:2]:
                mejor = candidato
        if mejor is None:
            restantes.append(image_id)
        else:
            asignaciones.setdefault(mejor[2], []).append((image_id, mejor[0]))
            vetadas.discard(image_id)
    return asignaciones, restantes, vetadas


# ---------------------------------------------------------------------------
# R4-R5 — agrupacion con veto facial
# ---------------------------------------------------------------------------
def _enlaces(ids, memoria, umbrales: Umbrales):
    """Enlaces candidatos (peso, i, j) entre indices, usando los K vecinos de ropa de cada imagen."""
    n = len(ids)
    ropa = np.stack([vector_ropa(memoria[i]) for i in ids])
    escena = np.stack([_f32(memoria[i].escena) for i in ids])
    senales = [memoria[i] for i in ids]
    k = min(umbrales.k_vecinos, n - 1)
    vistos, enlaces = set(), []
    for inicio in range(0, n, config.BLOQUE_FILAS):
        fin = min(inicio + config.BLOQUE_FILAS, n)
        sims = ropa[inicio:fin] @ ropa.T                    # solo este bloque en memoria
        sims[np.arange(fin - inicio), np.arange(inicio, fin)] = -np.inf
        vecinos = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for fila, i in enumerate(range(inicio, fin)):
            for j in vecinos[fila]:
                j = int(j)
                par = (min(i, j), max(i, j))
                if par in vistos:
                    continue
                vistos.add(par)
                relacion = relacion_cara(senales[i], senales[j], umbrales)
                if relacion == DISTINTA:
                    continue
                s = float(sims[fila, j])
                umbral = umbrales.ropa_con_cara if relacion == MISMA else umbrales.ropa
                if s < umbral:
                    continue
                peso = s + umbrales.peso_escena * float(escena[i] @ escena[j])
                if relacion == MISMA:
                    peso += umbrales.bono_cara
                enlaces.append((peso, par[0], par[1]))
    enlaces.sort(reverse=True)
    return enlaces


def agrupar_sesiones(ids, memoria, umbrales: Umbrales, min_album=config.MIN_ALBUM):
    """
    ids: imagenes con persona que no se asignaron a albumes existentes.
    Devuelve (grupos [[image_id]], sueltas {image_id: motivo}, n_vetos).
    """
    if not ids:
        return [], {}, 0
    if len(ids) == 1:
        return [], {ids[0]: "sin grupo"}, 0

    caras = {idx: _f32(memoria[i].cara) for idx, i in enumerate(ids) if memoria[i].tiene_cara}
    padre = list(range(len(ids)))
    caras_grupo = {idx: [idx] if idx in caras else [] for idx in range(len(ids))}

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    def hay_veto(a, b):
        if not caras_grupo[a] or not caras_grupo[b]:
            return False
        ca = np.stack([caras[i] for i in caras_grupo[a]])
        cb = np.stack([caras[i] for i in caras_grupo[b]])
        return bool(((ca @ cb.T) < umbrales.cara_distinta).any())

    n_vetos, involucradas_veto = 0, set()
    for _, i, j in _enlaces(ids, memoria, umbrales):
        a, b = raiz(i), raiz(j)
        if a == b:
            continue
        if hay_veto(a, b):
            n_vetos += 1
            involucradas_veto.update((i, j))
            continue
        if len(caras_grupo[a]) < len(caras_grupo[b]):
            a, b = b, a
        padre[b] = a
        caras_grupo[a].extend(caras_grupo.pop(b))

    componentes = {}
    for idx in range(len(ids)):
        componentes.setdefault(raiz(idx), []).append(idx)

    grupos, sueltas = [], {}
    for miembros in componentes.values():
        if len(miembros) >= min_album:
            grupos.append([ids[m] for m in miembros])
        else:
            for m in miembros:
                sueltas[ids[m]] = "vetada por cara" if m in involucradas_veto else "sin grupo"
    grupos.sort(key=len, reverse=True)
    return grupos, sueltas, n_vetos


# ---------------------------------------------------------------------------
# R8 — portada, cohesion, similitudes
# ---------------------------------------------------------------------------
def _matriz_ropa(ids, memoria):
    ropa = np.stack([vector_ropa(memoria[i]) for i in ids])
    return ropa @ ropa.T


def similitudes_miembros(ids, memoria) -> dict:
    """{image_id: similitud media de ropa con el resto del album}."""
    if len(ids) == 1:
        return {ids[0]: 1.0}
    sims = _matriz_ropa(ids, memoria)
    np.fill_diagonal(sims, 0.0)
    medias = sims.sum(axis=1) / (len(ids) - 1)
    return {i: float(m) for i, m in zip(ids, medias)}


def cohesion(ids, memoria) -> float:
    if len(ids) < 2:
        return 1.0
    sims = _matriz_ropa(ids, memoria)
    n = len(ids)
    return float((sims.sum() - np.trace(sims)) / (n * (n - 1)))


def elegir_portada(ids, memoria) -> int:
    similitudes = similitudes_miembros(ids, memoria)
    return max(ids, key=lambda i: similitudes[i])
