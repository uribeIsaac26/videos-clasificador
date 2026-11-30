"""
Orden dentro de un album por continuidad de pose (R7). Funciones puras sobre {image_id: SenalesImagen}.

- La secuencia empieza en la foto mas "abierta" (cuerpo completo, plano general).
- Camino abierto: vecino mas cercano + mejora 2-opt con el inicio fijo.
- En albumes confirmados las imagenes nuevas se insertan sin mover a las existentes.
"""
import numpy as np

from albumes import config
from albumes.agrupacion import vector_ropa
from albumes.entidades import PIERNAS

EPS = 1e-9


def distancia_pose(a, b) -> float:
    """Distancia media entre keypoints visibles en ambas; si no se puede, cae a la distancia de ropa."""
    if a.tiene_pose and b.tiene_pose:
        comunes = a.visibles & b.visibles
        if int(comunes.sum()) >= config.MIN_KP_COMUNES:
            ka = np.asarray(a.keypoints, dtype=np.float32)[comunes]
            kb = np.asarray(b.keypoints, dtype=np.float32)[comunes]
            return float(np.linalg.norm(ka - kb, axis=1).mean())
    return config.ESCALA_FALLBACK * (1.0 - float(vector_ropa(a) @ vector_ropa(b)))


def matriz_distancias(ids, memoria) -> np.ndarray:
    n = len(ids)
    d = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = distancia_pose(memoria[ids[i]], memoria[ids[j]])
    return d


def _apertura(senales):
    """Clave para elegir el plano mas abierto: piernas visibles, puntos visibles, menor area relativa."""
    if senales.visibles is None:
        return (0, 0, 0.0)
    piernas = int(sum(bool(senales.visibles[k]) for k in PIERNAS))
    area = senales.area_relativa if senales.area_relativa is not None else 1.0
    return (piernas, senales.n_visibles, -area)


def elegir_inicio(ids, memoria) -> int:
    return max(ids, key=lambda i: _apertura(memoria[i]))


def _dos_opt(camino, d, max_iter):
    """Mejora 2-opt de un camino abierto con el primer elemento fijo (indices de la matriz d)."""
    n = len(camino)
    c = np.array(camino)
    for _ in range(max_iter):
        mejoro = False
        for i in range(1, n - 1):
            js = np.arange(i + 1, n)
            a, b = c[i - 1], c[i]
            cc = c[js]
            delta = d[a, cc] - d[a, b]
            hay_siguiente = js < n - 1
            if hay_siguiente.any():
                sig = c[js[hay_siguiente] + 1]
                delta[hay_siguiente] += d[b, sig] - d[cc[hay_siguiente], sig]
            k = int(np.argmin(delta))
            if delta[k] < -EPS:
                j = int(js[k])
                c[i:j + 1] = c[i:j + 1][::-1].copy()
                mejoro = True
        if not mejoro:
            break
    return c.tolist()


def ordenar_por_pose(ids, memoria, max_iter=config.MAX_ITER_2OPT) -> list:
    """Permutacion de ids que empieza en el plano mas abierto y minimiza los saltos de pose."""
    ids = list(ids)
    if len(ids) <= 1:
        return ids
    d = matriz_distancias(ids, memoria)
    inicio = ids.index(elegir_inicio(ids, memoria))

    camino, restantes = [inicio], set(range(len(ids))) - {inicio}
    while restantes:
        ultimo = camino[-1]
        siguiente = min(restantes, key=lambda x: (d[ultimo, x], x))
        camino.append(siguiente)
        restantes.remove(siguiente)

    camino = _dos_opt(camino, d, max_iter)
    return [ids[i] for i in camino]


def insertar_en_secuencia(secuencia, nuevas, memoria) -> list:
    """Inserta cada imagen nueva en la posicion de menor costo sin alterar el orden relativo existente."""
    resultado = list(secuencia)
    for x in nuevas:
        if not resultado:
            resultado.append(x)
            continue
        sx = memoria[x]
        dist = [distancia_pose(memoria[s], sx) for s in resultado]
        costos = [dist[0]]                                   # al inicio
        for p in range(1, len(resultado)):
            entre = distancia_pose(memoria[resultado[p - 1]], memoria[resultado[p]])
            costos.append(dist[p - 1] + dist[p] - entre)
        costos.append(dist[-1])                              # al final
        resultado.insert(int(np.argmin(costos)), x)
    return resultado
