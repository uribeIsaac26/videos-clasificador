import numpy as np

from albumes.orden import elegir_inicio, insertar_en_secuencia, ordenar_por_pose
from fabrica import eje, senales

TODOS = [True] * 17
SIN_PIERNAS = [True] * 13 + [False] * 4


def _pose(desplazamiento, visibles=TODOS, area=0.5, image_id=0):
    base = np.linspace(-1, 1, 34).reshape(17, 2)
    return senales(image_id, eje(0), keypoints=base + desplazamiento, visibles=visibles, area=area)


def _memoria():
    # poses en una linea: 0.0, 0.1, ..., la 3 es la mas abierta (piernas visibles y plano mas general)
    memoria = {
        1: _pose(0.3, SIN_PIERNAS, area=0.6, image_id=1),
        2: _pose(0.1, SIN_PIERNAS, area=0.6, image_id=2),
        3: _pose(0.0, TODOS, area=0.2, image_id=3),
        4: _pose(0.2, SIN_PIERNAS, area=0.6, image_id=4),
    }
    return memoria


def test_inicio_es_el_plano_mas_abierto():
    assert elegir_inicio([1, 2, 3, 4], _memoria()) == 3


def test_ordenar_devuelve_permutacion_y_sigue_continuidad():
    secuencia = ordenar_por_pose([1, 2, 3, 4], _memoria())
    assert sorted(secuencia) == [1, 2, 3, 4]
    assert secuencia == [3, 2, 4, 1]


def test_insertar_no_altera_el_orden_existente():
    memoria = _memoria()
    memoria[5] = _pose(0.15, SIN_PIERNAS, image_id=5)
    resultado = insertar_en_secuencia([3, 2, 4, 1], [5], memoria)
    assert [i for i in resultado if i != 5] == [3, 2, 4, 1]
    assert resultado.index(5) == 2   # entre 0.1 y 0.2


def test_casos_triviales():
    memoria = _memoria()
    assert ordenar_por_pose([], memoria) == []
    assert ordenar_por_pose([2], memoria) == [2]
    assert insertar_en_secuencia([], [2], memoria) == [2]
