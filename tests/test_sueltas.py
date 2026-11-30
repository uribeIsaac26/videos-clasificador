from albumes.sueltas import planificar_sueltas


def test_conserva_orden_y_agrega_nuevas_al_final_por_id():
    orden, entran, salen = planificar_sueltas([30, 10, 20], {10, 20, 30, 7, 50})
    assert orden == [30, 10, 20, 7, 50]
    assert entran == [7, 50]
    assert salen == []


def test_salen_las_que_ya_tienen_album():
    orden, entran, salen = planificar_sueltas([30, 10, 20], {30, 20})
    assert orden == [30, 20]
    assert entran == []
    assert salen == [10]


def test_album_nuevo():
    orden, entran, salen = planificar_sueltas([], {5, 3})
    assert orden == [3, 5]
    assert entran == [3, 5]
    assert salen == []


def test_queda_vacio():
    orden, entran, salen = planificar_sueltas([1, 2], set())
    assert orden == []
    assert salen == [1, 2]
