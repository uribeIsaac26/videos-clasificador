from albumes.agrupacion import agrupar_sesiones, asignar_a_existentes, cohesion, elegir_portada
from albumes.entidades import AlbumExistente, MiembroExistente, Umbrales
from fabrica import con_coseno, eje, senales

U = Umbrales(cara_misma=0.45, cara_distinta=0.25, ropa=0.85, ropa_con_cara=0.75)
CARA_A, CARA_B = eje(100), eje(101)          # personas distintas (coseno 0)
ROPA = eje(0)


def _grupo_de(grupos, image_id):
    return next((set(g) for g in grupos if image_id in g), None)


def test_veto_facial_impide_unir_dos_personas_aunque_haya_puente_sin_cara():
    memoria = {
        1: senales(1, ROPA, cara=CARA_A),
        2: senales(2, ROPA, cara=CARA_B),     # misma ropa, otra persona
        3: senales(3, ROPA),                  # sin cara, parecida a ambas
    }
    grupos, sueltas, vetos = agrupar_sesiones([1, 2, 3], memoria, U, min_album=2)
    for g in grupos:
        assert not {1, 2} <= set(g)
    assert vetos >= 1


def test_misma_persona_y_ropa_parecida_se_agrupa_con_umbral_relajado():
    ropa_2 = con_coseno(ROPA, eje(1), 0.80)   # < UMBRAL_ROPA pero >= UMBRAL_ROPA_CON_CARA
    memoria = {1: senales(1, ROPA, cara=CARA_A), 2: senales(2, ropa_2, cara=CARA_A)}
    grupos, sueltas, _ = agrupar_sesiones([1, 2], memoria, U, min_album=2)
    assert _grupo_de(grupos, 1) == {1, 2}
    assert not sueltas


def test_sin_cara_y_ropa_bajo_umbral_no_se_agrupa():
    ropa_2 = con_coseno(ROPA, eje(1), 0.80)
    memoria = {1: senales(1, ROPA), 2: senales(2, ropa_2)}
    grupos, sueltas, _ = agrupar_sesiones([1, 2], memoria, U, min_album=2)
    assert grupos == []
    assert set(sueltas) == {1, 2}


def test_cara_dudosa_no_veta():
    cara_dudosa = con_coseno(CARA_A, eje(102), 0.35)   # entre cara_distinta y cara_misma
    memoria = {1: senales(1, ROPA, cara=CARA_A), 2: senales(2, ROPA, cara=cara_dudosa)}
    grupos, _, vetos = agrupar_sesiones([1, 2], memoria, U, min_album=2)
    assert _grupo_de(grupos, 1) == {1, 2}
    assert vetos == 0


def test_grupo_menor_al_minimo_queda_suelto():
    otra_ropa = eje(5)
    memoria = {1: senales(1, ROPA), 2: senales(2, ROPA), 3: senales(3, otra_ropa)}
    grupos, sueltas, _ = agrupar_sesiones([1, 2, 3], memoria, U, min_album=2)
    assert _grupo_de(grupos, 1) == {1, 2}
    assert sueltas == {3: "sin grupo"}


def test_asignar_respeta_rechazados_y_veto():
    memoria = {
        10: senales(10, ROPA, cara=CARA_A),
        11: senales(11, ROPA, cara=CARA_A),
        1: senales(1, ROPA, cara=CARA_A),     # encaja
        2: senales(2, ROPA, cara=CARA_B),     # otra persona: vetada
        3: senales(3, ROPA),                  # encaja pero fue rechazada antes en este album
    }
    album = AlbumExistente(album_id=7, estado="CONFIRMADO",
                           miembros_activos=[MiembroExistente(10, 0, "CONFIRMADO"), MiembroExistente(11, 1, "CONFIRMADO")],
                           rechazados={3})
    asignaciones, restantes, vetadas = asignar_a_existentes([1, 2, 3], [album], memoria, U)
    assert [i for i, _ in asignaciones[7]] == [1]
    assert set(restantes) == {2, 3}
    assert vetadas == {2}


def test_portada_y_cohesion():
    memoria = {
        1: senales(1, ROPA),
        2: senales(2, con_coseno(ROPA, eje(1), 0.95)),
        3: senales(3, con_coseno(ROPA, eje(2), 0.90)),
    }
    assert elegir_portada([1, 2, 3], memoria) == 1
    assert 0.0 < cohesion([1, 2, 3], memoria) <= 1.0
