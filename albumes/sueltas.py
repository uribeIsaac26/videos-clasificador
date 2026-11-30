"""
Album de sueltas por tag (titulo = nombre exacto del tag): guarda las imagenes del tag que no quedaron en
ningun album. El script lo re-sincroniza en cada corrida; sus imagenes se re-evaluan siempre.
"""


def planificar_sueltas(actuales_en_orden, finales):
    """
    actuales_en_orden: image_id activos hoy en el album de sueltas, en su orden.
    finales: image_id que deben quedar en el album al terminar la corrida.
    Devuelve (orden_final, entran, salen): las que se quedan conservan su orden relativo y las nuevas se
    agregan al final ordenadas por id.
    """
    finales = set(finales)
    actuales = list(actuales_en_orden)
    quedan = [i for i in actuales if i in finales]
    entran = sorted(finales - set(actuales))
    salen = [i for i in actuales if i not in finales]
    return quedan + entran, entran, salen
