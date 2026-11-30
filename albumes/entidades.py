"""Estructuras de datos de albumes (ver aidlc-docs .../functional-design/domain-entities.md)."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from albumes import config

# Indices COCO de los 17 keypoints de YOLO-pose
NARIZ, OJO_I, OJO_D, OREJA_I, OREJA_D = 0, 1, 2, 3, 4
HOMBRO_I, HOMBRO_D, CODO_I, CODO_D, MUNECA_I, MUNECA_D = 5, 6, 7, 8, 9, 10
CADERA_I, CADERA_D, RODILLA_I, RODILLA_D, TOBILLO_I, TOBILLO_D = 11, 12, 13, 14, 15, 16
PIERNAS = (RODILLA_I, RODILLA_D, TOBILLO_I, TOBILLO_D)

# Estados (mismos strings que util/EstadoAlbum del backend)
PENDIENTE = "PENDIENTE"
CONFIRMADO = "CONFIRMADO"
RECHAZADO = "RECHAZADO"


@dataclass
class SenalesImagen:
    """Senales de una imagen; es lo unico que se guarda en memoria_imagenes.pkl."""
    image_id: int
    image_path: str
    version: int = config.VERSION_SENALES
    tiene_persona: bool = False
    bbox: Optional[tuple] = None                 # (x1, y1, x2, y2) en pixeles de la imagen reducida
    area_relativa: Optional[float] = None        # area del bbox / area de la imagen
    keypoints: Optional[np.ndarray] = None       # (17, 2) float16 normalizados
    visibles: Optional[np.ndarray] = None        # (17,) bool
    tiene_cara: bool = False
    cara: Optional[np.ndarray] = None            # (512,) float16 normalizado (solo local)
    ropa: Optional[np.ndarray] = None            # (512,) float16 normalizado
    escena: Optional[np.ndarray] = None          # (512,) float16 normalizado

    @property
    def n_visibles(self) -> int:
        return int(self.visibles.sum()) if self.visibles is not None else 0

    @property
    def tiene_pose(self) -> bool:
        return self.tiene_persona and self.n_visibles >= config.MIN_KP_VISIBLES


@dataclass
class MiembroExistente:
    image_id: int
    orden: Optional[int]
    estado: str


@dataclass
class AlbumExistente:
    album_id: int
    estado: str                                   # PENDIENTE o CONFIRMADO
    miembros_activos: list = field(default_factory=list)   # [MiembroExistente] en orden
    rechazados: set = field(default_factory=set)            # image_id rechazados en este album

    @property
    def ids_activos(self) -> list:
        return [m.image_id for m in self.miembros_activos]


@dataclass
class GrupoPropuesto:
    image_ids: list                               # en el orden final
    portada_id: Optional[int] = None
    cohesion: float = 0.0
    similitudes: dict = field(default_factory=dict)   # image_id -> similitud media de ropa


@dataclass
class Umbrales:
    cara_misma: float = config.UMBRAL_CARA_MISMA
    cara_distinta: float = config.UMBRAL_CARA_DISTINTA
    ropa: float = config.UMBRAL_ROPA
    ropa_con_cara: float = config.UMBRAL_ROPA_CON_CARA
    peso_escena: float = config.PESO_ESCENA
    bono_cara: float = config.BONO_CARA_MISMA
    k_vecinos: int = config.K_VECINOS


@dataclass
class ResultadoImagen:
    """Una fila del reporte CSV."""
    image_id: int
    accion: str            # nuevo_album, agregado_pendiente, agregado_confirmado, suelta,
                           # sin_persona, error_lectura, omitida_ya_en_album
    album: str = ""        # id existente, "nuevo-<n>" o vacio
    orden: Optional[int] = None
    tiene_persona: bool = False
    tiene_cara: bool = False
    tiene_pose: bool = False
    similitud_album: Optional[float] = None
    motivo: str = ""
