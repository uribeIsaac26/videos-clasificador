"""Senales sinteticas para tests (sin modelos ni imagenes)."""
import numpy as np

from albumes.entidades import SenalesImagen

DIM = 512


def eje(k):
    v = np.zeros(DIM, dtype=np.float32)
    v[k] = 1.0
    return v


def con_coseno(base, otro, coseno):
    """Vector unitario con `coseno` respecto de `base` (base y otro ortonormales)."""
    return (coseno * base + np.sqrt(1 - coseno ** 2) * otro).astype(np.float32)


def senales(image_id, ropa, cara=None, escena=None, keypoints=None, visibles=None, area=0.5, persona=True):
    return SenalesImagen(
        image_id=image_id,
        image_path=f"images/{image_id}.jpg",
        tiene_persona=persona,
        bbox=(0, 0, 10, 10) if persona else None,
        area_relativa=area if persona else None,
        keypoints=None if keypoints is None else np.asarray(keypoints, dtype=np.float16),
        visibles=None if visibles is None else np.asarray(visibles, dtype=bool),
        tiene_cara=cara is not None,
        cara=None if cara is None else np.asarray(cara, dtype=np.float16),
        ropa=np.asarray(ropa, dtype=np.float16),
        escena=np.asarray(escena if escena is not None else eje(500), dtype=np.float16),
    )
