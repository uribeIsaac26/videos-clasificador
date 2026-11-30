"""
Constantes de albumes. Los umbrales son un punto de partida: calibrarlos con
`python generar_albumes.py <tag> --calibrar` y ajustar con los flags --umbral-*.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Rutas ---
_raw_path = os.getenv("BASE_PATH")
if not _raw_path:
    _raw_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")
BASE_PATH = os.path.normpath(_raw_path)

MEMORIA_FILE = "memoria_imagenes.pkl"
CARPETA_SALIDAS = "salidas"

# Subir cuando cambie la forma de extraer senales: invalida la cache y se recalcula todo.
VERSION_SENALES = 1

# --- Modelos ---
MODEL_CLIP = "openai/clip-vit-base-patch32"
MODELO_POSE = "yolo11n-pose.pt"
MODELO_CARA = "buffalo_l"
DET_SIZE_CARA = (640, 640)

# --- Deteccion ---
MIN_CONF_PERSONA = 0.5     # confianza minima de una persona (YOLO-pose)
MIN_CONF_KP = 0.5          # confianza minima de un keypoint para contarlo visible
MIN_KP_VISIBLES = 6        # puntos visibles para considerar que hay pose
MIN_CONF_CARA = 0.6        # det_score minimo de InsightFace
MIN_LADO_CARA = 40         # px minimos del lado menor de la cara
MARGEN_RECORTE = 0.10      # el recorte de la persona se amplia 10 % por lado

# --- Umbrales de agrupacion (R3-R6) ---
UMBRAL_CARA_MISMA = 0.45
UMBRAL_CARA_DISTINTA = 0.25
UMBRAL_ROPA = 0.85
UMBRAL_ROPA_CON_CARA = 0.75
PESO_ESCENA = 0.05
BONO_CARA_MISMA = 0.10
K_VECINOS = 30
MIN_ALBUM = 2

# --- Orden por pose (R7) ---
MIN_KP_COMUNES = 5
ESCALA_FALLBACK = 2.0      # d = ESCALA_FALLBACK * (1 - ropa) cuando no se pueden comparar poses
MAX_ITER_2OPT = 50

# --- Rendimiento / memoria ---
GUARDAR_CADA = 100
BLOQUE_FILAS = 512
LADO_MAX = 1280
MAX_MUESTRA_CARAS = 3000
SEMILLA = 42


def dispositivo():
    """`cuda` si existe (igual que el resto del clasificador), si no `cpu`."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
