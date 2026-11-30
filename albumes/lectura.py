"""Lectura de imagenes: orientacion EXIF, primer cuadro de GIF, HEIC opcional, reduccion de tamano."""
import os

from PIL import Image, ImageOps, UnidentifiedImageError

from albumes import config

try:  # HEIC/HEIF solo si pillow-heif esta instalado (opcional)
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_DISPONIBLE = True
except ImportError:
    HEIC_DISPONIBLE = False

EXTENSIONES_HEIC = (".heic", ".heif")


class ErrorLectura(Exception):
    """La imagen no se pudo leer; el mensaje es el motivo que va al reporte."""


def ruta_absoluta(image_path: str) -> str:
    return os.path.normpath(os.path.join(config.BASE_PATH, image_path))


def abrir_imagen(ruta: str) -> Image.Image:
    """Devuelve la imagen en RGB, con la orientacion EXIF aplicada y lado mayor <= LADO_MAX."""
    if not os.path.isfile(ruta):
        raise ErrorLectura("archivo no existe")
    if ruta.lower().endswith(EXTENSIONES_HEIC) and not HEIC_DISPONIBLE:
        raise ErrorLectura("HEIC sin pillow-heif")
    try:
        with Image.open(ruta) as original:
            original.seek(0)  # primer cuadro en GIF/WEBP animados
            imagen = ImageOps.exif_transpose(original)
            imagen = imagen.convert("RGB")
    except UnidentifiedImageError:
        raise ErrorLectura("formato no soportado")
    except (OSError, ValueError) as e:
        raise ErrorLectura(f"imagen corrupta ({type(e).__name__})")

    lado_mayor = max(imagen.size)
    if lado_mayor > config.LADO_MAX:
        escala = config.LADO_MAX / lado_mayor
        nuevo = (max(1, round(imagen.width * escala)), max(1, round(imagen.height * escala)))
        imagen = imagen.resize(nuevo, Image.LANCZOS)
    return imagen
