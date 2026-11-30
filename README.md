# videos-clasificador

Scripts batch de IA para la base de datos de videos e imagenes (clasificacion de videos, deteccion de
duplicados, idioma hablado y albumes de imagenes). Ver `CLAUDE.md` para el detalle de cada script.

## Instalacion

```bash
pip install -r requirements.txt
```

Requiere un `.env` con `BASE_PATH` y `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_DATABASE`.

### `insightface` en Mac (albumes de imagenes)

`insightface` normalmente se compila desde el codigo fuente en macOS:

```bash
xcode-select --install          # herramientas de compilacion (una vez)
pip install Cython numpy        # antes de instalar insightface
pip install -r requirements.txt
```

Usar Python 3.10–3.12: en versiones mas nuevas algunas dependencias pueden no tener paquetes listos.
Para leer fotos HEIC/HEIF (iPhone) instalar ademas `pip install pillow-heif`.

La primera ejecucion descarga los modelos: YOLO11n-pose (~6 MB, en la carpeta actual) e InsightFace
`buffalo_l` (~300 MB, en `~/.insightface`).

## Albumes de imagenes

El backend debe haber arrancado al menos una vez con las entidades de albumes (crea `image_album` e
`image_album_member`).

```bash
python generar_albumes.py <tag> --calibrar   # ver distribuciones de similitud para elegir umbrales
python generar_albumes.py <tag> --dry-run    # reporte en salidas/ sin escribir en la BD
python generar_albumes.py <tag>              # crea albumes PENDIENTE para revisar en /gallery/albums
python generar_albumes.py --help             # todos los flags
```

La primera corrida sobre un tag grande puede tardar horas en CPU; se puede interrumpir con Ctrl+C y la
siguiente continua donde quedo (cache en `memoria_imagenes.pkl`).

## Tests

```bash
pytest tests/
```
