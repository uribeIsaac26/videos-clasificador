# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

Multimodal AI video classification and duplicate detection system. It uses CLIP (vision) and CLAP (audio) embeddings to:
1. Build a knowledge base of embeddings from tagged training videos stored in MySQL
2. Classify new untagged videos via K-NN voting (K=5) with audio binary detection
3. Detect near-duplicate videos within a tag using cosine similarity + Union-Find clustering
4. Group the **images** of an `IMAGE` tag into photo-session albums (same person + same clothes) ordered by pose continuity (`generar_albumes.py` + `albumes/` package)

## Running the Scripts

```bash
# Install dependencies
pip install -r requirements.txt

# Sync knowledge base incrementally and classify a batch
python ia_video_service.py  # procesar_lote() calls sincronizar_memoria() first

# Classify a batch of unclassified videos (default limit=5); syncs memory first
python -c "from ia_video_service import procesar_lote; procesar_lote(limite=10)"

# Regenerate the knowledge base from scratch (only needed if the model/extraction changes)
python -c "from ia_video_service import regenerar_memoria; regenerar_memoria()"

# Print tag distribution and audio statistics for diagnostics
python -c "from ia_video_service import diagnostico_memoria; diagnostico_memoria()"
python -c "from ia_video_service import diagnostico_memoria; diagnostico_memoria(anonimizar=True)"

# Measure per-tag classification error: confirmed suggestions (video_tag_temporal.confirm=1) vs final tags (video_tag)
python medir_error_tags.py
python medir_error_tags.py --desde 2026-10-01 --min-soporte 10 --csv errores.csv
python medir_error_tags.py --anonimizar          # tag IDs (#37) instead of names, screen and CSV

# Exclude language-review suggestions (they include the real tags) from the measurement
python medir_error_tags.py --hasta 2026-10-15

# Spoken-language tags for existing videos (one-off): remove manual language tags, then suggest detected ones
python borrar_tags_idioma.py --dry-run          # default tags: Spanish English
python borrar_tags_idioma.py
python etiquetar_idioma_existentes.py --limite 20 --dry-run
python etiquetar_idioma_existentes.py           # resumable; skips videos already in salidas/resultados_idioma.csv
python etiquetar_idioma_existentes.py --corregir-music   # fix Music suggested by the old version (noise tagged as Music)
python borrar_tags_idioma.py --borrar-pendientes --dry-run   # delete ALL pending suggestions (confirm=0) to start over

# Detect duplicates within a specific tag (tag is a CLI argument)
python detectar_duplicados.py Nature
python detectar_duplicados.py Nature --umbral 0.98
python -c "from detectar_duplicados import detectar_duplicados; detectar_duplicados('Nature', umbral=1.0)"

# Image albums for an IMAGE tag (resumable; first run on a big tag takes hours on CPU)
python generar_albumes.py <tag> --calibrar        # similarity distributions to pick thresholds, writes nothing
python generar_albumes.py <tag> --dry-run         # CSV report in salidas/, writes nothing to the DB
python generar_albumes.py <tag>                   # creates PENDIENTE albums / adds members
python generar_albumes.py <tag> --umbral-ropa 0.88 --umbral-cara-misma 0.5 --anonimizar
python generar_albumes.py <tag> --incluir-rechazadas   # reconsider images of rejected albums

# Unit tests of the pure album algorithms (no DB/models needed)
pytest tests/
```

## Environment Variables (`.env` file required)

```
BASE_PATH=./media        # Root path where video files are stored
DB_HOST=...
DB_PORT=3306
DB_USER=...
DB_PASSWORD=...
DB_DATABASE=...
```

## Architecture

**Two scripts, three phases:**

- `ia_video_service.py` handles **training** (building `memoria_multimodal_ia.pkl`) and **classification** (writing predictions to `video_tag_temporal` table).
- `detectar_duplicados.py` handles **duplicate detection** (writing groups to `video_duplicate_group` and `video_duplicate_member` tables).

**Embedding pipeline:**
- Extract 8 uniformly-sampled frames → CLIP model → 512-dim visual embedding (average across frames)
- Load audio at 48kHz → CLAP model → 512-dim audio embedding
- Concatenate at 70%/30% weight → normalized 1024-dim combined embedding

**Classification (KNN voting):**
- Cosine similarity against all training embeddings
- Top-K=5 neighbors with similarity ≥ `UMBRAL_SIMILITUD` (0.20)
- Weighted vote: tag wins if it reaches `UMBRAL_VOTO` (0.30) of total weight
- Audio tags handled separately via binary detection (`hay_audio()`)
- Language and `Music` tags are excluded from KNN voting; they come from `detectar_idioma.py` instead

**Music and spoken language (`detectar_idioma.py`):**
- Analyzes 30 s windows at 0%, 20%, 40%, 60%, 80% of the video (`POSICIONES_VENTANA`; short videos collapse to fewer windows)
- Music: AST (`MIT/ast-finetuned-audioset-10-10-0.4593`, AudioSet labels Music/Speech/Singing) says whether music is present; relative loudness decides whether it is the protagonist. A window has dominant music if P(music) ≥ `UMBRAL_MUSICA` (0.5) AND:
  - window with voice (≥ `MIN_SEGUNDOS_VOZ_VENTANA` 1 s, VAD) and pauses (≥ `MIN_SEGUNDOS_PAUSA` 2 s): level of pauses (75th percentile, 50 ms frames) − level of voice (median) ≥ −`UMBRAL_FONDO_DB` (10 dB). Quiet background music under speech is NOT Music; music as loud as the voice is
  - no voice (instrumental) or continuous voice: P(singing) ≥ `UMBRAL_CANTO` (0.3) OR P(speech) < `UMBRAL_HABLA` (0.5). Singing labels exclude "Vocal music"/"Song" (AST fires them on any music)
  - video gets `Music` if ≥ `FRACCION_MUSICA` (50%) of windows do. Per-window difference is returned as `dif_fondo_db` (None = not measurable), printed by `etiquetar_idioma_existentes.py` (also in `--dry-run`) and saved in its CSV — use it to calibrate `UMBRAL_FONDO_DB`
- Language: faster-whisper (`MODELO_WHISPER = "small"`) on Silero-VAD speech segments, probabilities weighted by seconds of speech; needs ≥ `MIN_SEGUNDOS_VOZ` (3 s) and prob ≥ `UMBRAL_IDIOMA` (0.45). For non-music videos AST must also see speech/singing ≥ `UMBRAL_VOZ_AST` (0.3) — blocks Whisper hallucinating a language on noise
- Result (`"tags"` list): noise → nothing (keeps `Sound`); instrumental → `Music`; song with lyrics → `Music` + lyrics language; speech with quiet background music → language; speech with loud music → `Music` + language
- New language tags are created in `tag` (type `VIDEO`) via `asegurar_tags_video()` — the frontend drops suggestions whose tag doesn't exist
- `etiquetar_idioma_existentes.py` writes suggestions to `video_tag_temporal` (confirm=0) as **current real tags + detected tag**, because confirming in the backend replaces ALL video tags with the suggestion. Overwritten temporal rows are backed up to `salidas/` first; their `date_creation` is reset, so use `medir_error_tags.py --hasta` to keep them out of error metrics
- `borrar_tags_idioma.py --borrar-pendientes`: deletes ALL pending (confirm=0) rows of `video_tag_temporal` — language-script and classifier ones — with a CSV backup; confirmed rows and `video_tag` are untouched; keeps in `salidas/resultados_idioma.csv` only videos with a confirmed suggestion, so the rest get reprocessed; untagged videos get reclassified by `procesar_lote()`
- `borrar_tags_idioma.py` (default mode) only deletes `video_tag` rows (never `tag` rows — shared with images/mangas) and strips those names from pending suggestions, with a CSV backup in `salidas/` (gitignored)

**Duplicate detection:**
- Tag name is passed as a CLI positional argument (`python detectar_duplicados.py <tag>`), not hardcoded
- Videos are first grouped into connected components (Union-Find) by tag overlap: two videos are only compared visually if they share ≥ `MIN_TAGS_COMPARTIDOS` (3) tags
- Within each component, N×N cosine similarity matrix is computed over visual embeddings
- Complete-linkage clustering: a video joins a group only if it satisfies similarity ≥ `UMBRAL_DUPLICADO` (1.0) AND shares ≥ `MIN_TAGS_COMPARTIDOS` tags with EVERY current group member (avoids transitive false positives)
- Group leader = video with highest average similarity to all group members

**Image albums (`generar_albumes.py` + `albumes/`):**
- Modules: `config` (constants), `entidades` (dataclasses, COCO keypoint indices, estado strings), `lectura` (EXIF orientation, first GIF frame, optional HEIC via `pillow-heif`, resize to `LADO_MAX` 1280), `senales` (models, lazy-loaded), `memoria` (cache), `agrupacion` / `orden` (pure functions, unit-tested in `tests/`), `persistencia` (SQL), `reporte` (CSV, summary, `--calibrar`)
- Candidates: images with the tag and no active membership (member not `RECHAZADO` in an album not `RECHAZADO`); images in rejected albums are skipped unless `--incluir-rechazadas`
- Signals per image (protagonist = largest person): YOLO11n-pose (`ultralytics`) bbox + 17 keypoints normalized by hip center / torso length; InsightFace `buffalo_l` (detection + recognition only) run on the **protagonist crop**; CLIP of the crop (clothes) and of the full image (scene)
- Face relation: ≥ `UMBRAL_CARA_MISMA` same person (relaxes clothes threshold to `UMBRAL_ROPA_CON_CARA`), < `UMBRAL_CARA_DISTINTA` different person (**veto**), in between = ignored. Clothes decide (`UMBRAL_ROPA`); scene only breaks ties (`PESO_ESCENA`). Images without a person are always left out (`sin_persona`)
- New images are first matched against existing albums of the tag (mean of top-3 clothes similarity, veto by face, never to an album where the image was `RECHAZADO`): pending album → added `PENDIENTE` and the whole album is reordered (overwrites a manual order of a not-yet-confirmed album); confirmed album → added `PENDIENTE` at the cheapest position, existing order untouched
- Remaining images: top-`K_VECINOS` clothes neighbours computed in row blocks (`BLOQUE_FILAS`), then Kruskal from strongest link; two groups merge only if no face pair across them is "different person" (so a faceless photo can't bridge two people). Groups < `--min-album` are left as `suelta`
- Order: start at the most "open" shot (legs visible, most keypoints, smallest bbox area), nearest neighbour by pose distance + 2-opt with fixed start; falls back to clothes distance when poses can't be compared
- Writes one transaction per album, re-checking that each image is still free (`omitida_ya_en_album` otherwise). Per-image CSV `salidas/albumes_tag<id>_<fecha>.csv`; face embeddings never leave the `.pkl`
- `memoria_imagenes.pkl`: signals per `image.id` (float16), atomic writes, checkpoint every `GUARDAR_CADA` (100), Ctrl+C saves and exits 130 without writing albums; incompatible/corrupt file is backed up to `.pkl.bak` and recomputed (bump `VERSION_SENALES` when extraction changes). Unreadable files are reported as `error_lectura` and retried next run
- **Sueltas album** (`albumes/sueltas.py` + `persistencia.obtener_album_sueltas` / `sincronizar_album_sueltas`): one album per tag whose `titulo` is **exactly the tag name** (recognised in SQL by `_ES_SUELTAS`, no schema change). After writing the normal albums, the script makes it hold exactly the candidates that ended up in no album (`suelta` + `sin_persona`; images that failed analysis keep their place if already there), reported as `accion = en_sueltas`. Membership in a sueltas album never counts as "active": its images are re-evaluated on every run and leave it automatically when they fit an album; it is never a target of the existing-album matching. New entries go at the end by id; entries already there keep their order; a `RECHAZADO` row (user "Quitar") is reactivated if the image is still loose; members enter `CONFIRMADO` if the album is confirmed, else `PENDIENTE`; the album is deleted when empty. A **rejected** sueltas album means "start over": its images become candidates again and a new one is created. Renaming it makes the script create another; naming a normal album exactly like the tag turns it into the sueltas album
- Tables `image_album` / `image_album_member` are owned by the backend (`ddl-auto`); the script never creates them

**Persistence:**
- `memoria_multimodal_ia.pkl` — cached embeddings for all training videos (gitignored). Kept in sync incrementally by `sincronizar_memoria()` before every batch: embeds only new tagged videos, refreshes tags of existing ones (no re-embedding), drops untagged ones, recomputes if `video_path` changed. Written atomically (`.tmp` + `os.replace`), checkpointed every `GUARDAR_CADA` (100) new videos. Videos whose file is missing or whose visual embedding fails are not stored and are retried on the next sync.
- MySQL DB — source of video paths/tags and destination for classification/duplicate results

## Tag Names Are Confidential

The user cannot share real tag names. Never ask for them or for name listings. Reports meant to be shared must support `--anonimizar` / `anonimizar=True` (`anonimizar.py`: name → `#<tag.id>` of type `VIDEO` by default, `obtener_mapa_anonimo(conexion, tipo="IMAGE")` for image tags, `#?` if not found; `generar_albumes.py --anonimizar` prints the tag as `#<id>` and its CSV file name always uses the id); refer to tags by ID. Only generic names already in code (Sound/No Sound, Music, language names) are known.

## Key Tuning Constants

| Constant | File | Default | Effect |
|---|---|---|---|
| `N_FRAMES` | both | `8` | Frames sampled per video for visual embedding |
| `K_VECINOS` | ia_video_service | `5` | Neighbors used in KNN voting |
| `UMBRAL_SIMILITUD` | ia_video_service | `0.20` | Min cosine sim to include a neighbor |
| `UMBRAL_VOTO` | ia_video_service | `0.30` | Min vote fraction for a tag to be assigned |
| `UMBRAL_DUPLICADO` | detectar_duplicados | `1.0` | Cosine sim threshold to consider two videos duplicates (overridable via `--umbral`) |
| `UMBRAL_FONDO_DB` | detectar_idioma | `10.0` | dB the music in speech pauses may be below the voice and still count as `Music` (raise = more Music) |
| `MIN_TAGS_COMPARTIDOS` | detectar_duplicados | `3` | Min shared tags for two videos to be compared visually at all |
| `UMBRAL_ROPA` | albumes/config | `0.85` | Clothes similarity to link two photos without a matching face (`--umbral-ropa`) |
| `UMBRAL_ROPA_CON_CARA` | albumes/config | `0.75` | Clothes similarity when faces match (`--umbral-ropa-cara`) |
| `UMBRAL_CARA_MISMA` / `UMBRAL_CARA_DISTINTA` | albumes/config | `0.45` / `0.25` | Same person / different person (veto); calibrate with `--calibrar` |
| `K_VECINOS` | albumes/config | `30` | Clothes neighbours considered per image when grouping |
| `MIN_ALBUM` | albumes/config | `2` | Minimum images per album (`--min-album`) |

## Models Used

- **CLIP**: `openai/clip-vit-base-patch32` — vision embeddings
- **CLAP**: `HTSAT-tiny` (via `laion_clap`) — audio embeddings, initialized with `enable_fusion=False`

- **YOLO11n-pose** (`ultralytics`, AGPL) — person boxes + 17 COCO keypoints (albums)
- **InsightFace `buffalo_l`** (ArcFace on `onnxruntime`, non-commercial weights) — face embeddings (albums); on macOS `insightface` usually builds from source: needs Xcode CLT + `Cython`, Python 3.10–3.12

All models run on GPU (`cuda`) if available, falling back to CPU automatically.
