"""
Extraccion de senales por imagen (R2): persona protagonista + pose (YOLO-pose), cara (InsightFace
ArcFace sobre el recorte de la protagonista), ropa (CLIP del recorte) y escena (CLIP de la imagen).
Los modelos se cargan la primera vez que se necesitan.
"""
import os

import numpy as np

from albumes import config
from albumes.entidades import (
    SenalesImagen, HOMBRO_I, HOMBRO_D, CADERA_I, CADERA_D,
)


def _normalizar(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def normalizar_keypoints(xy, conf, bbox):
    """
    Keypoints (17, 2) en pixeles -> coordenadas relativas al centro del cuerpo y escaladas por el
    torso, para comparar posturas sin importar la posicion ni el tamano de la persona en la foto.
    """
    xy = np.asarray(xy, dtype=np.float32)
    visibles = np.asarray(conf, dtype=np.float32) >= config.MIN_CONF_KP
    x1, y1, x2, y2 = bbox

    def punto_medio(a, b):
        return (xy[a] + xy[b]) / 2 if visibles[a] and visibles[b] else None

    cadera = punto_medio(CADERA_I, CADERA_D)
    hombros = punto_medio(HOMBRO_I, HOMBRO_D)
    if cadera is not None:
        centro = cadera
    elif hombros is not None:
        centro = hombros
    else:
        centro = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)

    if cadera is not None and hombros is not None and np.linalg.norm(hombros - cadera) > 1:
        escala = float(np.linalg.norm(hombros - cadera))
    else:
        escala = max(float(y2 - y1), 1.0) / 3.0  # torso ~ un tercio de la altura del cuerpo

    normalizados = (xy - centro) / escala
    normalizados[~visibles] = 0.0
    return normalizados.astype(np.float16), visibles


class ExtractorSenales:
    def __init__(self):
        import torch

        self.dispositivo = config.dispositivo()
        torch.set_num_threads(os.cpu_count() or 1)
        self._clip_model = None
        self._clip_processor = None
        self._pose = None
        self._caras = None

    # ---------------- carga perezosa ----------------
    def _cargar_clip(self):
        if self._clip_model is None:
            from transformers import CLIPModel, CLIPProcessor

            print("Cargando CLIP...")
            self._clip_model = CLIPModel.from_pretrained(config.MODEL_CLIP).to(self.dispositivo)
            self._clip_model.eval()
            self._clip_processor = CLIPProcessor.from_pretrained(config.MODEL_CLIP)

    def _cargar_pose(self):
        if self._pose is None:
            from ultralytics import YOLO

            print("Cargando YOLO-pose...")
            self._pose = YOLO(config.MODELO_POSE)

    def _cargar_caras(self):
        if self._caras is None:
            from insightface.app import FaceAnalysis

            print("Cargando InsightFace...")
            usa_gpu = self.dispositivo == "cuda"
            proveedores = ["CUDAExecutionProvider", "CPUExecutionProvider"] if usa_gpu else ["CPUExecutionProvider"]
            self._caras = FaceAnalysis(
                name=config.MODELO_CARA,
                allowed_modules=["detection", "recognition"],
                providers=proveedores,
            )
            self._caras.prepare(ctx_id=0 if usa_gpu else -1, det_size=config.DET_SIZE_CARA)

    def cargar_modelos(self):
        self._cargar_clip()
        self._cargar_pose()
        self._cargar_caras()

    # ---------------- inferencia ----------------
    def _clip(self, imagenes):
        import torch

        entradas = self._clip_processor(images=imagenes, return_tensors="pt").to(self.dispositivo)
        with torch.no_grad():
            salida = self._clip_model.get_image_features(**entradas)
        # Segun la version de transformers devuelve un tensor o un ModelOutput (mismo ajuste que ia_video_service.py)
        tensor = salida if isinstance(salida, torch.Tensor) else getattr(salida, "pooler_output", None)
        if tensor is None:
            tensor = salida[0]
        emb = tensor.detach().cpu().numpy().astype(np.float32)
        return [_normalizar(e) for e in emb]

    def _protagonista(self, imagen):
        """(bbox, keypoints_xy, keypoints_conf) de la persona de mayor area, o None."""
        resultado = self._pose.predict(imagen, verbose=False, device=self.dispositivo)[0]
        if resultado.boxes is None or len(resultado.boxes) == 0:
            return None
        cajas = resultado.boxes.xyxy.cpu().numpy()
        confs = resultado.boxes.conf.cpu().numpy()
        validas = [i for i in range(len(cajas)) if confs[i] >= config.MIN_CONF_PERSONA]
        if not validas:
            return None
        areas = {i: (cajas[i][2] - cajas[i][0]) * (cajas[i][3] - cajas[i][1]) for i in validas}
        mejor = max(validas, key=areas.get)
        kps = resultado.keypoints
        if kps is None or kps.xy is None:
            return tuple(float(c) for c in cajas[mejor]), None, None
        xy = kps.xy.cpu().numpy()[mejor]
        conf = kps.conf.cpu().numpy()[mejor] if kps.conf is not None else np.ones(len(xy), dtype=np.float32)
        return tuple(float(c) for c in cajas[mejor]), xy, conf

    def _recorte(self, imagen, bbox):
        """Recorte del bbox ampliado MARGEN_RECORTE por lado; devuelve (recorte, (ox, oy))."""
        x1, y1, x2, y2 = bbox
        mx = (x2 - x1) * config.MARGEN_RECORTE
        my = (y2 - y1) * config.MARGEN_RECORTE
        cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        cx2, cy2 = min(imagen.width, int(x2 + mx)), min(imagen.height, int(y2 + my))
        return imagen.crop((cx1, cy1, cx2, cy2)), (cx1, cy1)

    def _cara(self, recorte, origen, bbox):
        """Embedding de la cara mas grande cuyo centro cae dentro del bbox de la protagonista."""
        import cv2

        bgr = cv2.cvtColor(np.asarray(recorte), cv2.COLOR_RGB2BGR)
        ox, oy = origen
        x1, y1, x2, y2 = bbox
        mejor, mejor_area = None, 0.0
        for cara in self._caras.get(bgr):
            fx1, fy1, fx2, fy2 = cara.bbox
            ancho, alto = fx2 - fx1, fy2 - fy1
            if cara.det_score < config.MIN_CONF_CARA or min(ancho, alto) < config.MIN_LADO_CARA:
                continue
            cx, cy = ox + (fx1 + fx2) / 2, oy + (fy1 + fy2) / 2
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                continue
            if ancho * alto > mejor_area and cara.normed_embedding is not None:
                mejor, mejor_area = cara, ancho * alto
        return None if mejor is None else _normalizar(mejor.normed_embedding)

    def extraer(self, imagen, image_id, image_path) -> SenalesImagen:
        """Senales de una imagen ya abierta (PIL RGB, ver lectura.abrir_imagen)."""
        self.cargar_modelos()
        senales = SenalesImagen(image_id=image_id, image_path=image_path)

        protagonista = self._protagonista(imagen)
        if protagonista is None:
            senales.escena = self._clip([imagen])[0].astype(np.float16)
            return senales

        bbox, xy, conf = protagonista
        senales.tiene_persona = True
        senales.bbox = bbox
        area_img = float(imagen.width * imagen.height) or 1.0
        senales.area_relativa = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / area_img
        if xy is not None:
            senales.keypoints, senales.visibles = normalizar_keypoints(xy, conf, bbox)

        recorte, origen = self._recorte(imagen, bbox)
        ropa, escena = self._clip([recorte, imagen])
        senales.ropa = ropa.astype(np.float16)
        senales.escena = escena.astype(np.float16)

        cara = self._cara(recorte, origen, bbox)
        if cara is not None:
            senales.tiene_cara = True
            senales.cara = cara.astype(np.float16)
        return senales
