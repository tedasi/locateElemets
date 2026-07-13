"""
Fase 3 - Tracking multi-objeto basado en IoU (IoU Tracker + tolerancia a frames perdidos).

Referencia del método: Bochinski et al., "High-Speed Tracking-by-Detection Without
Using Image Information" (AVSS 2017) y su extensión V-IOU (AVSS 2018).
https://github.com/bochinski/iou-tracker

Este módulo NO usa apariencia visual ni filtro de Kalman: asocia detecciones entre
frames consecutivos únicamente por solapamiento de área (IoU), agrupadas por clase.

Uso típico dentro del pipeline (Fase 2 -> Fase 3):

    tracker = IoUTracker(iou_threshold=0.3, max_lost=10)
    for frame_idx, detections in enumerate(detections_por_frame):
        tracks_activos = tracker.update(frame_idx, detections)
        # detections: lista de dicts {"box": (x1,y1,x2,y2), "class": str, "score": float}
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import itertools


def iou(box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float]) -> float:
    """Intersection over Union entre dos cajas (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


@dataclass
class Track:
    track_id: int
    class_name: str
    box: Tuple[float, float, float, float]
    first_frame: int
    last_frame: int
    lost_frames: int = 0
    status: str = "activo"          # nuevo | activo | perdido | finalizado
    history: List[Dict] = field(default_factory=list)

    def update_box(self, frame_idx: int, box: Tuple[float, float, float, float], score: float):
        self.box = box
        self.last_frame = frame_idx
        self.lost_frames = 0
        self.status = "activo"
        self.history.append({"frame": frame_idx, "box": box, "score": score})

    def mark_lost(self):
        self.lost_frames += 1
        self.status = "perdido"

    def finalize(self):
        self.status = "finalizado"


class IoUTracker:
    """
    Tracker por IoU con tolerancia a pérdidas temporales (oclusiones cortas).

    Parámetros
    ----------
    iou_threshold : float
        Umbral mínimo de IoU para considerar que una detección corresponde
        a un track existente. Valores típicos de referencia: 0.3-0.5.
        Un valor de 0.8 (como el propuesto inicialmente) es más estricto de
        lo habitual en la literatura y puede fragmentar tracks en vídeo con
        cámara en movimiento; se deja configurable, no como valor por defecto.
    max_lost : int
        Número máximo de frames consecutivos que un track puede estar sin
        coincidencia antes de finalizarse (gestiona oclusiones cortas).
    class_aware : bool
        Si True, solo se comparan detecciones y tracks de la misma clase
        (recomendado: evita fusionar, p. ej., una señal con un poste cercano).
    """

    def __init__(self, iou_threshold: float = 0.3, max_lost: int = 10,
                 class_aware: bool = True):
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self.class_aware = class_aware
        self.tracks: Dict[int, Track] = {}
        self._next_id = itertools.count(1)

    def update(self, frame_idx: int, detections: List[Dict]) -> List[Track]:
        """
        detections: lista de {"box": (x1,y1,x2,y2), "class": str, "score": float}
        Devuelve la lista de tracks activos tras procesar el frame.
        """
        unmatched_dets = list(range(len(detections)))
        matched_track_ids = set()

        # Emparejamiento greedy: para cada track, buscar la detección con mayor IoU
        for track_id, track in list(self.tracks.items()):
            if track.status == "finalizado":
                continue

            best_iou = 0.0
            best_det_idx: Optional[int] = None

            for det_idx in unmatched_dets:
                det = detections[det_idx]
                if self.class_aware and det["class"] != track.class_name:
                    continue
                score = iou(track.box, det["box"])
                if score > best_iou:
                    best_iou = score
                    best_det_idx = det_idx

            if best_det_idx is not None and best_iou >= self.iou_threshold:
                det = detections[best_det_idx]
                track.update_box(frame_idx, det["box"], det["score"])
                unmatched_dets.remove(best_det_idx)
                matched_track_ids.add(track_id)
            else:
                track.mark_lost()
                if track.lost_frames > self.max_lost:
                    track.finalize()

        # Crear tracks nuevos para detecciones no emparejadas
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            new_id = next(self._next_id)
            self.tracks[new_id] = Track(
                track_id=new_id,
                class_name=det["class"],
                box=det["box"],
                first_frame=frame_idx,
                last_frame=frame_idx,
                status="nuevo",
                history=[{"frame": frame_idx, "box": det["box"], "score": det["score"]}],
            )

        # Devolver solo tracks no finalizados
        return [t for t in self.tracks.values() if t.status != "finalizado"]

    def export_tracks(self) -> List[Dict]:
        """Exporta todos los tracks (incluidos finalizados) a formato serializable."""
        return [
            {
                "track_id": t.track_id,
                "class": t.class_name,
                "first_frame": t.first_frame,
                "last_frame": t.last_frame,
                "status": t.status,
                "history": t.history,
            }
            for t in self.tracks.values()
        ]


if __name__ == "__main__":
    # Ejemplo mínimo de uso con detecciones simuladas de 3 frames
    frames_detections = [
        [{"box": (100, 100, 200, 200), "class": "signal", "score": 0.9}],
        [{"box": (105, 102, 205, 202), "class": "signal", "score": 0.88}],  # se mueve poco -> mismo track
        [{"box": (400, 400, 420, 420), "class": "balise", "score": 0.7}],   # objeto nuevo
    ]

    tracker = IoUTracker(iou_threshold=0.3, max_lost=5)
    for i, dets in enumerate(frames_detections):
        activos = tracker.update(i, dets)
        print(f"Frame {i}: tracks activos = {[t.track_id for t in activos]}")

    print(tracker.export_tracks())
