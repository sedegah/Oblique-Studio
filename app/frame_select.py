from __future__ import annotations

import base64
import io
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import FRAMES_DIR
from .intelligence import analyze_image_quality, hamming_distance


@dataclass
class VideoAsset:
    video_id: str
    filename: str
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    file_size_bytes: int = 0
    codec: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)
    scene_boundaries: list[int] = field(default_factory=list)

    def to_meta(self) -> dict[str, Any]:
        gcd = int(np.gcd(max(1, self.width), max(1, self.height)))
        return {
            "video_id": self.video_id,
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": f"{self.width // gcd}:{self.height // gcd}" if gcd else "16:9",
            "fps": round(self.fps, 2),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 2),
            "file_size_bytes": self.file_size_bytes,
            "codec": self.codec or "H.264 / Auto",
            "scene_boundaries": self.scene_boundaries,
        }


def _thumb_b64(rgb: np.ndarray, max_dim: int = 380, quality: int = 82) -> str:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=1)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _face_region_sharpness(rgb: np.ndarray, faces: list[dict[str, float]], fallback: float) -> float:
    if not faces:
        return fallback
    h, w = rgb.shape[:2]
    scores = []
    for f in faces:
        x0 = max(0, int(f["x"] * w))
        y0 = max(0, int(f["y"] * h))
        x1 = min(w, int((f["x"] + f["w"]) * w))
        y1 = min(h, int((f["y"] + f["h"]) * h))
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue
        crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        lv = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        scores.append(float(np.clip((np.log1p(lv) / np.log1p(800.0)) * 100.0, 0.0, 100.0)))
    return round(float(np.mean(scores)), 1) if scores else fallback


class VideoSessionStore:
    def __init__(self) -> None:
        self._videos: dict[str, VideoAsset] = {}
        self._load_projects()

    def _projects_path(self) -> Path:
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        return FRAMES_DIR / "projects.json"

    def _load_projects(self) -> None:
        p = self._projects_path()
        if not p.is_file():
            return
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
            for r in rows:
                vp = Path(r["path"])
                if not vp.is_file():
                    continue
                self._videos[r["video_id"]] = VideoAsset(
                    video_id=r["video_id"],
                    filename=r["filename"],
                    path=vp,
                    width=int(r["width"]),
                    height=int(r["height"]),
                    fps=float(r["fps"]),
                    frame_count=int(r["frame_count"]),
                    duration_sec=float(r["duration_sec"]),
                    file_size_bytes=int(r.get("file_size_bytes", 0)),
                    codec=str(r.get("codec", "")),
                    scene_boundaries=list(r.get("scene_boundaries", [])),
                )
        except Exception:
            pass

    def _save_projects(self) -> None:
        rows = [
            {
                "video_id": a.video_id,
                "filename": a.filename,
                "path": str(a.path),
                "width": a.width,
                "height": a.height,
                "fps": a.fps,
                "frame_count": a.frame_count,
                "duration_sec": a.duration_sec,
                "file_size_bytes": a.file_size_bytes,
                "codec": a.codec,
                "scene_boundaries": a.scene_boundaries,
            }
            for a in self._videos.values()
        ]
        self._projects_path().write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def list_videos(self) -> list[dict[str, Any]]:
        return [a.to_meta() for a in reversed(list(self._videos.values()))]

    def register_upload(self, raw_bytes: bytes, filename: str) -> VideoAsset:
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        vid = uuid.uuid4().hex[:12]
        ext = Path(filename).suffix.lower() or ".mp4"
        dest = FRAMES_DIR / f"{vid}{ext}"
        dest.write_bytes(raw_bytes)

        cap = cv2.VideoCapture(str(dest))
        if not cap.isOpened():
            dest.unlink(missing_ok=True)
            raise ValueError(f"Could not open video file: {filename}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.1 or fps > 240.0:
                fps = 30.0
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip("\x00 ")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frame_count <= 0:
                count = 0
                while cap.grab():
                    count += 1
                frame_count = max(1, count)
            duration_sec = frame_count / fps
        finally:
            cap.release()

        asset = VideoAsset(
            video_id=vid,
            filename=filename,
            path=dest,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
            file_size_bytes=len(raw_bytes),
            codec=codec or "Auto",
        )
        self._videos[vid] = asset
        self._save_projects()
        return asset

    def get(self, video_id: str) -> VideoAsset:
        if video_id not in self._videos:
            raise KeyError(f"Video session not found: {video_id}")
        return self._videos[video_id]

    def delete(self, video_id: str) -> None:
        asset = self._videos.pop(video_id, None)
        if asset is not None:
            try:
                asset.path.unlink(missing_ok=True)
            except Exception:
                pass
            self._save_projects()

    def read_frame_rgb(self, video_id: str, frame_index: int) -> tuple[np.ndarray, float]:
        asset = self.get(video_id)
        idx = int(np.clip(frame_index, 0, max(0, asset.frame_count - 1)))
        cap = cv2.VideoCapture(str(asset.path))
        if not cap.isOpened():
            raise RuntimeError("Failed to open video stream")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
                idx = 0
            if not ok or bgr is None:
                raise RuntimeError("Could not decode video frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            ts = pts_ms / 1000.0 if pts_ms > 0.0 else (idx / max(0.1, asset.fps))
            return rgb, round(ts, 3)
        finally:
            cap.release()

    def get_full_res_image(self, video_id: str, frame_index: int) -> tuple[Image.Image, float, str]:
        asset = self.get(video_id)
        rgb, ts = self.read_frame_rgb(video_id, frame_index)
        stem = Path(asset.filename).stem
        out_name = f"{stem}_f{frame_index:05d}_{ts:.2f}s.png"
        return Image.fromarray(rgb), ts, out_name

    def extract_candidates(
        self,
        video_id: str,
        mode: str = "smart",
        interval_sec: float = 1.0,
        max_frames: int = 24,
        dedupe: bool = True,
        in_frame: int = 0,
        out_frame: int | None = None,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        asset = self.get(video_id)
        cap = cv2.VideoCapture(str(asset.path))
        if not cap.isOpened():
            raise RuntimeError("Failed to open video stream")

        total = max(1, asset.frame_count)
        start_f = int(np.clip(in_frame, 0, total - 1))
        end_f = int(np.clip(out_frame if out_frame is not None else total - 1, start_f, total - 1))
        span = max(1, end_f - start_f + 1)
        max_frames = int(np.clip(max_frames, 4, 120))

        if mode == "interval":
            step = max(1, int(round(max(0.1, interval_sec) * asset.fps)))
            sample_indices = list(range(start_f, end_f + 1, step))[:max_frames]
        elif mode == "every":
            step = max(1, span // max_frames) if span > max_frames else 1
            sample_indices = list(range(start_f, end_f + 1, step))[:max_frames]
        else:
            probe_count = min(span, max(max_frames * 2, 54))
            sample_indices = sorted({int(round(i)) for i in np.linspace(start_f, end_f, probe_count)})

        w_cfg = weights or {}
        w_sharp = float(w_cfg.get("sharpness", 0.35))
        w_exp = float(w_cfg.get("exposure", 0.20))
        w_face = float(w_cfg.get("face", 0.25))
        w_comp = float(w_cfg.get("composition", 0.20))
        w_sum = max(0.01, w_sharp + w_exp + w_face + w_comp)

        candidates: list[dict[str, Any]] = []
        scene_boundaries: list[int] = [start_f]
        scene_id = 1
        prev_hist: np.ndarray | None = None
        prev_gray: np.ndarray | None = None

        try:
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = round(pts_ms / 1000.0 if pts_ms > 0.0 else (idx / max(0.1, asset.fps)), 2)

                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                is_new_scene = False
                if prev_hist is not None:
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    if corr < 0.80:
                        scene_id += 1
                        scene_boundaries.append(int(idx))
                        is_new_scene = True
                prev_hist = hist

                if mode == "scenes" and len(candidates) > 0 and not is_new_scene:
                    continue

                small_gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
                motion_score = 0.0
                if prev_gray is not None:
                    motion_score = round(float(np.mean(np.abs(small_gray.astype(np.float32) - prev_gray.astype(np.float32)))), 1)
                prev_gray = small_gray

                metrics = analyze_image_quality(rgb)
                face_sharp = _face_region_sharpness(rgb, metrics["faces"], metrics["sharpness"])
                combined_sharp = round(metrics["sharpness"] * 0.45 + face_sharp * 0.55, 1) if metrics["faces"] else metrics["sharpness"]
                face_quality = min(100.0, face_sharp + 15.0) if metrics["faces"] else 45.0
                weighted_score = round(
                    (
                        combined_sharp * w_sharp
                        + metrics["exposure_score"] * w_exp
                        + face_quality * w_face
                        + metrics["composition_score"] * w_comp
                    )
                    / w_sum,
                    1,
                )

                candidates.append(
                    {
                        "frame_index": int(idx),
                        "timestamp_sec": ts,
                        "scene_id": scene_id,
                        "sharpness": combined_sharp,
                        "face_sharpness": face_sharp,
                        "exposure_score": metrics["exposure_score"],
                        "composition_score": metrics["composition_score"],
                        "motion_score": motion_score,
                        "face_count": metrics["face_count"],
                        "quality_score": weighted_score,
                        "is_blurry": metrics["is_blurry"],
                        "verdict": metrics["verdict"],
                        "dhash": metrics["dhash"],
                        "thumb": _thumb_b64(rgb),
                    }
                )
        finally:
            cap.release()

        group_id = 0
        assigned: dict[int, int] = {}
        for i, c in enumerate(candidates):
            if i in assigned:
                continue
            group_id += 1
            assigned[i] = group_id
            for j in range(i + 1, len(candidates)):
                if j not in assigned and hamming_distance(c["dhash"], candidates[j]["dhash"]) <= 7:
                    assigned[j] = group_id
        for i, c in enumerate(candidates):
            c["similarity_group"] = assigned.get(i, i + 1)

        if mode == "smart":
            candidates.sort(key=lambda c: c["quality_score"], reverse=True)
            if dedupe:
                seen_groups: set[int] = set()
                unique: list[dict[str, Any]] = []
                for c in candidates:
                    if c["similarity_group"] not in seen_groups:
                        seen_groups.add(c["similarity_group"])
                        unique.append(c)
                candidates = unique
            candidates = candidates[:max_frames]
            for i, c in enumerate(candidates):
                c["is_best"] = i < min(6, max(1, len(candidates) // 3))
            candidates.sort(key=lambda c: c["frame_index"])
        else:
            top_scores = sorted([c["quality_score"] for c in candidates], reverse=True)
            cutoff = top_scores[min(len(top_scores) - 1, 4)] if top_scores else 80.0
            for c in candidates:
                c["is_best"] = c["quality_score"] >= cutoff and not c["is_blurry"]

        asset.scene_boundaries = scene_boundaries
        asset.candidates = candidates
        self._save_projects()
        return {
            "video_id": video_id,
            "mode": mode,
            "count": len(candidates),
            "scene_boundaries": scene_boundaries,
            "frames": candidates,
        }
