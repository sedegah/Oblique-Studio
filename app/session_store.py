from __future__ import annotations

import base64
import copy
import io
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .studio_engine import EditParams

PREVIEW_MAX_SIDE = 960
INTERACTIVE_MAX_SIDE = 480
MAX_OPEN_DOCS = 6
MAX_HISTORY = 50

@dataclass
class HistoryEntry:
    label: str
    params: dict[str, Any]
    timestamp: float = field(default_factory=time.time)

@dataclass
class SnapshotEntry:
    snap_id: str
    name: str
    params: dict[str, Any]
    image_data: str
    created_at: float = field(default_factory=time.time)

@dataclass
class ObliqueDocument:
    doc_id: str
    filename: str
    source_full: Image.Image
    source_preview: Image.Image
    source_interactive: Image.Image | None = None
    thumb_data: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    history: list[HistoryEntry] = field(default_factory=list)
    history_index: int = 0
    snapshots: list[SnapshotEntry] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def current_params(self) -> EditParams:
        return EditParams.from_dict(self.history[self.history_index].params)

    def commit(self, params: EditParams, label: str) -> None:
        param_dict = params.to_dict()
        if self.history and self.history[self.history_index].params == param_dict:
            return
        self.history = self.history[: self.history_index + 1]
        self.history.append(HistoryEntry(label=label, params=copy.deepcopy(param_dict)))
        if len(self.history) > MAX_HISTORY:
            self.history.pop(0)
        self.history_index = len(self.history) - 1

    def undo(self) -> EditParams:
        if self.history_index > 0:
            self.history_index -= 1
        return self.current_params

    def redo(self) -> EditParams:
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
        return self.current_params

    def jump_to(self, index: int) -> EditParams:
        if 0 <= index < len(self.history):
            self.history_index = index
        return self.current_params

    def add_snapshot(self, name: str, params: EditParams, image_data: str) -> SnapshotEntry:
        snap = SnapshotEntry(
            snap_id=uuid.uuid4().hex[:8],
            name=name.strip() or f"Snapshot {len(self.snapshots) + 1}",
            params=copy.deepcopy(params.to_dict()),
            image_data=image_data,
        )
        self.snapshots.append(snap)
        if len(self.snapshots) > 12:
            self.snapshots.pop(0)
        return snap

    def delete_snapshot(self, snap_id: str) -> bool:
        before = len(self.snapshots)
        self.snapshots = [s for s in self.snapshots if s.snap_id != snap_id]
        return len(self.snapshots) < before

    def get_snapshot(self, snap_id: str) -> SnapshotEntry | None:
        for s in self.snapshots:
            if s.snap_id == snap_id:
                return s
        return None

    def snapshots_payload(self) -> list[dict[str, Any]]:
        return [{"id": s.snap_id, "name": s.name} for s in self.snapshots]

    def history_payload(self) -> dict[str, Any]:
        return {
            "index": self.history_index,
            "can_undo": self.history_index > 0,
            "can_redo": self.history_index < len(self.history) - 1,
            "entries": [
                {"index": i, "label": e.label, "active": i == self.history_index}
                for i, e in enumerate(self.history)
            ],
        }

def _make_thumb_b64(img: Image.Image) -> str:
    th = img.copy()
    th.thumbnail((96, 96), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    th.save(buf, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

class DocumentStore:

    def __init__(self, max_docs: int = MAX_OPEN_DOCS) -> None:
        self._docs: OrderedDict[str, ObliqueDocument] = OrderedDict()
        self._max_docs = max_docs

    def create(self, filename: str, image: Image.Image, metadata: dict[str, str] | None = None) -> ObliqueDocument:
        full = image.convert("RGB")
        w, h = full.size
        if max(w, h) > PREVIEW_MAX_SIDE:
            scale = PREVIEW_MAX_SIDE / float(max(w, h))
            preview = full.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        else:
            preview = full.copy()

        pw, ph = preview.size
        if max(pw, ph) > INTERACTIVE_MAX_SIDE:
            iscale = INTERACTIVE_MAX_SIDE / float(max(pw, ph))
            interactive = preview.resize((max(1, int(round(pw * iscale))), max(1, int(round(ph * iscale)))), Image.Resampling.LANCZOS)
        else:
            interactive = preview.copy()

        doc_id = uuid.uuid4().hex[:12]
        doc = ObliqueDocument(
            doc_id=doc_id,
            filename=filename,
            source_full=full,
            source_preview=preview,
            source_interactive=interactive,
            thumb_data=_make_thumb_b64(preview),
            metadata=metadata or {},
            history=[HistoryEntry(label="Open Document", params=EditParams().to_dict())],
            history_index=0,
        )
        self._docs[doc_id] = doc
        self._docs.move_to_end(doc_id)
        while len(self._docs) > self._max_docs:
            self._docs.popitem(last=False)
        return doc

    def get(self, doc_id: str) -> ObliqueDocument | None:
        doc = self._docs.get(doc_id)
        if doc is not None:
            self._docs.move_to_end(doc_id)
        return doc

    def list_filmstrip(self) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": d.doc_id,
                "filename": d.filename,
                "thumb": d.thumb_data,
                "width": d.source_full.width,
                "height": d.source_full.height,
            }
            for d in self._docs.values()
        ]
