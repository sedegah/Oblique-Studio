from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None

class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", wintypes.WCHAR * 128),
        ("VendorId", wintypes.UINT),
        ("DeviceId", wintypes.UINT),
        ("SubSysId", wintypes.UINT),
        ("Revision", wintypes.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", wintypes.UINT),
    ]

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

_BEST_DML_CACHE: tuple[int, str] | None = None

def _detect_best_dml_adapter() -> tuple[int, str]:
    global _BEST_DML_CACHE
    if _BEST_DML_CACHE is not None:
        return _BEST_DML_CACHE

    best_id = 0
    best_name = "DirectML GPU"
    best_score = -1

    try:
        dxgi = ctypes.windll.dxgi
        iid = _GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
        if hr == 0 and factory.value:
            vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
            release_factory = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])

            idx = 0
            while idx < 16:
                adapter = ctypes.c_void_p()
                if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0 or not adapter.value:
                    break
                a_vtbl = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1))(a_vtbl[10])
                release_adapter = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(a_vtbl[2])
                desc = _DXGI_ADAPTER_DESC1()
                if get_desc1(adapter, ctypes.byref(desc)) == 0:
                    is_software = bool(desc.Flags & 2)
                    if not is_software:
                        name = desc.Description.strip()
                        vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                        vendor_bonus = 100_000 if desc.VendorId in (0x10DE, 0x1002) else 0
                        score = vendor_bonus + vram_mb
                        if score > best_score:
                            best_score = score
                            best_id = idx
                            best_name = name
                release_adapter(adapter)
                idx += 1
            release_factory(factory)
    except Exception:
        pass

    _BEST_DML_CACHE = (best_id, best_name)
    return _BEST_DML_CACHE

def ort_available() -> bool:
    return ort is not None

def get_best_providers() -> list[Any]:
    if ort is None:
        return []
    avail = set(ort.get_available_providers())
    ordered: list[Any] = []
    if "DmlExecutionProvider" in avail:
        dev_id, _ = _detect_best_dml_adapter()
        ordered.append(("DmlExecutionProvider", {"device_id": dev_id}))
    if "CUDAExecutionProvider" in avail:
        ordered.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in avail or not ordered:
        ordered.append("CPUExecutionProvider")
    return ordered

def active_provider_label() -> str | None:
    if ort is None:
        return None
    avail = set(ort.get_available_providers())
    if "DmlExecutionProvider" in avail:
        _, name = _detect_best_dml_adapter()
        return f"DirectML: {name}"
    if "CUDAExecutionProvider" in avail:
        return "ONNX CUDA (GPU)"
    return "ONNX CPU"

def _create_session(model_path: Path):
    if ort is None:
        raise RuntimeError("onnxruntime is not installed.")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=get_best_providers())

def _hann_window_2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1].astype(np.float32)
    wx = np.hanning(w + 2)[1:-1].astype(np.float32)
    return np.maximum(wy[:, None] * wx[None, :], 1e-3)[..., None]

class OnnxRealESRGAN:

    def __init__(self, weights_path: Path, scale: int = 4) -> None:
        self.session = _create_session(weights_path)
        self.input_name = self.session.get_inputs()[0].name
        self.input_dtype = np.float16 if "float16" in self.session.get_inputs()[0].type else np.float32
        self.scale = scale

    def upscale(self, image: Image.Image, outscale: float = 2.0, tile_size: int = 384, tile_pad: int = 16) -> Image.Image:
        import math

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = rgb.shape
        s = self.scale

        if h <= tile_size and w <= tile_size:
            inp = rgb.transpose(2, 0, 1)[None, ...].astype(self.input_dtype)
            pred = self.session.run(None, {self.input_name: inp})[0][0].astype(np.float32)
            out = np.clip(pred.transpose(1, 2, 0), 0.0, 1.0)
        else:
            out = np.zeros((h * s, w * s, 3), dtype=np.float32)
            tiles_x = math.ceil(w / tile_size)
            tiles_y = math.ceil(h / tile_size)

            for y in range(tiles_y):
                for x in range(tiles_x):
                    ofs_x = x * tile_size
                    ofs_y = y * tile_size
                    input_start_x = ofs_x
                    input_end_x = min(ofs_x + tile_size, w)
                    input_start_y = ofs_y
                    input_end_y = min(ofs_y + tile_size, h)

                    pad_start_x = max(input_start_x - tile_pad, 0)
                    pad_end_x = min(input_end_x + tile_pad, w)
                    pad_start_y = max(input_start_y - tile_pad, 0)
                    pad_end_y = min(input_end_y + tile_pad, h)

                    patch = rgb[pad_start_y:pad_end_y, pad_start_x:pad_end_x, :].transpose(2, 0, 1)[None, ...].astype(self.input_dtype)
                    pred = self.session.run(None, {self.input_name: patch})[0][0].astype(np.float32)
                    pred_hwc = np.clip(pred.transpose(1, 2, 0), 0.0, 1.0)

                    out_start_x = input_start_x * s
                    out_end_x = input_end_x * s
                    out_start_y = input_start_y * s
                    out_end_y = input_end_y * s

                    tile_start_x = (input_start_x - pad_start_x) * s
                    tile_end_x = (input_end_x - pad_start_x) * s
                    tile_start_y = (input_start_y - pad_start_y) * s
                    tile_end_y = (input_end_y - pad_start_y) * s

                    out[out_start_y:out_end_y, out_start_x:out_end_x, :] = pred_hwc[
                        tile_start_y:tile_end_y, tile_start_x:tile_end_x, :
                    ]

        out_rgb = (out * 255.0).clip(0, 255).astype(np.uint8)
        result = Image.fromarray(out_rgb, mode="RGB")
        target_w = max(1, int(round(w * outscale)))
        target_h = max(1, int(round(h * outscale)))
        if (result.width, result.height) != (target_w, target_h):
            result = result.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return result

class OnnxCodeFormer:

    def __init__(self, weights_path: Path) -> None:
        self.session = _create_session(weights_path)
        self.inputs = self.session.get_inputs()
        self.img_name = self.inputs[0].name
        self.img_dtype = np.float16 if "float16" in self.inputs[0].type else np.float32
        self.w_name = self.inputs[1].name if len(self.inputs) > 1 else None
        self.w_dtype = (
            (np.float16 if "float16" in self.inputs[1].type else np.float32) if len(self.inputs) > 1 else np.float32
        )

    def restore_face_rgb(self, face_rgb_512: np.ndarray, fidelity: float = 0.65) -> np.ndarray:
        arr = (face_rgb_512.astype(np.float32) / 255.0 - 0.5) / 0.5
        inp = arr.transpose(2, 0, 1)[None, ...].astype(self.img_dtype)
        feed: dict[str, Any] = {self.img_name: inp}
        if self.w_name is not None:
            feed[self.w_name] = np.array([float(np.clip(fidelity, 0.0, 1.0))], dtype=self.w_dtype)
        out = self.session.run(None, feed)[0][0].astype(np.float32)
        out_np = ((out.transpose(1, 2, 0) * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
        return out_np

class OnnxObliqueNet:

    def __init__(self, weights_path: Path) -> None:
        self.session = _create_session(weights_path)
        self.inputs = self.session.get_inputs()
        self.img_name = self.inputs[0].name
        self.img_dtype = np.float16 if "float16" in self.inputs[0].type else np.float32
        self.cond_name = self.inputs[1].name if len(self.inputs) > 1 else None

    def enhance(self, image: Image.Image, clarity: float, lowlight: float, tile_size: int = 512, overlap: int = 48) -> Image.Image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = rgb.shape
        cond = np.array([[clarity, lowlight]], dtype=self.img_dtype)

        def _run_tile(tile: np.ndarray) -> np.ndarray:
            feed: dict[str, Any] = {self.img_name: tile.transpose(2, 0, 1)[None, ...].astype(self.img_dtype)}
            if self.cond_name is not None:
                feed[self.cond_name] = cond
            pred = self.session.run(None, feed)[0][0].astype(np.float32)
            return np.clip(pred.transpose(1, 2, 0), 0.0, 1.0)

        if h <= tile_size and w <= tile_size:
            out = _run_tile(rgb)
        else:
            out = np.zeros_like(rgb)
            weight = np.zeros((h, w, 1), dtype=np.float32)
            stride = tile_size - overlap
            win_full = _hann_window_2d(tile_size, tile_size)
            ys = list(range(0, max(1, h - tile_size + 1), stride))
            if ys[-1] + tile_size < h:
                ys.append(max(0, h - tile_size))
            xs = list(range(0, max(1, w - tile_size + 1), stride))
            if xs[-1] + tile_size < w:
                xs.append(max(0, w - tile_size))
            for y in ys:
                y2 = min(y + tile_size, h)
                for x in xs:
                    x2 = min(x + tile_size, w)
                    pred = _run_tile(rgb[y:y2, x:x2, :])
                    wp = win_full[: y2 - y, : x2 - x, :]
                    out[y:y2, x:x2, :] += pred * wp
                    weight[y:y2, x:x2, :] += wp
            out = np.clip(out / np.maximum(weight, 1e-6), 0.0, 1.0)

        return Image.fromarray((out * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")
