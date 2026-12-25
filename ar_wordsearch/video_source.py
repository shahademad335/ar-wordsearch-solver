from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

KIND_CAMERA = "camera"
KIND_STREAM = "stream"
KIND_VIDEO = "video"
KIND_IMAGES = "images"


def _natural_key(path: Path):
    import re

    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


class VideoSource:
    

    def __init__(
        self,
        source: Union[int, str],
        width: int = 1280,
        height: int = 720,
        loop: bool = True,
        fps: Optional[float] = None,
    ):
        self.source = source
        self.loop = loop
        self.requested_size = (width, height)
        self._cap: Optional[cv2.VideoCapture] = None
        self._images: List[Path] = []
        self._index = 0
        self.frame_count = 0  

        src = str(source).strip()
        if src.isdigit():
            self.kind = KIND_CAMERA
            self._open_camera(int(src), width, height, fps)
        elif src.lower().startswith(("http://", "https://", "rtsp://")):
            self.kind = KIND_STREAM
            self._cap = cv2.VideoCapture(src)
        else:
            path = Path(src)
            if not path.exists():
                raise FileNotFoundError(f"Source not found: {path}")
            if path.is_dir():
                self.kind = KIND_IMAGES
                self._images = sorted(
                    (p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS),
                    key=_natural_key,
                )
                if not self._images:
                    raise ValueError(f"No images found in folder: {path}")
            elif path.suffix.lower() in IMAGE_EXTS:
                self.kind = KIND_IMAGES
                self._images = [path]
            else:
                self.kind = KIND_VIDEO
                self._cap = cv2.VideoCapture(str(path))

        if self._cap is not None and not self._cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")

    def _open_camera(self, index: int, width: int, height: int, fps: Optional[float]):
        
        backends = [cv2.CAP_ANY]
        if platform.system() == "Windows":
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                if fps:
                    cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  
                self._cap = cap
                return
            cap.release()
        raise RuntimeError(
            f"Could not open camera {index}. Try another index (--source 1) "
            "or close other apps that use the camera (Zoom, Teams, browser)."
        )

    @property
    def is_static(self) -> bool:
        return self.kind == KIND_IMAGES

    @property
    def current_name(self) -> str:
        if self.kind == KIND_IMAGES:
            return self._images[(self._index - 1) % len(self._images)].name
        return str(self.source)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.kind == KIND_IMAGES:
            frame = self._read_image()
        else:
            ok, frame = self._cap.read()
            if not ok and self.kind == KIND_VIDEO and self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                frame = None
        if frame is None:
            return False, None
        self.frame_count += 1
        return True, frame

    def _read_image(self) -> Optional[np.ndarray]:
        if self._index >= len(self._images):
            if not self.loop:
                return None
            self._index = 0
        path = self._images[self._index]
        self._index += 1
        data = np.fromfile(str(path), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read image: {path}")
        return frame

    def previous(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.kind != KIND_IMAGES:
            return self.read()
        self._index = (self._index - 2) % len(self._images)
        return self.read()

    @property
    def size(self) -> Tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    @property
    def nominal_fps(self) -> float:
        if self._cap is None:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def __len__(self) -> int:
        if self.kind == KIND_IMAGES:
            return len(self._images)
        if self.kind == KIND_VIDEO:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self.read()
            if not ok:
                return
            yield frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"VideoSource(kind={self.kind!r}, source={self.source!r})"
