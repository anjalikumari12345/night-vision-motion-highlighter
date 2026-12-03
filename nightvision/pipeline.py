"""Motion highlighting for dark, noisy video.

Pipeline: grayscale -> blur -> CLAHE -> frame subtraction -> threshold
-> morphology -> edge detection -> highlight on the original frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

EDGE_DETECTORS = ("sobel", "prewitt", "roberts", "laplacian", "canny", "canny+laplacian")


@dataclass
class Params:
    blur_ksize: int = 5          # Gaussian blur kernel (odd). 0 disables blur.
    use_clahe: bool = True
    clip_limit: float = 2.0      # CLAHE contrast cap
    tile_grid: int = 8           # CLAHE tiles per side
    frame_gap: int = 1           # compare with the frame this many steps back
    diff_thresh: int = 25        # motion threshold on the frame difference
    use_morph: bool = True
    morph_ksize: int = 3         # kernel for opening (noise removal)
    dilate_iter: int = 2         # dilation passes (gap filling)
    canny_low: int = 30
    canny_high: int = 90
    detector: str = "canny+laplacian"


def preprocess(frame: np.ndarray, p: Params) -> np.ndarray:
    """Grayscale, denoise and enhance contrast."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if p.blur_ksize >= 3:
        gray = cv2.GaussianBlur(gray, (p.blur_ksize, p.blur_ksize), 0)
    if p.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=p.clip_limit, tileGridSize=(p.tile_grid, p.tile_grid))
        gray = clahe.apply(gray)
    return gray


def motion_mask(prev_gray: np.ndarray, gray: np.ndarray, p: Params) -> np.ndarray:
    """Binary mask (0/255) of pixels that changed between two frames."""
    diff = cv2.absdiff(prev_gray, gray)
    _, mask = cv2.threshold(diff, p.diff_thresh, 255, cv2.THRESH_BINARY)
    if p.use_morph:
        kernel = np.ones((p.morph_ksize, p.morph_ksize), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # erosion then dilation
        if p.dilate_iter > 0:
            mask = cv2.dilate(mask, kernel, iterations=p.dilate_iter)
    return mask


def _binarise(magnitude: np.ndarray) -> np.ndarray:
    """Scale a gradient magnitude to 0..255 and threshold it with Otsu."""
    mag = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edges = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return edges


def detect_edges(gray: np.ndarray, detector: str, p: Params | None = None) -> np.ndarray:
    """Return a binary edge map (0/255) using the named detector."""
    p = p or Params()
    g = gray.astype(np.float32)
    if detector == "sobel":
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return _binarise(cv2.magnitude(gx, gy))
    if detector == "prewitt":
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
        gx, gy = cv2.filter2D(g, cv2.CV_32F, kx), cv2.filter2D(g, cv2.CV_32F, kx.T)
        return _binarise(cv2.magnitude(gx, gy))
    if detector == "roberts":
        k1 = np.array([[1, 0], [0, -1]], np.float32)
        k2 = np.array([[0, 1], [-1, 0]], np.float32)
        gx, gy = cv2.filter2D(g, cv2.CV_32F, k1), cv2.filter2D(g, cv2.CV_32F, k2)
        return _binarise(cv2.magnitude(gx, gy))
    if detector == "laplacian":
        return _binarise(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)))
    if detector == "canny":
        return cv2.Canny(gray, p.canny_low, p.canny_high)
    if detector == "canny+laplacian":
        canny = cv2.Canny(gray, p.canny_low, p.canny_high)
        lap = _binarise(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)))
        return cv2.bitwise_or(canny, lap)
    raise ValueError(f"unknown detector {detector!r}; choose from {EDGE_DETECTORS}")


def highlight(frame: np.ndarray, mask: np.ndarray, moving_edges: np.ndarray) -> np.ndarray:
    """Draw moving regions (green outline) and their edges (red) on the frame."""
    out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    out[moving_edges > 0] = (0, 0, 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 1)
    return out


class MotionHighlighter:
    """Feed frames one by one; get the highlighted frame and the motion mask."""

    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self._history: deque[np.ndarray] = deque(maxlen=max(1, self.p.frame_gap))

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (highlighted frame, motion mask, moving edges)."""
        gray = preprocess(frame, self.p)
        if len(self._history) < self._history.maxlen:
            self._history.append(gray)
            empty = np.zeros(gray.shape, np.uint8)
            return highlight(frame, empty, empty), empty, empty
        mask = motion_mask(self._history[0], gray, self.p)
        self._history.append(gray)
        edges = detect_edges(gray, self.p.detector, self.p)
        moving_edges = cv2.bitwise_and(edges, mask)
        return highlight(frame, mask, moving_edges), mask, moving_edges
