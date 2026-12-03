"""Frame quality measurement and low-light enhancement.

Night / indoor footage from phone cameras is dark and noisy, which is the main reason YOLO and the
face detector miss people. When the mean luma drops below a threshold (with hysteresis so it does
not flicker), frames sent to the *detectors* get adaptive gamma + CLAHE on the L channel. The
recorded / displayed footage stays untouched (evidence integrity).
"""
import cv2
import numpy as np


def measure(img: np.ndarray) -> tuple[float, float]:
    """(mean luma 0..255, sharpness = variance of Laplacian) on a 160-px-wide thumbnail (fast)."""
    h, w = img.shape[:2]
    scale = 160.0 / max(w, 1)
    small = cv2.resize(img, (160, max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if w > 160 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var())


class LowLightEnhancer:
    def __init__(self, enter: float = 70.0, leave: float = 85.0, enabled: bool = True) -> None:
        self.enter, self.leave, self.enabled = enter, leave, enabled
        self.active = False
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._lut_cache: dict[int, np.ndarray] = {}

    def update(self, brightness: float) -> bool:
        if self.active and brightness > self.leave:
            self.active = False
        elif not self.active and brightness < self.enter:
            self.active = True
        return self.active

    def _gamma_lut(self, brightness: float) -> np.ndarray:
        # target mean ~110: gamma = log(110/255)/log(mean/255), clamped
        b = int(max(5, min(brightness, 250)))
        if b not in self._lut_cache:
            g = float(np.clip(np.log(110 / 255) / np.log(b / 255), 0.35, 1.0))
            self._lut_cache[b] = np.array([((i / 255.0) ** g) * 255 for i in range(256)], dtype=np.uint8)
        return self._lut_cache[b]

    def __call__(self, img: np.ndarray, brightness: float) -> tuple[np.ndarray, bool]:
        """Returns (frame for detectors, enhanced?)."""
        if not self.enabled or not self.update(brightness):
            return img, False
        img = cv2.LUT(img, self._gamma_lut(brightness))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if brightness < 40:  # very dark: sensor noise dominates, denoise lightly
            img = cv2.bilateralFilter(img, 5, 40, 5)
        return img, True
