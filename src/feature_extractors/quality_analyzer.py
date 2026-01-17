

import cv2
import numpy as np
from typing import Dict


class QualityAnalyzer:


    def __init__(self, config: Dict):
        thr = config.get("thresholds", {})
        self.blur_threshold = float(thr.get("blur_threshold", 100.0))
        self.brightness_min = float(thr.get("brightness_min", 50.0))
        self.brightness_max = float(thr.get("brightness_max", 200.0))
        self.contrast_threshold = float(thr.get("contrast_threshold", 40.0))
        self.edge_variance_threshold = float(thr.get("edge_variance_threshold", 30.0))

        print("  ✓ QualityAnalyzer initialized")
        print(f"    blur_threshold={self.blur_threshold}")
        print(f"    brightness=[{self.brightness_min}, {self.brightness_max}]")
        print(f"    contrast_threshold={self.contrast_threshold}")
        print(f"    edge_variance_threshold={self.edge_variance_threshold}\n")

    def _read_image(self, image_path: str):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to read image: {image_path}")
        return img

    def _compute_brightness_contrast(self, gray: np.ndarray) -> Dict:
        mean = float(np.mean(gray))
        std = float(np.std(gray))
        is_well_lit = self.brightness_min <= mean <= self.brightness_max
        is_high_contrast = std >= self.contrast_threshold
        return {
            "brightness": mean,
            "contrast": std,
            "is_well_lit": is_well_lit,
            "is_high_contrast": is_high_contrast,
        }

    def _compute_background_clutter(self, gray: np.ndarray) -> Dict:
        edges = cv2.Canny(gray, 100, 200)
        edge_var = float(np.var(edges))
        clean_background = edge_var < self.edge_variance_threshold
        return {
            "edge_variance": edge_var,
            "clean_background": clean_background,
        }

    def _saliency_aware_blur(self, gray: np.ndarray) -> Dict:
       

        h, w = gray.shape
        global_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Central 50% region as proxy for subject
        ch0, ch1 = int(h * 0.25), int(h * 0.75)
        cw0, cw1 = int(w * 0.25), int(w * 0.75)
        center = gray[ch0:ch1, cw0:cw1]
        center_var = float(cv2.Laplacian(center, cv2.CV_64F).var())

        # Heuristics
        is_center_sharp = center_var >= self.blur_threshold
        is_global_sharp = global_var >= self.blur_threshold

        # True bad blur: everything is soft
        is_poor_quality_blur = (not is_center_sharp) and (not is_global_sharp)

        # Artistic bokeh: center sharp but background softer
        has_artistic_blur = is_center_sharp and (center_var > global_var * 1.3)

        # Final flag: treat artistic blur as acceptable
        is_sharp_effective = is_center_sharp or is_global_sharp

        return {
            "blur_score_global": global_var,
            "blur_score_center": center_var,
            "is_center_sharp": is_center_sharp,
            "is_global_sharp": is_global_sharp,
            "is_sharp_effective": is_sharp_effective and not is_poor_quality_blur,
            "has_artistic_blur": has_artistic_blur,
            "is_poor_quality_blur": is_poor_quality_blur,
        }

    def extract(self, image_path: str) -> Dict:
       

        img = self._read_image(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        blur_info = self._saliency_aware_blur(gray)
        bc_info = self._compute_brightness_contrast(gray)
        clutter_info = self._compute_background_clutter(gray)

        # Score components in [0,1]
        sharp_score = 1.0 if blur_info["is_sharp_effective"] else 0.3 if blur_info["has_artistic_blur"] else 0.0
        light_score = 1.0 if bc_info["is_well_lit"] else 0.4
        contrast_score = 1.0 if bc_info["is_high_contrast"] else 0.5
        background_score = 1.0 if clutter_info["clean_background"] else 0.4

        # Weighted average; keep weights simple and interpretable
        overall = (
            0.4 * sharp_score +
            0.25 * light_score +
            0.15 * contrast_score +
            0.20 * background_score
        )

        return {
            "blur_score": blur_info["blur_score_center"],
            "blur_score_global": blur_info["blur_score_global"],
            "is_sharp": blur_info["is_sharp_effective"],
            "has_artistic_blur": blur_info["has_artistic_blur"],
            "is_poor_quality_blur": blur_info["is_poor_quality_blur"],

            "brightness": bc_info["brightness"],
            "is_well_lit": bc_info["is_well_lit"],
            "contrast": bc_info["contrast"],
            "is_high_contrast": bc_info["is_high_contrast"],

            "clean_background": clutter_info["clean_background"],
            "edge_variance": clutter_info["edge_variance"],

            "overall_quality_score": float(round(overall, 4)),
        }
