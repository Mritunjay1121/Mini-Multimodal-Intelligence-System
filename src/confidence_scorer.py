
import numpy as np
from typing import Dict, List


class ConfidenceScorer:
 

    def __init__(self, temperature: float = 1.5):
        self.temperature = float(temperature)
        print(f"  ✓ ConfidenceScorer initialized (T={self.temperature})\n")

    def _detect_cross_modal_conflict(self, features: Dict) -> Dict:
        clip_prof = float(features["clip"].get("professional_score", 0.0))
        quality = float(features["quality"].get("overall_quality_score", 0.5))

        conflict = clip_prof >= 0.9 and quality <= 0.5
        likely_cause = (
            "CLIP sees highly professional content but quality metrics flag technical issues. "
            "This often indicates artistic/lifestyle photography with intentional styling."
        )

        return {
            "conflict_detected": conflict,
            "clip_professional_score": clip_prof,
            "quality_overall_score": quality,
            "explanation": likely_cause if conflict else "No conflict detected",
        }

    def _apply_temperature_scaling(self, p: float) -> float:
        eps = 1e-7
        p = float(np.clip(p, eps, 1 - eps))
        logit = np.log(p / (1 - p))
        scaled_logit = logit / self.temperature
        calibrated = 1 / (1 + np.exp(-scaled_logit))
        return float(calibrated)

    def _detect_uncertainty_flags(
        self, features: Dict, llm_result: Dict, self_consistency: float, conflict_info: Dict
    ) -> List[str]:
        
        flags: List[str] = []

        # LLM self-consistency
        if self_consistency < 0.7:
            flags.append("Low LLM agreement across samples (<70%)")

        # Cross-modal conflict
        if conflict_info["conflict_detected"]:
            flags.append(
                f"Cross-modal conflict: CLIP={conflict_info['clip_professional_score']:.2f} "
                f"vs Quality={conflict_info['quality_overall_score']:.2f} "
                f"(likely artistic styling)"
            )

        # CLIP uncertainty
        clip = features["clip"]
        prof_score = float(clip.get("professional_score", 0.5))
        amat_score = float(clip.get("amateur_score", 0.5))
        if abs(prof_score - amat_score) < 0.1:
            flags.append("CLIP uncertain (professional vs amateur scores close)")

        # Quality flags (defensive)
        q = features["quality"]
        is_sharp = bool(q.get("is_sharp", False))
        has_artistic_blur = bool(q.get("has_artistic_blur", False))
        is_poor_quality_blur = bool(q.get("is_poor_quality_blur", False))
        brightness = float(q.get("brightness", 0.0))
        is_well_lit = bool(q.get("is_well_lit", False))
        clean_bg = bool(q.get("clean_background", True))
        edge_var = float(q.get("edge_variance", 0.0))
        overall_q = float(q.get("overall_quality_score", 0.5))

        if is_poor_quality_blur and not is_sharp:
            flags.append(f"True blur detected (score: {float(q.get('blur_score', 0.0)):.1f})")

        if not is_well_lit:
            flags.append(f"Poor lighting (brightness: {brightness:.1f})")

        if not clean_bg:
            flags.append(f"Background clutter (edge var: {edge_var:.1f})")

        if overall_q < 0.5:
            flags.append("Overall technical quality below threshold")

        return flags

    def _get_recommendation(self, conf: float, flags: List[str]) -> str:
        if conf > 0.85 and len(flags) == 0:
            return "High confidence - safe to auto-approve"
        if conf > 0.75:
            return "Moderate confidence - quick manual review recommended"
        if conf > 0.6:
            return "Low confidence - thorough manual review required"
        return "Very low confidence - expert human inspection needed"

    def calculate_combined_confidence(self, features: Dict, llm_result: Dict) -> Dict:
      

        # Extract signals defensively
        clip_conf = float(features["clip"].get("clip_confidence", 0.5))
        quality_score = float(features["quality"].get("overall_quality_score", 0.5))
        llm_conf = float(llm_result.get("confidence", 0.5))
        self_consistency = float(llm_result["metadata"].get("self_consistency_agreement", 1.0))

        # Feature agreement: CLIP says professional and quality is decent
        clip_professional = float(features["clip"].get("professional_score", 0.5)) > 0.5
        quality_good = quality_score > 0.6
        feature_agreement = 1.0 if clip_professional == quality_good else 0.6

        # Cross-modal conflict check
        conflict_info = self._detect_cross_modal_conflict(features)

        # Weighted combination
        weights = {
            "clip": 0.25,
            "quality": 0.20, 
            "llm": 0.30,
            "self_consistency": 0.15,
            "feature_agreement": 0.10,
        }

        raw_confidence = (
            weights["clip"] * clip_conf +
            weights["quality"] * quality_score +
            weights["llm"] * llm_conf +
            weights["self_consistency"] * self_consistency +
            weights["feature_agreement"] * feature_agreement
        )

        # Calibrate
        calibrated_confidence = self._apply_temperature_scaling(raw_confidence)

        # Conflict penalty (mild - CLIP is strong semantic signal)
        if conflict_info["conflict_detected"]:
            calibrated_confidence *= 0.9

        # Final flags and recommendation
        flags = self._detect_uncertainty_flags(
            features, llm_result, self_consistency, conflict_info
        )
        recommendation = self._get_recommendation(calibrated_confidence, flags)

        return {
            "combined_confidence": round(calibrated_confidence, 4),
            "raw_confidence": round(raw_confidence, 4),
            "individual_confidences": {
                "clip": round(clip_conf, 4),
                "quality": round(quality_score, 4),
                "llm": round(llm_conf, 4),
                "self_consistency": round(self_consistency, 4),
                "feature_agreement": round(feature_agreement, 4),
            },
            "confidence_weights": weights,
            "cross_modal_conflict": conflict_info,
            "uncertainty_flags": flags,
            "is_high_confidence": calibrated_confidence > 0.85,
            "recommendation": recommendation,
            "calibration_temperature": self.temperature,
        }
