import os
import json
from typing import Dict, List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class LLMReasoner:

    def __init__(self, api_key: str = None, model: str = "gpt-4", num_samples: int = 3):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.num_samples = num_samples

        print("  ✓ LLMReasoner initialized")
        print(f"    model={model}, samples={num_samples}\n")

    def create_prompt(self, features: Dict, user_question: str | None) -> str:
        if not user_question:
            user_question = (
                "Assess whether this image is suitable for use as a professional "
                "product image for an e-commerce website."
            )

        clip = features["clip"]
        ocr = features["ocr"]
        q = features["quality"]

        prompt = f"""
You are an expert e-commerce image quality assessor. A user asked:

USER QUESTION: "{user_question}"

You DO NOT see the raw image. You ONLY see pre-extracted features from computer vision models.
You must base your reasoning STRICTLY on these features.

━━━━━━━━━━ CLIP SEMANTIC ANALYSIS ━━━━━━━━━━
{json.dumps(clip, indent=2)}

Important CLIP signals:
- professional_score: {clip.get("professional_score", 0.0)} (0-1, >0.7 means clearly professional)
- amateur_score: {clip.get("amateur_score", 0.0)}
- top_concept: "{clip.get("top_concept", "")}"

━━━━━━━━━━ OCR TEXT DETECTION ━━━━━━━━━━
{json.dumps(ocr, indent=2)}

Important OCR signals:
- has_text: {ocr.get("has_text", False)}
- word_count: {ocr.get("word_count", 0)}

━━━━━━━━━━ QUALITY METRICS ━━━━━━━━━━
{json.dumps(q, indent=2)}

Important quality signals:
- is_sharp: {q.get("is_sharp", False)} (uses saliency-aware blur; center sharpness)
- has_artistic_blur: {q.get("has_artistic_blur", False)} (bokeh/background blur with sharp subject)
- is_poor_quality_blur: {q.get("is_poor_quality_blur", False)}
- brightness: {q.get("brightness", 0.0)}
- is_well_lit: {q.get("is_well_lit", False)}
- clean_background: {q.get("clean_background", False)}
- overall_quality_score: {q.get("overall_quality_score", 0.0)}

━━━━━━━━━━ REASONING RULES ━━━━━━━━━━
Follow these rules carefully:

1. PROFESSIONAL SEMANTICS:
   - If professional_score > 0.8, treat the styling as clearly professional.
   - If professional_score > 0.9 and amateur_score is low, the image content and composition
     are strongly aligned with professional product photography.

2. ARTISTIC BLUR vs BAD BLUR:
   - If has_artistic_blur is true and is_poor_quality_blur is false:
       → This is likely intentional bokeh or lifestyle styling, common in professional photos.
       → DO NOT penalize this as "blurry" or "unprofessional".
   - Only treat blur as a serious issue when is_poor_quality_blur is true and is_sharp is false.

3. CONFLICT RESOLUTION (CLIP vs QUALITY):
   - If professional_score > 0.9 but overall_quality_score < 0.5:
       → Assume the image is semantically very professional but may have minor technical issues.
       → Focus on whether these issues would realistically block e-commerce use.
       → Lean towards "Suitable" unless there are severe issues (e.g., product unreadable, very dark).

4. BACKGROUND:
   - clean_background = true is ideal for catalog.
   - If clean_background = false but professional_score is high, this might be lifestyle photography.
     In that case, mark background as "styled", not "cluttered", unless it truly hides the product.

5. FINAL VERDICT GUIDELINES:
   - "Suitable" if:
       * professional_score >= 0.7 AND
       * NOT is_poor_quality_blur AND
       * product appears visible and lighting is not terrible.
   - "Not suitable" if:
       * is_poor_quality_blur OR
       * product likely unclear / very dark / very cluttered.

━━━━━━━━━━ OUTPUT FORMAT ━━━━━━━━━━
Return ONLY a JSON object with:

- "image_quality_score": float in [0,1]
- "issues_detected": list[str]
- "detected_objects": list[str]
- "text_detected": list[str]
- "llm_reasoning_summary": short paragraph (2–3 sentences)
- "final_verdict": exactly "Suitable" or "Not suitable"
- "confidence": float in [0,1]

Be especially explicit about:
- Whether blur is artistic or truly harmful.
- How you resolved any conflict between CLIP (style) and quality metrics.
        """.strip()

        return prompt

    def reason(self, features: Dict, user_question: str | None = None) -> Dict:
        prompt = self.create_prompt(features, user_question)
        responses: List[Dict] = []

        print(f"  Running LLM reasoning with {self.num_samples} samples...")

        for i in range(self.num_samples):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an e-commerce image quality expert. "
                                "Always respond with VALID JSON only, no markdown."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                    max_tokens=900,
                )
                content = resp.choices[0].message.content.strip()
                if content.startswith("```"):
                    lines = [ln for ln in content.splitlines() if not ln.strip().startswith("```")]
                    content = "\n".join(lines).strip()
                parsed = json.loads(content)
                responses.append(parsed)
                print(f"    ✓ sample {i+1} OK")
            except Exception as e:
                print(f"    ✗ sample {i+1} failed: {e}")

        if not responses:
            raise RuntimeError("All LLM calls failed")

        return self._aggregate_responses(responses)

    def _aggregate_responses(self, responses: List[Dict]) -> Dict:
        verdicts = [r.get("final_verdict", "Not suitable") for r in responses]
        scores = [float(r.get("image_quality_score", 0.5)) for r in responses]
        confs = [float(r.get("confidence", 0.5)) for r in responses]

        # majority vote
        counts: Dict[str, int] = {}
        for v in verdicts:
            counts[v] = counts.get(v, 0) + 1
        final_verdict = max(counts, key=counts.get)
        agreement = counts[final_verdict] / len(verdicts)

        avg_score = sum(scores) / len(scores)
        avg_conf = sum(confs) / len(confs)

        issues = list({iss for r in responses for iss in r.get("issues_detected", [])})
        objects = list({o for r in responses for o in r.get("detected_objects", [])})
        text = list({t for r in responses for t in r.get("text_detected", [])})

        reasoning = responses[0].get("llm_reasoning_summary", "")

        return {
            "image_quality_score": round(avg_score, 4),
            "issues_detected": issues,
            "detected_objects": objects,
            "text_detected": text,
            "llm_reasoning_summary": reasoning,
            "final_verdict": final_verdict,
            "confidence": round(avg_conf, 4),
            "metadata": {
                "self_consistency_agreement": round(agreement, 4),
                "num_samples": len(responses),
                "all_verdicts": verdicts,
                "verdict_distribution": counts,
            },
        }
