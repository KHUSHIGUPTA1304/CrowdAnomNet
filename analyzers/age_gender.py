"""
Age & Gender Analyzer
======================
Uses DeepFace to estimate age and gender from a cropped face image.
Runs fast with enforce_detection=False — graceful even for partial faces.
"""
import os

_deepface = None

def _get_deepface():
    global _deepface
    if _deepface is None:
        try:
            from deepface import DeepFace
            _deepface = DeepFace
        except ImportError:
            print("[AgeGender] deepface not installed. Run: pip install deepface")
    return _deepface


class AgeGenderAnalyzer:
    """Estimates age and gender for a cropped face image."""

    def __init__(self):
        df = _get_deepface()
        if df is None:
            print("[AgeGender] ⚠️ DeepFace not available — age/gender disabled.")
            self.available = False
        else:
            print("[AgeGender] ✅ DeepFace loaded for age/gender analysis.")
            self.available = True

    def analyze(self, image_path: str):
        """
        Analyze a face crop.
        Returns (age: int, gender: str) or (None, None) on failure.
        """
        if not self.available:
            return None, None
        if not image_path or not os.path.exists(image_path):
            return None, None

        DeepFace = _get_deepface()
        if DeepFace is None:
            return None, None

        try:
            results = DeepFace.analyze(
                img_path=image_path,
                actions=["age", "gender"],
                enforce_detection=False,
                detector_backend="opencv",
                silent=True,
            )
            # DeepFace returns a list; take the first face
            if isinstance(results, list):
                result = results[0]
            else:
                result = results

            age = int(result.get("age", 0))
            # DeepFace returns dict like {"Man": 0.9, "Woman": 0.1}
            gender_scores = result.get("gender", {})
            gender = max(gender_scores, key=gender_scores.get) if gender_scores else "Unknown"
            # Simplify label
            gender = "Male" if "man" in gender.lower() else "Female"

            return age, gender

        except Exception as e:
            print(f"[AgeGender] Analysis error: {e}")
            return None, None
