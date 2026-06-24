"""
Face Re-ID Analyzer
====================
Uses DeepFace face embeddings stored in SQLite to give each real person
a persistent `person_id` that survives across ByteTrack sessions and
system restarts. Same face = same ID, always.

Flow:
  1. crop face → DeepFace.represent() → 128-dim embedding
  2. Cosine similarity against all stored embeddings
  3. Match above threshold → returning person  (update DB)
  4. No match            → new person         (insert DB)
"""
import os
import threading
import numpy as np

from config import REID_SIMILARITY_THRESHOLD, REID_MODEL

# Lazy import so the module loads even if deepface isn't installed yet
_deepface = None

def _get_deepface():
    global _deepface
    if _deepface is None:
        try:
            from deepface import DeepFace
            _deepface = DeepFace
        except ImportError:
            print("[FaceReID] deepface not installed. Run: pip install deepface")
    return _deepface


def _cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class FaceReID:
    """
    Assigns stable person_ids via face embedding comparison.
    Thread-safe for background use — all DB writes happen here.
    """

    def __init__(self):
        # In-memory cache: {person_id: embedding_array}
        # Loaded fresh from DB at startup, updated on each identify() call.
        self._cache = {}
        # Lock serializes identify() calls across background threads.
        # Without this, two threads can simultaneously find no cache match and
        # both call create_person(), creating duplicate DB rows for the same person.
        self._lock = threading.Lock()
        self._load_cache()
        print(f"[FaceReID] Initialized. {len(self._cache)} known persons in registry.")

    def _load_cache(self):
        """Load all stored embeddings from DB into memory."""
        from database import get_all_embeddings
        entries = get_all_embeddings()
        self._cache = {pid: emb for pid, emb in entries}

    def get_embedding(self, image_path: str):
        """Get a face embedding from an image. Returns list or None."""
        DeepFace = _get_deepface()
        if DeepFace is None or not image_path or not os.path.exists(image_path):
            return None
        try:
            result = DeepFace.represent(
                img_path=image_path,
                model_name=REID_MODEL,
                enforce_detection=False,  # Don't crash if face not clearly detected
                detector_backend="opencv",
            )
            if result and isinstance(result, list):
                return result[0].get("embedding")
            return None
        except Exception as e:
            print(f"[FaceReID] Embedding error: {e}")
            return None

    def identify(self, image_path: str, face_path=None, age=None,
                 gender=None, mask_status=None) -> tuple[int, bool]:
        """
        Given a face crop image path, return the stable person_id.
        Creates a new person entry if no match found.

        Thread-safe: serialized via self._lock to prevent two threads
        simultaneously finding no cache match and creating duplicate persons.
        """
        from database import create_person, update_person

        embedding = self.get_embedding(image_path)

        if embedding is None:
            # Can't compute embedding — create a new person without Re-ID
            pid = create_person([], face_path=face_path, age=age,
                                gender=gender, mask_status=mask_status)
            print(f"[FaceReID] No embedding — new person P:{pid} (no Re-ID)")
            return pid, True

        with self._lock:
            # Compare against cached embeddings
            best_pid = None
            best_sim = -1.0
            for pid, stored_emb in self._cache.items():
                sim = _cosine_similarity(embedding, stored_emb)
                if sim > best_sim:
                    best_sim = sim
                    best_pid = pid

            if best_sim >= REID_SIMILARITY_THRESHOLD and best_pid is not None:
                # Returning person — delete redundant face crop to save space
                if face_path and os.path.exists(face_path):
                    try:
                        os.remove(face_path)
                    except Exception as e:
                        print(f"[FaceReID] Failed to delete redundant face crop: {e}")

                update_person(best_pid, face_path=None, age=age,
                              gender=gender, mask_status=mask_status)
                # Refresh cache entry
                self._cache[best_pid] = embedding
                print(f"[FaceReID] Returning person P:{best_pid} (sim={best_sim:.3f})")
                return best_pid, False
            else:
                # New person — insert while still holding lock to prevent duplicates
                pid = create_person(embedding, face_path=face_path, age=age,
                                    gender=gender, mask_status=mask_status)
                self._cache[pid] = embedding
                print(f"[FaceReID] New person P:{pid} (best_sim={best_sim:.3f})")
                return pid, True
