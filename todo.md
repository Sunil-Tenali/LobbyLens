# Embedding Dimension Mismatch - Semantically Correct Fix

## Analysis: What's Actually in the Database

From `events.jsonl`, **all old sightings are histogram-based** (`"embedding_source": "histogram"`):
```json
{"visitor_id": "Visitor-001", "embedding_source": "histogram", ...}
{"visitor_id": "Visitor-005", "embedding_source": "histogram", ...}
```

**The 256-dimensional values are NOT face embeddings.** They are HSV color histograms (8×8×4 bins = 256 features). They come from the fallback when faces can't be detected reliably.

## The Semantic Problem with Previous Fix

My padding approach was fundamentally wrong because:

| Aspect | Face Embedding (512) | Histogram (256) |
|--------|---------------------|-----------------|
| **Model** | Deep CNN (InsightFace buffalo_l) | Handcrafted HSV histogram |
| **Feature space** | Biometric identity space | Color appearance space |
| **Semantic meaning** | "Who is this person?" | "What color/texture is this person?" |
| **Transferability** | Cross-video, cross-dataset | Within-video only, lighting-dependent |
| **My padding error** | Mixing fundamentally incompatible spaces ❌ | Cosine similarity now meaningless |

Padding zeros to make histograms 512-dim doesn't magically align them with face embeddings—it just hides the incompatibility.

## Proposed Correct Solution

### Task 1: Extend VisitorEmbedding to carry metadata
**File**: `utils/recognizer.py` (lines 26-30)

- [ ] Add fields to `VisitorEmbedding` dataclass:
  - `embedding_type: str = "unknown"` (values: "face", "histogram", "unknown")
  - `model_name: str = "unknown"` (values: "buffalo_l", "hsv_histogram", "unknown")
  - `embedding_dim: int = 0` (values: 512 or 256)

- [ ] Update `_face_embedding()`:
  - Set `embedding_type="face"`
  - Set `model_name="buffalo_l"`
  - Set `embedding_dim=512`
  - Return metadata with embedding

- [ ] Update `_histogram_embedding()`:
  - Set `embedding_type="histogram"`
  - Set `model_name="hsv_histogram"`
  - Set `embedding_dim=256`
  - **REVERT padding to 256-dim only** (remove zero-padding from previous fix)

### Task 2: Separate embeddings in Track by type
**File**: `utils/tracker.py` (lines 42-65)

- [ ] Refactor `Track` dataclass:
  - Replace `avg_embedding: np.ndarray` with:
    - `face_embedding: Optional[np.ndarray] = None`
    - `face_model: str = "unknown"`
    - `appearance_embedding: Optional[np.ndarray] = None`
    - `appearance_model: str = "unknown"`
    - `appearance_dim: int = 0`
  - Remove `embedding_source` field (replaced by model_name)

- [ ] Update `Track.update()` method:
  - Accept `embedding_type`, `model_name`, and `embedding_dim` parameters
  - If face: update `face_embedding` and `face_model` only
  - If histogram: update `appearance_embedding`, `appearance_model`, and `appearance_dim` only
  - Never mix types in weighted averaging

- [ ] Update `Track.as_dict()`:
  - Include both `face_embedding` and `appearance_embedding` in output (nullable)
  - Include `face_model` and `appearance_model`

### Task 3: Semantic checking in safe_cosine_similarity
**File**: `utils/tracker.py` (lines 14-27)

- [ ] Add model compatibility check:
  - Accept parameters: `a_model: str` and `b_model: str`
  - Return -1.0 if `a_model != b_model` or `a_model == "unknown"`
  - Prevent cross-space comparisons (face vs histogram)
  - Keep dimension mismatch check (defensive)

### Task 4: Separate matching logic in _find_match
**File**: `utils/tracker.py` (lines 115-135)

- [ ] Rewrite `_find_match()` method:
  - If item is face embedding:
    - Only compare against `track.face_embedding` (not appearance)
    - Use `self.sim_threshold` for matching threshold
  - If item is histogram embedding:
    - Only compare against `track.appearance_embedding` (not face)
    - Use stricter threshold (0.40) for histogram
  - Always use IoU as secondary signal for spatial continuity
  - Never compare face-to-histogram

### Task 5: Handle database loading appropriately
**File**: `utils/db.py` (lines 109-120)

- [ ] Update `load_known_visitors()` method:
  - Load ONLY face embeddings with `model="buffalo_l"` and `dim=512`
  - Skip histogram records (they are not suitable for cross-video matching)
  - Add dimension validation: reject embeddings not exactly 512-dim
  - Log count of histogram-only records as "candidates for re-enrollment"

- [ ] Update database schema (migration optional):
  - Add `embedding_model TEXT` column to `visitors` table
  - Add `embedding_dim INTEGER` column to track dimension
  - Record source model on upsert

### Task 6: Update VisitorTracker initialization
**File**: `utils/tracker.py` (lines 73-98)

- [ ] Modify `__init__()` to handle new Track structure:
  - When loading known_visitors from database:
    - Set `face_embedding` from loaded vector
    - Set `face_model = "buffalo_l"`
    - Leave `appearance_embedding = None`
  - Initialize next_id correctly

### Task 7: Update tracker.update() method
**File**: `utils/tracker.py` (lines 142-160)

- [ ] Modify to pass metadata:
  - Extract `embedding_type`, `model_name`, `embedding_dim` from item
  - When creating new Track: set appropriate embedding fields
  - When updating existing Track: call `track.update()` with all metadata
  - Never allow type mixing in same track

## Implementation Order

1. ✅ **Task 1**: Extend VisitorEmbedding (add metadata fields)
2. ✅ **Task 2**: Separate Track embeddings (data structure)
3. ✅ **Task 3**: Add semantic checking (safe_cosine_similarity)
4. ✅ **Task 4**: Rewrite matching logic (_find_match)
5. ✅ **Task 5**: Update database loading (load_known_visitors)
6. ✅ **Task 6**: Fix tracker initialization (__init__)
7. ✅ **Task 7**: Update tracker.update() method

## Files to Modify

- [ ] `utils/recognizer.py` — Add metadata to VisitorEmbedding, revert histogram to 256-dim
- [ ] `utils/tracker.py` — Separate Track fields, semantic checking, separate matching logic
- [ ] `utils/db.py` — Load only face embeddings, mark histogram records

## Validation Checklist

- [ ] No padding or truncation of embeddings
- [ ] Face embeddings always 512-dim (buffalo_l)
- [ ] Histogram embeddings always 256-dim (no padding)
- [ ] safe_cosine_similarity checks model compatibility
- [ ] _find_match never compares face-to-histogram
- [ ] Old database records (256-dim histogram) don't cause crashes
- [ ] Debug logging shows embedding type, model, and dimension
- [ ] Track.as_dict() includes metadata for database storage
- [ ] known_visitors loaded only from face embeddings
- [ ] Histogram records logged as re-enrollment candidates
