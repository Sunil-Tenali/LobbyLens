# Semantically Correct Embedding Fix - Implementation Plan

## Current Problems Identified

### 1. utils/recognizer.py
**Problem**: Histogram embeddings padded to 512-dim
- Line 95-111: `_histogram_embedding()` pads 256-dim histogram to 512-dim
- Line 26-30: `VisitorEmbedding` lacks metadata (embedding_type, model_name, embedding_dim)
- Multiple debug print statements (lines 85, 110)

**Fix**:
1. Extend `VisitorEmbedding` dataclass with metadata fields
2. Revert `_histogram_embedding()` to return ONLY 256-dim (remove padding)
3. Update `_face_embedding()` to set embedding_type="face", model_name="buffalo_l", embedding_dim=512
4. Update `_histogram_embedding()` to set embedding_type="histogram", model_name="hsv_histogram", embedding_dim=256
5. Remove per-embedding debug logging

### 2. utils/tracker.py
**Problems**:
- Line 14: `safe_cosine_similarity()` prints debug for every mismatch
- Line 42-65: `Track` dataclass has single `avg_embedding` (can't separate types)
- Line 115-135: `_find_match()` doesn't check embedding types semantically
- Multiple debug print statements

**Fix**:
1. Update `safe_cosine_similarity()` to be quiet (no prints), return Optional[float]
2. Refactor `Track` dataclass:
   - Remove `avg_embedding` and `embedding_source`
   - Add `face_embedding: Optional[np.ndarray] = None`
   - Add `face_model: str = "unknown"`
   - Add `appearance_embedding: Optional[np.ndarray] = None`
   - Add `appearance_model: str = "unknown"`
   - Add `appearance_dim: int = 0`
3. Add semantic compatibility check function
4. Rewrite `_find_match()` to:
   - Only compare face-to-face or histogram-to-histogram
   - Check model/type/dim compatibility
   - Use separate thresholds for face vs histogram
   - Use IoU only for within-frame continuity
5. Update `Track.update()` to handle both types separately
6. Update `Track.as_dict()` to output both embedding types
7. Update `__init__()` to initialize tracks correctly
8. Remove debug logging

### 3. utils/db.py
**Problems**:
- Line 26-43: Schema missing embedding_type, embedding_model, embedding_dim
- Line 109-120: `load_known_visitors()` loads all embeddings (should load only face)
- Line 122-140: `upsert_visitor()` saves all embeddings (should save only face)

**Fix**:
1. Update `create_tables()`:
   - Add `embedding_type TEXT` to visitors table (values: "face", "histogram")
   - Add `embedding_model TEXT` to visitors table (values: "buffalo_l", "hsv_histogram")
   - Add `embedding_dim INTEGER` to visitors table (values: 512, 256)
2. Update `load_known_visitors()`:
   - Query only rows where embedding_model='buffalo_l' and embedding_dim=512
   - Validate dimension is exactly 512 before loading
   - Log count of loaded face embeddings
3. Update `upsert_visitor()`:
   - Check if visitor has face_embedding before saving to database
   - Only save face embeddings (type="face", model="buffalo_l", dim=512)
   - Skip histogram-only tracks (not saved to DB)
   - Store embedding metadata
4. Add migration logic or fresh start capability

### 4. config.json
**Problem**: Missing specific threshold configuration
- Lines 11-12: Has generic embedding_similarity_threshold and iou_similarity_threshold
- Should have separate thresholds for face vs histogram

**Fix**:
1. Add `"face_similarity_threshold": 0.45`
2. Add `"histogram_similarity_threshold": 0.40` (stricter for appearance)
3. Rename or keep existing for backward compatibility

### 5. main.py
**Problem**: Minimal issue, but needs cleanup
- Lines 120-122: Logging about known_visitors
- Database loop should handle fresh DB gracefully

**Fix**:
1. Update logging to be clearer:
   - "Database created" or "Database loaded"
   - "Loaded N known face visitors"
   - "Processing started"
2. Add progress logging every 100 frames
3. Ensure clean resource release in finally block

## Implementation Order

1. **config.json** - Add threshold config (no code impact, safe)
2. **recognizer.py** - Fix embeddings (foundation for tracker)
3. **db.py** - Update schema and loading logic
4. **tracker.py** - Refactor for semantic separation (most complex)
5. **main.py** - Update logging and initialization

## Key Invariants to Maintain

- ✅ Face embeddings ALWAYS 512-dim (buffalo_l)
- ✅ Histogram embeddings ALWAYS 256-dim (no padding)
- ✅ Never compare face-to-histogram
- ✅ Never average face with histogram
- ✅ Known visitors loaded only from face embeddings
- ✅ Histogram tracks are temporary session tracks
- ✅ IoU used only for within-frame continuity, not identity matching
- ✅ Fresh database starts clean with zero known visitors

## Testing Checklist

- [ ] Embeddings generated with correct dimensions and metadata
- [ ] Tracks store face and histogram embeddings separately
- [ ] Face-only tracks created and stored in database
- [ ] Histogram-only tracks remain temporary (not persisted)
- [ ] No per-comparison debug output
- [ ] Video processes without errors
- [ ] Database created with new schema
- [ ] Summary shows correct counts at end
