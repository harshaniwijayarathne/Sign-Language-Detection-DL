# Sign-Language-Detection-DL

## Dataset & Preprocessing (Member 1 – FC221008)

### Dataset Overview
- **Classes (8):** `great`, `hello`, `i_love_you`, `no`, `please`, `sorry`, `thank_you`, `yes`
- **Total Samples:** `960` valid images (`0` corrupt/unreadable files removed)
- **Class Balance:** `120` images per class (`30` images/class × `4` team members)
- **Contributors:**
  - `member1_FC221008`: 240 images (capped at 30/class)
  - `member2_FC222014`: 240 images (capped at 30/class)
  - `member3_FC221010`: 240 images (capped at 30/class)
  - `member4_FC221007`: 240 images (capped at 30/class)

> **Data Merging Note:** `member1_FC221008` and `member3_FC221010` raw archives used a flat folder layout without word subdirectories. A positional fallback (mapping sorted image chunks evenly across the 8 classes) was applied during merging in `Data Collection/preprocess_sign_dataset.ipynb`.

### Preprocessing & Split Configuration
- **Script:** `Data Collection/preprocess_split.py`
- **Colab Notebook:** `Data Collection/preprocess_sign_dataset.ipynb`
- **Image Format:** `128 × 128` RGB, `float32` normalized to `[0, 1]`
- **Stratified Split (`seed=42`, 70 / 15 / 15):**
  - **Train:** `X_train (672, 128, 128, 3)`, `y_train (672,)` — 84 images/class
  - **Validation:** `X_val (144, 128, 128, 3)`, `y_val (144,)` — 18 images/class
  - **Test:** `X_test (144, 128, 128, 3)`, `y_test (144,)` — 18 images/class

### Artifact Location (Google Drive)
Raw images and `.npz` splits are excluded from Git via `.gitignore` and stored in the shared Drive folder:
- `SignLanguage_DL_Shared/processed_splits/sign_dataset.npz`
  - **Keys:** `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`, `class_names`