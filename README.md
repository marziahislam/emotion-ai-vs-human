# AI vs. Human Facial Emotion Judgments
 
Do AI models read ambiguous facial expressions the way people do? This project shows
faces that are blended between **fear** and **happy** to an open-source facial emotion
model (**DeepFace**) and compares its judgments with those of 66 human participants
from Sun et al. (2023).

 
## Data
 
Download from OSF: https://osf.io/26rhz/
 
| What | Where it goes | Contents |
|---|---|---|
| `01 Stimuli/Fear-Happy/*.tif` | `data/stimuli/` | 28 faces: 4 identities × 7 morph levels |
| `02 Behavioral Data and Code/behaviorData.mat` | `data/` | Every human trial: morph level shown and answer given |
 
Neither is committed to this repo (see `.gitignore`).
 
**Stimulus filenames** encode the face and blend: `SF1-fe70-ha30.tif` = identity SF1,
70% fear, 30% happy. Morph levels are 0, 30, 40, 50, 60, 70, and 100% fear.
 
**Human data** (`behaviorData.mat`): we use `combinedData`, the 66 neurotypical
participants from the eye-tracking, EEG, and fMRI studies. Per trial:
 
| Field | Meaning |
|---|---|
| `codeL` | Morph level: 1 = 100% fear, 2 = 70%, 3 = 60%, 4 = 50%, 5 = 40%, 6 = 30%, 7 = 0% |
| `codeI` | Face identity (1–4) |
| `vResp` | Answer: 1 = fear, 2 = happy, 0 = no response (excluded) |
 
## Setup
 
Requires conda and Python 3.10.
 
```bash
conda create -n deepface_env python=3.10 -y
conda activate deepface_env
pip install deepface werkzeug pandas numpy scipy matplotlib
```
 
`werkzeug` is listed separately because some DeepFace versions import it without
installing it. On the first run, DeepFace downloads its model weights to `~/.deepface`.
 
## Run
 
Run every script from the repository root, in this order:
 
```bash
python scripts/run_deepface.py                      # 1. AI judges each face
python scripts/compare_human_vs_deepface.py         # 2. Simple human vs. AI comparison
python scripts/compare_psychometric_curve_stats.py  # 3. Curve fits and statistics
```
 
Step 3 opens the figure in a window at the end. Close it to let the script finish.
 
## What each script does
 
**`run_deepface.py`** runs DeepFace on every image in `data/stimuli/`. DeepFace scores
7 emotions (adding up to 100%). Since participants could only choose fear or happy, we
compare on the same terms:
 
```
p_fear_over_fh = fear / (fear + happy)
```
 
**`compare_human_vs_deepface.py`** reduces both sides to one value per morph level:
DeepFace's mean `p_fear_over_fh` across the 4 identities, and the humans' mean
proportion of "fear" answers (computed per participant, then averaged, so each person
counts equally). It saves a side-by-side table and plot.
 
**`compare_psychometric_curve_stats.py`** tests whether the difference is real:
 
- Fits an S-shaped (logistic) curve to each side and reports the **PSE** (the % fear
  at which judgments are 50/50) and the **slope** (how sharply judgments flip).
- Measures the human − DeepFace gap at each morph level.
- Uses a **bootstrap** (resampling the 66 participants 3,000 times) to get 95%
  confidence intervals and p-values.
## Outputs (`results/`)
 
| File | Contents |
|---|---|
| `deepface_probs.csv` | DeepFace's 7 emotion probabilities and `p_fear_over_fh` for each image |
| `human_vs_deepface.csv` / `.png` | Mean human and DeepFace values per morph level, and plot |
| `human_vs_ai_statistics.csv` | Per-level differences with pointwise and simultaneous 95% CIs |
| `human_vs_ai_parameter_statistics.csv` | PSE and slope for each side, differences, CIs, p-values |
| `human_vs_ai_global_statistics.csv` | Overall test of whether the curves differ |
| `human_vs_ai_comparison.png` | Fitted curves (top) and human − DeepFace difference (bottom) |
 
## Repository layout
 
```
data/stimuli/        face images (download from OSF, not committed)
scripts/             analysis scripts (see above)
results/             output tables and figures
```
 
`scripts/run_libreface.py` is from an earlier attempt with the LibreFace model and is
not part of the current analysis.
 
## Reference
 
Sun, S., Cao, R., Rutishauser, U., Yu, R., & Wang, S. (2023). A uniform human multimodal
dataset for emotion perception and judgment. *Scientific Data*, 10(1), 773.
https://doi.org/10.1038/s41597-023-02693-z
 
