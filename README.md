# Which image embeddings align best with EEG, and do they transfer to a new person?

Course project on THINGS-EEG2. We train an EEG encoder to match frozen image embeddings and test it with
200-way zero-shot image retrieval: given the EEG recorded while a person looked at one of 200 test images,
find that image.

- **H1:** CLIP embeddings (image–text training) align better with EEG than DINOv2 embeddings (images only).
- **H2:** on a person the model has never seen (leave-one-subject-out), accuracy drops for both models
  but stays above chance (0.5% top-1).

## Results (17 channels, test set, 10 subjects)

Top-1 / top-5 in %, mean ± std over subjects. CNN: 3 seeds, models refitted on train+validation.

| Setting | Model | Top-1 | Top-5 |
|---|---|---|---|
| Within subject | CNN → CLIP | 20.8 ± 2.2 | 50.1 ± 5.0 |
| Within subject | CNN → DINOv2 | 12.8 ± 3.2 | 36.3 ± 2.9 |
| Within subject | Ridge → CLIP, centered | 17.1 ± 3.2 | 41.4 ± 5.3 |
| Within subject | Ridge → DINOv2 | 8.6 ± 2.4 | 25.3 ± 5.6 |
| Leave-one-subject-out | CNN → CLIP | 6.8 ± 2.1 | 21.7 ± 5.5 |
| Leave-one-subject-out | CNN → DINOv2 | 5.8 ± 1.8 | 18.9 ± 3.2 |
| Leave-one-subject-out | Ridge → CLIP, centered | 4.4 ± 1.6 | 15.5 ± 3.4 |
| Leave-one-subject-out | Ridge → DINOv2 | 2.1 ± 1.0 | 8.4 ± 1.9 |
| | Chance | 0.5 | 2.5 |

- **H1 is supported within subject:** CLIP beats DINOv2 by 8.0 pp (95% CI 6.3–9.7) for 10 of 10 subjects
  (Wilcoxon p = 0.002). On a new subject the difference is small and not significant
  (+0.9 pp, CI 0.0–1.8, p = 0.14).
- **H2 is supported:** every subject stays far above chance on a new subject (lowest top-1 is 4.2%).
  CLIP loses more than DINOv2 (14.1 vs 7.0 pp).
- Ridge results for centered DINOv2 and for the DINOv2 layer analysis are still running.

## Repository layout

| Path | Contents |
|---|---|
| `eeg_data/` | Shared data loaders used by the whole team: `within_subject()`, `loso()`, preprocessing. See [`eeg_data/README.md`](eeg_data/README.md). |
| `preproc_out/` | Fixed split and preprocessing statistics (`split_concepts.json`, `preproc_stats.json`). Do not edit by hand. |
| `notebooks/` | Colab notebooks, listed below. |
| `paper/` | LaTeX paper (`main.tex`, `references.bib`). |

### Notebooks

| Notebook | What it does | Main outputs |
|---|---|---|
| `EDA.ipynb` | Exploratory analysis of all subjects, 17 vs 63 channels | figures, summary numbers |
| `split_and_preprocessing.ipynb` | Fixes the validation concepts, LOSO folds and per-subject normalisation statistics | `preproc_out/*.json` |
| `loader_within_subject.ipynb`, `loader_LOSO.ipynb` | Standalone versions of the shared loaders | — |
| `image_embeddings.ipynb` | Frozen CLIP ViT-B/16 (512-d) and DINOv2 ViT-B/14 (768-d) embeddings for all images | `embeddings/{clip,dino}_{train,test}.npy` |
| `EEG_Ridge_train.ipynb` | Ridge baseline: CLIP, DINOv2 and centered CLIP, within subject and LOSO | `ridge_predictions/` |
| `EEG_CNN_train_full.ipynb` | **Main experiment (17 channels):** EEGNet-style CNN + InfoNCE, tuning, ablations, 3 seeds, train+val refit, statistics, comparison with Ridge | `results*.csv`, `tuning.csv`, `ablations.csv` |
| `EEG_CNN_train_63ch.ipynb` | Ablation: the same CNN on the 63-channel data | `ch63/` |

The Ridge experiments notebook (centered DINOv2 and DINOv2 layers) is not in the repository yet.

## Setup

The notebooks are written for Google Colab.

1. **Runtime.** CNN training and embedding extraction need a GPU (T4 or better). Ridge and the CNN cache
   need a High-RAM runtime.
2. **Data access.** The EEG data and images are read from the Hugging Face dataset
   `things-eeg2/things-eeg2-preprocessed`. Add a Colab Secret `HF_TOKEN` with a token that can read it.
3. **Outputs** are written to `MyDrive/Neural-Decoding/` on Google Drive. Each notebook resumes from what is
   already there, so after a disconnect run all cells again.

Using the loaders:

```python
!git clone https://github.com/AnnaAkhlamova/Neural_decoding_eeg_image.git /content/Neural_decoding_eeg_image
import sys; sys.path.insert(0, '/content/Neural_decoding_eeg_image')
from eeg_data.common import configure, info
from eeg_data.within_subject import within_subject
from eeg_data.loso import loso

configure(repo_id='things-eeg2/things-eeg2-preprocessed',
          config_dir='/content/Neural_decoding_eeg_image/preproc_out')   # required: the default path is configs/
print(info())      # config_id must be 03e3ad5453bd for everyone

d = within_subject('sub-01')             # X_train (14890, 17, 60), X_val (1650, 17, 60)
L = loso('sub-01')                       # 7 training subjects, 2 validation subjects
```

### Order to reproduce the results

1. `image_embeddings.ipynb`
2. `EEG_Ridge_train.ipynb`
3. `EEG_CNN_train_full.ipynb` (also produces the CNN vs Ridge comparison)
4. Optional: `EEG_CNN_train_63ch.ipynb`

## Data and protocol

- THINGS-EEG2 (Gifford et al., 2022): 10 subjects, 16,540 training images (1,654 concepts), 200 test images
  from 200 other concepts.
- Input: 17 posterior/occipital channels, 0–590 ms after stimulus onset (60 time points). Robust per-channel
  normalisation fitted on training concepts only, clipped at ±6. Repetitions are averaged (4 for training
  images, 80 for test images).
- Validation: 165 of the training concepts are held out for model selection.
- Leave-one-subject-out: 7 training subjects and 2 validation subjects per fold. The new subjects are
  normalised with statistics pooled over the 7 training subjects.
- The 200 test images are used only once, for the final evaluation.

## Team

| Member | Responsibility |
|---|---|
| Anna | EEG preprocessing, splits, EDA, repository structure |
| Daryna | CLIP and DINOv2 embeddings, Ridge baseline and experiments |
| Liliia | EEG encoder and InfoNCE loss |
| Mariana | Evaluation, run script, results tables |
| Oksana | Training loop, shared configuration, tuning |
