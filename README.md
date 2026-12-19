# Galaxy Morphology Classification

Team project for the **Artificial Neural Networks and Deep Learning** course (AN2DL 2026-27) at Politecnico di Milano, built for the course's Kaggle challenge and completed as a team.

The goal is to classify 256×256 RGB galaxy images into **10 morphological classes** (smooth, spiral, barred, edge-on, merging and disturbed galaxies), scored with weighted F1.

## Why it was hard

- **Distribution shift.** The test images differ from the training images: many are blurred or downscaled, darker, or carry colour casts, coloured bars, patches and blanked regions.
- **Noisy data.** The training set contains images unrelated to the task, near-duplicate copies, and corrupted copies whose labels are systematically swapped between similar classes.
- **Few labels.** About 4,000 labelled training images against almost 15,000 unlabelled test images, with imbalanced classes.

## How we got to the final model

### 1. Data audit and cleaning
- Found the out-of-task images by **image retrieval on pretrained ImageNet features** (cosine similarity to a few known examples), checked them by eye and removed them.
- Found **near-duplicates** with perceptual hashing and feature similarity.
- Discovered that bright, noisy copies of training images carry **systematically swapped labels**, confirmed it on copy/original pairs, and **corrected the labels** instead of deleting the images.

### 2. A validation we could trust
- **Grouped, stratified 5-fold cross-validation:** near-duplicates always stay in the same fold. Otherwise a model is tested on images it has practically already seen, and the score is inflated.
- Scores are computed **out of fold** on a clean subset without copies or conflicting labels, and differences smaller than the run-to-run noise are not treated as improvements.

### 3. Measuring the test shift and simulating it
- Compared simple image statistics between train and test: sharpness (variance of the Laplacian), noise, colour casts and saturation, and stripe scores. Checked the gap with **adversarial validation** (a classifier trained to tell train from test).
- Turned each measured distortion into a **training augmentation**: blur and downscaling, recolouring, channel swaps, coloured bars, patches, partial blanking, plus hue shifts, noise and random erasing. This made the models robust to the kind of images they are scored on.

### 4. Transfer learning and model choice
- Fine-tuned **ImageNet-pretrained** backbones from `timm`: EfficientNet-B0 as a baseline, then ConvNeXt (Tiny, Small, Base), **CAFormer** (convolution stages followed by attention stages) and SwinV2.
- Training recipe: AdamW with warm-up and cosine decay, a higher learning rate for the new head, label smoothing, **EMA** of the weights, **MixUp/CutMix**, mixed precision, and drop path for regularisation.

### 5. Pseudo-labelling: learning from the unlabelled test set
- A trained **teacher** model labels the test images, and a **student** is trained on the real labels plus these pseudo-labels.
- First versions kept only the most confident test images with a hard label. The selection was made **class-proportional**, so the rare and hard classes were not left out.
- We also tested a **prior-shift correction** (EM re-estimation of the test class mix). It was unnecessary, because the pseudo-labelled models had already adapted to the test mix.

### 6. Noisy Student with soft labels
- Instead of a few confident hard labels, **every test image keeps the teacher's full probability vector** as a soft target, trained with soft cross-entropy. Uncertain images still teach, with their uncertainty.
- The student is trained under **strong noise** (augmentation, MixUp/CutMix, drop path) so it can generalise beyond its teacher, and the best student becomes the **teacher of the next round** (Noisy Student).

### 7. Test-time augmentation
- Each test image is predicted in several versions (the 8 flips and rotations, a central zoom and a 45° rotation), and the probabilities are averaged. The best set of views was **chosen on the out-of-fold predictions**, not on the leaderboard.

### 8. Ensembling by diversity
- Measured how **different** the models are (agreement on the test set, shared errors on validation), not only how good each one is alone.
- A CAFormer was weaker than ConvNeXt on its own but made **different mistakes**, so averaging the two families helped more than adding more ConvNeXts.
- **Final model:** the average of a ConvNeXt-Base and a CAFormer-S36 noisy student, both taught by the previous round's best model.

## Results

| Metric | Weighted F1 |
|---|---|
| Kaggle public leaderboard | **0.881** |
| 5-fold out-of-fold, clean training subset (mean ± std over folds) | 0.884 ± 0.007 |

The out-of-fold score is slightly optimistic, because the teacher that produced the soft labels had seen every training image. It is used to compare models, while the leaderboard measures the real test set.

![Confusion matrix and per-class F1 of the final model](figures/final_model_results.png)

Most classes reach an F1 of 0.9 or more. The weakest is **Spaghetti** (disturbed galaxies, F1 0.62): it is confused mainly with Riccioli and Ravioli, because a disturbed galaxy can look like a loose spiral or a smooth one. The tight and loose spirals (Fusilli stretti and Riccioli) are also confused with each other.

## Files

| Notebook | What it does |
|---|---|
| `train_noisy_student_convnext_caformer.ipynb` | Final training round: noisy-student ConvNeXt-Base and CAFormer-S36 on the corrected labels and the teacher's soft labels for all test images. Runs 5 grouped folds per model on two GPUs at once (one worker per GPU on a shared task list), with augmentation on the GPU, EMA checkpoint selection and test-time augmentation. |
| `final_ensemble_and_submission.ipynb` | Averages the fold models of both architectures, scores the candidates on the clean out-of-fold images, and writes the final submission files. |

## Skills and tools

- **Deep learning:** CNNs and hybrid convolution/attention models, transfer learning and fine-tuning, regularisation (label smoothing, EMA, MixUp/CutMix, drop path), learning-rate schedules
- **Semi-supervised learning:** pseudo-labelling, teacher–student training, Noisy Student, soft targets
- **Robustness to distribution shift:** measuring a dataset shift, adversarial validation, test-like augmentation, test-time augmentation
- **Data quality:** near-duplicate detection, label-noise analysis and correction, leakage-free grouped cross-validation
- **Evaluation and ensembling:** out-of-fold evaluation, weighted F1, ensemble diversity analysis
- **Engineering:** PyTorch, timm, torchvision, NumPy, pandas, scikit-learn, SciPy; multi-GPU training on Kaggle (2× T4)

## Running

The notebooks ran on Kaggle with the **GPU T4 x2** accelerator. The competition data is downloaded with the Kaggle API: store your token as a Kaggle secret named `KAGGLE_API_TOKEN`. The data, model weights and prediction files are not included in this repository.
