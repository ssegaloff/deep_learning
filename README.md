# ModelNet10 3D Object Classifier

(This README and much of the code were written collaboratively with Claude; see [AI and borrowed code](#ai-and-borrowed-code).)

> **Status: HW4** (branch `hw4-final`): the final application, with a third model (DGCNN), an ablation, a label check and an upload view; see [HW4](#hw4-dgcnn-a-neighborhood-ablation-and-a-label-check). HW3 is on branch `hw3-design`; the HW2 submission is preserved at the git tag `hw2-submission`, and the HW1 version of this app (the Albemarle County building-footprint viewer, with annotation and a SQLite database) at `hw1-submission`.

## Description

A web application that shows 3D CAD models of household objects and classifies them with three neural networks (a voxel MLP, PointNet and DGCNN). The user picks an object, sees the 3D mesh with its basic metadata, and clicks **Classify** to see every model's predicted class and their probability for every class, side by side, next to the true class. A filter lists only the objects one or both models get wrong, and a review form records a person's judgment of each object's label in a SQLite database. An **Upload** view classifies a user's own `.off` mesh with every model. A **Train** view starts new training runs of any model with chosen settings, without touching the reported models, and shows each run's training curves live, then its final train, validation, and test metrics.

This is the first step toward a longer project on 3D shape completion. Classification comes first because it builds the full pipeline: mesh loading, preprocessing, training, a backend that serves meshes and predictions, and a 3D viewer.

## Data

- **Type:** 3D triangle meshes (OFF format), each labeled with one of 10 object classes.
- **Dataset:** ModelNet10. It has 4,899 meshes in 10 classes: bathtub, bed, chair, desk, dresser, monitor, night_stand, sofa, table, toilet.
- **Citation (required by the dataset's README):** Z. Wu, S. Song, A. Khosla, F. Yu, L. Zhang, X. Tang, J. Xiao. *3D ShapeNets: A Deep Representation for Volumetric Shapes.* CVPR 2015. (arXiv:1406.5670)
- **Not included in this repo.** The meshes are kept outside the repository and are never committed (`*.off` is in `.gitignore`). The frontend never holds data; meshes reach the viewer only through the backend.
- **Label provenance** (from the 3D ShapeNets paper):
  - Categories were chosen by querying common object categories from the SUN database.
  - CAD models were collected from 3D Warehouse and the Yobi3D search engine, plus the Princeton Shape Benchmark.
  - Labels were checked first by Amazon Mechanical Turk workers, who answered yes or no to whether each model matched its category. The authors then checked every model by hand, removing irrelevant content and discarding unrealistic and duplicate models.
  - The paper's 10-category subset (the categories that overlap with the NYU RGB-D dataset) matches the ten classes distributed as ModelNet10; the paper itself doesn't use that name.
- **Orientation:** the paper doesn't describe an alignment for these models. In this project's viewer, the meshes are consistently Z-up.

### Class balance

ModelNet's own training set is imbalanced: chair has 889 models and bathtub has 106, about 8.4×. The test set is close to balanced. This is why we report macro-F1 and balanced accuracy alongside accuracy.

## Pipeline

### 1. Manifest: `src/shapes/manifest.py`

Writes `data/manifest.csv` (one row per mesh: `id, class_name, label, split, source_split, relpath`) and `data/meta.json` (class list, validation fraction, seed). Both are committed.

- **Validation split:** 15% of ModelNet's training set, stratified by class (scikit-learn `train_test_split`, seed 0). ModelNet's test set is left untouched, so the test set is never used for model selection.
- **Split sizes:** train 3,392 / val 599 / test 908.
- **The class list is stored, never re-derived**, so label numbers can't shift under a trained model.
- **Deterministic:** re-running produces a byte-identical CSV.

### 2. Mesh preprocessing: `src/shapes/pointcloud.py`

Shared by training and the backend, so the model sees the same preprocessing at prediction time as in training.

- **`load_mesh`:** loads an OFF file with trimesh and drops vertices no face uses. All 4,899 files load without errors.
- **`normalize`:** centers the mesh on its bounding-box center and scales so the farthest vertex is at distance 1. The center and radius come from `center_radius`, which HW3 also uses to recover each object's original size.
  - The bounding-box center depends only on the object's extremes. A vertex average would be pulled toward densely modeled parts, such as a curved chair back next to legs made of a few vertices.
  - The farthest vertex gives the exact radius of the surface. Distance from a point is convex, so its maximum over a triangle is at a corner.
- **`sample_points`:** draws points uniformly from the surface.
  - It picks each triangle with probability proportional to its area, so how finely a part was modeled doesn't affect where points land.
  - It then picks a uniform point inside that triangle.
  - The sampler is written by hand (about 10 lines) instead of calling trimesh, so the area weighting can be checked by reading the code.
- **Order of operations:** normalizing, then sampling gives the same distribution as sampling, then normalizing with the same center and scale. Scaling multiplies every triangle's area by the same factor, so each triangle's share of the area is unchanged.

### 3. Point-cloud dataset: `training/build_dataset.py`

Samples 2,048 points from every normalized mesh, once, and writes `data/points/{train,val,test}.npz`. Each file contains:
- `points`: float32, shape (N, 2048, 3)
- `labels`: int64
- `ids`: the manifest ids, so any prediction can be traced back to its mesh
- `n_points` and `seed`: so each file records how it was made

The files are not committed; rebuild them with the steps below.

- Why 2,048 points when the models use 1,024: every split and both models use the first 1,024 stored points, so the comparison is on identical inputs. The extra points leave room for an optional augmentation experiment (a fresh random subset each epoch) without reloading meshes.
- **Reproducibility:** one random generator, consumed in manifest order, so a single seed reproduces every file.

### 4. Features and baselines: `training/baselines.py`

**Features: binary voxel occupancy** (`voxelize` in `src/shapes/pointcloud.py`).
- Take the first 1,024 stored points of each object.
- Divide the cube [−1, 1]³ into a 16×16×16 grid.
- Mark each cell 1 if any point falls in it, giving 4,096 features.

**Why voxels instead of raw coordinates:**
- A point cloud has no meaningful order. In a flattened coordinate vector, "position 17" is a different random point every time, so a linear model can't learn shape from it.
- A voxel grid gives the same result whatever order the points are in. It also uses ModelNet10's consistent object orientation.
- This is also why the shallow baseline uses voxels even though PointNet (below) uses points: logistic regression on raw coordinates would be meaningless for the same ordering reason.

**Same features for the baseline and the MLP.** Both models see identical inputs, so that comparison isolates one change: the hidden layer.

**Results:** numbers come from `results/baselines.json`, which the script writes.

| Model | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Majority class (always "chair") | 0.222 | 0.036 | 0.110 | 0.020 |
| Logistic regression (L2, C = 1.0) | 0.910 | 0.858 | **0.870** | **0.866** |

- **Choosing C:** the regularization strength C was chosen on validation macro-F1 from {0.01, 0.1, 1, 10, 100}. The test set was not used for any choice.
  - The chosen model's validation score is slightly optimistic, since it's the best of five. The test score is unbiased.
- **Majority class:** accuracy is 11% on the near-balanced test set but 22% on validation, which keeps the training set's imbalance. Its macro-F1 is close to 0 on both, because it never predicts nine of the ten classes.
- **Logistic regression:** accuracy drops from validation to test, but macro-F1 doesn't (0.858 → 0.866). This points to the different class mix, not overfitting: validation accuracy is dominated by large classes such as chair, while test weights the classes almost equally.
- **What a neural network has to beat:** a test error below 13.0%. With 908 test objects, the standard error of an accuracy near 0.87 is about 0.011. So a gain of about one point would be within noise.

### 5. Models and training: `src/shapes/model.py`, `training/train.py`

Two networks, trained with the same loop. Both return logits (no softmax inside the model; `CrossEntropyLoss` applies log-softmax itself).

**Model 1: VoxelMLP** (HW2 Part 1's MLP), 1,051,402 parameters.
- 4,096 voxel features → Linear 256 → ReLU → Dropout 0.5 → Linear 10.
- The one hidden layer is the only structural difference from logistic regression. Without the ReLU, two linear layers collapse into one, which is logistic regression again.

**Model 2: PointNet (vanilla)**, 811,914 parameters. From Qi et al., CVPR 2017 (Fig. 2, without the T-Nets).
- Input: the first 1,024 stored points, shape (1,024, 3).
- Shared MLP (64, 64) → shared MLP (64, 128, 1024) → max over points → FC 512 → FC 256 → Dropout 0.3 → FC 10, with batch norm and ReLU on every layer except the last.
- "Shared MLP" means the same weights applied to every point, written as `Conv1d(kernel_size=1)`. Kernel size 1 keeps each point separate; a wider kernel would mix each point with whichever points happen to be stored next to it.
- The max over points is a symmetric function, so the output can't depend on point order. That is how PointNet answers the ordering problem that rules out raw coordinates for logistic regression.
- Why PointNet as the second model: its segmentation version reuses this backbone (the planned next assignment), and point-based encoders are a common starting point for shape completion. It changes both the input representation and the architecture, so it is a parallel approach, not a controlled comparison with the MLP.
- Vanilla (no T-Nets) to keep the model small: the paper reports 0.8M parameters for vanilla vs. 3.5M for the full model (Table 6).

**Training loop** (the steps HW2 §2.1 lists):
1. **Initialize** a fresh model for every run (PyTorch's default initialization), with every random generator seeded (seed 0).
2. **Forward:** a batch of inputs → logits.
3. **Loss:** cross-entropy.
4. **Backpropagation:** `loss.backward()` fills each parameter's gradient.
5. **Gradients:** cleared before each batch with `optimizer.zero_grad()`, since PyTorch accumulates them by default.
6. **Update:** `optimizer.step()` with AdamW (lr 1e-3, weight decay 1e-2). AdamW is gradient descent with a per-weight step size, and it applies weight decay directly to the weights.
7. **Repeat** for up to 200 epochs. After each epoch the model is evaluated on validation; training stops when validation loss hasn't improved for 15 epochs, and the weights from the best epoch are restored.

- **Batch size:** 64 for the MLP; 32 for PointNet (the paper's value).
- **Selection uses validation only.** The test set is evaluated once per model, after selection.
- **Sanity check:** an untrained VoxelMLP has validation loss 2.3030, close to ln 10 = 2.3026, the loss of a uniform guess over 10 classes.
- **Saved weights:** `backend/model/mlp.pt` and `backend/model/pointnet.pt` (committed). Each checkpoint also stores the architecture name, constructor arguments, class list, point count, grid size, and training config, and the backend refuses to load one that doesn't match its own preprocessing.

**Hyperparameters on the command line.** `train.py` takes every training setting as a flag. With no flags it reproduces the committed level-1 run exactly.
- Both models: `--lr`, `--weight-decay`, `--max-epochs`, `--patience`, `--batch-size`, `--dropout`, `--seed`, and `--lr-step N` (halve the learning rate every N epochs, the PointNet paper's factor; off by default, as at level 1).
- VoxelMLP only: `--hidden N [N ...]` (one size per hidden layer, e.g. `--hidden 512 128`) and `--activation` (relu, tanh, gelu, or sigmoid). Passing either with `--model pointnet` is an error rather than being silently ignored. PointNet's architecture is fixed.
- The defaults live in one place, `src/shapes/defaults.py`, which both `train.py` and the backend read, so the command line and the app can't disagree about what "default" means.
- Values that would crash or be meaningless (a learning rate of 0, dropout of 1, a seed outside numpy's 0 to 2³² − 1) are rejected before any data loads.
- `--out-dir DIR` writes the checkpoint, the results JSON, and `progress.jsonl` (one line of metrics per epoch, as it happens) into one folder, instead of overwriting `backend/model/` and `results/`. This is what the app's training runs use.
- If the validation loss is never a finite number (for example, a learning rate so high that training diverges), the run stops with an error instead of saving a broken model.

### 6. Web application: `backend/main.py`, `frontend/`

```
React (Vite) → /api/* → Vite dev proxy → FastAPI → PyTorch (both models, CPU) → JSON → React
```

**Backend (FastAPI).** At startup it loads the manifest, every object's stored points, and both checkpoints (checked against the manifest and preprocessing), so each request only runs inference.

| Route | Returns |
|---|---|
| `GET /objects` | Every object's id, class, and split |
| `GET /objects/{id}` | One object's metadata: split, ModelNet source split, file path, vertex and face counts |
| `GET /objects/{id}/mesh` | The normalized mesh as binary PLY |
| `POST /predict` with `{"id": ...}` | True class, plus each model's predicted class and probability for every class |
| `GET /predictions?split=...&class_name=...` | Each listed object's predicted class from each model (for the filter) |
| `POST /objects/{id}/reviews` | Saves a label review and returns the stored row |
| `GET /objects/{id}/reviews` | That object's review history, newest first |
| `GET /reviews` | The latest review of every reviewed object |
| `GET /runs/defaults` | Each model's default training settings (the level-1 config) as `values`, with `sources` (where each default comes from) and `choices` (menu options, e.g. activations) |
| `POST /runs` | Starts a training run with the given settings; 409 if one is already running |
| `GET /runs` | Every training run, newest first |
| `GET /runs/{id}` | One run's status and settings, its per-epoch metrics so far, and its final metrics when done |
| `POST /runs/{id}/cancel` | Stops a running run |

- Predictions use the same stored 1,024 points that training used, not a fresh sample from the mesh, so a borderline object can't flip between runs. Running all 908 test objects through `/predict` reproduces the saved test accuracies exactly (0.870 and 0.903).
- Both prediction routes call one forward function, so the filter's labels and the Classify panel can't disagree.
- Inference runs on the CPU (a few milliseconds per object for both models), which keeps the GPU free for training.

**Label reviews (SQLite).** Reviews are stored in `backend/reviews.db`, created on first start.
- Each review records a verdict on the object's label (ok, wrong, or ambiguous), the class it should be when wrong, a separate mesh-problem flag (a label can be right while the mesh is broken), an optional note, and whether the model's prediction was on screen when the verdict was given. A verdict given after seeing "desk 91%" isn't independent of the model, so the record says which kind it is.
- **Append-only:** a correction is a new row, and the history keeps every earlier verdict. There's no delete route.
- **Reviews never change the dataset:** the manifest and training labels are untouched. A review is a record of judgment, not a correction.
- The rules are enforced twice: by the API (a readable 422, e.g. "wrong" without a class) and by the table's own CHECK constraints. Startup refuses a database file written for a different schema version.
- The database file is gitignored (it's user-generated state), so this repo ships no reviews; the demo video shows them.

**Training runs.** A run started from the app executes `train.py` as a separate process with `--out-dir runs/<id>/`. Each run folder holds `run.json` (the request, the exact command, status, timestamps), `log.txt`, `progress.jsonl`, and, when done, the checkpoint and results.
- **A separate process, not a thread in the server:** cancelling actually stops it (and frees the GPU), a crash or out-of-memory error can't take the server down, and the server itself stays CPU-only. Each run's saved command can be pasted into a terminal to rerun it.
- **One run at a time.** Runs never write to `backend/model/` or `results/`, so the reported models and numbers can't be overwritten from the app. `runs/` is gitignored.
- **Settings are checked before a run starts** (wrong types, unknown fields, and out-of-range values get a 422 naming the field), within caps chosen for this machine: up to 4 hidden layers of up to 5,000 units, up to 500 epochs, MLP batch size up to 4,096, PointNet batch size 2–512 (batch norm fails on a batch of one).
- **Status:** `running`, `done`, `failed` (with the last 20 lines of the log), `cancelled`, or `interrupted` (the server stopped while the run was going). A run that finished while no one was watching is still recorded as `done`.

**Frontend (React 19 + React Three Fiber).** A top bar switches between two views, **Explore** and **Train**. The view is part of the URL (`#/explore`, `#/train`), so reloading keeps it and the back button works. Switching views keeps Explore's selection, filter, Classify result, and camera angle, and Train's form and the run it is following. Explore has three panels:
- **Object picker:** class, split (test by default, since the models never trained on those objects), and a **Show** filter: all objects, any model wrong, PointNet wrong, or Voxel MLP wrong.
- **3D viewer:** the selected mesh, with rotate, zoom, and pan, under an info strip (id, class, split, file, vertex and face counts). The meshes arrive normalized to the unit sphere, so one fixed camera fits every object; ModelNet's Z-up is rotated to three.js's Y-up for display only.
- **Right panel:** an About section (the data, the models, limitations) while nothing is selected. Once an object is selected:
  - **Classify:** a table with one row per class and one column per model: a bar and percentage per cell, the true class's row marked, and ✓/✗ with the predicted class for each model.
  - **Label review:** the review form and the object's review history, newest first.
- **Train:** a form for each model, prefilled with its level-1 settings, each labeled with where the default comes from (the PointNet paper, a library default, or our own choice). Every training setting can be changed, including an optional schedule that halves the learning rate every N epochs (the PointNet paper halves it every 20). A mistake is shown under the field it concerns. Once a run starts, a status line follows it with a Cancel button, and reloading the page picks a running job back up. Next to the form, a list of past runs and a **monitor** for the selected run: training and validation loss and accuracy per epoch, updated about once a second while it trains, with markers where the learning rate halved and at the epoch whose weights are kept; a table of the per-epoch numbers; and, when the run is done, its train, validation, and test metrics (test labeled "not for choosing", since runs are compared on validation) and its test confusion matrix with per-class recall. A failed run shows the end of its log.

## Results

All numbers come from `results/baselines.json`, `results/mlp.json`, and `results/pointnet.json`. Seed 0; one training run per model; test evaluated once per model.

| Model | Parameters | Best epoch (stopped) | Train acc. | Val acc. | Test acc. | Test macro-F1 | Test balanced acc. |
|---|---|---|---|---|---|---|---|
| Majority class | – | – | – | 0.222 | 0.110 | 0.020 | 0.100 |
| Logistic regression | – | – | – | 0.910 | 0.870 | 0.866 | 0.863 |
| VoxelMLP | 1,051,402 | 12 (27) | 0.997 | 0.947 | 0.870 | 0.867 | 0.865 |
| PointNet (vanilla) | 811,914 | 18 (33) | 0.980 | 0.955 | **0.903** | **0.902** | **0.902** |

Train accuracy is from a separate eval-mode pass with the restored weights. Balanced accuracy is the mean per-class recall, the "avg. class" accuracy the PointNet paper reports.

![Training and validation loss and accuracy per epoch](results/figures/curves.png)

![VoxelMLP test confusion matrix](results/figures/confusion_mlp.png)
![PointNet test confusion matrix](results/figures/confusion_pointnet.png)

- **PointNet clears the shallow benchmark:** test error 9.7% vs. 13.0% for logistic regression, a 3.3-point gain, roughly two to three standard errors. (This is rough: both models are scored on the same test objects, so a paired comparison would be the precise test.)
- **The VoxelMLP ties logistic regression on test** (0.870 vs. 0.870), even though it led on validation (0.947 vs. 0.910). It overfits: training loss falls to about 0.01 while validation loss turns upward after epoch 12, and early stopping keeps the best epoch. Its validation score is also the best point of a noisy curve, which makes it optimistic.
- **PointNet overfits less** (training loss stays around 0.06–0.08), but its validation loss is jagged from epoch to epoch.
- **Where PointNet goes wrong:** 88 errors on 908 test objects. Two confusions account for 60 of them.
  - **Table → desk (29) and desk → table (6).** Table has the lowest recall, 0.71.
  - **Dresser ↔ night stand (12 and 13).** Both are boxes with drawers, and normalizing every object to the unit sphere removes absolute size; only proportions remain. HW3 measures how much size separates them and tests giving it back.
  - Every other class has recall of at least 0.94.
- **The two models share most of their table errors:** of the 100 test tables, the MLP gets 42 wrong and PointNet 29, and 23 of those are wrong for both. Most of PointNet's table errors are also MLP errors, despite different inputs and architectures, which suggests the hardest tables are genuinely desk-like rather than exposing one model's weakness (an interpretation, not a test).
- **Probabilities are confidences, not calibrated probabilities.** For example, on `table_0398` both models predict desk, with 80% (MLP) and 91% (PointNet).

## HW3: giving PointNet back the size that normalization removes

HW3 asks for one deliberate change to the HW2 model, motivated by a hypothesis, tested against that model with everything else held fixed, plus an experiment that helps explain the result. Everything here is on branch `hw3-design`.

### Task and dataset

Unchanged from HW2: 10-class classification of ModelNet10 meshes, with the same manifest and split (train 3,392 / val 599 / test 908), the same 1,024 stored points per object, and the same training settings. Decisions are made on validation; test is evaluated once per run and was looked at only after the validation verdict was committed.

### Baseline

The HW2 vanilla PointNet (section 5), unchanged: no T-Nets, no augmentation, the same 1,024 points every epoch. Level 1: test accuracy 0.903, validation 0.955.

![Baseline PointNet with the HW3 scale input](results/figures/hw3_architecture.png)

### The limitation and the hypothesis

- **Where the errors are.** Two confusions cause 60 of PointNet's 88 test errors. On validation, night stand ↔ dresser alone is 16 of 27 errors (6 + 10).
- **What normalization removes.** `normalize` divides every object by its radius, so the network never sees absolute size. Before normalization, training-set night stands have a median radius of 19.5 and dressers 30.2 (10th–90th percentiles 16.1–25.8 vs. 23.3–39.2; `training/raw_scale.py`).
- **Size separates that pair better than the shape ratio that survives normalization.** A single cutoff on log radius, chosen on train, scores 0.767 balanced accuracy on the 60 validation night stands and dressers; the same cutoff on height ÷ radius scores 0.533, about chance. The baseline gets at most 0.73 of those 60 right (plain accuracy, so not an exact comparison).
- **Why size for this pair and not the other.** Size came to mind for night stands and dressers but not for tables and desks, because tables and desks aren't inherently different sizes (their radii overlap).
- **Why keep the normalization.** Without it, a large object's points would be far more spread out than a small one's, so the network would see the same shape at two sizes as two very different things (PointNet's per-point functions are learned over the unit sphere, supplementary Fig. 19, and ModelNet's raw units vary by six orders of magnitude). Adding size beside the shape features instead keeps shape processing identical, so any change comes from the size input.
- **The PointNet paper** lists rotation and translation as examples of invariances (§4.2); scale invariance comes from its preprocessing ("normalize them into a unit sphere", §5.1), not from a stated principle.
- **Hypothesis:** I hypothesize that giving PointNet each object's size alongside its normalized shape will reduce night stand ↔ dresser confusion without hurting other classes.
- **Predicted failure modes, written before running:**
  1. **Mixed units.** ModelNet is CAD from many websites; radii range from 0.145 to 168,000. The network could learn a file's units rather than the object's size.
  2. **Ignored input.** One number beside 1,024 shape features may get almost no weight (the paper's supplement, §F, shows the global feature's width matters).
  3. **No change for table/desk.** Their sizes overlap. (Honestly, I'm not even personally sure what differentiates some tables from desks in the data.)
  4. **Too little evidence.** The failure I thought most likely: with only 60 validation night stands and dressers and four seeds, the data may not be big enough to detect a small real effect. (Raised before running, in the design discussion of statistical power; added to this list afterwards.)
- **ModelNet defines no class boundaries.** Labels came from search results checked by yes/no answers on thumbnails, so some confusions may be label ambiguity rather than model error.

### The modification

- **The scale feature.** Each object's raw radius (`training/build_scales.py` → `data/points/scales.npz`, matched to the point files by id) is log-transformed, then mapped to a standard normal quantile by its rank among the training objects (`src/shapes/scale.py`). Rank, not mean and standard deviation, because a handful of files in very different units would otherwise set the scale for everyone. The map is fit on train only and stored in each checkpoint.
- **Where it enters.** A 512 × 1 weight times the feature is added to the output of the first head layer (FC 1024 → 512, before its batch norm), which is the same as giving that layer a 1,025th input. Shape processing is untouched.
- **Initialized at zero and created last,** so no random numbers are drawn: for the same seed, every other weight, the dropout masks and the batch order match the baseline, and at the first step the model *is* the baseline.
- **`train.py --scale {none,real,shuffled}`** (PointNet only; default `none`, which reproduces level 1 exactly).
  - `real`: each object gets its own size.
  - `shuffled` (the control): the same feature values, randomly reassigned across objects of all classes and re-shuffled every epoch. Same extra input, same extra weight, no information about the object. If `real` helps and `shuffled` doesn't, the gain came from size, not from adding an input.

### Experimental design

- **Three conditions × four seeds (0–3), paired by seed.** Seed 0 of `none` is exactly the HW2 model.
- **Decision rule, agreed before any run:** it worked if `real` has fewer night stand ↔ dresser validation errors than **both** `shuffled` and `none` **in all four seeds** (ties count as losses), and its mean number of other validation errors rises by no more than the baseline's own seed-to-seed range.
- The rule is deliberately strict and has low power: a real but small effect can fail it.
- **Follow-up (exploratory, after the verdict):** 16 more seeds (4–19), with two questions written down before running and judged on those seeds only.

### Running the experiments

From the repo root, after the setup and data steps in [Running](#running):

```bash
uv run python training/build_scales.py
uv run python training/raw_scale.py
uv run python training/hw3_runs.py
uv run python training/hw3_summary.py
uv run python training/hw3_summary.py --show-test
uv run python training/hw3_analysis.py
uv run python training/hw3_runs.py --seeds 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19
uv run python training/hw3_followup.py
uv run python training/hw3_figures.py
```

- `build_scales.py` measures every object's raw radius (about a minute); `raw_scale.py` prints the per-class size table and the single-cutoff check (train and validation only).
- `hw3_runs.py` trains the 12 runs into `runs/hw3/<condition>-s<seed>/` (about 50 s each on an RTX 4080 laptop GPU). It skips finished runs and refuses to reuse a half-finished folder.
- `hw3_summary.py` prints the validation table and applies the rule (seeds 0–3 only); `--show-test` adds test. `hw3_analysis.py` re-scores the `real` models with their size input switched off or shuffled (no retraining). `hw3_followup.py` answers the follow-up questions on seeds 4–19.
- Results are written to `results/hw3_summary.json`, `hw3_analysis.json`, `hw3_followup.json`; figures to `results/figures/hw3_*.png`. `runs/` is gitignored.

### Main results

**1. The rule was not met.** `real` beat `shuffled` and `none` in 3 of 4 seeds each; seed 3 tied `shuffled` (15 vs. 15) and lost to `none` (15 vs. 14). The guardrail on other errors was met.

| Seeds 0–3, validation (means) | none | real | shuffled |
|---|---|---|---|
| Night stand ↔ dresser errors | 15.5 | 14.0 | 16.25 |
| Dresser → night stand | 9.5 | 7.25 | 9.5 |
| Night stand → dresser | 6.0 | 6.75 | 6.75 |
| Other errors | 13.75 | 15.5 | 13.75 |
| Accuracy | 0.951 | 0.951 | 0.950 |

The small reduction was all in dressers called night stands, and the baseline's own seed-to-seed range (14–17) was as large as the effect.

**2. Test, viewed after the verdict, showed no reliable gain** on the pair for seeds 0–3 (means 27.25 / 26.5 / 26.25), and an unexpected one: two `real` runs called 55 and 49 test tables desks (baseline, same seeds: 18–29). At first this looked like predicted failure 3 ("no change for table/desk") was wrong; points 3 and 4 show that size did not cause these jumps.

**3. The models barely use size.** Re-scoring each `real` model with its size input switched off changes under 1% of predictions (1–6 of 599 validation, 3–9 of 908 test). Where size is used it points the right way: removing it never lowers night stand ↔ dresser errors and adds up to 5. Predicted failure 2, mostly confirmed.
- **The table/desk spike is not caused by size at prediction time:** with size switched off, those two models still call 55 and 48 tables desks, and the misclassified tables have the same size feature as correctly classified ones.
- **Test tables are sized differently from training and validation tables** (raw-radius 10th percentile 28.9 vs. 19.7 and 18.2), which is part of why validation, drawn from ModelNet's training set, never showed the table/desk problem.
- **Mixed units, named:** the smallest radii are `bed_0057` (0.145) and `dresser_0092` (0.163), the largest `chair_0043` (168,000). The rank map makes `dresser_0092` the smallest dresser in the data (predicted failure 1).

**4. Follow-up, 16 new seeds (exploratory).**

| Seeds 4–19 (means) | none | real | shuffled |
|---|---|---|---|
| Validation night stand ↔ dresser errors | 14.4 | 14.7 | 15.0 |
| Test night stand ↔ dresser errors | 31.1 | 24.4 | 27.3 |
| Runs with > 34 test table → desk errors | 3 of 16 | 2 of 16 | 3 of 16 |
| Test accuracy | 0.896 | 0.904 | 0.897 |

- The table/desk spikes appear in every condition at similar rates, so they look like chance, not an effect of size. The two seed 0–3 spikes (55, 49) remain the largest values in all 60 runs.
- On test, `real` has fewer pair errors than `none` in 14 of 16 seeds (never more), but `shuffled` also beats `none`, so about half of that gain comes from adding an input at all. The part due to size itself (`real` vs. `shuffled`) is about 3 of 172 test night stands and dressers per run, lower in 10 of 16 seeds. Validation shows no difference.
- Predicted failure 4 (too little evidence) fits: nothing showed on validation with four seeds, and the small test effect appeared only with 16.

![Per-run errors by condition](results/figures/hw3_results.png)

![Training curves for all 60 runs](results/figures/hw3_curves.png)

- **Training behaved the same in all three conditions:** training loss falls steadily, validation loss is jagged (single-epoch spikes up to about 1.2), and the epoch early stopping keeps varies widely (8 to 34 in seeds 0–3). The scale input adds 512 parameters (811,914 → 812,426); per-run training times were similar across conditions (33–66 s).

### What I learned

- A feature that separates two classes on its own (size: 0.77 balanced accuracy) can still have only a small effect inside a network that gives it one input among 1,025.
- The control mattered: without `shuffled`, the follow-up's test gain over the baseline (about 6.6 errors per run) would have been credited to size, when about half of it comes from adding any input.
- Testing a cause directly beat reading it off a comparison. Comparing `real` with `shuffled` made the table → desk jumps look like a size effect; switching size off inside the trained models showed size wasn't causing them at prediction time.
- I was most surprised that the test benefit didn't show up in validation. Validation comes from ModelNet's training files and resembles them, not test (test tables are sized differently), so a model chosen on validation can hide what only test shows.
- Four seeds were too few to see an effect of this size; the seed-to-seed spread was as large as the effect.
- Fixing the decision rule before running kept me from reading a 3-of-4-seeds result as a success.
- If I started over, I would have tried to separate tables and desks by point structure, looking for drawers, after first checking whether ModelNet's desks actually have drawers more often than its tables.
- **Next:** give size more capacity than one number, e.g. binned log radius with a learned embedding, which could also learn that extreme sizes mean "units unreliable". Table vs. desk looks like a structural problem (drawers, local shape), better suited to models that look at local neighborhoods. For HW4 I will try either a larger dataset, for more evaluation power, or desk vs. table with a different model, starting with a blind check of the desk/table labels.

### Files added or changed for HW3

- `src/shapes/pointcloud.py` (`center_radius`), `src/shapes/scale.py` (radius loading, rank-to-normal map), `src/shapes/model.py` (`use_scale`, `scale_weight`)
- `training/train.py` (`--scale`, validation confusion matrix in the results), `training/build_scales.py`, `training/raw_scale.py`
- `training/hw3_runs.py`, `hw3_summary.py`, `hw3_analysis.py`, `hw3_followup.py`, `hw3_figures.py`
- `results/hw3_summary.json`, `hw3_analysis.json`, `hw3_followup.json`, `results/figures/hw3_*.png`
- The app (backend and Train form) doesn't know about `--scale` yet; its runs default to `none`.


## HW4: DGCNN, a neighborhood ablation, and a label check

**Question.** PointNet confuses tables and desks more than any other pair. It processes each point independently and pools once, so it never looks at a point's neighborhood, where drawers and shelves live. Does an architecture that builds features from neighborhoods help?

**Models.** PointNet (the HW2/HW3 baseline, seeds 0–2 from HW3, not retrained); DGCNN [Wang et al. 2019] with k = 20 neighbors; and DGCNN with k = 1, where each point's only neighbor is itself, so it keeps everything about DGCNN except neighborhoods (same parameters, activations, pooling and head). Three seeds each, all with the baseline's training recipe (AdamW, lr 1e-3, early stopping on validation loss).

**Rules written first.** `results/hw4_rule.md` holds every comparison rule, each committed before the runs it governs (`1cc9c47`, `97d33c1`, `aa708fd`).

**Results** (`results/hw4_summary.json`; means over seeds 0–2):

| Model | Val acc | Test acc | Macro-F1 | Test table↔desk errors | Parameters | s/epoch |
| --- | --- | --- | --- | --- | --- | --- |
| PointNet | 0.9505 | 0.8968 | 0.893 | 30.0 (35, 28, 27) | 811,914 | 1.3 |
| DGCNN k = 20 | 0.9432 | 0.9001 | 0.897 | 39.3 (47, 19, 52) | 1,801,866 | 20.1 |
| DGCNN k = 1 | 0.9533 | 0.9115 | 0.909 | 28.7 (32, 21, 33) | 1,801,866 | 5.2 |

- **Verdicts:** DGCNN was worse than PointNet on validation (below every PointNet seed) and did not reduce table↔desk errors in every seed; it was also worse than k = 1. **No detectable benefit from neighborhoods.**
- **Per-object analysis** (`results/hw4_objects.json`): 14 test tables are called desks by at least 7 of the 9 runs; DGCNN's large table→desk spikes (43 and 49 errors) are those plus seed-specific extras.
- **Label check** (`results/hw4_label_check.json`): with a desk criterion committed before viewing test tables, 13 of those 14 core tables are tables, and misclassified tables were not more desk-like than correctly classified ones. Mislabeled desks don't explain the stable errors. Exploratory: 6 of the 14 core tables can only be sat at from one side, against 1 of 15 tables every model gets right.
- **Augmentation follow-up** (`results/hw4_augment_summary.json`): up-axis rotation and jitter lowered validation accuracy for PointNet and DGCNN k = 1 (k = 1's table↔desk errors fell in every seed, but its test accuracy dropped from 0.9115 to 0.8844). For DGCNN k = 20 it removed the table→desk spikes (at most 26 per seed, against 47 and 52) and moved early stopping from epochs 7–9 to 21–48, with no detectable change in validation accuracy.
- **App model:** DGCNN seed 1 (highest validation accuracy among the three seeds), in `backend/model/dgcnn.pt`.

**Reproduce** (from the repo root, after Setup and Rebuild the data below):

```bash
uv run python training/check_dgcnn.py
for s in 0 1 2; do uv run python training/train.py --model dgcnn --seed $s --out-dir runs/hw4/dgcnn-s$s; done
for s in 0 1 2; do uv run python training/train.py --model dgcnn --k 1 --seed $s --out-dir runs/hw4/dgcnn-k1-s$s; done
uv run python training/hw4_summary.py
uv run python training/hw4_objects.py
```

- The PointNet baseline runs come from HW3: `uv run python training/hw3_runs.py` (they land in `runs/hw3/none-s*`).
- Augmented runs: the same commands with `--augment` and the folders `runs/hw4/pointnet-aug-s$s`, `dgcnn-aug-s$s` and `dgcnn-k1-aug-s$s`; then `uv run python training/hw4_summary.py --augmented`.
- DGCNN takes about 20 s per epoch and 6.7 GB of GPU memory at batch 32 on an RTX 4080 laptop GPU; each run took about 8–10 minutes.
- The label check used the app's review panel; the tally and export script is in the report, and the verdicts are in `results/hw4_label_check.json`.

**HW4 files**
- `src/shapes/model.py` (`knn`, `edge_features`, `DGCNN`), `src/shapes/defaults.py` (DGCNN defaults)
- `training/train.py` (`--model dgcnn`, `--k`, `--augment`), `training/check_dgcnn.py`, `training/hw4_summary.py`, `training/hw4_objects.py`
- `backend/main.py` (DGCNN, `POST /uploads`, `GET /uploads/{id}/mesh`), `backend/runs.py` (DGCNN training form)
- `frontend/src/components/UploadView.jsx` and changes to `MeshViewer`, `PredictionPanel`, `models.js`, `route.js`
- `results/hw4_rule.md`, `hw4_summary.json`, `hw4_objects.json`, `hw4_label_check.json`, `dgcnn.json`

## Features implemented

- [x] Dataset manifest with stratified train/val split
- [x] Mesh normalization and area-weighted surface sampling
- [x] Preprocessed point-cloud dataset
- [x] Voxel occupancy features
- [x] Baselines (majority class, logistic regression)
- [x] Two neural networks (VoxelMLP, PointNet) with a shared training loop, early stopping, saved weights, loss curves, and test metrics
- [x] FastAPI model server with checkpoint checks
- [x] 3D mesh viewer (React Three Fiber)
- [x] Classify button with both models' class probabilities side by side
- [x] Filter for misclassified objects (any model, PointNet, or Voxel MLP)
- [x] Object info strip (file, vertex and face counts) and an About panel
- [x] Label review form with history
- [x] SQLite database of label reviews (append-only)
- [x] Training hyperparameters as command-line flags, with per-epoch progress written as the run goes
- [x] Backend routes to start, list, follow, and cancel training runs (separate process, one at a time)
- [x] Explore / Train navigation
- [x] Interactive Training form
- [x] Training Monitor (live loss and accuracy curves, final train/val/test metrics, test confusion matrix and recall, past runs)
- [x] HW3: per-object size feature (rank-mapped log radius) as an optional PointNet input, with a shuffled control
- [x] HW3: 3 conditions × 4 seeds with a decision rule fixed before running, failure analysis, and a 16-seed follow-up
- [x] HW4: DGCNN (k = 20) and a k = 1 ablation, 3 seeds each, with comparison rules committed before the runs
- [x] HW4: DGCNN in the app (third prediction column, "DGCNN wrong" filter, Train form)
- [x] HW4: Upload view: classify your own `.off` mesh with every model (size and format checked, readable errors)
- [x] HW4: per-object failure analysis across all nine runs, and a label check with a pre-committed criterion
- [x] HW4: training augmentation (`--augment`: up-axis rotation and jitter) as a follow-up

**Annotation:** yes. Each object's label can be reviewed (ok / wrong with the correct class / ambiguous), with a mesh-problem flag and a note; every review is kept.
**Backend/database:** yes. FastAPI serves objects, meshes, predictions, uploads, reviews, and training runs; label reviews are stored in SQLite (`backend/reviews.db`, gitignored), and each training run keeps a record in `runs/<id>/run.json`.

## Libraries and frameworks

- **Python:** PyTorch, NumPy, scikit-learn, trimesh, matplotlib, FastAPI, Uvicorn
- **Frontend:** React 19, Vite, three.js, React Three Fiber, drei
- **Environment:** uv (Python ≥ 3.14, see `pyproject.toml`); Node.js and npm (exact versions in `frontend/package-lock.json`)

## Running

### Setup

```bash
uv sync
export MODELNET_ROOT=/path/to/ModelNet10
cd frontend && npm ci && cd ..
```

- `MODELNET_ROOT` is the folder that contains `bathtub/`, `bed/`, and so on, each with `train/` and `test/` inside.
- `npm ci` installs exactly the versions in `package-lock.json` (it fails if `package.json` and the lockfile disagree), so the frontend can't drift to a React version React Three Fiber doesn't support.

### Rebuild the data

```bash
uv run python -m shapes.manifest --out-dir data
uv run python training/build_dataset.py
```

The first command is only needed if `data/manifest.csv` is missing; the committed one is the canonical split. The second command takes about a minute.

### Baselines

```bash
uv run python training/baselines.py
```

This writes `results/baselines.json`. Every step is deterministic, so a rerun reproduces the same numbers.

### Train and plot

```bash
uv run python training/train.py --model mlp
uv run python training/train.py --model pointnet
uv run python training/train.py --model dgcnn
uv run python training/plot.py
```

The committed `backend/model/dgcnn.pt` and `results/dgcnn.json` are DGCNN seed 1 (see [HW4](#hw4-dgcnn-a-neighborhood-ablation-and-a-label-check)); `--model dgcnn` with no seed trains seed 0 and overwrites them.

- Each training run writes `backend/model/<model>.pt` and `results/<model>.json` (metrics, confusion matrix, per-epoch history). Training uses the GPU if one is available.
- `plot.py` reads the JSON files and writes `results/figures/curves.png`, `confusion_mlp.png`, and `confusion_pointnet.png`; it doesn't retrain.
- The committed weights and results come from seed 0. Retraining overwrites them.
- To try other settings without touching the committed files, give the run its own folder:

```bash
  uv run python training/train.py --model mlp --hidden 512 128 --activation gelu --out-dir runs/my-test
```

### The app (two terminals)

Backend:

```bash
uv run uvicorn main:app --app-dir backend --port 8000
```

This uses the `MODELNET_ROOT` exported in Setup.

Frontend:

```bash
cd frontend
npm run dev
```

Then open `http://localhost:5173`. The frontend calls `/api/...`, and Vite's dev server forwards those requests to the backend on port 8000, so no CORS setup is needed. If the app runs on a remote machine, forward only port 5173 (for example `ssh -L 5173:localhost:5173 <host>`).

The backend creates `backend/reviews.db` the first time it starts. Delete the file to start with no reviews.

The app has three views: **Explore** (browse, classify, review labels), **Upload** (pick a `.off` file; the server normalizes and samples it like the training data, runs every model, and keeps the last 20 uploads in memory for the viewer), and **Train**. Uploads over 20 MB are refused; empty or unreadable files get a message saying why.

## AI and borrowed code

- Code in this repository was written collaboratively with Claude (Anthropic). Claude drafted code section by section with explanations; I reviewed it, ran it, and checked each section's output before moving on. Design decisions were discussed and made together. Claude also helped with debugging and plots, and drafted documentation, including this README, which I edited.
- **HW3:** Claude acted as a sounding board for candidate limitations, pulled the error pattern out of my HW2 results and asked what normalization does to every object, wrote the HW3 code and scripts, including the analysis and plotting scripts, with explanations and tested them on synthetic data, reviewed my reasoning for overstatements at my request, and drafted this section and the experiment summary, which I edited. I chose the size limitation over my other ideas and its suggestions, the design (keep normalization, add size before the head), the rank-to-normal transform from options it laid out, four seeds, the non-target guardrail in the decision rule (Claude proposed the all-seeds criterion) and the 16-seed follow-up, and I edited the code and ran every experiment and check on my own machine. Claude also made mistakes that were caught before any result was affected, such as a bug that read the size feature as the labels when building the confusion matrix.
- **HW4: [TODO Sabine: check and edit.]** Claude proposed the plan and DGCNN as the simplest architecture that tests the question; I chose it, and chose to add the k = 1 ablation, the augmentation follow-up and the per-object analysis after Claude laid out their cost. Claude wrote the code as patches with explanations (DGCNN, the training flags, the check, summary and analysis scripts, the upload route and view) and drafted the comparison rules, this section and the report; I applied and ran everything on my machine, agreed and committed each rule before its runs, made the label observations, wrote the desk criterion and did the label review. Mistakes caught along the way are listed in the report.
- **PointNet** was implemented from the paper's description (Fig. 2 and Appendix C), not adapted from the authors' code.
- **DGCNN** follows the layer sizes and defaults of the authors' PyTorch implementation ([WangYueFt/dgcnn](https://github.com/WangYueFt/dgcnn), `pytorch/model.py`, `main.py`); the code was written for this repository, and the neighbor search uses the same squared-distance expansion as that implementation.
- No code was copied or adapted from other sources. I looked at files from a previous deep learning course (DS6050) for reference.

## References

- Z. Wu, S. Song, A. Khosla, F. Yu, L. Zhang, X. Tang, J. Xiao. *3D ShapeNets: A Deep Representation for Volumetric Shapes.* CVPR 2015. arXiv:1406.5670. (ModelNet)
- C. R. Qi, H. Su, K. Mo, L. J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation.* CVPR 2017. arXiv:1612.00593.
- D. Maturana, S. Scherer. *VoxNet: A 3D Convolutional Neural Network for Real-Time Object Recognition.* IROS 2015. (Background on voxel-based classification; not used in the code.)
- I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019. (AdamW)
- Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, J. M. Solomon. *Dynamic Graph CNN for Learning on Point Clouds.* ACM Transactions on Graphics, 2019. arXiv:1801.07829. (DGCNN)