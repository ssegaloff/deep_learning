# HW4 comparison rule (written before any DGCNN run)

**Question.** HW3 left table/desk as PointNet's largest and least stable error. A desk's distinguishing parts (drawers, a modesty panel) are local structure. PointNet processes each point independently and pools once over the whole object, so it has no operation that looks at a point's neighborhood. DGCNN (Wang et al. 2019) builds features from each point's nearest neighbors, recomputed in feature space at every layer. Does adding neighborhoods help?

**Models.** Baseline: HW2/HW3 PointNet, `none` condition, seeds 0–2 (runs from HW3, not retrained). New: DGCNN, layer sizes and k = 20 from the authors' PyTorch code, seeds 0–2.

**Held fixed.** Data (ModelNet10, 1,024 points, unit-sphere normalization), split, optimizer and schedule (AdamW, lr 1e-3, weight decay 1e-2, constant rate), early stopping on val loss (patience 15, max 200 epochs), no augmentation. Batch size and dropout are each model's own paper or code values (PointNet 32 / 0.3, DGCNN 32 / 0.5). Same seed means the same batch order (seeded loader); the initial weights and dropout masks differ, since the architectures differ.

**Baseline numbers** (from `results/hw3_summary.json`, seeds 0, 1, 2):
- val accuracy 0.9549, 0.9516, 0.9449 (mean 0.9505)
- test accuracy 0.9031, 0.8844, 0.9031 (mean 0.8969)
- test table↔desk errors 35, 28, 27 (mean 30.0)
- test night_stand↔dresser errors 25, 33, 27 (mean 28.3)

**Q1, overall (val).** DGCNN is "better" if its mean val accuracy is above every PointNet seed (> 0.9549), "worse" if below every PointNet seed (< 0.9449), otherwise "no detectable difference." One val object is 0.17 points.

**Q2, the hypothesis (test only).** Val barely contains the problem (3 table/desk errors for PointNet seed 0), so this can only be checked on test. Supported if DGCNN has fewer test table↔desk errors than PointNet in each of seeds 0, 1, 2. Not supported otherwise. Both directions (table→desk, desk→table) are reported.

**Reported either way (description, no pass/fail).** Test accuracy, macro-F1, balanced accuracy, per-class recall, night_stand↔dresser errors, training time, parameter count.

**Limits stated in advance.**
- Three seeds detect only large effects. PointNet's own test table↔desk errors range 27–35 over these seeds and 6–40 over HW3's 20 seeds.
- PointNet's test results were already seen during HW3. DGCNN's test set is evaluated once per run, after val-based early stopping, and never used for selection.
- ModelNet does not define table vs desk (3D ShapeNets, arXiv:1406.5670 §5). Some errors may be label ambiguity, which no architecture can fix.
**App checkpoint.** The app uses the DGCNN seed with the highest val accuracy (ties: lowest seed), chosen before test results are viewed.

## Addendum (Dec 17, before any k = 1 run): neighborhood ablation

**Why.** DGCNN differs from PointNet in more than neighborhoods: 1,801,866 vs 811,914 parameters (most of the extra in conv5 and the head), LeakyReLU, dropout 0.5, max + mean pooling. A k = 20 win over PointNet alone can't be credited to neighborhoods.

**Ablation.** DGCNN with k = 1, seeds 0–2, everything else identical (`--k 1`). Each point's only neighbor is itself, so every edge feature is (0, x_i): per-point processing, as in PointNet, inside DGCNN's layers, pooling and head. Same parameter count; the half of each EdgeConv weight that reads x_j − x_i receives only zeros.

**Q3.** Neighborhoods supported if k = 20 has fewer test table↔desk errors than k = 1 in each of seeds 0, 1, 2. On val, k = 20 is "better" than k = 1 if its mean val accuracy is above every k = 1 seed, "worse" if below every k = 1 seed, otherwise no detectable difference.

**How the three models will be read together** (fixed now):
- k = 20 better than both PointNet and k = 1 → support for neighborhoods.
- k = 20 and k = 1 similar, both better than PointNet → the gain comes from the rest of DGCNN (capacity, pooling, head), not neighborhoods.
- No model better than PointNet → no detectable benefit from either.
- Any other pattern is reported as it comes out, without a story fitted afterwards.

## Label check criterion (Dec 17, formed on train objects, before viewing test tables)

Desk: a work surface with built-in storage (drawers, shelves or a hutch) or a corner/L shape. Table: a flat surface on supports without these.

## Label check criterion (Dec 17, formed on train objects, before viewing test tables)

Desk: a work surface with built-in storage (drawers, shelves or a hutch) and knee space for sitting at it, or a corner/L shape. Table: anything else with a flat top on supports.

Sets: every test table PointNet seed 0 calls a desk; and as many correctly classified test tables (all models right), taking every third in list order. Verdicts recorded in the review panel without clicking Classify. One annotator, not blind to the set. No label is changed for any metric.

## Note on the reading table (Dec 17, after the addendum was committed, before any result was summarized)

The addendum did not name the metric for "better". It is test table-desk errors, fewer in every seed (the Q2/Q3 metric); val verdicts are reported separately. Implemented in training/hw4_summary.py.

**Clarification (Dec 17, before viewing test tables):** the criterion above was appended twice by mistake. The second (with knee space) is the one applied; the first is superseded.

## Addendum 2 (Dec 17, ~22:00, after the first summary, before any augmented run): training augmentation

Why: DGCNN's best epochs were 7-9 while training accuracy kept rising (seen in the first summary), and the PointNet paper trains with augmentation (5.1) that our baseline skips. Change: --augment rotates each training batch by a random angle about the up (z) axis and adds Gaussian jitter (sigma 0.02); val and test untouched. Applied to PointNet, DGCNN k=20 and DGCNN k=1, seeds 0-2, everything else unchanged. Q4, per model, augmented vs its own unaugmented runs: val better if the augmented mean val accuracy is above every unaugmented seed, worse if below every one, else no detectable difference; test table-desk supported if fewer in every seed. Test accuracy and macro-F1 reported as description. This follows from a pattern seen in these results, so it is a follow-up, not a confirmation. If time runs out, unfinished models are reported as incomplete, with no verdict from partial seeds. The app checkpoint stays DGCNN k=20 seed 1.
