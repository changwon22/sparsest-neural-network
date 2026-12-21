# Classification datasets

Binary classification datasets from the [UCI Machine Learning Repository](https://archive.ics.uci.edu), downloaded from `https://archive.ics.uci.edu/static/public/<id>/<name>.zip`: the first 13 files on 2026-11-22, and balloons (4 files), vertebral-column, magic-gamma-telescope and liver-disorders on 2026-12-05. A dataset's page is `https://archive.ics.uci.edu/dataset/<id>`.

**Format of every `.txt` file:** comma-separated. The first row is a header of column names; every row after it is numeric, with no missing values. Features come first and the class label (`0`/`1`) is in the last column. Features are in their original units; `train_classification.py` scales them at training time.

**Column names:**
- Columns that were not recoded keep UCI's variable name (e.g. `Recency`, `vconst_corr`). planning-relax has no names in UCI, so its columns are `coef1`–`coef12`.
- A `0`/`1` column created from a categorical value is named **`attribute=value`**, meaning it is 1 exactly when the original attribute had that value. For example, `A13=g`, `A13=p`, `A13=s` are the one-hot columns of credit attribute A13, and `Sex=female` is 1 for female patients.
- The label column follows the same convention: `Class=die` means label 1 = died. A plain name (`class`, `outcome`) means UCI's own 0/1 coding was kept.

**Rules applied to every dataset:**
- Drop ID or index columns.
- Drop every column with missing values (`?`). Rows are never dropped, with one documented exception: one extreme outlier in vertebral-column.
- Drop every column that has the same value in all rows. It carries no information and cannot help separate the classes.
- **Drop known collinearities:** when a feature is an exact linear function of other features, drop the derived one and keep the primary measurements. A network can rebuild the dropped column, so it adds no information, only another weight to count.
  - Every file was checked for exact linear dependencies by computing the rank of its feature matrix with an intercept. Only two exist: blood-transfusion's Monetary = 250 × Frequency and vertebral-column's sacral_slope = pelvic_incidence − pelvic_tilt. Both derived columns were dropped on 2026-12-05.
  - **Exception:** each complete one-hot group (credit-approval's A13 and MONK's a1, a2, a4, a5) sums to 1, so it is collinear with the bias. These groups are kept whole on purpose, so that every value has its own column and a sparse network can use any single value.
- Every remaining column must be either **binary** or **purely numeric**: a measurement, count or continuous quantity, where differences between values are meaningful.
  - binary attributes (two values) → one `0`/`1` column
  - nominal attributes (unordered, more than two values) → **one-hot**: one `0`/`1` column per value
  - **ordinal attributes with more than two levels** (ordered grades or categories, e.g. low/medium/high) → the **whole dataset is discarded**, since an integer code would impose equal spacing between levels
- Keep only datasets with at most 20 features (D) after these steps.

## Included (20 files from 16 UCI datasets)

D = number of features. Class 1 / 0 = number of instances in each class.

| File | UCI id | Rows | D | Class 1 / 0 | Dropped | Encoding · label (1 vs 0) |
|---|---|---|---|---|---|---|
| `acute-inflam-nephritis.txt` | 184 | 120 | 6 | 50 / 70 | bladder-inflammation (the other target) | temperature; 5 symptoms yes/no → 1/0; no one-hot · nephritis yes vs no |
| `acute-inflam-urinary.txt` | 184 | 120 | 6 | 59 / 61 | nephritis (the other target) | same · bladder inflammation yes vs no |
| `balloons-adult-or-stretch.txt` | 13 | 20 | 4 | 12 / 8 | — | UCI file `adult-stretch.data`; color, size, act, age are binary → `color=yellow`, `size=small`, `act=stretch`, `age=adult`; no one-hot · inflated (T) vs not (F); rule: adult OR stretch |
| `balloons-adult-and-stretch.txt` | 13 | 20 | 4 | 8 / 12 | — | UCI file `adult+stretch.data`; same encoding · rule: adult AND stretch |
| `balloons-yellow-and-small.txt` | 13 | 20 | 4 | 8 / 12 | — | UCI file `yellow-small.data`; same encoding · rule: yellow AND small |
| `balloons-yellow-small-or-adult-stretch.txt` | 13 | 16 | 4 | 7 / 9 | — | UCI file `yellow-small+adult-stretch.data`; same encoding · rule: (yellow AND small) OR (adult AND stretch) |
| `banknote-authentication.txt` | 267 | 1372 | 4 | 610 / 762 | — | all continuous; no one-hot · class as provided |
| `blood-transfusion-center.txt` | 176 | 748 | 3 | 178 / 570 | Monetary (= 250 × Frequency, collinear; dropped 2026-12-05) | Recency, Frequency, Time: counts or months; no one-hot · donated in March 2007 vs not |
| `climate-simul-crashes.txt` | 252 | 540 | 18 | 494 / 46 | Study, Run (index columns) | all continuous in [0, 1]; no one-hot · success vs failure (as provided) |
| `credit-approval.txt` | 27 | 690 | 10 | 307 / 383 | A1, A2, A4–A7, A14 (all have missing values) | A3, A8, A11, A15 continuous; A9, A10, A12 t/f → 1/0; **one-hot: A13 (g, p, s) → 3 columns**. Attribute meanings are anonymized by UCI · approved (+) vs not (−) |
| `habermans-survival.txt` | 43 | 306 | 3 | 81 / 225 | — | age, operation year, number of positive nodes; no one-hot · died within 5 years vs survived |
| `hepatitis.txt` | 46 | 155 | 4 | 32 / 123 | 15 of 19 features with missing values | Age; Sex (male/female → 0/1), Antivirals and Histology (no/yes → 0/1); no one-hot · died vs lived |
| `indian-liver-patient.txt` | 225 | 583 | 9 | 416 / 167 | A/G Ratio (4 missing) | age and lab values; Gender Female/Male → 0/1; no one-hot · liver patient vs not |
| `liver-disorders.txt` | 60 | 345 | 5 | 155 / 190 | selector (a train/test split marker, not a class); drinks (turned into the label) | 5 blood tests, continuous; no one-hot · **drinks > 3** vs ≤ 3 half-pint equivalents of alcohol per day (our choice, see below) |
| `magic-gamma-telescope.txt` | 159 | 19020 | 10 | 12332 / 6688 | — | 10 continuous image parameters from a Monte Carlo simulation; no one-hot · gamma (signal) vs hadron (background) |
| `monks1.txt` | 70 | 432 | 15 | 216 / 216 | Id | **one-hot: a1, a2, a4 (3 values each) and a5 (4 values)**; a3, a6 binary (1 if code 1). All 432 inputs (`monks-1.test`) · as provided |
| `monks2.txt` | 70 | 432 | 15 | 142 / 290 | Id | same, from `monks-2.test` |
| `monks3.txt` | 70 | 432 | 15 | 228 / 204 | Id | same, from `monks-3.test`, which is noise-free (only the training file has noise) |
| `planning-relax.txt` | 230 | 182 | 12 | 52 / 130 | — | wavelet coefficients, continuous; no one-hot · original class 2 vs 1. UCI does not say which code is planning and which is relax |
| `vertebral-column.txt` | 212 | 309 | 5 | 209 / 100 | 1 row, an extreme outlier (see below); sacral_slope (= pelvic_incidence − pelvic_tilt, collinear) | 5 continuous biomechanical measurements, from the 2-class file `column_2C_weka.arff`; no one-hot · abnormal (disc hernia or spondylolisthesis) vs normal |

**MONK's problems:** these are artificial problems, made for a 1991 comparison of about 25 learning methods (Thrun et al., 1991, CMU-CS-91-197).

*Robots and labels.* Each problem describes imaginary robots by 6 attributes, a1–a6: head shape, body shape, is smiling, holding, jacket colour and has tie. They have 3, 3, 2, 3, 4 and 2 values, so there are exactly 3·3·2·3·4·2 = 432 possible robots. Each problem labels them by a known rule:
- **MONK-1:** head shape = body shape, or jacket colour = red.
- **MONK-2:** exactly two of the six attributes take their first value. This is a counting rule that has no short AND/OR form over the one-hot columns.
- **MONK-3:** (jacket colour = green and holding = sword) or (jacket colour ≠ blue and body shape ≠ octagon).

*Files.* UCI provides a `.train` and a `.test` file for each problem.
- Each `.test` file lists all 432 robots, labelled by the rule. It is the whole input space, not a held-out sample.
- Each `.train` file is a random subset of it, with 124, 169 and 122 rows. All of these rows appear in the matching `.test` file.
- In MONK-3's `.train` file, 6 of the 122 labels (about 5%) were deliberately flipped to test robustness to noise. The `.test` file has no noise.
- The original protocol was to learn from `.train` and report accuracy on `.test`, i.e. over every possible input.

*Why the files here use `.test`.* `train_classification.py` and `milp_classification.py` draw their own N training rows and report accuracy on the whole file. Building each file from the `.test` file has three consequences:
- the N rows are a random sample of the full input space;
- the whole-dataset accuracy is accuracy over every possible robot, which is what the original study measured;
- the noisy `.train` labels of MONK-3 are not used.

The `.train` files were not appended, since every row in them is already in the `.test` file.

*Encoding.* All attributes are nominal or binary, so they are one-hot encoded. UCI's files give only codes, so columns are named by attribute and code: for example, `a5=1` is 1 when attribute a5 has code 1. The target rules hold exactly on the encoded files.

**Balloons:** the data come from a concept-learning experiment in psychology (Pazzani, 1991). Its 4 files are 4 experimental conditions, each with its own rule, so they are kept as 4 datasets.
- Each file has every one of the 16 combinations of the 4 attributes exactly once. Three of the files also repeat 4 rows, which gives them 20 rows, although UCI's description says 16. The repeats are kept.
- Each file's labels follow its rule exactly, as checked on the data. UCI's description calls one file `small-yellow.data`, but the actual file is `yellow-small.data`, and its rule ends in a stray "or". The rule `yellow AND small` was confirmed on the data.
- The 1 of each binary column is the value that appears in the rules.
- N can't exceed 20, or 16 for `balloons-yellow-small-or-adult-stretch`.

**Vertebral column:** the archive has a 2-class and a 3-class version, each as `.dat` (rounded to 2 decimals) and `.arff` (full precision). The file here uses the 2-class `.arff`, which has the same 310 rows in the same order.
- **Outlier removed.** Data row 116 of the `.arff` was dropped (pelvic incidence 129.83, pelvic tilt 8.40, lumbar lordosis angle 48.38, sacral slope 121.43, pelvic radius 107.69, degree of spondylolisthesis 418.54, class Abnormal). Its spondylolisthesis value is 2.8 times the next largest (148.75). Min-max scaling over the file would therefore squeeze all other patients into a narrow band of that feature. The row's sacral slope, 121.43 against a next largest of 79.70, was just as extreme, before that column was dropped.
- **Collinear column dropped.** sacral_slope = pelvic_incidence − pelvic_tilt holds exactly (to 1e-8). This is a geometric identity of the pelvis, so sacral_slope, the derived quantity, was dropped.

**MAGIC gamma telescope:** the events are simulated, not observed. They come from the Monte Carlo program CORSIKA (Bock et al., 2004).
- UCI notes that the hadron class is under-represented relative to real data. It also says plain accuracy is not meaningful for this dataset and recommends ROC curves instead. Accuracy is used here anyway, for consistency with the other datasets.
- 115 feature vectors occur more than once, all with the same label.

**Liver disorders (BUPA):** the last column, `selector`, was used for decades as the class label, but it only marks a train/test split (McDermott & Forsyth, 2016). UCI now advises using `drinks` as the target.
- **Label threshold.** The label here is **drinks > 3** half-pint equivalents per day, which gives 155 positive and 190 negative rows. This threshold is our choice; UCI does not prescribe one. It gives a nearly balanced split. `drinks` takes values 0–20, with 21 rows at exactly 3.
- `drinks` was removed from the features, since it defines the label, and `selector` was dropped.
- UCI's description says "drinks > 5 is some sort of a selector", but `selector` does not match drinks > 5 on the data.
- UCI lists 4 pairs of duplicate rows (data rows 84/86, 141/318, 143/150, 170/176). They are kept.

**Constant columns:** none of the included files has any. All files were checked.

**Inconsistent rows (identical features, opposite labels):** four files contain feature vectors that occur with both labels. Any classifier gives such rows the same output, so it gets at least one of them wrong. The other 16 files have no such rows. Checked on 2026-12-05, after the collinear columns were dropped.

| File | Rows | Distinct feature vectors | Vectors with both labels | Rows involved | Unavoidable errors | Max whole-dataset accuracy |
|---|---|---|---|---|---|---|
| `blood-transfusion-center.txt` | 748 | 502 | 31 | 200 | 51 | 0.932 |
| `credit-approval.txt` | 690 | 681 | 2 | 8 | 3 | 0.996 |
| `habermans-survival.txt` | 306 | 283 | 6 | 12 | 6 | 0.980 |
| `hepatitis.txt` | 155 | 95 | 15 | 43 | 16 | 0.897 |

- **Unavoidable errors** is the sum, over each inconsistent vector, of its less frequent label's count. The best possible classifier gives every such vector its majority label.
- **Out-of-sample accuracy can never reach 1.0 on these four datasets when the training sample is conflict-free,** as `run_compare.py` ensures. Each inconsistent vector then always leaves at least one out-of-sample row whose label differs from that vector's training rows, or both labels if none of its rows were sampled.
- **The only exception** would be a sample that contains every row of every inconsistent vector. Such a sample can't be fitted itself.
- A network that fits its training sample therefore makes at least as many out-of-sample errors as the unavoidable count.
- `train_classification.py --check_conflicts` reports the same counts for any file.

## Discarded for now

| Dataset | UCI id | Reason | D after rules | Dropped, or would have to be dropped · notes |
|---|---|---|---|---|
| breast-cancer-wisconsin | 15 | ordinal | 8 | Sample code number (ID); Bare Nuclei (16 missing). All 8 remaining features are cytologist-assigned grades on a 1–10 scale (ordinal), not measurements |
| fertility-diagnosis | 244 | ordinal | 12 | high_fevers (3 levels: < 3 months ago, > 3 months ago, never), alcohol (5 frequency levels), smoking (never / occasional / daily) are ordinal. The rest would be fine: season one-hot (4), age and hours sitting (numeric), 3 binary. Without the 3 ordinal columns: 9 |
| seismic-bumps | 266 | ordinal | 15 | seismic, seismoacoustic, ghazard are hazard levels a–d (none, low, high, danger), which are ordinal. Also nbumps6, nbumps7, nbumps89 (always 0). The rest would be fine: shift (binary), 11 numeric. Without the 3 ordinal columns: 12 |
| breast-cancer-diag | 17 | D > 20 | 30 | ID |
| breast-cancer-prog | 16 | D > 20 | 32 | ID; lymph_node_status (4 missing). Time is recurrence or disease-free time depending on the label, so it leaks the class; dropping it gives 31 |
| chess-kr-vs-kp | 22 | D > 20 | 38 | none; 35 binary attributes + 1 nominal with 3 values (one-hot) |
| connect-mines-rocks (sonar) | 151 | D > 20 | 60 | none |
| ionosphere | 52 | D > 20 | 33 | feature 2 (always 0) |
| parkinsons | 174 | D > 20 | 22 | name (recording ID); 195 recordings from 31 subjects |
| qsar-biodegradation | 254 | D > 20 | 41 | none |
| spambase | 94 | D > 20 | 57 | none |
| spect-heart | 95 | D > 20 | 22 | none (train + test files) |
| spectf-heart | 96 | D > 20 | 44 | none (train + test files) |
| statlog-german-credit | 144 | D > 20 | 59 | none; 13 of 20 attributes are text codes, mostly nominal (one-hot). UCI's numeric version has 24 columns, but it codes nominal attributes as integers |
| thoracic-surgery | 277 | D > 20; ordinal | 22 | none; DGN nominal (7 codes, one-hot); PRE6 (Zubrod performance scale) and PRE14 (tumour size OC11–OC14) are ordinal; 10 binary; 3 numeric |
| tic-tac-toe | 101 | D > 20 | 27 | none; 9 squares, each x/o/blank, nominal → one-hot. A symmetric x = 1, o = −1, blank = 0 coding would give 9 |
| mammographic-mass | 161 | no features left | 0 | all 5 features have missing values (BI-RADS, Age, Shape, Margin, Density) |
| ozone-eighthr, ozone-onehr | 172 | no features left | 0 | Date (ID); all 72 features have missing values |
| congressional-voting | 105 | no features left | 0 | all 16 votes contain `?` (abstentions) |
| echocardiogram | 38 | no features left | 0 | name, group; every feature and the targets have missing values |
| cylinder-bands | 32 | target missing; malformed rows | — | ID-like columns (timestamp, cylinder no., customer, job no.); most others have missing values |
| pima-indians-diab | — | no longer on UCI | — | |
| heart-disease-cleveland | 45 | 5 classes; ordinal | 16 | ca, thal (missing); cp (4 types) and restecg (3) nominal → one-hot; slope (up / flat / down) ordinal. Often made binary as disease (1–4) vs none (0) |
| statlog-heart | 145 | ordinal | 20 | none (no missing values). slope (up / flat / down) is ordinal; cp (4 types), restecg (3), thal (3) nominal → one-hot; ca (0–3 vessels) is a count. The complete 270-patient version of the Cleveland data. Without slope: 19, of which 13 binary |
| breast-cancer (Ljubljana) | 14 | ordinal | 9 | node-caps (8 missing), breast-quad (1 missing). age, tumor-size, inv-nodes are ordinal ranges and deg-malig is a 1–3 grade; menopause nominal (one-hot, 3). Without the 4 ordinal columns: 5 |
| adult (census income) | 2 | ordinal; D > 20 | 25 | workclass, occupation, native-country (missing). education is ordinal (16 levels; education-num is its integer code); marital (7), relationship (6), race (5) nominal → one-hot. Without education: 24 |
| statlog-australian-credit | 143 | D > 20 | 38 | none visible: UCI replaced the missing values by the mode or mean, which hides them. A4 (3), A5 (14), A6 (8), A12 (3) nominal → one-hot. The same 690 applications as `credit-approval.txt`, which is included |
| mushroom | 73 | D > 20 | 104 | stalk-root (2480 missing); veil-type (always "partial"). 14 nominal attributes → one-hot (98 columns), 5 binary, ring-number as a count. Known for exact short rules (odor alone is about 98.5% accurate) |
| bank-marketing | 222 | D > 20 | 25 | job, education, contact, poutcome (value "unknown", treated as missing). month (12) and marital (3) nominal → one-hot. duration leaks the label: it is only known after the call, and UCI advises discarding it. Without it: 24 |
| horse-colic | 47 | no usable features left | — | All 19 clinical measurements and the surgery column have missing values. What remains is age (adult / young), the hospital number (ID), cp_data, and lesion codes that describe the diagnosis, so they leak the surgical-lesion target. The other target, outcome, has 3 classes |
| diabetic-retinopathy-debrecen | 329 | not classic (2014) | 19 | none; 3 binary, 16 continuous |
| htru2 (pulsars) | 372 | not classic (2017) | 8 | none; all continuous |
| breast-cancer-coimbra | 451 | not classic (2018) | 9 | none; all continuous |
| heart-failure-clinical-records | 519 | not classic (2020) | 11 | time (follow-up period, which leaks the death label, as in breast-cancer-prog). 5 binary, 6 continuous |
| iris, balance-scale, optical-recognition, seeds, car-evaluation, connect-vowel, contraceptive-method, dermatology, hayes-roth, image-segmentation, soybean-small, statlog-landsat-sat, teaching-assist-eval, thyroid-ann, thyroid-new, wall-following-robot-2, wine | | more than 2 classes | | |

## Selection criteria

The benchmark uses classic UCI datasets, those donated before 2014 and long used with classic methods, rather than the repository's recent additions. They are chosen for curation and trust.
- **Labels:** each has exactly two classes as provided, or a binary label derived from a documented target.
- **Features:** after the rules above, every feature is binary or purely numeric, no column has missing values, no feature is an exact linear function of the others (one-hot groups aside), and there are at most 20 features.
- **What disqualifies a dataset:**
  - an ordinal attribute with more than two levels, since it disqualifies the whole dataset rather than just its column;
  - a feature that leaks the label;
  - a duplicate of an included dataset.

## Decisions to know for reproducibility

- **Outliers:** the only row removed from any file is data row 116 of vertebral-column (degree of spondylolisthesis 418.54, 2.8 times the next largest value), because it would dominate min-max scaling of that feature; every other row is kept, including exact duplicates.
- **Derived label:** liver-disorders is the only dataset whose label is not provided by UCI: it is drinks > 3 half-pint equivalents per day (155 / 190), our choice of threshold, because the commonly used `selector` column is a train/test split marker.
- **Label orientation:** the 1 of every label is the class named in its column header (e.g. `Class=die`, `inflated=T`), and `train_classification.py` maps 1 to +1 and 0 to −1.
- **planning-relax label:** UCI's class 2 is labelled 1 without knowing whether it means planning or relax, because UCI does not say.
- **Two targets, two files:** acute-inflammations has two targets, so each becomes its own file with the other target dropped.
- **One file per balloons condition:** the 4 balloons files are kept as separate datasets because each follows a different rule, and their repeated rows are kept.
- **MONK's files:** monks1–3 are built from UCI's `.test` files, which list all 432 possible inputs, and not from the `.train` subsets (124, 169 and 122 rows, with 6 deliberately flipped labels in monks3's), so sampling covers the whole input space and whole-dataset accuracy is accuracy over every possible input.
- **MONK's column names:** MONK's columns are named by UCI's attribute codes (e.g. `a5=1`) because UCI's files do not give the values' meanings.
- **Collinear columns:** blood-transfusion's Monetary (= 250 × Frequency) and vertebral-column's sacral_slope (= pelvic_incidence − pelvic_tilt) were dropped as exact linear functions of other features, and a rank check of every file found no other such dependency.
- **One-hot groups kept whole:** complete one-hot groups are kept although each sums to 1, which makes it collinear with the bias, so that every category value keeps its own column.
- **Runs before the collinearity drop:** all runs before 2026-12-05 (experiments 1–6 in `classification/EXPERIMENTS.md`) used blood-transfusion with Monetary included (D = 4), so reproducing them needs that column restored from the UCI file, e.g. as the third column, `Monetary = 250 × Frequency`.
- **Precision:** vertebral-column uses the full-precision `.arff` file rather than the `.dat` file rounded to 2 decimals.
- **Feature loss in hepatitis:** dropping columns with missing values leaves hepatitis with 4 of its 19 features, which is why 43 of its 155 rows have identical features with opposite labels.
- **Hidden missing values:** statlog-australian-credit is excluded even though it shows no missing values, because UCI filled them in by mode or mean and it repeats `credit-approval.txt`.
- **"unknown" as missing:** in bank-marketing the value "unknown" was treated as missing, the same as `?`.
- **Leaking columns:** a column that defines or leaks the label is never a feature (liver-disorders' drinks; bank-marketing's duration, heart-failure's time and breast-cancer-prog's Time in the excluded datasets).
- **Accuracy on MAGIC:** magic-gamma-telescope is evaluated with plain accuracy although UCI recommends ROC curves, for consistency with the other datasets.
- **Inconsistent rows:** blood-transfusion, credit-approval, haberman and hepatitis contain identical feature vectors with opposite labels, and they are kept, so with a conflict-free training sample, accuracy outside it can never be 1.0 on them (see the table above).
- **Original units:** features are stored in their original units, and all scaling happens at training time.
