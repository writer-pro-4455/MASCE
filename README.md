# MASCE reproducibility source package

**Study:** MASCE: A Multimodal Edge-AI Communication Ecosystem for Persons with Visual Disabilities Using Conversational Assistance and Adaptive Haptic–Audio Feedback.

**Release status:** Manuscript-derived reference implementation and aggregate audit, version 0.1.0. This is not the original experimental repository and does not independently replicate the reported experiments. No raw Saudi corpus, participant data, original trained weights, baseline implementations, board logs or ethics identifiers were supplied. No underlying data are invented. This is for research, not operational navigation, clinical use or emergency warnings.

## Quick start (Python 3.12)
```bash
python -m venv .venv
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m masce.audit
```
The core uses only the standard library. The CSVs under `reported/` transcribe manuscript Tables 1–9; the JSON audit checks split counts, available-condition macro means, and stage latency sums. They are not prediction records; do not label the output as an experimental rerun. Tests use tiny unit-test fixtures only, not synthetic experimental observations.

## Contents
- `masce/routing.py`: confidence gate and normalized urgency scores, based on Eqs. 1–3 and Algorithm 1; returns a descriptor, not physical feedback.
- `masce/calibrate.py`: reference validation-only logistic fitting of the three gate weights; original weights and training recipe are unavailable.
- `masce/models.py`: optional untrained MobileNetV3-Small anchor-free head, affine STN/CNN/LSTM/CTC OCR and eight-head fusion submodules. Architectural choices absent from the manuscript are reference choices, not original settings. No original distilled wav2vec/LLaVA weights, detector training loss, target assignment, decoding, or speech/haptic integration are claimed.
- `masce/preprocess.py`: optional CLAHE, lens correction, sharpness and normalization reference; parameters must be supplied by the researcher.
- `masce/manifest.py`: sample integrity and session split leakage audit.
- `masce/evaluate.py`: COCO detection AP, character error/accuracy, task outcomes, latency statistics.
- `masce/benchmark.py`: timing an actual user-supplied synchronous adapter; no device run has been performed.
- `configs/reported.json`: documented settings and explicit unknowns.
- `schemas/`: empty CSV headers for authorized real records.
- `reported/`: manuscript aggregates and arithmetic check.
- `tests/`: core logic tests, not experimental tests.

## Re-evaluate after securing approved data
Keep real records and checkpoints outside Git. Use consent-cleared, de-identified IDs. Fill the schemas with actual data. Manifest paths are relative to the approved root; SHA256 is the file content digest. A session may not occur in more than one split. Participant and near-duplicate leakage must be independently checked.

```bash
python -m masce.manifest private/manifest.csv private/data
python -m masce.evaluate ocr private/ocr.csv
python -m masce.evaluate tasks private/tasks.csv
python -m masce.evaluate profile private/profile.csv
python -m masce.calibrate private/calibration.csv private/router.json
pip install -r requirements-detection.txt
python -m masce.evaluate detection private/ground_truth.json --predictions private/predictions.json --iou coco
```

The COCO protocol uses IoU 0.50:0.95, or `--iou ap50` for IoU 0.50; manuscript does not specify its original protocol. Supply COCO ground truth and standard prediction JSON records with image_id, category_id, bbox [x,y,width,height] and score. Filter ground truth and predictions together for each scenario, baseline or ablation; never tune on test data. OCR uses NFC Unicode normalization, case/whitespace retained, pooled character edit error rate and 100 × (1−CER); insertions can produce negative character accuracy. Confirm the historical metric definition before comparing. Task outcomes are per unique task, satisfaction is averaged over nonblank task observations, overload counts are summed by session; these are explicit reference definitions, not recovered participant protocols. Latency excludes warm-ups and reports mean, sample SD, median and nearest-rank P95.

## Optional reference components and board profiling
```bash
pip install -r requirements-models.txt -r requirements-preprocess.txt
python -m masce.benchmark your_adapter:run private/inputs private/profile.csv --device RaspberryPi4B --warmup 10 --repeats 100
```
The adapter must block until the selected processing scope actually finishes; accelerator synchronization and input/output scope must be documented. Record exact OS, board configuration, precision, clocks, thermal conditions, model hashes, batch size, resolution, warm-up settings, RAM/power instrument, and sustained throughput separately. Do not infer power or full-pipeline runtime from this timer. Optional dependencies and models were not installed/run in the present core-test environment.

## Evidence and release checklist
1. Obtain ethics determination, consent and a controlled data-access mechanism from the study owners; never publish identifying data.
2. Release approved split/annotation documentation, checkpoint hashes, exact training/decoding configuration, original seed, learned weights and comparator revisions.
3. Re-run each baseline/ablation with identical held-out inputs and report paired uncertainty from independent sampling units.
4. Verify both boards independently; archive machine-readable traces and network-disabled tests before claiming local/offline operation.
5. Authors must review code and data licensing before public release. No third-party weights, original images/audio, private logs or participant records are distributed here.

## Citation
Cite the MASCE manuscript by its verified authors and bibliographic details once available. This package is manuscript-derived; no DOI or original repository identity is asserted. Code use and redistribution terms require confirmation from the research owners before public release.
