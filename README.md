# Adaptive Unsupervised Learning for Calibration-Free BCIs: Extending Reconvolution-CCA with Confidence Weighting

This repository contains code and materials for my Bachelor thesis (Artificial Intelligence).

## Summary
Calibration requirements are a major barrier to practical non-invasive brain-computer interfaces (BCIs). In code-modulated visual evoked potential (c-VEP) spellers, zero-training reconvolution-CCA (rCCA) can decode without subject-specific calibration by exploiting known stimulus structure and adapting online via pseudo-labeling. However, naive cumulative updates can be brittle when early predictions are uncertain.

This project extends cumulative rCCA with **confidence-weighted unsupervised updates**. Confidence is estimated from the margin between the best and second-best class scores and mapped to a trial-specific update coefficient that controls exponential moving average updates of rCCA sufficient statistics.

## Repository layout
- `src/` – implementation code

## Running experiments
Place required datasets under `data/` (see the thesis for dataset details and licensing).

Example (placeholder):
```bash
python src/weighted-cumulative_rcca.py
```

## License
- Thesis PDF: Copyright © the author
