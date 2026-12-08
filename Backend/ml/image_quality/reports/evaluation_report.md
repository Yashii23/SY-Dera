# Image-quality CNN — evaluation report

**Status: EXPERIMENTAL.** All test numbers below are on SYNTHETIC degradations of SkinDisNet images (CC BY-NC 4.0). They are not real-world or clinical performance.

## A. Synthetic test split — 7-class (n=4301)

Accuracy **0.957**, macro-F1 **0.9566**

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acceptable | 0.9629 | 0.9565 | 0.9597 | 759 |
| blurry | 0.9766 | 0.8814 | 0.9266 | 759 |
| underexposed | 0.9004 | 1.0 | 0.9476 | 253 |
| overexposed | 0.9941 | 0.996 | 0.9951 | 506 |
| poor_lighting | 0.9596 | 0.9697 | 0.9646 | 759 |
| low_resolution | 0.8931 | 0.9743 | 0.9319 | 506 |
| obstructed | 0.9735 | 0.9684 | 0.9709 | 759 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | acceptable | blurry | underexposed | overexposed | poor_lighting | low_resolution | obstructed |
|---|---|---|---|---|---|---|---|
| acceptable | 726 | 5 | 8 | 2 | 9 | 0 | 9 |
| blurry | 13 | 669 | 7 | 1 | 10 | 59 | 0 |
| underexposed | 0 | 0 | 253 | 0 | 0 | 0 | 0 |
| overexposed | 2 | 0 | 0 | 504 | 0 | 0 | 0 |
| poor_lighting | 4 | 3 | 5 | 0 | 736 | 0 | 11 |
| low_resolution | 0 | 7 | 6 | 0 | 0 | 493 | 0 |
| obstructed | 9 | 1 | 2 | 0 | 12 | 0 | 735 |

## B. Synthetic test split — ACCEPTABLE vs REJECTED (threshold 0.1 on P(acceptable), chosen on validation)

Accuracy **0.9786** · poor-quality precision **0.9997** · recall **0.9743** · F1 **0.9868** · acceptable retention **0.9987** · correct reason among rejected poor images **0.9649**

| true \ decision | ACCEPTABLE | REJECTED |
|---|---|---|
| acceptable | 758 | 1 |
| poor quality | 91 | 3451 |

## C. Per degradation sub-type (synthetic test split)

| class/sub-type | n | rejected (or accepted) | correct reason |
|---|---|---|---|
| acceptable/mild_variation | 506 | accepted 0.998 | — |
| acceptable/original | 253 | accepted 1.0 | — |
| blurry/defocus | 253 | rejected 0.9921 | 0.9447 |
| blurry/gaussian | 253 | rejected 1.0 | 0.9328 |
| blurry/motion | 253 | rejected 0.8261 | 0.6482 |
| low_resolution/low_res_compressed | 253 | rejected 1.0 | 0.9723 |
| low_resolution/pixelated | 253 | rejected 1.0 | 0.9763 |
| obstructed/finger | 253 | rejected 0.9881 | 0.9763 |
| obstructed/lens_cover | 253 | rejected 1.0 | 0.996 |
| obstructed/object | 253 | rejected 0.9486 | 0.9051 |
| overexposed/flash_glare | 253 | rejected 0.9921 | 0.9921 |
| overexposed/global | 253 | rejected 0.9644 | 0.9644 |
| poor_lighting/hard_shadow | 253 | rejected 0.9802 | 0.9289 |
| poor_lighting/low_contrast_haze | 253 | rejected 0.9605 | 0.9526 |
| poor_lighting/uneven_gradient | 253 | rejected 0.9881 | 0.9723 |
| underexposed/low_light | 253 | rejected 1.0 | 1.0 |

## D. Subset from eczema-model test-split images (n=1819)

Binary accuracy 0.9775, poor-quality recall 0.9733, acceptable retention 0.9969

## E. Strength sweeps (rejection rate by degradation strength)

- **gaussian_blur_sigma_px_at_224**: 0 → 0.0, 0.5 → 0.0, 1.0 → 0.1 (blurry), 1.5 → 1.0 (blurry), 2.0 → 1.0 (blurry), 3.0 → 1.0 (blurry), 4.5 → 1.0 (blurry)
- **exposure_gain**: 1.0 → 0.0, 0.7 → 0.062 (underexposed), 0.5 → 0.4 (underexposed), 0.35 → 1.0 (underexposed), 0.25 → 1.0 (underexposed), 0.15 → 1.0 (underexposed)
- **overexposure_gain**: 1.0 → 0.0, 1.3 → 0.037 (overexposed), 1.6 → 0.2 (overexposed), 2.0 → 0.512 (overexposed), 2.5 → 0.8 (overexposed), 3.0 → 0.912 (overexposed)
- **effective_resolution_px**: 224 → 0.0, 160 → 0.0, 112 → 0.0, 80 → 0.075 (low_resolution), 64 → 0.175 (blurry), 48 → 0.95 (low_resolution), 32 → 0.988 (low_resolution)
- **finger_obstruction**: random → 0.988 (obstructed)

## F. Natural (non-synthetic) images — n=26

Single non-expert visual review of borderline SkinDisNet photos. Too small and too subjective to estimate real-world performance.

Correct accept/reject decisions: 21/26

| image | reviewed label | decision | reason | P(acceptable) |
|---|---|---|---|---|
| AD_34 | blurry | ACCEPTABLE | — | 0.577 |
| AD_35 | acceptable | ACCEPTABLE | — | 0.717 |
| CD_167 | acceptable | ACCEPTABLE | — | 0.89 |
| CD_299 | acceptable | ACCEPTABLE | — | 0.264 |
| CD_300 | acceptable | ACCEPTABLE | — | 0.898 |
| CD_313 | acceptable | ACCEPTABLE | — | 0.491 |
| CD_343 | acceptable | ACCEPTABLE | — | 0.775 |
| CD_354 | underexposed | REJECTED | underexposed | 0.004 |
| CD_355 | underexposed | REJECTED | underexposed | 0.006 |
| CD_356 | underexposed | REJECTED | underexposed | 0.005 |
| CD_365 | acceptable | ACCEPTABLE | — | 0.506 |
| CD_425 | acceptable | ACCEPTABLE | — | 0.32 |
| EC_171 | acceptable | ACCEPTABLE | — | 0.911 |
| EC_174 | blurry | ACCEPTABLE | — | 0.126 |
| EC_451 | blurry | REJECTED | poor_lighting | 0.032 |
| EC_452 | blurry | REJECTED | poor_lighting | 0.011 |
| EC_454 | blurry | REJECTED | poor_lighting | 0.051 |
| SC_271 | acceptable | ACCEPTABLE | — | 0.108 |
| SC_272 | acceptable | ACCEPTABLE | — | 0.121 |
| SC_91 | acceptable | REJECTED | poor_lighting | 0.007 |
| SD_15 | acceptable | ACCEPTABLE | — | 0.812 |
| SD_23 | blurry | ACCEPTABLE | — | 0.116 |
| TC_200 | acceptable | ACCEPTABLE | — | 0.653 |
| TC_211 | acceptable | ACCEPTABLE | — | 0.724 |
| TC_212 | blurry | ACCEPTABLE | — | 0.77 |
| TC_26 | acceptable | ACCEPTABLE | — | 0.301 |

## Limitations

- Poor-quality test images are synthetic degradations; real-world performance on blurry or badly lit phone photos is unknown.
- No labelled real-world poor-quality skin photographs were available; the 26 'natural' images were labelled by one non-expert reviewer.
- Source images come from one dataset (SkinDisNet, clinic smartphone photos from Bangladesh); other devices, skin tones and settings are under-represented.
- Patient identifiers were unavailable; near-duplicate clustering only approximates patient-level separation.
- Probabilities are uncalibrated model outputs, not quality scores.
- Not clinically validated. For experimental use only.
