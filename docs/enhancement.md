# With and without enhancement (measured 2026-11-19)

Each enhancement step is measured at the stage it is meant to help, with the model weights and the
test images fixed; only the step changes. Every test runs twice: on the images as recorded, and on a
dark and noisy copy (30 % of the brightness plus Gaussian noise with σ = 10, fixed seed per image),
to imitate night or a poor camera.

Script: `scripts/evaluate_enhancement_ablation.py`. Results: `experiments/ablation/enhancement_v1.json`.
Figure: `runs/figures/enhancement_ablation.png`.

| Step (switch in the app) | Measured with | Test data | As recorded: off → on | Dark and noisy: off → on |
|---|---|---|---|---|
| Clean up the photo | Model 1, vehicles found, AP@0.5 (class ignored) | 600 UA-DETRAC test frames, 6,319 vehicles | 87.2 % → 87.0 % | **62.3 % → 68.4 %** |
| Enhance each vehicle | Model 2, plate mAP@0.5, far crops | 133 held-out far vehicle crops | 97.0 % → 96.5 % | **63.8 % → 77.2 %** |
| Enhance each vehicle | Model 2, plate recall, near crops | 133 held-out near vehicle crops | 99.0 % → 98.5 % | 94.7 % → 96.0 % |
| Enhance plates | Model 3, plates read fully right | 120 held-out real plates | 88.3 % → 85.8 % | **75.0 % → 82.5 %** |
| Straighten plates | Model 3, plates read fully right | same | 88.3 % → 87.5 % | 75.0 % → 75.8 % |

Model 1 here is `vehicle_yolo11n_v1.pt`; Model 2 `plate_yolo11n_v1.pt`; Model 3 `ocr_crnn_mixed_v1.pt`.

**Reading it**

* On images as recorded, no step helps; some cost a little. The models were trained on ordinary,
  well-lit images, so enhancement moves the pixels away from what they learned.
* On dark, noisy images every enhancement step recovers a large part of the loss: +6 points of
  vehicles found, +13 points of mAP on far plates, +7.5 points (9 of 120 plates) read fully right.
* Frame clean-up helps medium vehicles in the dark (AP 0.625 → 0.718) but not small ones
  (0.350 → 0.305): denoising also smooths away tiny vehicles.
* Straightening plates does not help in either condition with axis-aligned boxes only.

**Decision.** All steps stay switches, off by default; turn them on for dark or noisy input. The app
shows the effect live with "Compare with every step off".

