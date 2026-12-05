| group | setting | experiment | N | FID | KID_x1000 | KID_std | IS | IS_std | sec_per_img |
|---|---|---|---|---|---|---|---|---|---|
| reference | real COCO images (N=500) |  | 500 | 84.23 | 0.05 | 0.13 | 17.97 | 2.15 | — |
| reference | real COCO images (N=150) |  | 150 | 156.12 | 0.44 | 0.70 | 8.86 | 0.58 | — |
| main | SD 1.5 baseline | sd15_base | 500 | 90.81 | 7.15 | 0.68 | 16.72 | 1.56 | 3.48 |
| guidance | s = 1.0 | sd15_cfg1.0 | 150 | 181.75 | 14.43 | 3.06 | 6.99 | 0.86 | 3.48 |
| guidance | s = 3.0 | sd15_cfg3.0 | 150 | 151.01 | 2.49 | 1.01 | 8.45 | 0.55 | 3.49 |
| guidance | s = 7.5 | sd15_base | 150 | 154.58 | 7.89 | 1.90 | 8.58 | 0.94 | 3.48 |
| guidance | s = 15.0 | sd15_cfg15.0 | 150 | 154.82 | 9.73 | 1.88 | 8.09 | 0.83 | 3.48 |
| embedding | final layer + negative prompt (baseline) | sd15_base | 150 | 154.58 | 7.89 | 1.90 | 8.58 | 0.94 | 3.48 |
| embedding | final layer + empty uncond | sd15_uncond_empty | 150 | 158.41 | 6.21 | 1.52 | 8.97 | 0.79 | 2.92 |
| embedding | penultimate layer (CLIP skip) + negative prompt | sd15_clipskip1 | 150 | 151.37 | 8.65 | 2.01 | 8.66 | 0.91 | 3.45 |
| model | SD 1.5 (CLIP ViT-L/14) | sd15_base | 150 | 154.58 | 7.89 | 1.90 | 8.58 | 0.94 | 3.48 |
| model | SD 2.1-base (OpenCLIP ViT-H/14) | sd21_base | 150 | 153.67 | 7.63 | 1.75 | 8.28 | 1.09 | 3.21 |
