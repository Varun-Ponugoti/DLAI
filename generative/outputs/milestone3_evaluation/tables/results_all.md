| group | setting | N | FID | KID_x1000 | IS | CLIPScore | R_precision | sec_per_img |
|---|---|---|---|---|---|---|---|---|
| reference | real COCO images (N=500) | 500 | 84.23 | 0.05 | 17.97 | 30.50 | 0.80 | — |
| reference | real COCO images (N=150) | 150 | 156.12 | 0.44 | 8.86 | 30.62 | 0.78 | — |
| main | SD 1.5 baseline | 500 | 90.81 | 7.15 | 16.72 | 30.99 | 0.92 | 3.48 |
| guidance | s = 1.0 | 150 | 181.75 | 14.43 | 6.99 | 26.73 | 0.56 | 3.48 |
| guidance | s = 3.0 | 150 | 151.01 | 2.49 | 8.45 | 30.47 | 0.87 | 3.49 |
| guidance | s = 7.5 | 150 | 154.58 | 7.89 | 8.58 | 31.13 | 0.91 | 3.48 |
| guidance | s = 15.0 | 150 | 154.82 | 9.73 | 8.09 | 31.07 | 0.90 | 3.48 |
| embedding | final layer + negative prompt (baseline) | 150 | 154.58 | 7.89 | 8.58 | 31.13 | 0.91 | 3.48 |
| embedding | final layer + empty uncond | 150 | 158.41 | 6.21 | 8.97 | 31.13 | 0.93 | 2.92 |
| embedding | penultimate layer (CLIP skip) + negative prompt | 150 | 151.37 | 8.65 | 8.66 | 30.49 | 0.92 | 3.45 |
| model | SD 1.5 (CLIP ViT-L/14) | 150 | 154.58 | 7.89 | 8.58 | 31.13 | 0.91 | 3.48 |
| model | SD 2.1-base (OpenCLIP ViT-H/14) | 150 | 153.67 | 7.63 | 8.28 | 30.68 | 0.89 | 3.21 |
