| group | setting | experiment | N | CLIPScore | CLIPScore_sem | R_precision |
|---|---|---|---|---|---|---|
| reference | real COCO images (N=500) |  | 500 | 30.497 | 0.142 | 0.798 |
| reference | real COCO images (N=150) |  | 150 | 30.616 | 0.262 | 0.780 |
| main | SD 1.5 baseline | sd15_base | 500 | 30.992 | 0.121 | 0.924 |
| guidance | s = 1.0 | sd15_cfg1.0 | 150 | 26.725 | 0.266 | 0.560 |
| guidance | s = 3.0 | sd15_cfg3.0 | 150 | 30.475 | 0.247 | 0.873 |
| guidance | s = 7.5 | sd15_base | 150 | 31.134 | 0.230 | 0.913 |
| guidance | s = 15.0 | sd15_cfg15.0 | 150 | 31.067 | 0.238 | 0.900 |
| embedding | final layer + negative prompt (baseline) | sd15_base | 150 | 31.134 | 0.230 | 0.913 |
| embedding | final layer + empty uncond | sd15_uncond_empty | 150 | 31.132 | 0.236 | 0.927 |
| embedding | penultimate layer (CLIP skip) + negative prompt | sd15_clipskip1 | 150 | 30.493 | 0.219 | 0.920 |
| model | SD 1.5 (CLIP ViT-L/14) | sd15_base | 150 | 31.134 | 0.230 | 0.913 |
| model | SD 2.1-base (OpenCLIP ViT-H/14) | sd21_base | 150 | 30.676 | 0.241 | 0.887 |
