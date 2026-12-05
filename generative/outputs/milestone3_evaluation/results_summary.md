# Milestone 3 results (fast profile: N_MAIN=500, N_SWEEP=150)

Generated on Tesla T4, torch 2.14.1+cu130, diffusers 0.31.0.

## Image counts

| set | generated | real | used for |
|---|---|---|---|
| real reference images (split B) | 0 | 1000 | FID / KID reference; captions never used |
| real images of split A | 0 | 500 | real-vs-real floor, real CLIPScore |
| SD 1.5 baseline | 500 | 1000 | headline numbers, FID vs. N |
| sd15_cfg1.0 | 150 | 1000 | guidance comparison |
| sd15_cfg3.0 | 150 | 1000 | guidance comparison |
| sd15_cfg15.0 | 150 | 1000 | guidance comparison |
| sd15_uncond_empty | 150 | 1000 | embedding comparison |
| sd15_clipskip1 | 150 | 1000 | embedding comparison |
| sd21_base | 150 | 1000 | model comparison |
| probe prompts (SD 1.5 + SD 2.1) | 164 | 0 | qualitative alignment, diversity |


## FID vs. N

|   N |   FID_generated |   FID_real |   gap |   gap_vs_largest_N_pct |
|----:|----------------:|-----------:|------:|-----------------------:|
|  50 |          220.57 |     222.39 | -1.82 |                -127.73 |
| 100 |          180.43 |     182.62 | -2.19 |                -133.27 |
| 200 |          137.56 |     134.75 |  2.8  |                 -57.38 |
| 300 |          115.06 |     110.78 |  4.29 |                 -34.8  |
| 500 |           90.81 |      84.23 |  6.58 |                   0    |

(Columns corrected after the run: the notebook had swapped the generated and real columns of this table.)


## Ranking stability

| experiment | FID@50 | FID@100 | FID@150 |
|---|---|---|---|
| sd15_base | 226.56 | 176.89 | 154.58 |
| sd15_cfg1.0 | 256.73 | 207.47 | 181.75 |
| sd15_cfg15.0 | 227.03 | 177.98 | 154.82 |
| sd15_cfg3.0 | 224.04 | 174.14 | 151.01 |
| sd15_clipskip1 | 220.77 | 172.69 | 151.37 |
| sd15_uncond_empty | 228.51 | 179.80 | 158.41 |
| sd21_base | 223.49 | 175.91 | 153.67 |


## All metrics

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


## Quantitative (with std)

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


## CLIP alignment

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


## Alignment checks per category

| category | model | objects | count | relation | color | all_pass |
|---|---|---|---|---|---|---|
| abstract | sd15 | — | — | — | — | — |
| abstract | sd21 | — | — | — | — | — |
| attribute binding | sd15 | 0.12 | — | — | 0.00 | 0.00 |
| attribute binding | sd21 | 0.25 | — | — | 0.12 | 0.12 |
| counting | sd15 | 1.00 | 0.62 | — | — | 0.62 |
| counting | sd21 | 1.00 | 0.75 | — | — | 0.75 |
| multiple objects | sd15 | 0.33 | — | — | — | 0.33 |
| multiple objects | sd21 | 0.50 | — | — | — | 0.50 |
| single object | sd15 | 1.00 | — | — | 1.00 | 1.00 |
| single object | sd21 | 1.00 | — | — | 1.00 | 1.00 |
| spatial | sd15 | 0.58 | — | 0.17 | 0.50 | 0.17 |
| spatial | sd21 | 0.67 | — | 0.33 | 0.50 | 0.33 |
| style | sd15 | 0.50 | — | — | — | 0.50 |
| style | sd21 | 0.75 | — | — | — | 0.75 |


## Alignment per prompt

| tag | category | sd15_CLIPScore | sd21_CLIPScore | sd15_all_pass | sd21_all_pass |
|---|---|---|---|---|---|
| c1_two_animals | multiple objects | 32.36 | 34.02 | 0.50 | 1.00 |
| c2_three_objects | multiple objects | 29.84 | 28.79 | 0.00 | 0.25 |
| c3_count_two | counting | 30.19 | 31.23 | 1.00 | 0.75 |
| c4_count_three | counting | 34.03 | 36.11 | 0.25 | 0.75 |
| c5_color_binding | attribute binding | 29.22 | 28.32 | 0.00 | 0.00 |
| c6_color_binding | attribute binding | 30.60 | 30.85 | 0.00 | 0.25 |
| c7_left_of | spatial | 31.49 | 33.32 | 0.00 | 0.00 |
| c8_above | spatial | 28.11 | 32.36 | 0.50 | 1.00 |
| p1_simple_object | single object | 31.39 | 31.17 | 1.00 | 1.00 |
| p2_multi_object | multiple objects | 31.51 | 32.44 | 0.50 | 0.25 |
| p3_spatial | spatial | 35.43 | 32.11 | 0.00 | 0.00 |
| p4_stylistic | style | 33.36 | 31.22 | 0.50 | 0.75 |
| p5_abstract | abstract | 30.07 | 30.09 | — | — |


## Diversity vs. guidance

| tag | 1.0 | 3.0 | 7.5 | 15.0 |
|---|---|---|---|---|
| p1_simple_object | 0.251 | 0.083 | 0.067 | 0.043 |
| p2_multi_object | 0.222 | 0.158 | 0.177 | 0.149 |
| p3_spatial | 0.261 | 0.248 | 0.171 | 0.146 |
| p4_stylistic | 0.162 | 0.138 | 0.087 | 0.077 |
| p5_abstract | 0.241 | 0.196 | 0.134 | 0.147 |


## Figures

![alignment_by_category](figures/alignment_by_category.png)
![alignment_examples](figures/alignment_examples.png)
![alignment_grid_sd15](figures/alignment_grid_sd15.png)
![alignment_grid_sd21](figures/alignment_grid_sd21.png)
![coco_comparison_grid](figures/coco_comparison_grid.png)
![diversity_vs_guidance](figures/diversity_vs_guidance.png)
![embedding_comparison](figures/embedding_comparison.png)
![fid_vs_n](figures/fid_vs_n.png)
![guidance_metrics](figures/guidance_metrics.png)
![guidance_seed_grid_p2_multi_object](figures/guidance_seed_grid_p2_multi_object.png)
![guidance_tradeoff](figures/guidance_tradeoff.png)
![model_comparison](figures/model_comparison.png)
![ranking_stability](figures/ranking_stability.png)