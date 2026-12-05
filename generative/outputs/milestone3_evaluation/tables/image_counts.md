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
