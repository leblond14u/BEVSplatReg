<br>
<p align="center">
<img src="assets/logo.png" style="height:200px">
</p>


# Gaussian Splatting Map Registration with Orthographic Bird’s-Eye-View Renderings

🌟 **Official Repository of the Paper**  
**H. Leblond¹, G. Simon¹, R. Martins², C. Demonceaux², M.-O. Berger¹**  
¹ Université de Lorraine, INRIA, LORIA, France  
² Université Bourgogne Franche-Comté, CNRS, ICB, France  

<br>
<p align="center">
    <img src="assets/logo_inria.png" width="700">
</p>

🟢 **Accepted and presented to WACV 2026**

Access to gitlab repo here : https://gitlab.inria.fr/tangram/bev-splatreg 

---

## Abstract

Gaussian Splatting (GS) is a promising scene representation for visual localization and SLAM. Recent works have explored loop closure detection via Gaussian registration, improving map consistency and accuracy. However, achieving reliable registration given two GS representations from different acquisitions remains challenging.

In this paper, we propose a complete pipeline to perform the matching and registration given two GS maps. The proposed method is grounded in generating orthographic bird’s-eye views (BEVs) of optimized Gaussian models. The proposed approach leverages photometric and geometric information extracted directly from the GS to provide a trade-off of accuracy and invariance to different viewing changes (e.g., as types of GS maps, seasons, or illumination).

Unlike existing 3D registration methods, which become inefficient as the number of Gaussians grows, our approach leverages 2D orthographic renders thus considerably reducing the registration complexity. Experiments on two public datasets demonstrate that our method achieves higher accuracy than several existing baselines, while also maintaining better registration results when dealing with GS maps learned by different techniques (e.g., 3DGS to LightGaussian), or GS maps presenting viewing changes such as varying illumination conditions.

![My Image](assets/Presentation_figure.jpg)

## Local Setup 

Our default, provided install method is based on Conda package and environment management:
```shell
conda env create --file environment.yml
conda activate BEVSplatReg
```

## Modifications

If you can afford the disk space, we recommend using our environment files for setting up a training environment identical to ours. If you want to make modifications, please note that major version changes might affect the results of our method.

## Running the demo
### Preprocessed dataset download

Before running the demo, download the preprocessed dataset from:

[This link - DOREL repository](https://doi.org/10.57745/ESBF7R) (will be opened soon)

This dataset contains the preprocessed Tanks and Temples dataset with scenes aligned along the Z axis and processed with different overlap ratios: 0.2, 0.4, and 0.6.

Files included:

- `GS_Z_aligned_dataset.zip` – base images and GS dataset for training the scenes.
- `GS_trained_data.zip` – pretrained GS scenes for direct testing of our method.

After downloading, extract the contents to your desired directory.


### running the demo
1. Modify the paths in `globe_eval_tank_temples.py` (lines 35, 45, and 46) to point to:

    - The preprocessed dataset
    - The pretrained GS data

2. Run the demo script:

    ```python globe_eval_tank_temples.py```

## 🔗 Citation

```bibtex
@INPROCEEDINGS{11492142,
  author={Leblond, H. and Simon, G. and Martins, R. and Demonceaux, C. and Berger, M.-O.},
  booktitle={2026 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)}, 
  title={Gaussian Splatting Map Registration with Orthographic Bird’s-Eye-View Renderings}, 
  year={2026},
  volume={},
  number={},
  pages={6080-6089},
  keywords={Filtering;Filters;Anisotropic;Location awareness;Pixel;Indoor environment;Mobile communication;Protocols;HTTP;Digital images;gaussian splatting;registration;orthographic rendering;feature matching;place recognition},
  doi={10.1109/WACV61042.2026.00588}}
```


