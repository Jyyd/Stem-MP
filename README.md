# my_project:PM_Estimate

## 1.Description

**Machine Learning-Enhanced High-Resolution Exposure Assessment of Ultrafine Particles**
![alt text](figure.png)
## 2.File Structure
```
support_fuc/
│
├── wash_data.py                # Data cleaning & feature engineering
├── stack_train.py              # Training + hyperparameter tuning for Stem-MP
├── stack_downscale_pred.py     # 1-km spatial prediction pipeline
├── plot_stack.py               # Model comparison visualization
├── pollution_pop.py            # Exposure & population-related calculations
│
├── 1_wash_data.ipynb           # Notebook: data cleaning
├── 2_pollution_train.ipynb     # Notebook: model training
├── 3_pollution_cv.ipynb        # Notebook: LOOCV evaluation
├── 4_plot_stack.ipynb          # Notebook: model comparison plots
├── 5_plot_map.ipynb            # Notebook: spatial prediction maps
│
├── README.md
└── requirements.txt


```

## 3.Software and Hardware Environment and Version

### 3.1 Hardware

#### 3.1.1 Computer
+ **CPU：** Intel(R) Core(TM) i7-10750H
+ **GPU：** NVIDIA Geforce GTX 1650 Ti
+ **RAM：** 16GB

#### 3.1.2 Workstation GPU
+ **CPU：** Intel(R) Xeon(R) Platinum 8488C 2.40 GHz
+ **GPU：** 4 x NVIDIA RTX A6000
+ **RAM：** 512GB

## 4.Usage

### 4.1 Environment configuration commands
- For convenience, execute the following command.

```
    pip install -r requirements.txt
```

### 4.2 Usage Notes

`.ipynb` notebooks provide step-by-step reproducible workflows.

`.py` modules contain reusable functions for batch runs or integration into other pipelines.

## 5.Citation

If you find this repo useful, please cite our paper.

- [1] Jianyao, Y., Cheng, Y., Huang, L. et al. Uneven Compound Air Pollution Exposure Across Urbanization Gradients Revealed by High-Resolution Machine Learnin. Environmental Pollution, 414, 129694 (2027). [https://doi.org/10.1038/s41467-025-56581-8](https://doi.org/10.1016/j.envpol.2026.129694).


## 6.Contact
If you have any questions or suggestions, feel free to contact:

- Yudie Jianyao (Ph.D. student, jyyd23@mails.tsinghua.edu.cn)
