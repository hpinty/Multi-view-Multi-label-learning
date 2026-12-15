# Multi-view-Multi-label-learning
This repository is dedicated to our research on multi-view multi-label learning, an emerging field that focuses on learning from multiple views or modalities, each providing different information about the same set of labels. Our work explores advanced algorithms and models to enhance feature selection, classification accuracy, and understanding in multi-modal data environments.
(keywords:multi-view, multi-label, supervised learning, sparse models, python, datasets)

## Publications

Our research includes the following articles that detail our methodologies and findings:

1. **"Adaptive Hypergraph-Induced Dual-Structure Tensor Embedding for Multi-View Image Representation Learning"** - [IEEE Transactions on Image Processing, 35 (2026) 10404-10416](https://ieeexplore.ieee.org/abstract/document/11715972/) (`alg/AHATE.py`)
2. **"Scalable Multi-View Multi-Label Feature Selection via Tensor-Coupled Hypergraph-Bipartite Consensus"** - [Proceedings of the 34th ACM International Conference on Multimedia. 2026](https://dl.acm.org/doi/abs/10.1145/3767308.3835518) (`alg/THBFS.py`)
3. **"Tensor-based Opposing yet Complementary Learning for Multi-view Multi-label Feature Selection"** - [Proceedings of the 33rd ACM International Conference on Multimedia. 2025](https://dl.acm.org/doi/abs/10.1145/3746027.3755447) (`alg/TOCL.py`)
4. **"Uncertainty-Aware Global-View Reconstruction for Multi-View Multi-Label Feature Selection"** - [Proceedings of the AAAI Conference on Artificial Intelligence. 2025](https://github.com/hpinty/Multi-view-Multi-label-learning/tree/main/pre-pdf) (`alg/UGRFS.py`)
5. **"Embedded feature fusion for multi-view multi-label feature selection"** - [Pattern Recognition, 157 (2025) 110888](https://www.sciencedirect.com/science/article/pii/S0031320324006393) (`alg/EF2FS.py`)
6. **"Double-Layer Hybrid-Label Identification Feature Selection for Multi-View Multi-Label Learning"** - [Proceedings of the AAAI Conference on Artificial Intelligence. 2024, 38(11): 12295-12303](https://ojs.aaai.org/index.php/AAAI/article/view/29120) (`alg/DHLI.py`)
7. **"Anchor-guided global view reconstruction for multi-view multi-label feature selection"** - [Information Sciences, 679 (2024) 121124](https://www.sciencedirect.com/science/article/pii/S0020025524010387) (`alg/GRAFS.py`)
8. **"Exploring view-specific label relationships for multi-view multi-label feature selection"** - [Information Sciences, 681 (2024) 121215](https://www.sciencedirect.com/science/article/pii/S0020025524011290) (`alg/I2VSLC.py`)


## Datasets

The following datasets have been utilized in our research and are referenced within the aforementioned articles:

- **yeast**
- **VOC07**
- **SCENE**
- **OBJECT**
- **MIRFlickr**
- **iaprtc12**
- **espgame**
- **emotions**
- **corel5k**
- **3sources**

Original addresses for these datasets can be found within the linked articles above.

## Citation

We kindly invite researchers and academics to cite our work in their research. Your citations help contribute to the advancement of multi-view multi-label learning research and are greatly appreciated.

## Contribution

We welcome contributions from the community, including bug reports, new features, and improvements. Please feel free to open an issue or submit a pull request.

## Official Implementation & Reproducibility Notes

The code provided herein is the official reference implementation of the core algorithms described in our papers and is released strictly for **academic research and peer verification**.

- **Environment & Numerical Variance**: Minor fluctuations in quantitative metrics across machines are normal due to differences in OS, Python/NumPy/SciPy/scikit-learn versions, BLAS/LAPACK/FFT backends, random seeds, train/test fold splits, and optional graph-construction libraries (e.g., `scikit-feature` vs. built-in fallbacks).
- **Experimental Protocol**: Each file under `alg/` implements the core optimization module. Dataset preprocessing, cross-validation partitioning, hyperparameter grid search, and downstream classifiers (e.g., MLkNN) should follow the experimental setup detailed in the corresponding publication.
- **Dependencies**: See [`requirements.txt`](requirements.txt) for core Python dependencies. When reporting an issue, please include your Python/library versions, dataset name, exact hyperparameter settings, and full stack trace so we can reproduce and assist efficiently.

## Contact

For any inquiries or collaboration opportunities, please contact:

- Lecture. [Pingting Hao] ([862316425@qq.com(wx为前缀)](mailto:haopingting@nenu.edu.cn))
- [Northeast Normal University]

Thank you for your interest in our research!



