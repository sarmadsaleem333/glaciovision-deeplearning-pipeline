# GlacioVision: Deep Learning Pipeline for Glacier Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19305311.svg)](https://doi.org/10.5281/zenodo.19305311)

GlacioVision is a deep learning-based framework designed to predict future glacier extent, elevation changes, and volume variations using multi-modal satellite imagery and climate data. The project focuses on three major glaciers in Pakistan: Siachen, Baltoro, and Chiantar, over the period 2019–2024, enabling accurate glacier monitoring and analysis to support climate research and environmental studies. The system is designed to be scalable and can be integrated into real-world applications such as web, mobile, or desktop platforms.

This repository contains the complete pipeline for model development, including training, inference, and post-analysis workflows.

---

## Repository Structure

- **Model/**: Contains the complete deep learning architecture code, including encoders, decoders, and fusion transformers.  
- **Model Training/**: Complete pipeline for dataset loading, preprocessing, model training, evaluation, and results generation.  
- **Model Inference/**: Inference code used to run the trained model on new data and generate predictions.  
- **Analysis/**: Analysis pipeline for post-processing inference results, comparing predicted vs. actual volume changes, and generating volume and area change graphs.  

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/sarmadsaleem333/GlacioVision
   cd GlacioVision
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

1. Download the dataset from:  
   https://zenodo.org/records/19305311  

2. Follow the dataset processing and preparation steps from:  
   https://github.com/Abubakar-Imran/GlacioVision-Dataset  

3. After preparing the dataset:

   - For training, go to the `Model Training/` folder  
   - For inference, go to the `Model Inference/` folder  
   - For analysis, go to the `Analysis/` folder  

---

## Dataset

The dataset used for training and evaluation is available on Zenodo:  
https://zenodo.org/records/19305311  

For dataset processing scripts, downloading, and preprocessing instructions, refer to:  
https://github.com/Abubakar-Imran/GlacioVision-Dataset  

---

## Trained Model

Pre-trained models and statistics are available here:  
https://drive.google.com/drive/folders/1ncWZUZ5F2tscAztkESM1nV--le9Duqmk?usp=drive_link  

---

## Citation

If you use this repository, please cite:

```bibtex
@software{glaciovision2026,
  author = {Saleem, Muhammad Sarmad and Imran, Abubakar and Haider, Ali and Zafar, Zuhair and Berns, Karsten and Fraz, Muhammad Moazam},
  title = {GlacioVision: Deep Learning Pipeline for Glacier Prediction},
  year = {2026},
  url = {https://github.com/sarmadsaleem333/GlacioVision}
}
```

Also cite the dataset:

```bibtex
@dataset{glaciovision_dataset2026,
  author = {Imran, Abubakar and Saleem, Muhammad Sarmad and Haider, Ali},
  title = {GlacioVision Dataset},
  year = {2026},
  doi = {10.5281/zenodo.19305311},
  url = {https://zenodo.org/records/19305311}
}
```

---

## Contributors

- Muhammad Sarmad Saleem — https://orcid.org/0009-0002-7341-3060  
- Abubakar Imran — https://orcid.org/0009-0004-2181-0499  
- Ali Haider — https://orcid.org/0009-0004-2181-0499  
- Zuhair Zafar — https://orcid.org/0000-0003-2330-4384  
- Karsten Berns — https://orcid.org/0000-0002-9080-1404  
- Muhammad Moazam Fraz — https://orcid.org/0000-0003-0495-463X   

---

## Affiliation

Machine Vision & Intelligent Systems Lab  
SEECS (School of Electrical Engineering and Computer Science)  
National University of Sciences & Technology (NUST)  

Lab Website: https://vision.seecs.edu.pk/  
SEECS Website: https://seecs.nust.edu.pk/  
NUST Website: https://nust.edu.pk/  

---

## Contact

For any queries, please contact:

- msaleem.bscs22seecs@seecs.edu.pk  
- abuimran.bscs22seecs@seecs.edu.pk  

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgments

We acknowledge the data sources: Copernicus Atmosphere Data Store (CAMS), Google Earth Engine, and NASA GEDI mission.
