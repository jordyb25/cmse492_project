# Animal Shelter Outcome Prediction

## Project Overview
This project aims to predict animal shelter outcomes using machine learning techniques. The goal is to assist animal shelters in making data-driven decisions about resource allocation, animal placement, and intervention strategies by accurately predicting the likely outcome for each animal based on intake characteristics.

## Dataset
The dataset used in this project comes from the Austin Animal Center Outcomes dataset (2013-2021). It contains 173,775 records with 12 original features expanded to 31 after preprocessing. The target variable has 8 classes after grouping rare outcomes.

## Project Structure
```
mse492_project/
├── README.md
├── .gitignore
├── data/
│   ├── raw/                 # Original data files
│   └── processed/          # Cleaned and transformed data
├── notebooks/
│   └── exploratory/        # Jupyter notebooks for EDA
├── src/
│   ├── preprocessing/      # Data cleaning scripts
│   ├── models/            # Model implementation
│   └── evaluation/        # Model evaluation scripts
├── figures/               # Generated plots
├── docs/                  # Documentation and reports
└── requirements.txt       # Python dependencies
```

## Models Implemented
1. **Logistic Regression** (Baseline model)
2. **Linear Support Vector Classifier** (Intermediate model)
3. **HistGradientBoostingClassifier** (Complex model)

## Key Results
- **Best Model**: HistGradientBoostingClassifier
- **Test Accuracy**: 70.36%
- **Weighted F1 Score**: 67.44%
- **Training Time**: 3.5 seconds (most efficient)
- **Key Finding**: Animal age is the dominant predictor (98.85% feature importance)

## Setup Instructions

### Prerequisites
- Python 3.8+
- pip package manager

### Installation
1. Clone the repository:
```bash
git clone https://github.com/jordyb25/cmse492_project.git
cd cmse492_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Project
1. Run data preprocessing:
```bash
python src/preprocessing/process_data.py
```

2. Train models:
```bash
python src/models/train_models.py
```

3. Evaluate results:
```bash
python src/evaluation/evaluate_models.py
```

## File Descriptions

### Data Files
- `data/raw/`: Contains the original Austin Animal Center dataset
- `data/processed/`: Contains cleaned and preprocessed datasets

### Source Code
- `src/preprocessing/`: Scripts for data cleaning and feature engineering
- `src/models/`: Implementation of ML models and training pipelines
- `src/evaluation/`: Scripts for model evaluation and visualization

### Notebooks
- `notebooks/exploratory/`: Jupyter notebooks for exploratory data analysis and experimentation

### Documentation
- `docs/`: Contains project report (PDF) and additional documentation
- `figures/`: All generated plots and visualizations

## Dependencies
Key Python packages used:
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- jupyter

See `requirements.txt` for complete list.

## Author
Jordyn Bradley - Michigan State University CMSE 492 Project

## License
This project is for educational purposes as part of CMSE 492 at Michigan State University.

## Acknowledgments
- City of Austin for providing the dataset
- Michigan State University CMSE 492 instructional team
- Scikit-learn development team for machine learning tools