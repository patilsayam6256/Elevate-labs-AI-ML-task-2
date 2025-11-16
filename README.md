# Titanic Dataset Exploratory Data Analysis (EDA)

## Task Description
This project completes **Task 2: Exploratory Data Analysis (EDA)** from the AI & ML Internship Labs. The objective is to understand the Titanic dataset using statistics and visualizations.

## Project Structure

```
titanic-eda/
├── Titanic-Dataset.csv              # Original dataset
├── titanic_eda.py                   # Main EDA Python script
├── EDA_Report.txt                   # Comprehensive analysis report
├── EDA_Summary_Statistics.csv       # Summary statistics table
├── Feature_Analysis.csv             # Feature-level analysis
├── correlation_matrix.csv           # Correlation matrix export
│
├── Visualizations/
│   ├── 01_Distribution_Analysis.png  # Age, Fare, Survival distributions
│   ├── 02_Survival_Analysis.png      # Survival by gender/class/age
│   ├── 03_Correlation_Heatmap.png    # Feature correlations
│   └── 04_Boxplots_Outliers.png      # Outlier detection
│
└── README.md                        # This file
```

## Dataset Overview

**Titanic Dataset**: Contains passenger information and survival data from the RMS Titanic shipwreck

- **Rows**: 891 passengers
- **Columns**: 12 features
- **Target Variable**: Survived (0 = No, 1 = Yes)
- **Survival Rate**: 38.38% (342 survivors)

## Features

| Feature | Type | Missing | Description |
|---------|------|---------|-------------|
| PassengerId | Integer | 0% | Unique passenger identifier |
| Survived | Binary | 0% | **Target variable** (0=No, 1=Yes) |
| Pclass | Categorical | 0% | Passenger class (1, 2, or 3) |
| Name | Text | 0% | Passenger name |
| Sex | Categorical | 0% | Gender (male/female) |
| Age | Numerical | 19.87% | Passenger age in years |
| SibSp | Integer | 0% | Number of siblings/spouses aboard |
| Parch | Integer | 0% | Number of parents/children aboard |
| Ticket | Text | 0% | Ticket number |
| Fare | Numerical | 0% | Passenger fare paid |
| Cabin | Text | 77.10% | Cabin number *(too sparse, dropped)* |
| Embarked | Categorical | 0.22% | Port of embarkation (C, Q, S) |

## Key Findings

### 1. Data Quality
- **Age**: 19.87% missing → Can be imputed using median or KNN
- **Cabin**: 77.10% missing → Drop from analysis (too sparse)
- **Embarked**: 0.22% missing → Negligible, can drop rows

### 2. Survival Patterns (Critical Insights)

#### By Gender (Strongest Predictor)
| Gender | Survival Rate |
|--------|--------------|
| Female | 74.2% |
| Male | 18.9% |

#### By Passenger Class
| Class | Survival Rate |
|-------|--------------|
| 1st Class | 62.96% |
| 2nd Class | 47.28% |
| 3rd Class | 24.24% |

#### By Age Group
| Age Group | Survival Rate |
|-----------|--------------|
| Child (0-12) | 57.97% |
| Teen (13-18) | 42.86% |
| Young Adult (19-35) | 38.27% |
| Adult (36-50) | 39.87% |
| Senior (51-65) | 37.50% |
| 65+ | 12.50% |

#### By Fare Category
| Fare Level | Survival Rate |
|-----------|--------------|
| High Fare | 58.11% |
| Medium Fare | 44.54% |
| Low Fare | 30.88% |
| Very Low Fare | 20.67% |

#### By Family Size
| Family Size | Survival Rate |
|------------|--------------|
| Solo | 30.35% |
| Small (2-4) | 57.88% |
| Large (5+) | 16.13% |

### 3. Distribution Characteristics

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| Age Skewness | 0.3891 | Slightly right-skewed |
| Fare Skewness | 4.7873 | Highly right-skewed (outliers) |
| SibSp Skewness | 3.6954 | Extremely right-skewed |
| Parch Skewness | 2.7491 | Extremely right-skewed |

### 4. Correlation Analysis

**Correlations with Survival**:
```
Fare         +0.2573 (positive, higher fare = higher survival)
Parch        +0.0816 (weak positive)
SibSp        -0.0353 (weak negative)
Age          -0.0772 (negative, younger = higher survival)
Pclass       -0.3385 (negative, lower class = lower survival)
```

**Multicollinearity Issues**:
- Pclass ↔ Fare: -0.5495 (strong negative)
- Pclass ↔ Age: -0.3692 (moderate negative)
- SibSp ↔ Parch: +0.4148 (moderate positive)

### 5. Anomalies & Outliers

- **Fare outliers**: 3 passengers paid >$300 (extreme outliers)
- **Age range**: 0.42 years (infant) to 80 years
- **SibSp outlier**: 1 passenger with 8 siblings/spouses
- **Parch outlier**: 1 passenger with 6 parents/children
- **Zero fares**: Several passengers paid $0 (possible data quality issue)

## Tools & Libraries Used

- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Matplotlib**: Static visualizations
- **Seaborn**: Statistical visualizations
- **SciPy**: Statistical tests
- **Python 3.8+**: Programming language

## Analysis Methods Applied

### 1. Descriptive Statistics
- Mean, Median, Standard Deviation, Min, Max, Quartiles
- Skewness and Kurtosis for distribution shape
- IQR-based outlier detection

### 2. Data Quality Assessment
- Missing value analysis
- Data type verification
- Duplicate checking (none found)

### 3. Univariate Analysis
- Histograms and KDE plots for distributions
- Bar charts for categorical features
- Box plots for outlier detection

### 4. Bivariate Analysis
- Correlation matrix and heatmap
- Cross-tabulation for categorical relationships
- Survival rate analysis by feature

### 5. Multivariate Analysis
- Correlation heatmap of all features
- Multicollinearity detection
- Combined feature impact on survival

## Visualizations Generated

### 1. Distribution Analysis
- Age, Fare, and Family Size histograms
- Survival count distribution
- Passenger class pie chart

### 2. Survival Analysis
- Survival rates by gender, class, and age
- Boxplots showing age/fare differences by survival
- Family size impact on survival

### 3. Correlation Heatmap
- Feature-to-feature correlations
- Survival correlations highlighted
- Color-coded correlation strength

### 4. Outlier Detection
- Boxplots for each numerical feature
- Separate boxplots by survival status
- IQR-based outlier identification

## Interview Questions Answered

**Q1: What is the purpose of EDA?**
- Understand data structure, distribution, and relationships
- Identify patterns, trends, and anomalies
- Reveal potential predictors and data quality issues
- Inform feature selection and model design

**Q2: How do boxplots help in understanding a dataset?**
- Show median, quartiles, and interquartile range
- Identify outliers visually
- Compare distributions between groups
- Detect skewness in data

**Q3: What is correlation and why is it useful?**
- Measures linear relationship between variables (-1 to +1)
- Identifies feature importance for prediction
- Detects multicollinearity (redundancy)
- Guides feature selection for models

**Q4: How do you detect skewness in data?**
- Skewness coefficient: 0 (symmetric), >0 (right), <0 (left)
- Visual inspection of histograms
- Summary statistics comparison
- Example: Titanic Fare (4.79) is highly right-skewed

**Q5: What is multicollinearity?**
- High correlation between independent features
- Causes unstable model coefficients
- Reduces model interpretability
- Example: Pclass-Fare correlation (-0.55)

**Q6: What tools do you use for EDA?**
- Pandas: Data manipulation
- Matplotlib/Seaborn: Visualization
- NumPy: Statistical calculations
- SciPy: Advanced statistics

**Q7: Can you explain a time when EDA helped find a problem?**
- Discovered 77% missing Cabin values → Dropped feature
- Found extreme Fare outliers (>$300) → Investigated further
- Identified Age missingness → Plan imputation strategy

**Q8: What is the role of visualization in ML?**
- Reveals patterns invisible in raw data
- Shows feature relationships and importance
- Identifies distribution properties for scaling
- Communicates findings to stakeholders

## Recommendations for Modeling

### Data Preprocessing
1. **Handle Missing Values**:
   - Age: Impute using median or KNN
   - Embarked: Drop 2 rows or impute mode
   - Cabin: Drop entire column

2. **Feature Engineering**:
   - Extract Title from Name (Mr., Mrs., Miss., etc.)
   - Create FamilySize = SibSp + Parch + 1
   - Create IsChild and IsElderly binary features
   - Bin Age and Fare into categorical groups
   - Calculate FarePerPerson = Fare / FamilySize

3. **Handle Outliers**:
   - Keep extreme fares (legitimate rich passengers)
   - Investigate zero-fare passengers
   - Log-transform Fare distribution

### Feature Selection
1. **Strong Predictors**: Sex, Pclass, Fare
2. **Weak Predictors**: Age, SibSp, Parch
3. **Redundant**: May drop Embarked (only 77% from S)

### Model Considerations
1. **Class Imbalance**: 61.6% non-survived vs 38.4% survived
   - Use stratified cross-validation
   - Consider class weights in model
   - Evaluate F1-score, not just accuracy

2. **Multicollinearity**: 
   - Consider feature selection
   - Use regularization (L1/L2)
   - Check VIF scores

## How to Run the Analysis

```bash
# 1. Install required libraries
pip install pandas numpy matplotlib seaborn scipy

# 2. Ensure dataset is in working directory
# Place 'Titanic-Dataset.csv' here

# 3. Run the EDA script
python titanic_eda.py

# 4. Output files will be generated:
# - EDA_Report.txt
# - EDA_Summary_Statistics.csv
# - Feature_Analysis.csv
# - 01_Distribution_Analysis.png
# - 02_Survival_Analysis.png
# - 03_Correlation_Heatmap.png
# - 04_Boxplots_Outliers.png
```

## Files Included

1. **titanic_eda.py**: Complete Python script for EDA
2. **EDA_Report.txt**: Detailed analysis report
3. **EDA_Summary_Statistics.csv**: Key statistics table
4. **Feature_Analysis.csv**: Feature-level analysis
5. **correlation_matrix.csv**: Correlation values
6. **Visualizations**: Four PNG files with charts
7. **README.md**: This documentation

## Conclusion

The Titanic EDA reveals clear patterns in survival rates:
- **Gender** is the strongest predictor (Women: 74%, Men: 19%)
- **Class** affects survival (1st: 63%, 3rd: 24%)
- **Fare** positively correlates with survival
- **Age** shows "women and children first" policy
- **Family size** matters (small families survived better)

These insights should guide feature selection and model design for the predictive modeling phase.

---

**Completion Date**: November 14, 2025  
**Dataset**: Titanic Passenger Dataset (891 records)  
**Tools**: Python, Pandas, Matplotlib, Seaborn  
**Analysis Type**: Exploratory Data Analysis (EDA)
