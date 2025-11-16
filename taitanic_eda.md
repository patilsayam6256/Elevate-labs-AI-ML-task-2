# Titanic Dataset Exploratory Data Analysis (EDA)
# AI & ML Internship Task 2
# Author: Data Analyst

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD AND EXPLORE DATA
# ============================================================================

# Load dataset
df = pd.read_csv('Titanic-Dataset.csv')

print("=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)
print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nMissing percentage:\n{(df.isnull().sum() / len(df) * 100).round(2)}")

# ============================================================================
# 2. DESCRIPTIVE STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("DESCRIPTIVE STATISTICS")
print("=" * 80)
print(f"\n{df.describe()}")

# Additional statistics
print("\nSkewness and Kurtosis:")
for col in df.select_dtypes(include=[np.number]).columns:
    print(f"{col}: Skewness={df[col].skew():.4f}, Kurtosis={df[col].kurtosis():.4f}")

# ============================================================================
# 3. CATEGORICAL VARIABLES ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("CATEGORICAL VARIABLES ANALYSIS")
print("=" * 80)

print(f"\nSurvived Distribution:\n{df['Survived'].value_counts()}")
print(f"Survival Rate: {(df['Survived'].sum() / len(df) * 100):.2f}%")

print(f"\nPassenger Class Distribution:\n{df['Pclass'].value_counts().sort_index()}")

print(f"\nGender Distribution:\n{df['Sex'].value_counts()}")

print(f"\nEmbarked Port Distribution:\n{df['Embarked'].value_counts()}")

# ============================================================================
# 4. CORRELATION ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("CORRELATION ANALYSIS")
print("=" * 80)

numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

print(f"\nCorrelation Matrix:\n{correlation_matrix}")

print(f"\nCorrelations with Survival:\n{correlation_matrix['Survived'].sort_values(ascending=False)}")

# ============================================================================
# 5. SURVIVAL PATTERNS BY VARIABLES
# ============================================================================

print("\n" + "=" * 80)
print("SURVIVAL PATTERNS")
print("=" * 80)

print("\nSurvival by Gender:")
print(pd.crosstab(df['Sex'], df['Survived'], normalize='index').round(4))

print("\nSurvival by Passenger Class:")
print(pd.crosstab(df['Pclass'], df['Survived'], normalize='index').round(4))

print("\nSurvival by Embarked Port:")
print(pd.crosstab(df['Embarked'], df['Survived'], normalize='index').round(4))

# ============================================================================
# 6. CREATE AGE GROUPS
# ============================================================================

age_bins = [0, 12, 18, 35, 50, 65, 100]
age_labels = ['Child (0-12)', 'Teen (13-18)', 'Young Adult (19-35)', 
              'Adult (36-50)', 'Senior (51-65)', '65+']
df['AgeGroup'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels)

print("\nSurvival by Age Group:")
print(pd.crosstab(df['AgeGroup'], df['Survived'], normalize='index').round(4))

# ============================================================================
# 7. FAMILY SIZE ANALYSIS
# ============================================================================

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['FamilyGroup'] = pd.cut(df['FamilySize'], bins=[0, 1, 4, 100], 
                           labels=['Solo', 'Small (2-4)', 'Large (5+)'])

print("\nSurvival by Family Size:")
print(pd.crosstab(df['FamilyGroup'], df['Survived'], normalize='index').round(4))

# ============================================================================
# 8. OUTLIER DETECTION
# ============================================================================

print("\n" + "=" * 80)
print("OUTLIER DETECTION")
print("=" * 80)

# IQR method for Fare
Q1_fare = df['Fare'].quantile(0.25)
Q3_fare = df['Fare'].quantile(0.75)
IQR_fare = Q3_fare - Q1_fare
outliers_fare = df[(df['Fare'] < Q1_fare - 1.5 * IQR_fare) | 
                   (df['Fare'] > Q3_fare + 1.5 * IQR_fare)]
print(f"\nFare Outliers (IQR method): {len(outliers_fare)}")

# Age outliers
Q1_age = df['Age'].quantile(0.25)
Q3_age = df['Age'].quantile(0.75)
IQR_age = Q3_age - Q1_age
outliers_age = df[(df['Age'] < Q1_age - 1.5 * IQR_age) | 
                  (df['Age'] > Q3_age + 1.5 * IQR_age)]
print(f"Age Outliers (IQR method): {len(outliers_age)}")

print(f"\nPassengers with 0 fare: {len(df[df['Fare'] == 0])}")
print(f"Passengers with fare > 300: {len(df[df['Fare'] > 300])}")

# ============================================================================
# 9. VISUALIZATIONS
# ============================================================================

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

# Figure 1: Distribution Analysis
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Age histogram
axes[0, 0].hist(df['Age'].dropna(), bins=30, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Age Distribution', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Age')
axes[0, 0].set_ylabel('Frequency')

# Fare histogram
axes[0, 1].hist(df['Fare'], bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
axes[0, 1].set_title('Fare Distribution', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Fare')
axes[0, 1].set_ylabel('Frequency')

# Survival count
survival_counts = df['Survived'].value_counts()
axes[0, 2].bar(['Did Not Survive', 'Survived'], survival_counts.values, 
               color=['#d62728', '#2ca02c'], alpha=0.7, edgecolor='black')
axes[0, 2].set_title('Survival Distribution', fontsize=12, fontweight='bold')
axes[0, 2].set_ylabel('Count')

# Passenger class
pclass_counts = df['Pclass'].value_counts().sort_index()
axes[1, 0].bar(['Class 1', 'Class 2', 'Class 3'], pclass_counts.values,
               color=['gold', 'silver', '#CD7F32'], alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Passenger Class Distribution', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Count')

# Gender distribution
gender_counts = df['Sex'].value_counts()
axes[1, 1].bar(['Male', 'Female'], gender_counts.values,
               color=['steelblue', 'lightpink'], alpha=0.7, edgecolor='black')
axes[1, 1].set_title('Gender Distribution', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Count')

# Family size
axes[1, 2].hist(df['FamilySize'], bins=range(1, 12), color='mediumpurple', 
                edgecolor='black', alpha=0.7)
axes[1, 2].set_title('Family Size Distribution', fontsize=12, fontweight='bold')
axes[1, 2].set_xlabel('Family Size')
axes[1, 2].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('01_Distribution_Analysis.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved: 01_Distribution_Analysis.png")
plt.close()

# Figure 2: Survival Analysis
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Survival by Gender
survival_gender = pd.crosstab(df['Sex'], df['Survived'])
survival_gender.plot(kind='bar', ax=axes[0, 0], color=['#d62728', '#2ca02c'], 
                     alpha=0.7, edgecolor='black')
axes[0, 0].set_title('Survival by Gender', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Gender')
axes[0, 0].set_ylabel('Count')
axes[0, 0].legend(['Did Not Survive', 'Survived'])

# Survival by Class
survival_class = pd.crosstab(df['Pclass'], df['Survived'])
survival_class.plot(kind='bar', ax=axes[0, 1], color=['#d62728', '#2ca02c'],
                    alpha=0.7, edgecolor='black')
axes[0, 1].set_title('Survival by Passenger Class', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Class')
axes[0, 1].set_ylabel('Count')
axes[0, 1].legend(['Did Not Survive', 'Survived'])

# Boxplot Age vs Survival
df.boxplot(column='Age', by='Survived', ax=axes[1, 0])
axes[1, 0].set_title('Age Distribution by Survival Status', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Survived (0=No, 1=Yes)')
axes[1, 0].set_ylabel('Age')
plt.sca(axes[1, 0])
plt.xticks([1, 2], ['No', 'Yes'])

# Boxplot Fare vs Survival
df.boxplot(column='Fare', by='Survived', ax=axes[1, 1])
axes[1, 1].set_title('Fare Distribution by Survival Status', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Survived (0=No, 1=Yes)')
axes[1, 1].set_ylabel('Fare')
plt.sca(axes[1, 1])
plt.xticks([1, 2], ['No', 'Yes'])

plt.tight_layout()
plt.savefig('02_Survival_Analysis.png', dpi=300, bbox_inches='tight')
print("Visualization saved: 02_Survival_Analysis.png")
plt.close()

# Figure 3: Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix - Titanic Dataset', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('03_Correlation_Heatmap.png', dpi=300, bbox_inches='tight')
print("Visualization saved: 03_Correlation_Heatmap.png")
plt.close()

# Figure 4: Boxplots for Outlier Detection
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

df.boxplot(column='Age', ax=axes[0, 0])
axes[0, 0].set_title('Age Boxplot', fontweight='bold')
axes[0, 0].set_ylabel('Age')

df.boxplot(column='Fare', ax=axes[0, 1])
axes[0, 1].set_title('Fare Boxplot', fontweight='bold')
axes[0, 1].set_ylabel('Fare')

df.boxplot(column='SibSp', ax=axes[0, 2])
axes[0, 2].set_title('SibSp Boxplot', fontweight='bold')
axes[0, 2].set_ylabel('SibSp')

df.boxplot(column='Parch', ax=axes[1, 0])
axes[1, 0].set_title('Parch Boxplot', fontweight='bold')
axes[1, 0].set_ylabel('Parch')

df.boxplot(column='Age', by='Survived', ax=axes[1, 1])
axes[1, 1].set_title('Age by Survival', fontweight='bold')
axes[1, 1].set_xlabel('Survived')
axes[1, 1].set_ylabel('Age')

df.boxplot(column='Fare', by='Survived', ax=axes[1, 2])
axes[1, 2].set_title('Fare by Survival', fontweight='bold')
axes[1, 2].set_xlabel('Survived')
axes[1, 2].set_ylabel('Fare')

plt.tight_layout()
plt.savefig('04_Boxplots_Outliers.png', dpi=300, bbox_inches='tight')
print("Visualization saved: 04_Boxplots_Outliers.png")
plt.close()

# ============================================================================
# 10. SUMMARY AND RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 80)
print("EDA SUMMARY & RECOMMENDATIONS")
print("=" * 80)

print("""
KEY FINDINGS:
1. Survival Predictors:
   - Gender: Female survival rate (74.2%) >> Male (18.9%)
   - Class: Higher class = Higher survival rate
   - Fare: Higher fare = Higher survival rate
   - Age: Younger passengers had better survival chances
   
2. Data Quality:
   - Missing Age: 19.87% (can be imputed)
   - Missing Cabin: 77.10% (should be dropped)
   - Missing Embarked: 0.22% (negligible)
   
3. Distributions:
   - Age: Slightly right-skewed
   - Fare: Highly right-skewed (outliers present)
   - Most passengers traveled solo or with small families
   
4. Multicollinearity:
   - Pclass and Fare: -0.549 (strong negative correlation)
   - May need feature selection for predictive modeling

RECOMMENDATIONS FOR MODELING:
1. Handle missing values (Age imputation, drop Cabin)
2. Encode categorical variables (Sex, Embarked)
3. Feature engineering: Family size, title extraction, age groups
4. Handle outliers in Fare distribution
5. Consider class imbalance (38% survival rate)
6. Use stratified cross-validation due to class imbalance
""")

print("=" * 80)
print("EDA COMPLETE!")
print("=" * 80)
