
# AI Usage Behaviour Segmentation Using Machine Learning

## Project Overview
This project analyses AI usage behaviour using unsupervised
machine learning to identify exploratory user groups.

## Internship Details
- Organization: Voidmain Technologies
- Task: 7 - Clustering
- Domain: Machine Learning

## Dataset
- Source: Mendeley Data
- Respondents: 1,481
- Original columns: 9
- Cleaned features: 8
- Encoded features: 70
- Missing values after cleaning: 0

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Streamlit
- Plotly

## Project Methodology
1. Dataset collection
2. Data inspection and cleaning
3. Exploratory data analysis
4. One-hot encoding
5. K-Means clustering
6. Hierarchical clustering
7. DBSCAN clustering
8. Model evaluation and comparison
9. Cluster interpretation
10. Interactive dashboard development

## Model Comparison

| Model | Clusters | Silhouette | Coverage |
|---|---:|---:|---:|
| K-Means | 3 | 0.0487 | 100% |
| Hierarchical | 2 | 0.0495 | 100% |
| DBSCAN High Score | 3 | 0.2855 | 1.01% |
| DBSCAN High Coverage | 3 | 0.0051 | 92.30% |

## Selected Model
K-Means with three clusters was selected for exploratory
segmentation because of its complete data coverage and
relatively balanced cluster sizes.

## Final User Groups

| User Group | Respondents | Percentage |
|---|---:|---:|
| ChatGPT-Oriented Learning Users | 573 | 38.69% |
| Multi-Tool and Content-Oriented Users | 573 | 38.69% |
| Research-Oriented AI Users | 335 | 22.62% |

## Dashboard Features
- Project overview
- Interactive exploratory data analysis
- Clustering algorithm visualizations
- Model performance comparison
- Individual cluster analysis
- Downloadable project results
- Findings and limitations

## Installation

pip install -r requirements.txt

## Run the Dashboard

python -m streamlit run app.py

## Limitations
The low silhouette score indicates weak cluster separation.
The identified groups represent exploratory user profiles,
not definitive behavioural categories.

DBSCAN evaluation scores exclude noise points and must
be interpreted together with data coverage.

## Conclusion
AI tool preferences and usage purposes are the main
observed differences between the identified user groups.

## Author
Madduluri Lokesh Kumar

## Dataset Citation and License

Kumar, Abhijeet (2026), "AI Tools and Technology Trends",
Mendeley Data, V1, doi: 10.17632/wphjf9t7bv.1.

Dataset Source:
https://doi.org/10.17632/wphjf9t7bv.1

License: Creative Commons Attribution 4.0 International
(CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

The original dataset was modified through data cleaning,
one-hot encoding, clustering and cluster labelling.

Credit for the original dataset belongs to Abhijeet Kumar.
