# README for Machine Learning App:

**Project Overview:**

This project is an unsupervised machine learning (ML) application. In this app, users can use the sample dataset provided on red wine quality or upload a dataset of their choosing to begin. Following the user's selection, they are able to gain hands-on experience with unsupervised machine learning, such as by experimenting with the adjustable hyperparameters to explore how the adjustments impact the models within the project. As unsupervised ML is a large facet of data science, users are able to deepen their knowledge of unsupervised ML through interacting with the application, its features, and models. Enjoy!

**Link To Deployed App:**

Here is the link to the deployed app itself: 

https://egbuonu-data-science-portfolio-redwine.streamlit.app/

**How to Run App Locally:**

Here are the instructions for how to run this app locally. Please ensure to follow it in these exact steps:

1) cd MLUnsupervisedApp
2) pip install -r new_requirements.txt
3) streamlit run unsuper_app.py

**Libraries Needed:**

The libraries you will need for this app are:
- pandas    
- streamlit 
- numpy
- scikit-learn
- scipy 
- matplotlib

**Models Used and Hyperparameter Adjustment:**


Models: K-Means Clustering, Hierarchical Clustering, PCA

Hyperparameters for Models: Number of clusters (k), number of components, and linkage criterion

Performance Metrics: Explained Variance Ratio and Silhouette Score 



**References Used:**
OpenML, "wine-quality-red", - This reference was used via being the source of where I derived the red wine quality dataset that serves as the sample dataset in the application.
https://www.openml.org/search?type=data&sort=version&status=any&order=asc&exact_name=wine-quality-red&id=40691

CodeAcademy, "What is Streamlit? A Complete Guide for Building Data Apps" - This references was used to assist in coding for the Streamlit application of the project itself.
https://www.codecademy.com/article/what-is-streamlit-

**Screenshot of App:**

<img width="1249" height="798" alt="Screenshot 2026-12-12 at 1 14 13 PM" src="https://github.com/user-attachments/assets/202c6e39-7491-491d-8cd6-b1b2578ae523" />

