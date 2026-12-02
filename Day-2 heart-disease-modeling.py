#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# ## Step 1 - Understand the problem
# | Question | Answer |
# |---|---|
# | Target (what we predict) | whether a patient is at risk of heart disease or not |
# | Task | **Classification** -2 categories (Binary Classification) |
# | Features (clues) | Age,cholestrol,chest pain type and other basic medical test values |
# | Measure |**Accuracy,Recall and ROC-AUC** (to evaluate model performance) |
# | User | Patients and healthcare professionals who want to identify the risk of heart disease |

# In[ ]:





# ## Step 2 - Import the libraries and load the data

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\heart.csv")
df.head()


# In[4]:


print("Learning rows:",df.shape)
df.head()


# In[ ]:





# ## Step 3 - Explore the data

# In[5]:


df.info()
print("\nMissing Values:\n",df.isnull().sum())
print("\nDuplicate rows:",df.duplicated().sum())


# In[ ]:





# In[6]:


print(df["target"].value_counts())
df["target"].value_counts().plot(kind="bar",title="Heart Disease Distribution")
plt.show()


# In[7]:


heart_names={0: "No Heart Disease", 1: "Heart Disease"}
df["target"]=df["target"].map(heart_names)
print(df["target"].value_counts())


# In[8]:


medical_features=[
    "age","trestbps","chol","thalach","oldpeak"    
]
print(df[medical_features].describe())



# In[9]:


sns.boxplot(data=df,x="target",y="age")
plt.title("Age:Heart Disease vs No Heart Disease")
plt.show()
print(df.groupby("target")["age"].mean().round(2))


# In[ ]:





# ## Step 4 -Clean the Data

# In[10]:


df=df.drop_duplicates()
print(df.shape)


# In[ ]:




