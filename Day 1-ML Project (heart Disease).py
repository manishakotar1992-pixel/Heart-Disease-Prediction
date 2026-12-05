#!/usr/bin/env python
# coding: utf-8

# 

# In[ ]:





# 

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[3]:


df=pd.read_csv("C:\\Users\Dell\\Downloads\\heart.csv")


# In[4]:


df


# In[5]:


df.shape


# In[6]:


df.head()


# In[7]:


df.info()


# In[8]:


df.describe()


# In[9]:


df.isnull().sum()


# In[10]:


sns.histplot(df["age"])


# sns.countplot(x=df["sex"])

# In[ ]:





# In[13]:


sns.heatmap(df.corr(numeric_only=True))


# In[18]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="target",y="thalach")
plt.title("Max heart rate vs disease")
plt.xlabel("Heart Disease(0 = no, 1 = yes)")
plt.ylabel("Max Heart Rate")
plt.show()


# In[ ]:





# In[ ]:




