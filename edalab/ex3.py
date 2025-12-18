import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Exploring_file
df=pd.read_csv("Marketing Analytics.csv")
print(df.head())

#Identifying_outliers
for column in df:
    plt.figure(figsize=(12,8))
    sns.boxplot(x=df[column])
    plt.show()


#Removing_outliers
q1=df["Income"].quantile(0.25)
q3=df["Income"].quantile(0.75)
IQR=q3-q1
low_bound=IQR-(1.5*q1)
upp_bound=IQR+(1.5*q3)
df=df[(df["Income"]>=low_bound) & (df["Income"]<=upp_bound)]

#Replacing_null_with_mean
df["Income"]=df["Income"].fillna(df["Income"].mean())
print(df.head())

#Total_amnt_spent
df["Totalmnt"]=df["MntWines"]+df["MntFruits"]+df["MntMeatProducts"]+df["MntFishProducts"]+df["MntSweetProducts"]+df["MntGoldProds"]+df["MntTotal"]+df["MntRegularProds"]
print(df.iloc[0,:])

#purchases_from_different_channels
df["Totalpurchase"]=df["NumWebPurchases"]+df["NumCatalogPurchases"]+df["NumStorePurchases"]+df["NumDealsPurchases"]
print(df.iloc[0,:])

#relationship_between_age_and_income

plt.figure(figsize=(16,8))
sns.scatterplot(x="Age",y="Income",data=df)
plt.show()


#save_new_dataset
df.drop(columns=["marital_Divorced","marital_Married","marital_Single","marital_Together","marital_Widow"],inplace=True)
df.to_csv("Modified data.csv")



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Reading_data
df1=pd.read_csv("California Housing Data 1.csv")
df2=pd.read_csv("California Housing Data 2.csv")
print(df1.info())
print(df2.info())

#Merging_data
df_Inn=pd.merge(df1,df2,how="inner",on="ID")
df_Out=pd.merge(df1,df2,how="outer",on="ID")
df_lef=pd.merge(df1,df2,how="left",on="ID")
df_rig=pd.merge(df1,df2,how="right",on="ID")
print(df_Inn.info())
print(df_Out.info())
print(df_lef.info())
print(df_rig.info())

#remove_duplicates
df_Inn.drop_duplicates(subset="ID",keep="first",inplace=True)
print(df_Inn["ID"].value_counts())

#drop_latitude_and_longitude
df_Inn.drop(columns=["latitude","longitude"],inplace=True)
print(df_Inn.head())

#plot_histogram
columns=["housing_median_age","total_rooms","total_bedrooms","median_income","median_house_value"]
for col in columns:
    plt.figure(figsize=(12,8))
    sns.histplot(data=df_Inn[col])
    plt.show()

#Scatter_plot
plt.figure(figsize=(12,8))
sns.scatterplot(x="housing_median_age",y="median_house_value",data=df_Inn)
plt.show()

#correlation_coefficient
print(df_Inn["housing_median_age"].corr(df_Inn["median_house_value"]))