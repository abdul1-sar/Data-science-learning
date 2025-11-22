
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


df= pd.read_csv('retail_dataset_with_target.csv')

ord_enc = OrdinalEncoder()
df[['Gender','ProductCategory']] = ord_enc.fit_transform(df[['Gender','ProductCategory']])
print(df)

# # for column in df.columns:
# #     print(f"\nPillar: {column}")
# #     print(df[column].unique())
X = df[['Age','Gender','AnnualIncome','SpendingScore','ProductCategory','PurchaseAmount','LoyaltyPoints']]
y = df['HighSpender']

scaler = StandardScaler()
scaled_data = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(scaled_data, columns=X.columns)

final_df = pd.concat([X_scaled_df,y],axis=1)
print(final_df)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled_df, y, test_size=0.2, random_state=42)

