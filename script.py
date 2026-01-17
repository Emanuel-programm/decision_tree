import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import tree
from sklearn.preprocessing import LabelEncoder


# path to the CSV file
path='G:/data-file/salaries.csv'


#load the data
data=pd.read_csv(path)

data.head(20)

# Rename the column for easier access
data.rename(columns={'salary_more_then_100k':'salary_more_than_100k'},inplace=True)

#split the data into inputs and target
inputs=data.drop('salary_more_than_100k',axis='columns')
target=data['salary_more_than_100k']


#encode categorical columns
le_company=LabelEncoder()
le_job=LabelEncoder()
le_degree=LabelEncoder()

#apply label encoding to categorical columns
inputs['company_n']=le_company.fit_transform(inputs['company'])
inputs['job_n']=le_job.fit_transform(inputs['job'])
inputs['degree_n']=le_degree.fit_transform(inputs['degree'])

inputs.head()

# drop original categorical columns
inputs_n=inputs.drop(['company','job','degree'],axis='columns')

inputs_n.head()

# split the train and test data
X_train, X_test, y_train, y_test=train_test_split(inputs_n,target,test_size=0.1)
# create and train the Logistic Regression model
model=tree.DecisionTreeClassifier()
model.fit(X_train,y_train)

# evaluate the model
model.score(X_test,y_test)

model.predict([[2,2,1]])