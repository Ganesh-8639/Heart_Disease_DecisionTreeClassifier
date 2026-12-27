import numpy as np
import pandas as pd
import sys
import sklearn
from sklearn.model_selection import train_test_split
#from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')


class Heart:
    def __init__(self, path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path)
            self.df = self.df.dropna().reset_index(drop=True)

            self.df['Gender'] = self.df['Gender'].map({'Male': 0, 'Female': 1})
            self.df['education'] = self.df['education'].map({
                'postgraduate': 0,
                'primaryschool': 1,
                'uneducated': 2,
                'graduate': 3
            })
            self.df['prevalentStroke'] = self.df['prevalentStroke'].map({'no': 0, 'yes': 1})
            self.df['Heart_ stroke'] = self.df['Heart_ stroke'].map({'No': 0, 'yes': 1})

            self.x = self.df.iloc[:, :-1]
            self.y = self.df.iloc[:, -1]

            self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
                self.x, self.y, test_size=0.2, random_state=42
            )

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")

    def training(self):
        try:
            #self.reg = KNeighborsClassifier()
            self.reg = DecisionTreeClassifier(criterion='entropy')
            self.reg.fit(self.x_train, self.y_train)
            model = self.reg.predict(self.x_train)
            print("Predictions:", model)
            print("Accuracy:", accuracy_score(self.y_train, model))
            print("Confusion matrix :",confusion_matrix(self.y_train,model))
            print("Classifictaion report :",classification_report(self.y_train,model))

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")

    def testing(self):
        try:
            test_model = self.reg.predict(self.x_test)
            print("_______________________________________________________________________________________")
            print("Test_Predictions:", test_model)
            print("Test_Accuracy:", accuracy_score(self.y_test, test_model))
            print("Test_Confusion matrix :", confusion_matrix(self.y_test, test_model))
            print("Test_Classifictaion report :", classification_report(self.y_test, test_model))
        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")

    def sample_input(self):
        try:
            self.my_data = [[0, 55, 2, 1, 20, 0, 0, 1, 0, 260, 150, 95, 28.5, 80, 90]]


            prediction = self.reg.predict(self.my_data)

            if prediction == 1:
                print("Prediction: High Risk of Heart Stroke (1)")
            else:
                print("Prediction: Low Risk / No Heart Stroke (0)")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")

    def model_file(self):
        try:
            with open("Heart_disease.pkl", "wb") as f:
                pickle.dump(self.reg,f)

            #load the pickle file and predictions
            with open("Heart_disease.pkl", "rb") as g:
                model_load = pickle.load(g)

                prediction = self.reg.predict(self.my_data)

                if prediction == 1:
                    print("Prediction: High Risk of Heart Stroke (1)")
                else:
                    print("Prediction: Low Risk / No Heart Stroke (0)")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")



if __name__ == '__main__':
    try:
        dataset_path = "C:\\Users\\shiva\\OneDrive\\Desktop\\ViharaTech\\Mini_projects\\Heart\\heart_disease.csv"
        obj = Heart(dataset_path)
        obj.training()
        obj.testing()
        obj.sample_input()
        obj.model_file()

    except Exception as e:
        er_type, er_msg, er_lineno = sys.exc_info()
        print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")
