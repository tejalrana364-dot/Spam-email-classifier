# Spam Email Classifier using Machine Learning

## Overview

This project is a Machine Learning-based Spam Email Classifier that automatically identifies whether a message is Spam or Ham (Not Spam).

The model is trained using the SMS Spam Collection Dataset and uses Natural Language Processing (NLP) techniques along with the Naive Bayes classification algorithm.

## Features

* Text preprocessing
* Spam detection using Machine Learning
* NLP-based feature extraction
* High classification accuracy
* Easy-to-use interface
* Custom message prediction

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* NLTK

## Machine Learning Algorithm

The project uses:

* Count Vectorizer for text feature extraction
* Multinomial Naive Bayes for classification

## Dataset

SMS Spam Collection Dataset

Dataset Source:
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

The dataset contains thousands of SMS messages labeled as:

* Spam
* Ham (Not Spam)

## Project Structure

Spam_Email_Classifier/

├── spam.csv

├── spam_classifier.py

├── requirements.txt

└── README.md

## Installation

Clone the repository:

git clone https://github.com/yourusername/Spam-Email-Classifier.git

Move to project folder:

cd Spam-Email-Classifier

Install dependencies:

pip install -r requirements.txt

## Run the Project

python spam_classifier.py

## Sample Output

Accuracy: 0.98

Spam Email

## Workflow

1. Load dataset
2. Clean and preprocess text
3. Convert text into numerical features
4. Split data into training and testing sets
5. Train Naive Bayes model
6. Evaluate model performance
7. Predict new messages

## Future Improvements

* Email attachment analysis
* Deep Learning implementation
* GUI using Tkinter
* Flask Web Application
* Real-time spam filtering

## Learning Outcomes

Through this project, I learned:

* Data preprocessing
* Natural Language Processing
* Feature engineering
* Text classification
* Model evaluation
* Machine Learning workflow

## Author

Pareekshit Verma

Machine Learning Internship Project
