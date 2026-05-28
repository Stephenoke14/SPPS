# Student Performance Prediction System (SPPS)

## Overview
An end-to-end machine learning pipeline that predicts student outcomes  
(Dropout, Enrolled, Graduate) using exclusively first-year academic data.

## Dataset
Download from UCI Machine Learning Repository and save as `data.csv` in this folder:  
https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

## Run Order
	python spps_preprocessing.py
	python spps_models.py
	python spps_evaluation.py
	python spps_shap.py
	python file5_figures.py