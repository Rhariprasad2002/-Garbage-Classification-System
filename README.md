# -Garbage-Classification-System
An intelligent Deep Learning-based Waste Classification App built with TensorFlow and Streamlit. This web app can classify uploaded or webcam-captured images

🧠 Overview

This project demonstrates how Artificial Intelligence can be applied to automate waste segregation — a critical step toward sustainable waste management and recycling efficiency.

The system uses a Convolutional Neural Network (CNN) model trained on labeled waste images to predict the correct category.
Users can upload an image or use their webcam for real-time classification.

🚀 Features

✅ Classifies images into 5 waste categories
✅ Supports both image upload and live webcam capture
✅ Displays prediction confidence and class probabilities
✅ Loads trained TensorFlow model dynamically using caching
✅ Built with a clean, interactive Streamlit UI

🧩 Tech Stack
Component	Technology Used
Framework	Streamlit
Deep Learning	TensorFlow / Keras
Image Handling	OpenCV, Pillow (PIL)
Data Processing	NumPy
Model Format	.h5 (Keras Saved Model)
Configuration	class_labels.json
