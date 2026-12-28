# Real Time ASL Translator

This is an ASL (american sign language) fingerspelling and gesture translator built in Python using OpenCV, MediaPipe Hand Landmarker, and a custom neural network. 

It is currently a work in progress, as it is to be updated with words and left handed fingerspelling. At the moment, it is trained on a set of static and dynamic letters (A-Z), using 20 frame motion sequences. 

# How it works

It uses Hand Tracking via MediaPipe to capture 21 hand landmarks per frame through a live webcam feed. It then anchors each frame relative to the first frame's wrist coordinates and scales them so that distance/position on screen does not affect the translation. It then trains a 2 layer neural network on flattened 1260 feature sequences, for real time inference. 

# Setup and Usage

1. Install dependencies: pip install opencv-python mediapipe numpy
2. Collect the sign sequences: python collect_data.py
3. Train the model: python train_model.py
4. Run live translation: python translate.py

In order to change the signs you want to add to the dataset, modify the "SIGNS" list in collect_data.py and add your sign. 

# Next steps
1. Improving model accuracy such that camera angles, lighting, and signing speeds don't affect translation.
2. Expand beyond letters to full words.
3. Support left handed signing. 
