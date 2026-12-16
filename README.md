# Driver Drowsiness Detection

Detect if the driver is drowsy from the camera, using MediaPipe face landmarks and machine learning.

The project has 3 parts:

**feature_extraction** : 13 features from 96 real videos of 48 alert and drowsy people (UTA-RLDD)

**machine_learning** : training and testing the drowsiness model, XGBoost with 88.1% accuracy on people it never saw

**live_program** : the live program with the camera, instant alarms and the model warning
