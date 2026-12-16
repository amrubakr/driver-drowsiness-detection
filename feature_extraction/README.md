# Driver Drowsiness Features (UTA-RLDD)

In this project I extract drowsiness features from real videos of people while they are alert and while they are drowsy.
I use these features later to train a model that tells if a driver is drowsy from the camera.

------------------------------------------

## Data Source

The videos are from the **UTA Real-Life Drowsiness Dataset (UTA-RLDD)**.

- 60 people, every person recorded himself with his phone or laptop camera
- every person has 3 videos, about 10 minutes each: alert (0), low vigilance (5) and drowsy (10)
- the label of every video is from the person himself (how he felt)

Dataset page: https://sites.google.com/view/utarldd/home

Videos download (Google Drive, 111 GB): https://drive.google.com/drive/folders/1d_QwgpMXnLY_FmLYXDn7TLcw0D-svXEl

Paper:

> R. Ghoddoosian, M. Galib and V. Athitsos, "A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection", CVPR Workshops 2019. https://arxiv.org/abs/1904.07312

The videos are not in this repo, you can download them from the link above.
In this data I used 48 people (Fold 1 to Fold 4) and only the alert (0) and drowsy (10) videos.

------------------------------------------

## How The Features Are Made

### Stage 1, from video to raw numbers

Every frame goes to **MediaPipe Face Landmarker** and I save 3 numbers for the frame:

#### 'ear' ,Eye Aspect Ratio, how open the eyes are (Soukupová and Čech, 2016)
#### 'mar' ,Mouth Aspect Ratio, how open the mouth is
#### 'pitch' ,the place of the nose between the forehead and the chin, it goes up when the head goes down

### Stage 2, from raw numbers to features

- calibration on seconds 10 to 13 of the alert video of the same person (the same 3 seconds calibration like the live program)
- the eye is closed when ear < 75% of the person's normal ear
- every 30 seconds I take one row that describes the last 60 seconds

The same code is used in the live program, so the model sees the same numbers in training and in real time.

------------------------------------------

## Columns

#### 'person' ,A column representing the person number in UTA-RLDD
#### 'label' ,A column representing the state, 0 = alert and 1 = drowsy
#### 'time' ,A column representing the second in the video where the row ends
#### 'perclos' ,A column representing the percent of time the eyes are closed in the last minute (PERCLOS, Dinges and Grace, 1998)
#### 'mean_blink_duration' ,A column representing the average time of one eye closing in milliseconds
#### 'blink_rate' ,A column representing how many blinks in one minute
#### 'yawn_count' ,A column representing how many yawns (mouth open more than 1 second)
#### 'mean_eye_openness' ,A column representing the average eye opening compared to the calibration in percent
#### 'reopen_speed' ,A column representing how fast the eye opens after closing
#### 'nod_count' ,A column representing how many times the head goes down and up fast
#### 'microsleep_count' ,A column representing how many eye closings are longer than half a second
#### 'closing_speed' ,A column representing how fast the eye closes
#### 'blink_interval_std' ,A column representing if the blinking is regular or not
#### 'ear_std' ,A column representing how much the open eye changes
#### 'head_movement' ,A column representing how much the head moves up and down
#### 'mean_mouth_opening' ,A column representing the mouth opening compared to the calibration

------------------------------------------

## Files

- `extract_features.ipynb` , the notebook that makes the features from the videos
- `features.csv` , the features of 48 people (1864 rows)

## References

- R. Ghoddoosian, M. Galib, V. Athitsos. A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection. CVPR Workshops, 2019.
- T. Soukupová, J. Čech. Real-Time Eye Blink Detection using Facial Landmarks. Computer Vision Winter Workshop, 2016.
- D. F. Dinges, R. Grace. PERCLOS: A Valid Psychophysiological Measure of Alertness as Assessed by Psychomotor Vigilance. Federal Highway Administration, 1998.
- Google MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
