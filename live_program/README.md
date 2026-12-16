# Live Program

The live program watches the driver from the camera and gives two kinds of warnings:
instant alarms for danger right now, and a model warning for tiredness that grows with time.

------------------------------------------

## What It Measures

Every frame goes to **MediaPipe Face Landmarker**, and from the face points the program measures:

#### 'EAR' ,Eye Aspect Ratio, how open the eyes are
#### 'MAR' ,Mouth Aspect Ratio, how open the mouth is
#### 'yaw' ,the place of the nose between the two eyes, it changes when the head turns left or right
#### 'pitch' ,the place of the nose between the forehead and the chin, it changes when the head goes up or down

From these numbers it calculates 13 features on the last minute (the same code as `feature_extraction`):
PERCLOS, blink duration, blink rate, yawns, eye openness, eye reopen speed, head nods,
micro sleeps, eye closing speed, blink regularity, eye openness change, head movement and mouth opening.

------------------------------------------

## How It Works

### 1. Calibration (first 3 seconds)
The driver looks forward and the program measures his normal eyes, mouth and head.
All the thresholds come from this calibration, so they fit every face.
I use the median and skip the blink frames, so one blink does not change the calibration.

### 2. The driver's normal (first 5 minutes)
The program saves the features every 30 seconds and takes their average as the driver's normal.
The model does not judge in this time, but the instant alarms work from the first second.

### 3. The model (after 5 minutes)
Every 30 seconds the program gives the model 26 numbers: the 13 features and how far every one is from the driver's normal.
The model gives the probability that the driver is drowsy, and the decision is the average of the last 5 predictions (about 2.5 minutes).

------------------------------------------

## Alarms

### Instant alarms (beep sound, it repeats until the danger stops)

| Alarm | When |
|---|---|
| WAKE UP | eyes closed (EAR under 75% of normal) for 2.5 seconds |
| YAWN ALARM | mouth open (MAR more than normal + 0.25) for 1.5 seconds |
| LOOK AT THE ROAD | head turned left or right for 2.5 seconds |
| KEEP YOUR HEAD UP | head down or up for 2.5 seconds |
| DRIVER NOT FOUND | no face for 2.5 seconds |

The times are in seconds, not frames, so the alarms work the same on a fast or a slow laptop.

### Model warning (alarm.wav)

| State on screen | Meaning | Sound |
|---|---|---|
| LEARNING YOUR NORMAL (yellow) | first 5 minutes | no |
| YOU ARE OK (green) | average under 50% | no |
| YOU LOOK TIRED, TAKE A BREAK! (red) | average and newest prediction over 50% | yes, with every new prediction |
| BETTER NOW, STILL WATCHING (orange) | average still over 50% but the newest prediction is under 50% | no |

The orange state is for a driver who wakes up after the warning: the sound stops right away,
but the program keeps watching because a tired driver can go back to sleep after a few minutes.

The status on the top right is NORMAL, WARNING (instant alarm or model sound) or WATCHING (orange state).

------------------------------------------

## The Screen

- left side: the 7 main features of the last minute and the model result
- right side: the status and a summary since the start (blinks, yawns, nods and every alarm)
- the terminal prints every alarm with its time, every model prediction with the numbers it saw, and a session summary at the end

Keys: **C** calibrate again (new driver), **Q** quit.

------------------------------------------

## How To Run

```
pip install -r requirements.txt
python Driving_Warning_v4.py
```

- `Models/face_landmarker.task` , MediaPipe face model
- `Models/drowsiness_model.pkl` , the model from `machine_learning`
- `alarm.wav` , the model warning sound (the beep sound is made by the program)

The model needs `scikit-learn==1.9.1` and `xgboost==3.4.1`, other versions can fail to open it.
In the calibration sit the same way you will sit all the time, if you look at the camera in the calibration and at the screen after it, the eyes look smaller and the program sees them as closing.
