
import os 
import mediapipe as mp 
import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import urllib.request
import math
import statistics
import winsound
from collections import deque
import joblib
import wave
import struct
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

options=vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=os.path.join(BASE_DIR, 'Models', 'face_landmarker.task')),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=False,
)

Detector = vision.FaceLandmarker.create_from_options(options)

Alarm_frams=75
Yawn_frams=12
ALARM_SECONDS=2.5        # in seconds so it works the same on any laptop
YAWN_SECONDS=1.5         # talking is shorter than a yawn
ALARM_FILE=os.path.join(BASE_DIR, 'alarm.wav')     # model warning sound
BEEP_FILE=os.path.join(BASE_DIR, 'beep.wav')       # instant alarms sound

# make a short beep sound if beep.wav is not there
if not os.path.exists(BEEP_FILE):
    rate = 22050
    samples = [int(12000 * math.sin(2 * math.pi * 1000 * i / rate)) for i in range(int(rate * 0.25))] + [0] * int(rate * 0.15)
    with wave.open(BEEP_FILE, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(struct.pack('<' + 'h' * len(samples), *samples))
CALIB_SECONDS=3

#eyes>>E.A.R
right_eye=[33, 160, 158, 133, 153, 144]
left_eye=[362, 385, 387, 263, 373, 380]
EAR_threshold=0.22
E_A_R_Counter=0


def eye_aspect_ratio(face_point_Pxel,eye):
    eyes_points=[]
    for i in eye:
        eyes_points.append(face_point_Pxel[i])

    P1,P2,P3,P4,P5,P6=eyes_points
    #E.A.R
    return (math.dist(P2, P6) + math.dist(P3, P5)) / (2 * math.dist(P1, P4))


#mouth
mouth=[13, 14, 61, 291]
M_A_R_threshold=0.3
M_A_R_Counter=0
def Mouth_aspect_ratio(face_point_pxel,mouth_):
    mouth_points=[]
    for i in mouth_:
        mouth_points.append(face_point_pxel[i])
    P1,P2,P3,P4=mouth_points
    return(math.dist(P1,P2)/math.dist(P3,P4))



#Head Yaw (turning left and right)
head_right_left=[1, 33, 263]
Yaw_right_thresholf=0.35
Yaw_left_thresholf=0.66
yaw_right_left_counter=0
def head_yaw_aspect_ratio(face_point_pexel,head_):
    yaw_points=[]
    for i in head_:
        yaw_points.append(face_point_pexel[i])
    P1,P2,P3=yaw_points
    # (x of nose(0)- x of point 33 ) / x of point 263 - x of point 33
    return (P1[0] - P2[0]) / (P3[0] - P2[0])
 
#   0 -------- 0.35 ======== 0.5 ======== 0.66 -------- 1
#   |  turned   |       looking forward     |  turned   |
#   |  (alarm)  |    nose in the middle     |  (alarm)  |



#Head up & down 
head_up_down=[1, 10, 152]
up_threshold=0.44
down_threshold=0.55
up_down_Counter=0
def up_down_aspect_ratio(face_point_pexel,up_down):
    up_down_points=[]
    for i in up_down:
        up_down_points.append(face_point_pexel[i])
    P1,P2,P3=up_down_points
        
    # (y of nose(1) - y of point 10) / (y of point 152 - y of point 10)
    return (P1[1] - P2[1]) / (P3[1] - P2[1])

#   0 -------- 0.44 ======== 0.53 ======== 0.55 -------- 1
#   |  head up  |       looking forward      | head down |
#   |  (alarm)  |    nose in the middle      |  (alarm)  |



#Fatigue features (last minute)
# same code as extract_features.ipynb so the model gets the same numbers
WINDOW_SECONDS = 60      # features on the last minute
YAWN_MIN_SECONDS = 1.0   # real yawn is more than 1 second
NOD_MAX_SECONDS = 2.0    # nod = head down and up fast
NOD_MIN_SECONDS = 0.3    # shorter is noise
NOD_MARGIN = 0.10        # small head shakes stay under this
MICROSLEEP_MS = 500      # eye closed more than half a second = micro sleep

class FatigueFeatures:
    def __init__(self):
        self.frames = deque()
        self.blinks = deque()
        self.yawns = deque()
        self.nods = deque()
        self.eye_closed = False
        self.close_start = 0
        self.min_ear = 0
        self.min_t = 0
        self.last_open = (0, ear_base)     # last open eye frame, for the closing speed
        self.open_before = (0, ear_base)
        self.yawning = False
        self.yawn_start = 0
        self.head_down = False
        self.down_start = 0
        # totals for the session summary
        self.total_blinks = 0
        self.total_yawns = 0
        self.total_nods = 0

    def update(self, t, ear, mar, pitch):
        closed = ear < EAR_threshold
        self.frames.append((t, ear, closed, mar, pitch))
        if closed:
            if not self.eye_closed:
                self.eye_closed = True
                self.close_start = t
                self.min_ear, self.min_t = ear, t
                self.open_before = self.last_open
            elif ear < self.min_ear:
                self.min_ear, self.min_t = ear, t
        else:
            if self.eye_closed:
                self.eye_closed = False
                duration_ms = (t - self.close_start) * 1000
                reopen_speed = (ear - self.min_ear) / max(t - self.min_t, 0.001)
                open_t, open_ear = self.open_before
                closing_speed = (open_ear - self.min_ear) / max(self.min_t - open_t, 0.001)
                self.blinks.append((t, duration_ms, reopen_speed, closing_speed))
                self.total_blinks += 1
            self.last_open = (t, ear)
        if mar > M_A_R_threshold:
            if not self.yawning:
                self.yawning = True
                self.yawn_start = t
        elif self.yawning:
            self.yawning = False
            if t - self.yawn_start >= YAWN_MIN_SECONDS:
                self.yawns.append(t)
                self.total_yawns += 1
                print(f"[{session_time()}] yawn #{self.total_yawns}")
        if pitch > pitch_base + NOD_MARGIN:
            if not self.head_down:
                self.head_down = True
                self.down_start = t
        elif self.head_down:
            self.head_down = False
            if NOD_MIN_SECONDS <= t - self.down_start <= NOD_MAX_SECONDS:
                self.nods.append(t)
                self.total_nods += 1
                print(f"[{session_time()}] head nod #{self.total_nods}")
        old = t - WINDOW_SECONDS
        while self.frames and self.frames[0][0] < old:
            self.frames.popleft()
        while self.blinks and self.blinks[0][0] < old:
            self.blinks.popleft()
        while self.yawns and self.yawns[0] < old:
            self.yawns.popleft()
        while self.nods and self.nods[0] < old:
            self.nods.popleft()

    def get_features(self):
        n = len(self.frames)
        if n < 2:
            return None
        minutes = max((self.frames[-1][0] - self.frames[0][0]) / 60, 1/60)
        closed_frames = sum(1 for f in self.frames if f[2])
        mean_ear = sum(f[1] for f in self.frames) / n
        durations = [b[1] for b in self.blinks]
        speeds = [b[2] for b in self.blinks]
        closing = [b[3] for b in self.blinks]
        blink_times = [b[0] for b in self.blinks]
        gaps = [b - a for a, b in zip(blink_times, blink_times[1:])]
        open_ears = [f[1] for f in self.frames if not f[2]]
        return {
            'perclos': closed_frames / n * 100,
            'mean_blink_duration': sum(durations) / len(durations) if durations else 0,
            'blink_rate': len(self.blinks) / minutes,
            'yawn_count': len(self.yawns),
            'mean_eye_openness': mean_ear / ear_base * 100,
            'reopen_speed': sum(speeds) / len(speeds) if speeds else 0,
            'nod_count': len(self.nods),
            'microsleep_count': sum(1 for d in durations if d >= MICROSLEEP_MS),
            'closing_speed': sum(closing) / len(closing) if closing else 0,         # slow closing = heavy eyes
            'blink_interval_std': statistics.pstdev(gaps) if len(blink_times) >= 3 else 0,   # regular blinking or not
            'ear_std': statistics.pstdev(open_ears) / ear_base * 100 if len(open_ears) > 2 else 0,
            'head_movement': statistics.pstdev(f[4] for f in self.frames),
            'mean_mouth_opening': sum(f[3] for f in self.frames) / n - mar_base,
        }

ear_base = mar_base = pitch_base = 0    # set by the calibration
fatigue = FatigueFeatures()


# drowsiness model from train_model_final.ipynb, the numbers here must be the same as the training
DROWSY_MODEL = joblib.load(os.path.join(BASE_DIR, 'Models', 'drowsiness_model.pkl'))
FEATURE_ORDER = list(DROWSY_MODEL.feature_names_in_)
BASELINE_SECONDS = 300   # first 5 minutes = the driver's normal
STEP_SECONDS = 30        # one prediction every 30 seconds
AVG_ROWS = 5             # average of the last 5 predictions (2.5 minutes)
DROWSY_THRESHOLD = 0.5

class DrowsinessModel:
    def __init__(self):
        self.start = None              # time of the end of the calibration
        self.next_row = WINDOW_SECONDS # first row after one full minute
        self.normal_rows = []
        self.normal = None             # the driver's normal
        self.probs = deque(maxlen=AVG_ROWS)
        self.score = None              # average of the last 5 predictions
        self.last_prob = None          # newest prediction

    def update(self, now, feats):
        if self.start is None:
            self.start = now
        elapsed = now - self.start
        if elapsed < self.next_row:
            return False
        row_time = self.next_row       # 60, 90, 120 ... like the data
        self.next_row += STEP_SECONDS
        if not feats:                  # no face in the last minute
            return False
        if row_time <= BASELINE_SECONDS:
            self.normal_rows.append(feats)
            return False
        if self.normal is None:
            if not self.normal_rows:
                return False
            self.normal = pd.DataFrame(self.normal_rows).mean()
        row = dict(feats)
        for name in feats:
            row[name + '_change'] = feats[name] - self.normal[name]
        X = pd.DataFrame([row])[FEATURE_ORDER]
        prob = DROWSY_MODEL.predict_proba(X)[0, 1]
        self.probs.append(prob)
        self.last_prob = prob
        self.score = sum(self.probs) / len(self.probs)
        print(f"[{session_time()}] drowsy now: {prob*100:.0f}%  average: {self.score*100:.0f}%")
        # numbers now / normal
        print("    " + " | ".join(f"{name}: {feats[name]:.1f} / {self.normal[name]:.1f}" for name in feats))
        return True

    def learning_left(self, now):
        if self.start is None:
            return BASELINE_SECONDS + STEP_SECONDS
        return max(0, BASELINE_SECONDS + STEP_SECONDS - (now - self.start))

    def is_drowsy(self):
        # warning on the screen while the average is high
        return self.score is not None and self.score >= DROWSY_THRESHOLD

    def still_drowsy_now(self):
        # sound only if the newest prediction is high too
        return self.is_drowsy() and self.last_prob >= DROWSY_THRESHOLD

drowsy_model = DrowsinessModel()


# count every alarm one time when it starts
events = {'WAKE UP': 0, 'YAWN ALARM': 0, 'LOOK AT THE ROAD': 0, 'HEAD DOWN/UP': 0, 'DRIVER NOT FOUND': 0, 'DROWSY (MODEL)': 0}
was_on = {name: False for name in events}
session_start = time.monotonic()

def session_time():
    s = int(time.monotonic() - session_start)
    return f"{s // 60:02d}:{s % 60:02d}"

def count_event(name, is_on):
    if is_on and not was_on[name]:
        events[name] += 1
        print(f"[{session_time()}] {name} #{events[name]}")
    was_on[name] = is_on


# try camera 0 then camera 1
cap = None
for index in [0, 1]:
    print(f"trying camera {index}...")
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap.isOpened() and cap.read()[0]:
        print(f"camera {index} is working")
        break
    cap.release()
else:
    print("no camera found, close any app that uses the camera (Zoom, Teams, browser) and try again")
    raise SystemExit
print("press C to calibrate again (new person), press Q to quit")
start_time=time.monotonic()
last_stamp=-1
frame_count=0
fps_start=time.monotonic()

alarm_on=False
no_face_counter=0


calib_start=time.monotonic()
calibrated=False

ear_values=[]
mar_values=[]
yaw_values=[]
pitch_values=[]

while True:
    ok,frame =cap.read()
    if not ok :
        break
    
    frame = cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    img_mp=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
    
    realtime=max(int((time.monotonic()-start_time)*1000),last_stamp+1)
    last_stamp=realtime
    result=Detector.detect_for_video(img_mp,realtime)

    frame_count+=1
    fps=frame_count/(time.monotonic()-fps_start)
    Alarm_frams=max(1, int(ALARM_SECONDS*fps))
    Yawn_frams=max(1, int(YAWN_SECONDS*fps))
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    h,w=frame.shape[:2]

    # no face
    if not result.face_landmarks:
        no_face_counter+=1
        E_A_R_Counter=0
        M_A_R_Counter=0
        yaw_right_left_counter=0
        up_down_Counter=0
    else:
        no_face_counter=0
    if no_face_counter>=Alarm_frams:
        cv2.putText(frame, "DRIVER NOT FOUND!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)


    for face in result.face_landmarks:
        points=[(int(p.x * w), int(p.y * h)) for p in face]

        if not calibrated:
            ear_values.append((eye_aspect_ratio(points,right_eye)+eye_aspect_ratio(points,left_eye))/2)
            mar_values.append(Mouth_aspect_ratio(points,mouth))
            yaw_values.append(head_yaw_aspect_ratio(points,head_right_left))
            pitch_values.append(up_down_aspect_ratio(points,head_up_down))
            continue

        #eyes
        right_eye_aspect_ratio=eye_aspect_ratio(points,right_eye)
        left_eye_aspect_ratio=eye_aspect_ratio(points,left_eye)
        E_A_R_mean=(right_eye_aspect_ratio+left_eye_aspect_ratio)/2
        if E_A_R_mean<EAR_threshold:
            E_A_R_Counter+=1
        else:
            E_A_R_Counter=0
        if E_A_R_Counter>=Alarm_frams:
            cv2.putText(frame, "WAKE UP!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        


        #Mouth
        Mouth_aspect_ratio_=Mouth_aspect_ratio(points,mouth)
        # cv2.putText(frame, f"MAR: {Mouth_aspect_ratio_:.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # cv2.putText(frame, f"MAR count: {M_A_R_Counter}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if Mouth_aspect_ratio_> M_A_R_threshold:
            M_A_R_Counter+=1
        else:
            M_A_R_Counter=0
        if M_A_R_Counter>=Yawn_frams:
            cv2.putText(frame, "STOP Driving u need to sleep!", (10,110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)


        #Righ left head
        right_left_ratio = head_yaw_aspect_ratio(points,head_right_left)
        if right_left_ratio < Yaw_right_thresholf or right_left_ratio>Yaw_left_thresholf:
            yaw_right_left_counter+=1
        else:
            yaw_right_left_counter=0
        if yaw_right_left_counter>=Alarm_frams:
            cv2.putText(frame, "LOOK AT THE ROAD!", (10,150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        


        # Up Down Head
        up_down_ratio= up_down_aspect_ratio(points,head_up_down)
        if up_down_ratio < up_threshold or up_down_ratio>down_threshold:
            up_down_Counter+=1
        else:
            up_down_Counter=0
        if up_down_Counter>=Alarm_frams:
            cv2.putText(frame, "KEEP YOUR HEAD UP!", (10,190), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

        # Fatigue features
        fatigue.update(time.monotonic(), E_A_R_mean, Mouth_aspect_ratio_, up_down_ratio)
        


        # for point in points:
        #     cv2.circle(frame,point,1,(0, 0, 255),-1)
    
    
    
    
    if not calibrated:
            remaining=CALIB_SECONDS-(time.monotonic()-calib_start)
            cv2.putText(frame, "MEASURING YOUR FACE...", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(frame, f"LOOK FORWARD  {max(remaining,0):.0f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            if time.monotonic()-calib_start>=CALIB_SECONDS and len(ear_values)>0:
                # use median and skip blinks so the calibration is stable
                ear_median=statistics.median(ear_values)
                open_eyes=[e for e in ear_values if e>=ear_median*0.8]
                ear_base=sum(open_eyes)/len(open_eyes)
                mar_base=statistics.median(mar_values)
                yaw_base=statistics.median(yaw_values)
                pitch_base=statistics.median(pitch_values)

                EAR_threshold=ear_base*0.75
                M_A_R_threshold=mar_base+0.25
                Yaw_right_thresholf=yaw_base-0.15
                Yaw_left_thresholf=yaw_base+0.15
                up_threshold=pitch_base-0.08
                down_threshold=pitch_base+0.04

                calibrated=True
                fatigue = FatigueFeatures()     # start again with the new calibration
    
    # count alarm events
    count_event('DRIVER NOT FOUND', no_face_counter>=Alarm_frams)
    count_event('WAKE UP', E_A_R_Counter>=Alarm_frams)
    count_event('YAWN ALARM', M_A_R_Counter>=Yawn_frams)
    count_event('LOOK AT THE ROAD', yaw_right_left_counter>=Alarm_frams)
    count_event('HEAD DOWN/UP', up_down_Counter>=Alarm_frams)

    # model: one prediction every 30 seconds after the first 5 minutes
    feats = fatigue.get_features()
    new_prediction = False
    if calibrated:
        new_prediction = drowsy_model.update(time.monotonic(), feats)
    model_drowsy = drowsy_model.is_drowsy()
    model_sound = drowsy_model.still_drowsy_now()
    count_event('DROWSY (MODEL)', model_drowsy)

    danger = (no_face_counter>=Alarm_frams
                or E_A_R_Counter>=Alarm_frams
              or M_A_R_Counter>=Yawn_frams
              or yaw_right_left_counter>=Alarm_frams
              or up_down_Counter>=Alarm_frams)

    # instant alarms come first, the model sound plays with every new prediction while drowsy
    if danger and not alarm_on:
        winsound.PlaySound(BEEP_FILE, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
        alarm_on=True
    elif not danger and alarm_on:
        winsound.PlaySound(None, winsound.SND_PURGE)
        alarm_on=False
    if model_sound and new_prediction and not alarm_on:
        winsound.PlaySound(ALARM_FILE, winsound.SND_FILENAME | winsound.SND_ASYNC)

    # features of the last minute on the left
    y = 230
    if feats:
        labels = {'perclos': 'perclos (%)',
                  'mean_blink_duration': 'blink duration (ms)',
                  'blink_rate': 'blinks per minute',
                  'yawn_count': 'yawns',
                  'mean_eye_openness': 'eye openness (%)',
                  'reopen_speed': 'eye reopen speed',
                  'nod_count': 'head nods'}
        cv2.putText(frame, f"LAST {WINDOW_SECONDS} SECONDS:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        y += 22
        for name in labels:                      # 7 main features on the screen
            value = feats[name]
            cv2.putText(frame, f"{labels[name]}: {value:.1f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 22

    # model result: learning (yellow), ok (green), tired (red), watching (orange)
    if calibrated:
        left = drowsy_model.learning_left(time.monotonic())
        if drowsy_model.score is not None:
            score = drowsy_model.score * 100
            if model_sound:
                text, color = "YOU LOOK TIRED, TAKE A BREAK!", (0, 0, 255)
            elif model_drowsy:
                text, color = "BETTER NOW, STILL WATCHING", (0, 165, 255)
            else:
                text, color = "YOU ARE OK", (0, 200, 0)
            cv2.putText(frame, f"DROWSINESS: {score:.0f}%", (10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, text, (10, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"last check: {drowsy_model.last_prob*100:.0f}%  (every 30 s)", (10, y + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        else:
            cv2.putText(frame, f"LEARNING YOUR NORMAL... {int(left)//60}:{int(left)%60:02d}", (10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # status on the right
    if calibrated:
        if danger or model_sound:
            status, color = "WARNING", (0, 0, 255)
        elif model_drowsy:
            status, color = "WATCHING", (0, 165, 255)
        else:
            status, color = "NORMAL", (0, 200, 0)
        (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        cv2.putText(frame, status, (w - tw - 10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)

    # session summary on the right
    lines = ["SINCE START:",
             f"time: {session_time()}",
             f"blinks: {fatigue.total_blinks}",
             f"yawns: {fatigue.total_yawns}",
             f"head nods: {fatigue.total_nods}",
             f"eyes closed (WAKE UP): {events['WAKE UP']}",
             f"look away: {events['LOOK AT THE ROAD']}",
             f"head down/up: {events['HEAD DOWN/UP']}",
             f"driver not found: {events['DRIVER NOT FOUND']}",
             f"drowsy warnings: {events['DROWSY (MODEL)']}"]
    y = 90
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.putText(frame, line, (w - tw - 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += 24

    cv2.imshow('camera',frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
         break
    if key == ord('c'):
        # calibrate again for a new person
        calibrated=False
        calib_start=time.monotonic()
        ear_values, mar_values, yaw_values, pitch_values = [], [], [], []
        E_A_R_Counter=M_A_R_Counter=yaw_right_left_counter=up_down_Counter=0
        fatigue = FatigueFeatures()
        drowsy_model = DrowsinessModel()
        events = {name: 0 for name in events}
        was_on = {name: False for name in events}
        session_start = time.monotonic()
        print("calibrating again...")
cap.release()
cv2.destroyAllWindows()

print("\n===== SESSION SUMMARY =====")
print(f"time: {session_time()}")
print(f"blinks: {fatigue.total_blinks}")
print(f"yawns: {fatigue.total_yawns}")
print(f"head nods: {fatigue.total_nods}")
for name, n in events.items():
    print(f"{name}: {n}")
winsound.PlaySound(None, winsound.SND_PURGE)
Detector.close()




