import cv2
import mediapipe as mp
import time

class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        # Use the standard 'mp.solutions' to avoid path errors
        self.mpHands = mp.solutions.hands
        self.mpDraw = mp.solutions.drawing_utils
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode, 
            max_num_hands=self.maxHands, 
            min_detection_confidence=self.detectionCon, 
            min_tracking_confidence=self.trackCon
        )

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgRGB.flags.writeable = False 
        self.results = self.hands.process(imgRGB)
        imgRGB.flags.writeable = True

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        self.lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 7, (255, 0, 255), cv2.FILLED)
        return self.lmList

    def fingersUp(self):
        fingers = []
        if not self.results.multi_hand_landmarks:
            return [0, 0, 0, 0, 0]

        # 1. Get Hand Label (AI says 'Left' or 'Right')
        handType = self.results.multi_handedness[0].classification[0].label

        # 2. Thumb Logic - ADJUSTED FOR MIRRORED WEBCAM
        # On a mirrored screen, the physical Left hand appears on the right.
        if handType == "Left":
            # Mirrored Left: Open if Tip X > Joint X
            if self.lmList[4][1] > self.lmList[3][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            # Mirrored Right: Open if Tip X < Joint X
            if self.lmList[4][1] < self.lmList[3][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        # 3. 4 Fingers Logic (Universal Y-axis)
        tipIds = [8, 12, 16, 20]
        for id in tipIds:
            if self.lmList[id][2] < self.lmList[id - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
                
        return fingers