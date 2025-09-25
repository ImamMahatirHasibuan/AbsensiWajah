import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

path = 'absensi'  # folder tempat simpan foto wajah
images = []
classNames = []
myList = os.listdir(path)

# Load semua gambar dari folder absensi
for cl in myList:
    curlImg = cv2.imread(f'{path}/{cl}')
    images.append(curlImg)
    classNames.append(os.path.splitext(cl)[0])
print("Data wajah ditemukan:", classNames)

# Fungsi untuk encode wajah
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

# Fungsi untuk catat absensi
def faceList(name):
    # pastikan file ada, kalau belum ada bikin dengan header
    if not os.path.exists('data.csv'):
        with open('data.csv', 'w') as f:
            f.write("Name,Time")

    with open('data.csv', 'a+') as f:  # append mode
        f.seek(0)  # pindah ke awal file
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.strip().split(',')
            nameList.append(entry[0])
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')

encodeListUnkown = findEncodings(images)
print('Encoding complete!')

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)  # kecilkan biar cepat
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    faceCurFrame = face_recognition.face_locations(imgS)
    encodeCurFrame = face_recognition.face_encodings(imgS, faceCurFrame)

    for encodeFace, faceLoc in zip(encodeCurFrame, faceCurFrame):
        faceDis = face_recognition.face_distance(encodeListUnkown, encodeFace)
        matchesIndex = np.argmin(faceDis)

        # threshold: semakin kecil semakin ketat
        if faceDis[matchesIndex] < 0.45:
            name = classNames[matchesIndex].upper()
        else:
            name = "UNKNOWN"

        print(name)

        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
        cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.rectangle(img, (x1, y2-35), (x2, y2), (0,255,0), cv2.FILLED)
        cv2.putText(img, name, (x1+6, y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 2)

        if name != "UNKNOWN":
            faceList(name)

    cv2.imshow('Face Recognition Attendance', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):  # tekan Q untuk keluar
        break

cap.release()
cv2.destroyAllWindows()
