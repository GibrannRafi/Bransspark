import cv2

cap = cv2.VideoCapture("http://192.168.18.139:4747/video")

if not cap.isOpened():
    print("❌ Gagal membuka stream dari DroidCam")
else:
    print("✅ Stream terbuka")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Gagal membaca frame")
            break
        cv2.imshow("Test", frame)
        if cv2.waitKey(1) == 27:  # tekan ESC untuk keluar
            break
    cap.release()
    cv2.destroyAllWindows()