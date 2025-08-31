import cv2
import time
import sys

print("Checking available cameras...")
found_camera = False
cap = None

# Coba berbagai ID kamera, biasanya 0 adalah built-in webcam
for i in range(5): # Coba ID 0, 1, 2, 3, 4
    print(f"Attempting to open camera with ID: {i}")
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"--- Camera found and opened successfully at ID: {i} ---")
        found_camera = True
        # Optional: Set resolution to match what's expected by your app
        # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        break
    else:
        print(f"No camera found or failed to open at ID: {i}")
        if i == 0: # Coba setidaknya ID 0 untuk beberapa waktu
            time.sleep(0.5) # Give it a moment

if not found_camera:
    print("\nERROR: No camera could be opened. Please check:")
    print("- Is your webcam connected and powered on?")
    print("- Is any other application (Zoom, Teams, camera app) using the webcam?")
    print("- Do you have proper webcam drivers installed?")
    print("- Try restarting your computer.")
    sys.exit(1) # Exit if no camera is found

print("\nAttempting to read frames. Press 'q' to quit the window.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Camera might be disconnected or busy.")
        break

    # Tampilkan frame di jendela terpisah
    cv2.imshow("LIVE Camera Test - Press 'q' to quit", frame)

    # Log shape of the frame to verify it's valid
    # print(f"Frame shape: {frame.shape}") # Uncomment to see shape in console

    # Tunggu 1ms dan cek tombol 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Quitting camera test.")
        break

    # Jeda kecil agar tidak terlalu membebani CPU
    time.sleep(0.01)

cap.release()
cv2.destroyAllWindows()
print("Camera test finished.")