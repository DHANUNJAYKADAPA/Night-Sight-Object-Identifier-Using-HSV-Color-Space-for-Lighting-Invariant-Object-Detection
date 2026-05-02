# import cv2
# from hsv_utils import convert_to_hsv, hsv_mask
# from detector import detect_objects

# # Open webcam
# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("Camera not accessible")
#     exit()
# # Real time processing the loop dynamically
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Resize for faster processing
#     frame = cv2.resize(frame, (640, 480))

#     # Convert RGB to HSV (in built function)
#     hsv = convert_to_hsv(frame)

#     # Generate HSV mask
#     mask = hsv_mask(hsv)

#     # Detect objects
#     output = detect_objects(frame, mask)

#     # Display
#     cv2.imshow("Night Sight Object Detection", output)
#     cv2.imshow("HSV Mask", mask)

#     # Exit key
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()   
import cv2
from hsv_utils import convert_to_hsv, hsv_mask
from detector import detect_objects

# -------------------------------
# Camera Calibration (One-Time)
# -------------------------------
KNOWN_DISTANCE = 50  # cm
KNOWN_WIDTH = 7      # cm
IMAGE_WIDTH = 120    # pixels (measured manually once)

# Calculate focal length
focal_length = (IMAGE_WIDTH * KNOWN_DISTANCE) / KNOWN_WIDTH

# Start Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not accessible")
    exit()

print("Night Sight AI Started")
print("Press Q  to exit")

# Real-Time Processing Loop

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # HSV conversion
    hsv = convert_to_hsv(frame)

    # Binary mask
    mask = hsv_mask(hsv)

    # Object detection + distance
    output = detect_objects(frame, mask, focal_length)

    # Display results
    cv2.imshow("Night Sight AI - Output", output)
    cv2.imshow("Binary Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):  # press 'q' to quit
        break


# Release Resources

cap.release()
cv2.destroyAllWindows()
