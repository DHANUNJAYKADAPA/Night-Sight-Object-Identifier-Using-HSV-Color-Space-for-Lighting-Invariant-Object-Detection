# #This entire file is the core functionality of the hsv based detection
# import cv2
# import numpy as np

# def convert_to_hsv(frame):#this will convert the rgb to hsv
#     hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#     return hsv

# def hsv_mask(hsv):#it will takes the image as input and give the binary images as output
#     # HSV range (tuned for night / low light objects)
#     lower = np.array([0, 40, 40])
#     upper = np.array([180, 255, 255])

#     mask = cv2.inRange(hsv, lower, upper)#for creating the binary mask

#     # Noise removal
#     kernel = np.ones((5, 5), np.uint8)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

#     return mask
import cv2
import numpy as np

def convert_to_hsv(frame):#this will convert the rgb to hsv
    """
    Converts BGR image to HSV color space
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return hsv


def hsv_mask(hsv):#it will takes the image as input and give the binary images as output
    """
    Generates binary mask using HSV thresholding
    """

    # HSV range suitable for low-light visibility
    lower = np.array([0, 40, 40])
    upper = np.array([180, 255, 255])

    # Create binary mask
    mask = cv2.inRange(hsv, lower, upper)#for creating the binary mask

    # Morphological noise removal
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask
