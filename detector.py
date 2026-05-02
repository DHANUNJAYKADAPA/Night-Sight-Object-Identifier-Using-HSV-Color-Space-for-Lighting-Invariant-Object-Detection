# import cv2

# def detect_objects(frame, mask):#frame is the orginal vedio and the mask is the binary image(from the hsv thresholding)
#     contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# #RETR_EXTERNAL is used for the outer counters
# #CHAIN_APPROX_SIMPLE is used for to saves the memory by compressing the units
#     for cnt in contours:
#         area = cv2.contourArea(cnt)#this will measures the object size

#         if area > 800:  # ignore small noise and 800 is the threshold values
#             x, y, w, h = cv2.boundingRect(cnt)
#             cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)#the above two instructions is for to create the rectungular box where the objected is detected
#             cv2.putText(frame, "Object Detected",
#                         (x, y - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.6,
#                         (0, 255, 0),
#                         2)

#     return frame
import cv2

# Estimate distance using pinhole camera model
def estimate_distance(known_width, focal_length, perceived_width):
    if perceived_width == 0:
        return 0
    return (known_width * focal_length) / perceived_width


def detect_objects(frame, mask, focal_length):#frame is the orginal vedio and the mask is the binary image(from the hsv thresholding)
    """
    Detects objects using contours and estimates distance
    """

    KNOWN_WIDTH = 7  # cm (example object width)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:#this will measures the object size
        area = cv2.contourArea(cnt)

        if area > 800:  # noise filtering ignore small noise and 800 is the threshold values
            x, y, w, h = cv2.boundingRect(cnt)

            distance = estimate_distance(KNOWN_WIDTH, focal_length, w)

            # Draw bounding box
            #the above two instructions is for to create the rectungular box where the objected is detected
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )
            # Object label and it will print the text on the top of the box
            cv2.putText(
                frame,
                "Object Detected",
                (x, y - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            # Display distance from the camera to the object that we identified
            cv2.putText(
                frame,
                f"Distance: {int(distance)} cm",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    return frame
