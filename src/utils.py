import numpy as np
import cv2

def pose_image_to_landmarks(input_image, pose):
    image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
    # Process the image and detect the pose
    results = pose.process(image)

    # Revert image color back to BGR for rendering
    if results.pose_landmarks:
        return image, results.pose_landmarks
    else:
        return image, None
    

def calculate_angle(a, b, c):
    """
    Calculate the angle between three points.
    Args:
    - a: First point (x, y)
    - b: Second point (x, y)
    - c: Third point (x, y)
    Returns:
    - Angle in degrees.
    """
    a = np.array(a)  # First point
    b = np.array(b)  # Second point (center point)
    c = np.array(c)  # Third point

    # Calculate the angle
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle
