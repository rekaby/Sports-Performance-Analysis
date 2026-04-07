import cv2
import mediapipe as mp
import numpy as np
import utils as utils
import os



# Function to handle image processing
def handle_image(frame, pose):
    # Convert the image color to RGB since MediaPipe uses RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False

    # Process the image and detect the pose
    results = pose.process(image)

    # Revert image color back to BGR for rendering
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Extract landmark points for pose analysis
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        # Example: Get coordinates for elbow, shoulder, and wrist
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                       landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]

        
        # Draw the pose landmarks on the image
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    else:
        print ("NO LANDMARKS")
    # Show the video feed with pose analysis
    cv2.imshow('Athletic Pose Analysis', image)

# Define the directory path
directory_path = "C:/Users/salamamr/movement-analysis1/movementenv/Training_position2/positive"

# Loop through files in the directory
for filename in os.listdir(directory_path):
    # Check for .jpg or .png extensions
    if filename.lower().endswith(('.jpg', '.png')):
        file_path = os.path.join(directory_path, filename)

        # Initialize MediaPipe Pose model and OpenCV
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose()
        mp_drawing = mp.solutions.drawing_utils
        
        # Read the image
        img = cv2.imread(file_path)

        # Check if the image was loaded successfully
        if img is not None:
            # Optionally resize the image to a standard size (e.g., 640x480)
            img = cv2.resize(img, (640, 480))

            # Process the image with MediaPipe
            handle_image(img, pose)

            # Wait for a key press
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break
        else:
            print(f"Failed to load image: {file_path}")

# Clean up
cv2.destroyAllWindows()
