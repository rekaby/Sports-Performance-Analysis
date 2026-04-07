import cv2
import mediapipe as mp
import numpy as np
import utils as utils
import pose_classifier as pose_classifier


postive_dir = "C:/Users/salamamr/movement-analysis1/movementenv/Training_position2/positive"
negative_dir = "C:/Users/salamamr/movement-analysis1/movementenv/Training_position2/negative"
model = pose_classifier.train_model(postive_dir,negative_dir)
# Initialize MediaPipe Pose model and OpenCV
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

# Start capturing video from the webcam
#video_path = 'video.mp4'
#cap = cv2.VideoCapture(video_path)
cap = cv2.VideoCapture(0)


while cap.isOpened():
    ret, frame = cap.read()
    
    # Convert the image color to RGB since MediaPipe uses RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False

    # Process the image and detect the pose
    pose_class = pose_classifier.infere_pose (model,image)

    # Revert image color back to BGR for rendering
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    color= (0,0,0)
    if pose_class=="positive":
        color= (0,255,0)
    if pose_class=="negative":
        color= (255,255,255)
    # Extract landmark points for pose analysis
    cv2.putText(image, str(pose_class),
                    (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA
                    )

    # Show the video feed with pose analysis
    cv2.imshow('Athletic Pose Analysis', image)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()
