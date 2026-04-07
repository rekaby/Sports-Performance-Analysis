import cv2
import mediapipe as mp
import numpy as np
import utils as utils
import os as os

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def calculate_angles(landmarks, mp_pose):
    
    """
    elbow_angle_right = float(utils.calculate_angle([landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y], 
                    [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y], [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]))
    elbow_angle_left = float(utils.calculate_angle([landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y], 
                    [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y], [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]))
    """
    knee_angle_right = float(utils.calculate_angle([landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y], 
                    [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y], 
                    [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]))
    knee_angle_left = float(utils.calculate_angle([landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y], 
                    [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y], 
                    [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]))
    
    return [knee_angle_right,knee_angle_left]


def embed_position(input_image, pose=pose):
    embedding = []
    #image, pose_results = utils.pose_image_to_landmarks(input_image,pose=pose).landmark
    
    image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
    # Process the image and detect the pose
    pose_results = pose.process(image)

    # Revert image color back to BGR for rendering
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    
    # Extract landmark points for pose analysis
    if pose_results.pose_landmarks is not None:
        landmarks = pose_results.pose_landmarks.landmark
        #for item in landmarks:
        #    embedding.append(item.x)
        #    embedding.append(item.y)
        #    embedding.append(item.z)
        
        
        # Calculate the angle at the elbow
        angles = calculate_angles(landmarks, mp.solutions.pose)
        embedding = embedding  + angles
    return embedding if len (embedding)>0 else None
    

def embed_images(directory_path):
    print (directory_path)
    results = []
    for filename in os.listdir(directory_path):
        # Check if the file has a .jpg extension
        if filename.lower().endswith('.jpg') or  filename.lower().endswith('.png'):
            img = cv2.imread(os.path.join(directory_path, filename))
            embeddings = embed_position(img, pose)
            print(filename)
            print(embeddings)
            if embeddings is not None:
                results.append(embeddings)
    return results
