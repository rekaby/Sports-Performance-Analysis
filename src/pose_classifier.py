import prepare_data as prepare_date
from sklearn.neighbors import KNeighborsClassifier
import numpy as np


def train_model(postive_dir,negative_dir):

    positive_points = prepare_date.embed_images(postive_dir)
    negative_points = prepare_date.embed_images(negative_dir)

    # Combine points and create labels
    data_points = positive_points + negative_points
    labels = [1] * len(positive_points) + [0] * len(negative_points)  # 1 for positive, 0 for negative
    print(data_points)
    # Convert to numpy arrays for scikit-learn compatibility
    X = np.array(data_points)  # Feature matrix (coordinates)
    y = np.array(labels)       # Labels (0 or 1)

    # Initialize KNN model
    k = 3  # Number of neighbors
    knn = KNeighborsClassifier(n_neighbors=k)

    # Train the model with data
    knn.fit(X, y)
    return knn

def infere_pose(knn, image):


    # Test point for classification
    test_point = prepare_date.embed_position(image)
    if test_point is not None:
        test_point=[np.array(test_point)]
        print("TESTTTT")
        print(test_point)
        # Predict the class of the test point
        predicted_class = knn.predict(test_point)
        predicted_label = 'positive' if predicted_class[0] == 1 else 'negative'
    else:
        predicted_label = "Error"
    # Output the predicted class
    
    return predicted_label
