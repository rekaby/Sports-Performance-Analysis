import matplotlib.pyplot as plt
import prepare_data as prepare_data

postive_dir = "C:/Users/salamamr/movement-analysis1/movementenv/Training_position2/positive"
negative_dir = "C:/Users/salamamr/movement-analysis1/movementenv/Training_position2/negative"

positive_points = prepare_data.embed_images(postive_dir)
negative_points = prepare_data.embed_images(negative_dir)


# Convert lists into x and y coordinates for positive points
pos_x = [point[0] for point in positive_points]
pos_y = [point[1] for point in positive_points]

# Convert lists into x and y coordinates for negative points
neg_x = [point[0] for point in negative_points]
neg_y = [point[1] for point in negative_points]

# Create a scatter plot
plt.scatter(pos_x, pos_y, color='blue', label='Positive Class', marker='o')  # Blue circles for positive points
plt.scatter(neg_x, neg_y, color='red', label='Negative Class', marker='x')   # Red crosses for negative points

# Adding labels and title
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Positive and Negative Points')

# Add a legend
plt.legend()

# Show the plot
plt.grid(True)
plt.show()
