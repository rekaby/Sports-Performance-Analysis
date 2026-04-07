import cv2
import yt_dlp
import os

# Step 1: Download the video using yt-dlp
video_url = 'https://www.youtube.com/watch?v=56vUOad6Irs'
output_filename = 'pushup.mp4'

ydl_opts = {
    'format': 'best',
    'outtmpl': output_filename,
}


try:
    with yt_dlp.YoutubeDL() as ydl:
        print(f"Listing available formats for: {video_url}")
        info = ydl.extract_info(video_url, download=False)  # Only list formats, no download

except Exception as e:
    print(f"Error listing formats: {e}")

try:
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        print(f"Downloading video: {video_url}")
        ydl.download([video_url])
        print(f"Download complete: {output_filename}")

except Exception as e:
    print(f"Error downloading video: {e}")
    exit()

# Step 2: Open the downloaded video using OpenCV
cap = cv2.VideoCapture(output_filename)

if not cap.isOpened():
    print(f"Error opening video file: {output_filename}")
    exit()

# Get the video's FPS (frames per second) to display at the correct speed
fps = int(cap.get(cv2.CAP_PROP_FPS))
delay = int(1000 / fps)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Reached the end of the video.")
        break

    # Display the frame
    cv2.imshow('YouTube Video', frame)

    # Adjust wait time to match the video's FPS
    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
