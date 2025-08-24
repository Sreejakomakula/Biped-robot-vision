import cv2
import numpy as np
import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import VGG16_Weights
from sklearn.cluster import KMeans
import time

def extract_vgg16_features(video_path):
    cap = cv2.VideoCapture(video_path)
    model = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
    model.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    features = []
    frames = []
    indices = []
    frame_idx = 0
    num = 0

    start_time = time.time()  # Start timing

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = transform(frame_rgb).unsqueeze(0)

        with torch.no_grad():
            feature = model(img_tensor).view(-1).numpy()

        features.append(feature)
        frames.append(frame)
        indices.append(frame_idx)
        frame_idx += 1
        num += 1

    cap.release()

    end_time = time.time()  # End timing
    vgg16_inference_time = end_time - start_time  # Calculate inference time

    return np.array(features), frames, indices, vgg16_inference_time, num
def select_key_frames(features, frames, indices, n_clusters):
    start_time = time.time()  # Start timing K-Means clustering

    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(features)
    inertia = kmeans.inertia_

    cluster_indices = kmeans.predict(features)
    cluster_centers = kmeans.cluster_centers_

    key_frames = []
    key_frame_indices = []
    for cluster_id in range(n_clusters):
        cluster_frame_indices = np.where(cluster_indices == cluster_id)[0]
        cluster_features = features[cluster_frame_indices]
        cluster_center = cluster_centers[cluster_id]

        distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
        best_frame_idx = cluster_frame_indices[np.argmin(distances)]
        key_frames.append(frames[best_frame_idx])
        key_frame_indices.append(indices[best_frame_idx])

    end_time = time.time()  # End timing K-Means clustering
    kmeans_time = end_time - start_time  # Calculate K-Means time

    sorted_key_frames = [(idx, frame) for idx, frame in sorted(zip(key_frame_indices, key_frames))]
    return sorted_key_frames, inertia, kmeans_time

def save_frames(frames, frames_dir):
    if not os.path.exists(frames_dir):
        os.makedirs(frames_dir)
    for i, frame in enumerate(frames):
        frame_path = os.path.join(frames_dir, f"frame_{i+1}.png")
        cv2.imwrite(frame_path, frame)

def save_key_frames(key_frames, key_frames_dir):
    if not os.path.exists(key_frames_dir):
        os.makedirs(key_frames_dir)
    for i, (frame_idx, frame) in enumerate(key_frames):
        key_frame_path = os.path.join(key_frames_dir, f"frame_{frame_idx + 1}.png")
        cv2.imwrite(key_frame_path, frame)

def all_frames(frames, key_frames, output_dir):
    color = (255, 0, 0)
    thickness = 3

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    for i, frame in enumerate(frames):
        output_path = os.path.join(output_dir, f"frame_{i+1}.png")
        cv2.imwrite(output_path, frame)
    for i, (frame_idx, frame) in enumerate(key_frames):
        height, width = frame.shape[:2]
        start_point = (25, 25)
        end_point = (width - 25, height - 25)
        frame = cv2.rectangle(frame, start_point, end_point, color, thickness)
        output_path = os.path.join(output_dir, f"frame_{frame_idx + 1}.png")
        cv2.imwrite(output_path, frame)

# Example usage
video_path = "/home/sreeja/Documents/project/vgg16/sample_video.mp4"
frames_dir = "/home/sreeja/Documents/project/vgg16/frames/"
key_frames_dir = "/home/sreeja/Documents/project/vgg16/key_frames/"
output_dir = "/home/sreeja/Documents/project/vgg16/all_frames/"
n_clusters = 30

# Extract VGG16 features
features, frames, indices, vgg16_inference_time, num_features = extract_vgg16_features(video_path)

# Save the frames
save_frames(frames, frames_dir)

# Select key frames and measure K-means metrics
key_frames, inertia, kmeans_time = select_key_frames(features, frames, indices, n_clusters)

# Save the key frames
save_key_frames(key_frames, key_frames_dir)

# Save the frames along with the marked key frames
all_frames(frames, key_frames, output_dir)

# Print results
print(f"Extracted {len(frames)} frames.")
print(f"Extracted {len(key_frames)} key frames.")
print(f"Inertia (K-Means): {inertia}")
print(f"VGG16 inference time: {vgg16_inference_time:.2f} seconds")
print(f"K-Means clustering time: {kmeans_time:.2f} seconds")
print(f"Number of features extracted: {len(features[0])}")
print(f"Number of unique features extracted: {num_features}")

