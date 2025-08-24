import cv2
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def extract_sift_features(video_path):
    cap = cv2.VideoCapture(video_path)
    sift = cv2.SIFT_create()
    features = []
    frames = []
    indices = []
    num_features = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        if des is not None:
            avg_des = np.mean(des, axis=0)
            features.append(avg_des)
            frames.append(frame)
            indices.append(frame_idx)
            num_features += len(des)
        frame_idx += 1

    cap.release()
    return np.array(features), frames, indices, num_features

def save_frames(frames, frames_dir):
    if not os.path.exists(frames_dir):
        os.makedirs(frames_dir)
    for i, frame in enumerate(frames):
        frame_path = os.path.join(frames_dir, f"frame_{i+1}.png")
        cv2.imwrite(frame_path, frame)    

def select_key_frames(features, frames, indices, n_clusters):
    pca = PCA(n_components=50)
    reduced_features = pca.fit_transform(features)
    explained_variance_ratio = np.sum(pca.explained_variance_ratio_)

    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(reduced_features)
    inertia = kmeans.inertia_

    cluster_indices = kmeans.predict(reduced_features)
    cluster_centers = kmeans.cluster_centers_

    key_frames = []
    key_frame_indices = []
    for cluster_id in range(n_clusters):
        cluster_frame_indices = np.where(cluster_indices == cluster_id)[0]
        cluster_features = reduced_features[cluster_frame_indices]
        cluster_center = cluster_centers[cluster_id]

        distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
        best_frame_idx = cluster_frame_indices[np.argmin(distances)]
        key_frames.append(frames[best_frame_idx])
        key_frame_indices.append(indices[best_frame_idx])

    sorted_key_frames = [(idx, frame) for idx, frame in sorted(zip(key_frame_indices, key_frames))]
    return sorted_key_frames, explained_variance_ratio, inertia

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
video_path = "/home/sreeja/Documents/project/sift_pca_wc/sample_video.mp4"
frames_dir = "/home/sreeja/Documents/project/sift_pca_wc/frames/"
key_frames_dir = "/home/sreeja/Documents/project/sift_pca_wc/key_frames/"
output_dir = "/home/sreeja/Documents/project/sift_pca_wc/all_frames/"
n_clusters = 30

# Extract SIFT features
features, frames, indices, num_features = extract_sift_features(video_path)

# Save the key frames
save_frames(frames, frames_dir)

# Select key frames and measure PCA and K-means metrics
key_frames, explained_variance_ratio, inertia = select_key_frames(features, frames, indices, n_clusters)

# Save the key frames
save_key_frames(key_frames, key_frames_dir)

# Save the frames along with the marked frames
all_frames(frames, key_frames, output_dir)

# Print results
print(f"Extracted {len(frames)} frames.")
print(f"Extracted {len(key_frames)} key frames.")
print(f"Number of features extracted: {num_features}")
print(f"Explained variance ratio (PCA): {explained_variance_ratio}")
print(f"Inertia (K-Means): {inertia}")

