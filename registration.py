import os
import cv2
import chromadb
from insightface.app import FaceAnalysis

# -----------------------------
# Load InsightFace Model
# -----------------------------
print("Loading Face Model...")

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

print("Model Loaded Successfully!")


# ChromaDB
client = chromadb.PersistentClient(path="face_db")

collection = client.get_or_create_collection(
    name="employees",
    metadata={"hnsw:space": "cosine"}
)


# Images Folder
IMAGE_FOLDER = "images"  # Change this to your images folder path

if not os.path.exists(IMAGE_FOLDER):
    print("Images folder not found!")
    exit()

images = os.listdir(IMAGE_FOLDER)

if len(images) == 0:
    print("No Images Found!")
    exit()

print(f"\nFound {len(images)} Images\n")


# Register Images
for image_name in images:

    image_path = os.path.join(IMAGE_FOLDER, image_name)

    image = cv2.imread(image_path)

    if image is None:
        print(f"Cannot Read {image_name}")
        continue

    faces = app.get(image)

    if len(faces) == 0:
        print(f"No Face Found -> {image_name}")
        continue

    if len(faces) > 1:
        print(f"Multiple Faces Found -> {image_name}")
        continue

    face = faces[0]

    embedding = face.embedding.tolist()

    person_name = os.path.splitext(image_name)[0]

    # Check if already exists
    data = collection.get(ids=[person_name])

    if len(data["ids"]) != 0:
        print(f"{person_name} Already Registered")
        continue

    collection.add(
        ids=[person_name],
        embeddings=[embedding],
        metadatas=[
            {
                "name": person_name
            }
        ]
    )

    print(f"Registered : {person_name}")

print("\nRegistration Completed Successfully!")