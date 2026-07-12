import cv2
import chromadb
import numpy as np
from insightface.app import FaceAnalysis


# Load InsightFace Model
print("Loading Face Model...")

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

print("Model Loaded Successfully!")


# Connect ChromaDB
client = chromadb.PersistentClient(path="face_db")

collection = client.get_collection("employees")


# Cosine Similarity
def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1, dtype=np.float32)
    vec2 = np.array(vec2, dtype=np.float32)

    return np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )


# Duplicate Attendance
attendance = set()


# Open Camera
cap = cv2.VideoCapture(0)

print("\nPress 'q' to Quit\n")

THRESHOLD = 0.60

while True:

    ret, frame = cap.read()

    if not ret:
        break

    faces = app.get(frame)

    for face in faces:

        box = face.bbox.astype(int)

        embedding = face.embedding.tolist()

        
        # Search nearest face
        result = collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["embeddings", "metadatas"]
        )

        text = "Unknown"

        color = (0, 0, 255)

        if len(result["ids"][0]) > 0:

            db_embedding = result["embeddings"][0][0] # type: ignore

            similarity = cosine_similarity(
                embedding,
                db_embedding
            )

            person = result["metadatas"][0][0]["name"] # type: ignore

            confidence = similarity * 100

            if similarity >= THRESHOLD:

                color = (0,255,0)

                if person in attendance:

                    text = f"{person} ({confidence:.1f}%) - Already"

                else:

                    attendance.add(person)

                    print(f"{person} Attendance Marked")

                    text = f"{person} ({confidence:.1f}%)"

            else:

                text = "Unknown"

        # Draw Rectangle

        cv2.rectangle(
            frame,
            (box[0], box[1]),
            (box[2], box[3]),
            color,
            2
        )

        cv2.putText(
            frame,
            text,
            (box[0], box[1]-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Attendance", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()

print("\nToday's Attendance")

for person in attendance:
    print(person)