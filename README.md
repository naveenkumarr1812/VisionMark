# VisionMark

VisionMark is a computer vision face-recognition attendance system built with InsightFace, OpenCV, and ChromaDB. It lets you register employee faces from a local image folder, then run live webcam attendance marking by matching detected face embeddings against the stored face database.

## What it does

- Registers one face per image from the `images/` folder.
- Stores face embeddings in a persistent local ChromaDB database under `face_db/`.
- Opens your webcam and detects faces in real time.
- Compares each detected face against the registered database.
- Marks attendance once per person per session and avoids duplicate marking.
- Displays the detected name and confidence on screen while the camera is running.

## Project Structure

- `registration.py` - scans images in `images/` and saves face embeddings into ChromaDB.
- `mark_attendence.py` - starts the webcam attendance workflow and shows live recognition results.
- `images/` - place registration images here.
- `face_db/` - persistent vector database used for face matching.
- `requirements.txt` - Python dependencies.

## Requirements

- Python 3.10 or newer is recommended.
- A webcam.
- A CUDA-capable GPU is recommended for the current code because the InsightFace model is initialized with `ctx_id=0`.

If you only have a CPU, update the model initialization in both Python files to use CPU mode before running the scripts.

## Setup

1. Create and activate a virtual environment.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the dependencies.

   ```powershell
   pip install -r requirements.txt
   ```

3. Add your registration images to the `images/` folder.

   Use one image per person, and name each file with the person’s name.

   Example:

   - `images/Alice.jpg`
   - `images/Bob.png`

   The filename becomes the registered name.

## Registration

Run the registration script first to build the face database.

```powershell
python registration.py
```

What happens during registration:

- The script loads the InsightFace model.
- It reads every image in `images/`.
- It skips images with no face or multiple faces.
- It stores each valid face embedding in ChromaDB.

## Attendance Marking

After registration is complete, start the live attendance app.

```powershell
python mark_attendence.py
```

How it works:

- The webcam opens and starts detecting faces.
- Each detected face is converted into an embedding.
- The embedding is compared with the stored employee embeddings.
- If the similarity is high enough, the person is marked present.
- A person is only marked once per session.

Press `q` to quit the attendance window.

## Notes

- The similarity threshold is currently set to `0.60` in `mark_attendence.py`.
- The database is persistent, so registered faces remain available between runs.
- If you add or replace images, run `registration.py` again to refresh the database.
- Make sure the face in each image is clear, front-facing, and visible.

## Troubleshooting

- If the camera does not open, check that no other application is using it.
- If a face is not detected, try a clearer image with better lighting.
- If you see GPU or CUDA errors, switch the InsightFace context to CPU mode or install the proper GPU runtime.
- If registration reports duplicate names, rename the image file before running it again.

## Dependencies

The main Python packages used by this project are:

- `opencv-python`
- `insightface`
- `chromadb`
- `onnxruntime`
- `numpy`
