# Water Sport Status Detection

This project is a real-time water sport status detection web application based on YOLOv8, Flask, and OpenCV. It uses a webcam feed to detect and classify people into three water-related states:

- `drowning`
- `swimming`
- `person out of water`

The detection result is displayed as a live video stream in the browser with bounding boxes and class labels.

## Features

- Real-time webcam detection using YOLOv8
- Flask-based video streaming endpoint
- OpenCV bounding box visualization
- Three-class water sport status detection
- Color-coded detection boxes:
  - `drowning`: red
  - `swimming`: green
  - `person out of water`: purple
- Displays the number of detected boxes on each frame
- Prints detection confidence and class name in the terminal

## Project Structure

```text
project/
├── camera_yolov8_flask.py
├── best.pt
├── README.md
└── templates/
    └── index.html        # Optional, if you add a webpage to display the stream
```

## Requirements

Install the required Python packages:

```bash
pip install flask ultralytics opencv-python
```

The project requires:

- Python 3.8 or higher
- A trained YOLOv8 model file named `best.pt`
- A webcam or camera device
- Flask
- Ultralytics YOLO
- OpenCV

## Model

The model is loaded from:

```python
model = YOLO("best.pt")
```

Make sure your trained YOLOv8 model file is named `best.pt` and placed in the same directory as the Python script.

The class order used in the code is:

```python
classNames = ["drowning", "swimming", "person out of water"]
```

Your trained model should use the same class order to avoid incorrect labels.

## How to Run

1. Clone or download this project.

2. Place your trained YOLOv8 model file in the project folder:

```text
best.pt
```

3. Install dependencies:

```bash
pip install flask ultralytics opencv-python
```

4. Run the Flask application:

```bash
python camera_yolov8_flask.py
```

5. Open the video stream in your browser:

```text
http://127.0.0.1:5000/video_feed
```

## Detection Classes and Colors

| Class | Meaning | Box Color |
|---|---|---|
| `drowning` | A person may be in a drowning state | Red |
| `swimming` | A person is swimming | Green |
| `person out of water` | A person is outside the water area | Purple |


## Video Stream Endpoint

The Flask route below returns the live camera stream:

```python
@app.route('/video_feed')
def video_feed():
    return Response(gen(WebcamThread()), mimetype='multipart/x-mixed-replace; boundary=frame')
```

The stream can be embedded in an HTML page like this:

```html
<img src="{{ url_for('video_feed') }}" width="640" height="480">
```

## Notes

- The default camera index is `0`:

```python
self.cap = cv2.VideoCapture(0)
```

If you use an external camera, you may need to change it to `1` or another camera index.

- The camera resolution is set to 640 x 480:

```python
self.cap.set(3, 640)
self.cap.set(4, 480)
```

- This project is intended for real-time detection demonstrations and experiments. For safety-critical drowning detection systems, additional validation, alert mechanisms, environmental testing, and fail-safe design are required.

## Troubleshooting

### The camera does not open

Try changing the camera index:

```python
self.cap = cv2.VideoCapture(1)
```

### The model file cannot be found

Check that `best.pt` is in the same directory as the Python script.

### The browser does not show the video stream

Make sure the Flask server is running and open:

```text
http://127.0.0.1:5000/video_feed
```

### Labels are incorrect

Make sure the class order in your training dataset matches:

```python
["drowning", "swimming", "person out of water"]
```

## License

This project is for educational and research purposes. Add your own license if you plan to publish or distribute it.
