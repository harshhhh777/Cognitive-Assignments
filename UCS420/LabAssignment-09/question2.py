"""Emotion-aware Cognitive Assistant using Facial Expression Detection.

Perceive (camera frame) -> Detect face (OpenCV Haar cascade) -> Recognise emotion (CNN trained on
FER-2013: 48x48 grayscale faces, 7 emotions) -> Reason (confidence + recent mood history)
-> Respond (empathetic message and a suggested action).

Dataset: FER-2013 from Kaggle (msambare/fer2013), folder layout fer2013/train/<emotion>/*.jpg and
fer2013/test/<emotion>/*.jpg. If the folder is missing the script tries kagglehub to download it.

Usage:
    python question2.py --train                 # train + evaluate, saves emotion_cnn.keras
    python question2.py face1.jpg face2.jpg     # run the assistant on photos
    In Colab: run with --train once, then call webcam_session() in a cell to use the webcam.
"""
import argparse
import os
from collections import Counter, deque

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]  # FER-2013 folder order
IMG_SIZE = 48
MODEL_PATH = "emotion_cnn.keras"
CONF_THRESHOLD = 0.45

tf.random.set_seed(35)
np.random.seed(35)


# ---------------------------------------------------------------- data
def get_data_dir(data_dir="fer2013"):
    if os.path.isdir(os.path.join(data_dir, "train")):
        return data_dir
    import kagglehub  # pip install kagglehub (needs Kaggle access in Colab)
    return kagglehub.dataset_download("msambare/fer2013")


def load_datasets(data_dir, batch=64):
    common = dict(color_mode="grayscale", image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch,
                  class_names=EMOTIONS, label_mode="int", seed=35)
    train = tf.keras.utils.image_dataset_from_directory(os.path.join(data_dir, "train"),
                                                        validation_split=0.1, subset="training", **common)
    val = tf.keras.utils.image_dataset_from_directory(os.path.join(data_dir, "train"),
                                                      validation_split=0.1, subset="validation", **common)
    test = tf.keras.utils.image_dataset_from_directory(os.path.join(data_dir, "test"), shuffle=False, **common)
    return [d.prefetch(tf.data.AUTOTUNE) for d in (train, val, test)]


# ---------------------------------------------------------------- model
def build_model():
    augment = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
                                   layers.RandomZoom(0.1)])

    def block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    inp = layers.Input((IMG_SIZE, IMG_SIZE, 1))
    x = layers.Rescaling(1 / 255)(augment(inp))
    for f in (32, 64, 128):
        x = block(x, f)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(len(EMOTIONS), activation="softmax")(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train(data_dir, epochs=30):
    from sklearn.metrics import classification_report, confusion_matrix

    train_ds, val_ds, test_ds = load_datasets(data_dir)
    model = build_model()
    model.summary()
    callbacks = [tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)]
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest accuracy: {acc:.3f}")
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
    print(classification_report(y_true, y_pred, labels=range(len(EMOTIONS)),
                                target_names=EMOTIONS, zero_division=0))
    print("Confusion matrix (rows = true):")
    print(confusion_matrix(y_true, y_pred, labels=range(len(EMOTIONS))))
    model.save(MODEL_PATH)
    print("Saved model to", MODEL_PATH)
    return model


# ---------------------------------------------------------------- perception
def load_face_detector(name="haarcascade_frontalface_default.xml"):
    detector = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
    if detector.empty():  # some OpenCV builds ship without the cascade files
        import urllib.request
        if not os.path.exists(name):
            urllib.request.urlretrieve(
                f"https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/{name}", name)
        detector = cv2.CascadeClassifier(name)
    return detector


FACE_DETECTOR = load_face_detector()


def detect_faces(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return gray, faces


def predict_emotions(model, bgr):
    """Returns a list of (box, emotion, confidence, all_probs) for every face in the frame."""
    gray, faces = detect_faces(bgr)
    results = []
    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y + h, x:x + w], (IMG_SIZE, IMG_SIZE))
        probs = model.predict(face[None, :, :, None].astype("float32"), verbose=0)[0]
        k = int(probs.argmax())
        results.append(((x, y, w, h), EMOTIONS[k], float(probs[k]), probs))
    return results


# ---------------------------------------------------------------- reasoning + response
RESPONSES = {
    "happy":    ("You look happy! Great time to tackle something challenging.", "Suggest: continue current task"),
    "sad":      ("You seem a bit down. Want to take a short break or talk about it?", "Suggest: 5-min break, calming music"),
    "angry":    ("You look frustrated. Let's slow down - try a few deep breaths.", "Suggest: breathing exercise, pause task"),
    "fear":     ("You seem worried. Take it one step at a time, I can help break the task down.", "Suggest: split task into steps"),
    "surprise": ("Something surprised you! Is everything okay?", "Suggest: check in with the user"),
    "disgust":  ("Looks like something is bothering you. Shall we switch to something else?", "Suggest: change activity"),
    "neutral":  ("You look calm and focused. I'll stay quiet so you can work.", "Suggest: no interruption"),
}


class EmotionAwareAssistant:
    """Keeps a short memory of recent moods so one odd frame does not change its behaviour."""

    def __init__(self, model, window=5):
        self.model = model
        self.history = deque(maxlen=window)

    def respond(self, bgr):
        results = predict_emotions(self.model, bgr)
        if not results:
            return None, "I can't see your face. Please face the camera with good lighting."
        box, emotion, conf, _ = max(results, key=lambda r: r[0][2] * r[0][3])  # largest face = user
        if conf < CONF_THRESHOLD:
            return (box, emotion, conf), f"I'm not sure how you feel (best guess: {emotion}, {conf:.0%}). How are you doing?"
        self.history.append(emotion)
        message, action = RESPONSES[emotion]
        # rule: a negative mood that persists across most recent frames triggers stronger support
        negative = sum(e in ("sad", "angry", "fear") for e in self.history)
        if len(self.history) == self.history.maxlen and negative >= 3:
            message += " You've seemed stressed for a while - consider stepping away or talking to someone you trust."
            action = "Escalate: recommend a longer break"
        mood = Counter(self.history).most_common(1)[0][0]
        return (box, emotion, conf), f"[{emotion} {conf:.0%} | recent mood: {mood}] {message} ({action})"


def annotate(bgr, detection):
    if detection:
        (x, y, w, h), emotion, conf = detection
        cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(bgr, f"{emotion} {conf:.0%}", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
    return bgr


# ---------------------------------------------------------------- Colab webcam
def capture_colab_photo(filename="webcam.jpg", quality=0.8):
    from base64 import b64decode
    from IPython.display import Javascript, display
    from google.colab.output import eval_js

    display(Javascript("""
      async function takePhoto(quality) {
        const div = document.createElement('div');
        const button = document.createElement('button');
        button.textContent = 'Capture';
        div.appendChild(button);
        const video = document.createElement('video');
        video.style.display = 'block';
        const stream = await navigator.mediaDevices.getUserMedia({video: true});
        document.body.appendChild(div);
        div.appendChild(video);
        video.srcObject = stream;
        await video.play();
        google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
        await new Promise((resolve) => button.onclick = resolve);
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext('2d').drawImage(video, 0, 0);
        stream.getVideoTracks()[0].stop();
        div.remove();
        return canvas.toDataURL('image/jpeg', quality);
      }"""))
    data = eval_js(f"takePhoto({quality})")
    with open(filename, "wb") as f:
        f.write(b64decode(data.split(",")[1]))
    return filename


def webcam_session(rounds=3):
    from google.colab.patches import cv2_imshow

    bot = EmotionAwareAssistant(tf.keras.models.load_model(MODEL_PATH))
    for i in range(rounds):
        print(f"\nCapture {i + 1}/{rounds}")
        frame = cv2.imread(capture_colab_photo())
        detection, reply = bot.respond(frame)
        cv2_imshow(annotate(frame, detection))
        print("Assistant:", reply)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", default="fer2013")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("images", nargs="*")
    args = ap.parse_args()

    if args.train:
        train(get_data_dir(args.data), args.epochs)
    if args.images:
        bot = EmotionAwareAssistant(tf.keras.models.load_model(MODEL_PATH))
        for path in args.images:
            frame = cv2.imread(path)
            detection, reply = bot.respond(frame)
            cv2.imwrite("annotated_" + os.path.basename(path), annotate(frame, detection))
            print(f"{path}: {reply}")
