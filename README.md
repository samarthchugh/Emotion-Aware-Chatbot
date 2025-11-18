# 🎭 Emotion-Aware Chatbot
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Emotion%20Model-orange)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Face%20Detection-green)](https://opencv.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20Interface-orange)](https://gradio.app/)
[![Google%20Gemini](https://img.shields.io/badge/Gemini-Generative%20AI-blue)](https://ai.google.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-Chat%20History%20DB-lightgrey)](https://www.sqlite.org/)
---

### Project Overview
This project is an interactive emotion-aware chatbot that detects user facial emotions via webcam input and adapts its conversational tone accordingly. It uses a TensorFlow/Keras deep learning model trained on the FER2013 dataset to classify seven emotion categories. Based on detected emotions, the chatbot modifies its tone dynamically through the Gemini generative AI API, providing empathetic, context-sensitive responses. All interactions are logged and visualized in a user-friendly Gradio web app.

---

### Features
- Real-time emotion detection from webcam using a CNN model trained on FER2013.
- Emotion-to-tone mapping for chatbot response adaptation:
    - **Angry**: calm, de-escalating
    - **Disgust**: neutral, calming
    - **Fear**: safe, reassuring
    - **Happy**: cheerful, positive
    - **Sad**: gentle, empathetic
    - **Surprise**: enthusiastic, interested
    - **Neutral**: neutral, helpful
- Chatbot powered by Google Gemini API, generating emotion-tuned replies.
- Interaction logging (emotion, confidence, user and bot texts) stored in SQLite.
- Analytics dashboard showing emotion frequency charts and conversation logs.
- Clean Gradio interface with separate tabs for chatting and analytics.

---
### Project Structure
```bash
Emotion-Aware-Chatbot/
│── fer2013/   # dataset
│    │── train/  # with subfolder of each emotion
│    │── test/
│── venv/
│── .env
│── .gitattributes
│── .gitignore
│── app.py
│── Emotion_Aware_Model.ipynb
│── emotion_chat_logs.db
│── EmotionAwareModel.keras
│── face_script.py
│── README.md
└── requirements.txt
```

---


### Technologies Used
1. **tensorflow**
2. **kaggle**
3. **opencv-python**
4. **altair**
5. **numpy**
6. **google-generativeai**
7. **dotenv**
8. **pandas**
9. **gradio**

---

### Model Training 
The emotion detection model is a VGG19-based CNN fine-tuned on the FER2013 dataset. Key details:
- **Image input**: **48x48** **grayscale images** converted to **RGB** and resized to **224x224**
- **Data augmentation**: random flips, rotations, zooms, brightness
- **Architecture**: Pretrained **VGG19 (frozen)**, with custom dense layers
- **Loss**: Sparse categorical crossentropy, **Optimizer**: Adam
- **Early stopping** and best model checkpointing used
- Achieved accuracy evaluated on test set

*Model Architecture: *
```bash
# Build VGG16 model
base_model = keras.applications.VGG19(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3),
)
base_model.trainable=False # un-freeze VGG16 layers for now
inputs = keras.Input(shape=(48, 48, 3))

# Preprocess for vgg16
# x = x = layers.Lambda(lambda x: tf.image.grayscale_to_rgb(x))(inputs)
x = layers.Resizing(224, 224)(inputs)
x = keras.applications.vgg16.preprocess_input(x)

# Feature extraction
x = base_model(x, training=False)

# custom classifier
# Dense block with BatchNorm
x = layers.Flatten()(x)
x = layers.Dense(256)(x)                  # No activation here
x = layers.BatchNormalization()(x)        # BatchNorm after Dense
x = layers.ReLU()(x)                      # Activation after BN
x = layers.Dropout(0.4)(x)                # Dropout last
outputs = layers.Dense(7, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=['accuracy']
)
es= EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)
checkpoint = ModelCheckpoint(
    'EmotionAwareModel.keras',
    save_best_only=True,
    monitor='val_loss',
    verbose=1
)
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=25,
    callbacks=[es,checkpoint]
)
```

---

### Installation
1. Clone the repository:
```text
git clone https://github.com/samarthchugh/Emotion-Aware-Chatbot.git
cd Emotion-Aware-Chatbot
```

2. Create Virtual Environment `venv`(*recommended*):
```bash
conda create -p venv python==3.x -y
conda activate venv/
```

3. Install Dependencies:
```bash
pip install -r requirements.txt
```
4. Create `.env`:
```bash
GEMINI_API_KEY=YOUR-API-KEY
```

5. RUN the app:
```gradio
gradio app.py
```

The Gradio interface will open in your browser with two tabs:
1. Chat & Emotion: Start webcam emotion detection, chat with the bot, and see live feedback.
2. Logs & Analytics: View past emotion logs, frequency charts, and download or clear logs.

---

### How It Works
- The app captures frames from webcam for 4 seconds.
- Uses OpenCV Haar cascades to detect faces, preprocesses each face, and predicts emotion with the CNN model.
- Smooths predictions over a buffer to stabilize detection.
- Maps detected emotion to a tone instruction string.
- Constructs a prompt for Gemini API by combining tone and user input.
- Gemini generates a response tailored to the detected emotion.
- All chat interactions with emotion and confidence scores are logged in SQLite.
- Logs are displayed and visualized with Plotly graphs in the analytics tab.

---

## Author
#### Samarth Chugh
- <img src="https://img.icons8.com/color/20/000000/gmail-new.png"/> [Gmail](mailto:samarthchugh049@gmail.com)  
- <img src="https://img.icons8.com/color/20/000000/linkedin.png"/> [LinkedIn](https://www.linkedin.com/in/-samarthchugh/)  
- <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="20"/> [HuggingFace](https://huggingface.co/PredatorAlpha)  
- <img src="https://img.icons8.com/ios-glyphs/20/ffffff/github.png" style="background:black; border-radius:3px;"/> [GitHub](https://github.com/samarthchugh)  
