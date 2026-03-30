import os
import sys

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Flask
from flask import Flask, request, render_template, Response, jsonify
#from werkzeug.utils import secure_filename
from gevent.pywsgi import WSGIServer

# TensorFlow and tf.keras
#import tensorflow as tf
#from tensorflow import keras
from keras.applications.imagenet_utils import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, SeparableConv2D, BatchNormalization, Activation, Flatten, Dense, Dropout
from keras.preprocessing import image

# Some utilites
import numpy as np
from util import base64_to_pil


# Declare a flask app
app = Flask(__name__)


#print('Model loaded. Check http://127.0.0.1:5000/')



MODEL_PATH = 'models/oldModel.h5'

# Define the model architecture
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3), name='conv2d_57'))
model.add(MaxPooling2D((2, 2), name='max_pooling2d_57'))
model.add(Conv2D(32, (3, 3), activation='relu', name='conv2d_58'))
model.add(MaxPooling2D((2, 2), name='max_pooling2d_58'))
model.add(Flatten(name='flatten_29'))
model.add(Dense(128, activation='relu', name='dense_60'))
model.add(Dense(1, activation='sigmoid', name='dense_61'))

# Load the weights
model.load_weights(MODEL_PATH)
print('Model loaded. Start serving...')


def model_predict(img, model):
    
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x, mode='tf')
    
    preds = model.predict(x)
    
    return preds


@app.route('/', methods=['GET'])
def index():
    # Main page
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        
        # Get the image from post request
        img = base64_to_pil(request.json)
       
                
        img.save(os.path.join("uploads", "image.jpg"))
        
        img_path = os.path.join(os.path.dirname(__file__), 'uploads', 'image.jpg')
        
        os.path.isfile(img_path)
        
        img = image.load_img(img_path, target_size=(64,64))

        preds = model_predict(img, model)
        
        
        result = preds[0,0]
        
        print(result)
        
        if result >0.5:
            return jsonify(result="PNEMONIA")
        else:
            return jsonify(result="NORMAL")

    return None


if __name__ == '__main__':
    app.run(port=5002, threaded=False)

    # Serve the app with gevent
    http_server = WSGIServer(('0.0.0.0', 5000), app)
    http_server.serve_forever()
