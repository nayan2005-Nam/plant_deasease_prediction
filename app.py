
import os
import io
import datetime
import shutil
import uuid
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import tensorflow as tf
from solutions import solutions

app = Flask(__name__)

# Config
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'dataset/uploads'
app.config['TRAIN_DIR'] = 'dataset/dataset/train'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Extensions
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    scans = db.relationship('Scan', backref='user', lazy=True)

class Scan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_path = db.Column(db.String(500), nullable=True) 
    prediction = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    date = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    feedback_given = db.Column(db.Boolean, default=False)
    corrected_label = db.Column(db.String(100), nullable=True)
    user_comments = db.Column(db.String(500), nullable=True)

# User Loader
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ML Model Setup
MODEL_PATH = 'model/model_unquant.tflite'
LABELS_PATH = 'model/labels.txt'

try:
    with open(LABELS_PATH, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
except FileNotFoundError:
    labels = []
    print("Warning: Labels file not found.")

try:
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    interpreter = None

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    # MobileNetV2 expects [-1, 1] range
    img_array = (img_array / 127.5) - 1.0  
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    return img_array

# Routes
@app.route('/')
@login_required
def home():
    return render_template('index.html', labels=labels)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'error')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Username already exists.', 'warning')
        else:
            new_user = User(username=username, password=generate_password_hash(password))
            db.session.add(new_user)
            db.session.commit()
            login_user(new_user)
            flash('Account created successfully!', 'success')
            return redirect(url_for('home'))
    return render_template('signup.html')

@app.route('/history')
@login_required
def history():
    # Get user's scans, ordered by newest first
    user_scans = Scan.query.filter_by(user_id=current_user.id).order_by(Scan.date.desc()).all()
    return render_template('history.html', scans=user_scans, labels=labels)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if interpreter is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # Save temp file
        filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Read back for inference
        with open(filepath, 'rb') as f:
            img_bytes = f.read()
        
        input_data = preprocess_image(img_bytes)

        # Inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])

        # Post-process
        prediction_idx = np.argmax(output_data[0])
        confidence = float(output_data[0][prediction_idx])
        
        predicted_label = labels[prediction_idx] if labels else str(prediction_idx)

        # Save to DB only if authenticated
        scan_id = None
        if current_user.is_authenticated:
            new_scan = Scan(
                image_path=filename, # Store filename only
                prediction=predicted_label, 
                confidence=confidence, 
                user_id=current_user.id
            )
            db.session.add(new_scan)
            db.session.commit()
            scan_id = new_scan.id

        # Get Solution
        solution_info = solutions.get(predicted_label, {
            "cause": "Unknown", "solution": "No specific solution found.", "prevention": "General care."
        })

        # Create a sorted list of all predictions
        sorted_predictions = []
        if labels:
            for i in range(len(labels)):
                if i < len(output_data[0]):
                    sorted_predictions.append({
                        'label': labels[i],
                        'confidence': float(output_data[0][i])
                    })
            # Sort by confidence descending
            sorted_predictions.sort(key=lambda x: x['confidence'], reverse=True)

        return jsonify({
            'scan_id': scan_id,
            'prediction': predicted_label,
            'confidence': confidence,
            'sorted_predictions': sorted_predictions,
            'solution': solution_info
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/feedback', methods=['POST'])
@login_required
def feedback():
    data = request.json
    scan_id = data.get('scan_id')
    correct_label = data.get('correct_label')
    comments = data.get('comments')
    
    scan = Scan.query.get(scan_id)
    if not scan:
        return jsonify({'error': 'Scan not found'}), 404

    # Update DB
    scan.feedback_given = True
    scan.corrected_label = correct_label
    scan.user_comments = comments
    db.session.commit()

    # Move image to training dataset
    try:
        source_path = os.path.join(app.config['UPLOAD_FOLDER'], scan.image_path)
        dest_dir = os.path.join(app.config['TRAIN_DIR'], correct_label)
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, scan.image_path)
        
        # Copy instead of move so we keep the original record valid
        shutil.copy(source_path, dest_path)
        
        return jsonify({'message': 'Feedback received and image added to training set.'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, host='0.0.0.0', port=5001)
