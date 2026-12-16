from flask import Flask, render_template, redirect, url_for, request, jsonify,flash,session,Response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import json
import numpy as np
from tensorflow.keras.models import load_model
from predict_utils import predict_image
from test import get_youtube_videos
import requests
import pickle
import pandas as pd
import google.generativeai as genai
import os
from dotenv import load_dotenv
load_dotenv()
import joblib
from flask_cors import CORS
from datetime import timedelta
from transformers import AutoModelForCausalLM, AutoTokenizer
from disease import predict_disease, get_details,symptoms_dict,diseases_list
import smtplib, random
from flask_mail import Mail, Message





genai.configure(api_key="AIzaSyBME9GVL6Sn7tYoffeX79FaLHsSMxyfluo")   # ✅ Replace with your key
genmodel = genai.GenerativeModel('gemini-2.0-flash')




with open('data/doctor_links.json', 'r') as f:
    doctor_links = json.load(f)



# Load encoders



# Flask app setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['SECRET_KEY'] = 'Anushree20'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False


CORS(app)

app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = os.getenv('MAIL_USERNAME')  # from .env
app.config['MAIL_PASSWORD'] = os.getenv('MAIL_PASSWORD')  # from .env
app.config['MAIL_DEFAULT_SENDER'] = os.getenv('MAIL_USERNAME')

mail = Mail(app)
# Ensure uploads directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# Load model and class indices
model = load_model('models/transfer_model.h5')
class_indices = {
    'Aloevera': 0, 'Amla': 1, 'Amruta_Balli': 2, 'Arali': 3, 'Ashoka': 4,
    'Ashwagandha': 5, 'Avacado': 6, 'Bamboo': 7, 'Basale': 8, 'Betel': 9,
    'Betel_Nut': 10, 'Brahmi': 11, 'Castor': 12, 'Curry_Leaf': 13, 'Doddapatre': 14,
    'Ekka': 15, 'Ganike': 16, 'Gauva': 17, 'Geranium': 18, 'Henna': 19,
    'Hibiscus': 20, 'Honge': 21, 'Insulin': 22, 'Jasmine': 23, 'Lemon': 24,
    'Lemon_grass': 25, 'Mango': 26, 'Mint': 27, 'Nagadali': 28, 'Neem': 29,
    'Nithyapushpa': 30, 'Nooni': 31, 'Pappaya': 32, 'Pepper': 33, 'Pomegranate': 34,
    'Raktachandini': 35, 'Rose': 36, 'Sapota': 37, 'Tulasi': 38, 'Wood_sorel': 39,
}
idx_to_class = {v: k for k, v in class_indices.items()}

genai.configure(api_key="AIzaSyBK4kdKaHnEwzd2roNlrVYSr8KXwNlSvvU")   # Replace with your key
genmodel = genai.GenerativeModel('gemini-2.0-flash')


# DB and login setup
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    otp = db.Column(db.String(6), nullable=True)


with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Login
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            flash('Logged in successfully!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password', 'danger')

    return render_template('login.html')




# Register
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Check if user exists
        user = User.query.filter_by(email=email).first()
        if user:
            flash('Email already registered.', 'warning')
            return redirect(url_for('register'))

        # Create new user
        new_user = User(email=email, password=generate_password_hash(password, method='pbkdf2:sha256'))

        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')



@app.route("/")
@login_required
def home():
    return render_template('index.html')


@app.route("/about")
def about():
    return render_template('about.html')

@app.route("/methodology")
def methodology():
    return render_template('methodology.html')







@app.route('/predict-plant', methods=['GET', 'POST'])
def predict_plant():
    form_action = "/predict-plant"

    if request.method == 'POST':
        image_file = request.files.get('file')
        if not image_file or image_file.filename == '':
            flash("No image selected.", "warning")
            return redirect(url_for('predict_plant'))

        # Save uploaded image
        img_name = secure_filename(image_file.filename)
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], img_name)
        image_file.save(img_path)

        # ✅ Use your global model and class indices directly
        predicted_class, confidence = predict_image(model, img_path, class_indices)

        # Load your data (only once, if small)
        with open('data/plant_data.json', 'r', encoding='utf-8') as f:
            plant_data = json.load(f)
        with open('data/recipes.json', 'r', encoding='utf-8') as f:
            recipe_data = json.load(f)

        info = plant_data.get(predicted_class, {})
        recipes = recipe_data.get(predicted_class, [])

        # Prepare result data
        result = {
            'prediction': predicted_class,
            'confidence': round(confidence * 100, 2),
            'image_path': url_for('static', filename='uploads/' + img_name),
            'common_name': info.get("Scientific Name"),
            'family': info.get("family"),
            'uses': info.get("uses", []),
            'safety': info.get("safety"),
            'recipes': recipes
        }

        session['plant_result'] = result
        return redirect(url_for('predict_plant'))

    # Display the prediction result
    result = session.pop('plant_result', None)
    return render_template('detect-plant.html', form_action=form_action, **(result or {}))






@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('detect-disease.html', symptoms_dict=symptoms_dict)

    data = request.get_json()
    symptoms = data.get('symptoms', [])

    if not symptoms:
        return jsonify({"error": "No symptoms provided"}), 400

    # ⚙️ Always compute fresh disease prediction
    disease = predict_disease(symptoms)
    details = get_details(disease)

    # ✅ Clean details
    cleaned_details = {}
    for key, value in details.items():
        if isinstance(value, list):
            cleaned_value = [item for item in value if item not in [None, '', np.nan]]
            cleaned_details[key] = cleaned_value if cleaned_value else ['No data available']
        elif value not in [None, '', np.nan]:
            cleaned_details[key] = value

    # ✅ Doctor link
    doctor_link = doctor_links.get(disease.strip(), "https://www.practo.com/doctors")

    return jsonify({
        "disease": disease.strip(),
        "details": cleaned_details,
        "doctor_link": doctor_link
    })





# Logout
@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))

# chatbot section:

# chatbot section:
@app.route('/chatbot', methods=['POST'])
def chatbot():
    user_message = request.json.get("message")
    
    # Check if the user is asking about a specific plant
    plant_name = None
    for plant in class_indices.keys():
        if plant.lower() in user_message.lower():
            plant_name = plant
            break # Stop at the first match

    if plant_name:
        # If a plant is identified, create a specialized prompt
        prompt = f"You are an expert botanist. The user is asking about the plant '{plant_name}'. Provide detailed information about this plant, including its medicinal uses, common habitat, and care instructions.kepp sentence short.answer in 4 sentence."
    else:
        # If no specific plant is identified, provide a general prompt
        prompt = f"You are a helpful assistant specializing in plant and botanical information. The user's query is: '{user_message}'. Please respond helpfully."
    
    try:
        response = genmodel.generate_content(prompt)
        bot_reply = response.text.strip()
    except Exception as e:
        bot_reply = "Error: " + str(e)
    
    return jsonify({'reply': bot_reply})



@app.route('/chatbot-disease', methods=['POST'])
def chatbot_disease():
    user_message = request.json.get("message")

    # Detect symptoms from user input
    detected_symptoms = []
    for symptom in symptoms_dict.keys():
        if symptom.replace("_", " ").lower() in user_message.lower():
            detected_symptoms.append(symptom)

    # Build prompt ONLY for human symptoms & diseases
    if detected_symptoms:
        symptom_list = ", ".join(detected_symptoms)
        prompt = (
            f"You are a medical symptom-analysis assistant. "
            f"The user reported these symptoms: {symptom_list}. "
            f"Provide a short reply with: the likely disease, the cause, a basic remedy, "
            f"and whether medical consultation is needed. Keep it within 4 short sentences only."
        )
    else:
        prompt = (
            f"You are a medical symptom-analysis assistant. "
            f"The user's message is: '{user_message}'. "
            f"Identify possible symptoms or diseases based on the message and give a short 4-sentence response. "
            f"Stick strictly to human symptoms and diseases only."
        )

    try:
        response = genmodel.generate_content(prompt)
        bot_reply = response.text.strip()
    except Exception as e:
        bot_reply = "Error: " + str(e)

    return jsonify({'reply': bot_reply})



@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        user = User.query.filter_by(email=email).first()

        if not user:
            flash('❌ No account found with that email.', 'danger')
            return redirect(url_for('forgot_password'))

        otp = str(random.randint(100000, 999999))
        user.otp = otp
        db.session.commit()

        msg = Message(
            subject='Password Reset Code',
            recipients=[user.email]
        )
        msg.body = f"""
Hello {user.email},

We received a request to reset your password.
Your OTP code is: {otp}

If you didn’t request this, you can ignore this email.

– Flask ML App
"""
        mail.send(msg)

        flash('✅ OTP sent to your registered email! Check your inbox.', 'success')
        return redirect(url_for('reset_password'))

    return render_template('forgot_password.html')


# --------------------------
# Reset Password Route
# --------------------------
@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    if request.method == 'POST':
        otp = request.form['otp']
        new_password = request.form['password']

        user = User.query.filter_by(otp=otp).first()
        if not user:
            flash('❌ Invalid or expired OTP. Please try again.', 'danger')
            return redirect(url_for('reset_password'))

        user.password = generate_password_hash(new_password, method='pbkdf2:sha256')
        user.otp = None
        db.session.commit()

        flash('✅ Password reset successful! You can now log in.', 'success')
        return redirect(url_for('login'))

    return render_template('reset_password.html')

if __name__ == '__main__':
    with app.app_context():
        if not os.path.exists('users.db'):
            db.create_all()
    app.run(debug=True)









