import os
import json
import uuid
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from groq import Groq
import spacy
from geopy.geocoders import Nominatim
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import nltk
nltk.download('stopwords')
import urllib.parse
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'PlantD!@#*&&'  # Required for sessions

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Data files
USERS_FILE = 'data/users.json'
HISTORY_FILE = 'data/history.json'
os.makedirs('data', exist_ok=True)

# Load CNN model
MODEL_PATH = "E:/PlantDiseaseCNN/model/Plant_Disease_Model_file.h5"
model = load_model(MODEL_PATH)

# Disease classes (must match model output order)
CLASSES = [
    "Rice Bacterial Blight",
    "Rice Blast",
    "Rice Brown Spot",
    "Rice Tungro",
    "Wheat Aphid Infestation",
    "Wheat Common Root Rot",
    "Wheat Fusarium Head Blight",
    "Wheat Mite Infestation"
]

# Mapping for NLP (lowercase keywords to disease keys)
DISEASE_KEYWORDS = {
    "rice bacterial blight": "Rice_Bacterialblight",
    "rice blast": "Rice_Blast",
    "rice brown spot": "Rice_Brownspot",
    "rice tungro": "Rice_Tungro",
    "wheat aphid": "Wheat_Aphid",
    "wheat root rot": "Wheat_Common_Root_Rot",
    "wheat fusarium": "Wheat_Fusarium_Head_Blight",
    "wheat mite": "Wheat_Mite"
}

# Agro shops mapping
SHOPS = {

"Rice_Bacterialblight": [
{
"name":"Vinayaga Agri Care",
"address":"162, Mettupalayam Road, R.S. Puram, Coimbatore, Tamil Nadu 641002",
"city":"Coimbatore"
},
{
"name":"Sivasakthi Agro Service",
"address":"45, Trichy Road, Singanallur, Coimbatore, Tamil Nadu 641005",
"city":"Coimbatore"
},
{
"name":"Sree Sakthy Agro Chemicals",
"address":"78, Avinashi Road, Peelamedu, Coimbatore, Tamil Nadu 641004",
"city":"Coimbatore"
}
],

"Rice_Blast": [
{
"name":"International Fertilizer Agency",
"address":"12, Big Bazaar Street, Town Hall, Coimbatore, Tamil Nadu 641001",
"city":"Coimbatore"
},
{
"name":"Sri Ganesh Agro Inputs",
"address":"Nehru Street, Ram Nagar, Coimbatore, Tamil Nadu 641009",
"city":"Coimbatore"
}
],

"Rice_Brownspot": [
{
"name":"MGM Agro Traders",
"address":"Opposite NSP Hospital, Town Hall, Coimbatore, Tamil Nadu 641001",
"city":"Coimbatore"
},
{
"name":"Mega Agro Mart",
"address":"4th Street Extension, Gandhipuram, Coimbatore, Tamil Nadu 641012",
"city":"Coimbatore"
}
],

"Rice_Tungro": [
{
"name":"Balaji Agro Service",
"address":"NSR Road Corner, Saibaba Colony, Coimbatore, Tamil Nadu 641011",
"city":"Coimbatore"
}
],

"Wheat_Aphid": [
{
"name":"Jesinth Agro Service",
"address":"Sowripalayam Road, Puliyakulam, Coimbatore, Tamil Nadu 641045",
"city":"Coimbatore"
},
{
"name":"JSS Biosuccess Pvt Ltd",
"address":"Kalapatty Main Road, Near IndusInd Bank, Coimbatore Aerodrome, Coimbatore, Tamil Nadu 641014",
"city":"Coimbatore"
}
],

"Wheat_Common_Root_Rot": [
{
"name":"Mega Agro Mart",
"address":"4th Street Extension, Gandhipuram, Coimbatore, Tamil Nadu 641012",
"city":"Coimbatore"
}
],

"Wheat_Fusarium_Head_Blight": [
{
"name":"Vinayaga Agri Care",
"address":"162, Mettupalayam Road, R.S. Puram, Coimbatore, Tamil Nadu 641002",
"city":"Coimbatore"
}
],

"Wheat_Mite": [
{
"name":"Sivasakthi Agro Service",
"address":"45, Trichy Road, Singanallur, Coimbatore, Tamil Nadu 641005",
"city":"Coimbatore"
}
]

}

# Initialize Groq client
GROQ_API_KEY = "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"
client = Groq(api_key=GROQ_API_KEY)

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Helper: allowed file
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Helper: detect disease from text using NLP
def detect_disease_from_text(text):
    text = text.lower()
    for keyword, disease_key in DISEASE_KEYWORDS.items():
        if keyword in text:
            return disease_key
    return None

# Helper: generate treatment using Groq
def generate_treatment(disease_name):
    prompt = f"""
    You are an agriculture expert.
    Provide information for the disease: {disease_name}
    Return in this format:

    English:
    Home Remedy:
    Chemical Treatment:
    Nearby Shop Recommendation (Tamil Nadu India):

    Tamil:
    வீட்டு வைத்தியம்:
    ரசாயன சிகிச்சை:
    அருகிலுள்ள வேளாண்மை கடை:
    """
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating treatment: {str(e)}"

# Helper: get location coordinates from city
def get_location(city):
    geolocator = Nominatim(user_agent="crop_ai")
    try:
        location = geolocator.geocode(city)
        if location:
            return location.latitude, location.longitude
    except:
        pass
    return None, None

# Helper: load users from JSON
def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

# Helper: save users to JSON
def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

# Helper: load history for a user
def load_history(user_id):
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            all_history = json.load(f)
            return all_history.get(str(user_id), [])
    return []

# Helper: save history for a user
def save_history(user_id, history_list):
    all_history = {}
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            all_history = json.load(f)
    all_history[str(user_id)] = history_list
    with open(HISTORY_FILE, 'w') as f:
        json.dump(all_history, f, indent=2)

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ---------- Routes ----------
@app.route('/')
def index():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        users = load_users()
        if email in users:
            return render_template('register.html', error='Email already registered')
        user_id = str(uuid.uuid4())
        users[email] = {
            'id': user_id,
            'name': name,
            'password': generate_password_hash(password)
        }
        save_users(users)
        session['user_id'] = user_id
        session['user_name'] = name
        return redirect(url_for('dashboard'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        users = load_users()
        user = users.get(email)
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            return redirect(url_for('dashboard'))
        return render_template('login.html', error='Invalid email or password')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session['user_id']
    history = load_history(user_id)
    # Compute stats
    total = len(history)
    accurate = sum(1 for h in history if h.get('confidence', 0) > 90)  # example threshold
    shops_visited = len(set(h.get('shop_name') for h in history if h.get('shop_name')))
    return render_template('dashboard.html', total=total, accurate=accurate, shops_visited=shops_visited, recent=history[-5:])

import random
from datetime import datetime

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict_page():

    if request.method == 'POST':

        # Check file
        if 'file' not in request.files:
            return redirect(request.url)

        file = request.files['file']

        if file.filename == '' or not allowed_file(file.filename):
            return redirect(request.url)

        # Save image
        filename = str(uuid.uuid4()) + "_" + file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocess image
        img = image.load_img(filepath, target_size=(224,224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Model prediction
        pred = model.predict(img_array)
        predicted_class_idx = np.argmax(pred)
        predicted_class = CLASSES[predicted_class_idx]
        confidence = float(np.max(pred)) * 100

        # -------- Disease Key Mapping --------
        if "Rice" in predicted_class:

            if "Blight" in predicted_class:
                disease_key = "Rice_Bacterialblight"
            elif "Blast" in predicted_class:
                disease_key = "Rice_Blast"
            elif "Brown" in predicted_class:
                disease_key = "Rice_Brownspot"
            elif "Tungro" in predicted_class:
                disease_key = "Rice_Tungro"
            else:
                disease_key = None

        elif "Wheat" in predicted_class:

            if "Aphid" in predicted_class:
                disease_key = "Wheat_Aphid"
            elif "Root Rot" in predicted_class:
                disease_key = "Wheat_Common_Root_Rot"
            elif "Fusarium" in predicted_class:
                disease_key = "Wheat_Fusarium_Head_Blight"
            elif "Mite" in predicted_class:
                disease_key = "Wheat_Mite"
            else:
                disease_key = None

        else:
            disease_key = None

        # -------- Shop Recommendation --------
        shop_name = "Not Available"
        shop_city = ""
        shop_address = ""
        lat, lon = None, None
        maps_link = None

        if disease_key and disease_key in SHOPS:

            shop_list = SHOPS[disease_key]

            if shop_list:
                shop_info = random.choice(shop_list)

                shop_name = shop_info["name"]
                shop_city = shop_info["city"]
                shop_address = shop_info["address"]

                lat, lon = get_location(shop_city)

                # Generate Google Maps link using shop name, city, address
                query = f"{shop_name} {shop_city} {shop_address}".strip()
                maps_link = f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote_plus(query)}"

        # -------- Generate Treatment --------
        treatment_text = generate_treatment(predicted_class)

        # -------- Save History --------
        user_id = session['user_id']
        history = load_history(user_id)

        record = {
            'id': str(uuid.uuid4()),
            'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'image': filepath,
            'disease': predicted_class,
            'confidence': round(confidence,2),
            'shop_name': shop_name,
            'shop_city': shop_city,
            'shop_address': shop_address,
            'latitude': lat,
            'longitude': lon
        }

        history.append(record)
        save_history(user_id, history)

        # -------- Send to Result Page --------
        return render_template(
            'result.html',
            img_path=filepath,
            prediction=predicted_class,
            confidence=round(confidence,2),
            treatment=treatment_text,
            shop_name=shop_name,
            shop_city=shop_city,
            shop_address=shop_address,
            latitude=lat,
            longitude=lon,
            maps_link=maps_link   # new variable for map link
        )

    return render_template('predict.html')
# For backward compatibility with your existing /predict endpoint (if any)
@app.route('/predict_old', methods=['POST'])
def predict_old():
    # This is the original simple prediction without login
    if "file" not in request.files:
        return "No file uploaded"
    file = request.files["file"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)
    img = image.load_img(filepath, target_size=(224,224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    predicted_class = CLASSES[np.argmax(prediction)]
    confidence = np.max(prediction)
    return render_template(
        "result_simple.html",
        prediction=predicted_class,
        confidence=round(confidence*100,2),
        img_path=filepath
    )

@app.route('/history')
@login_required
def history():
    user_id = session['user_id']
    history_list = load_history(user_id)
    # Reverse to show newest first
    history_list.reverse()
    return render_template('history.html', history=history_list)

@app.route('/analysis')
@login_required
def analysis():
    user_id = session['user_id']
    history = load_history(user_id)
    
    if not history:
        return render_template('analysis.html', 
                               disease_labels=None, 
                               disease_counts=None, 
                               confidence_avg=0, 
                               monthly_labels=None, 
                               monthly_counts=None)
    
    # 1. Disease distribution
    disease_counts = {}
    for record in history:
        disease = record['disease']
        disease_counts[disease] = disease_counts.get(disease, 0) + 1
    disease_labels = list(disease_counts.keys())
    disease_counts = list(disease_counts.values())
    
    # 2. Average confidence
    total_confidence = sum(record['confidence'] for record in history)
    confidence_avg = total_confidence / len(history)
    
    # 3. Monthly predictions (last 6 months)
    from datetime import datetime, timedelta
    months = []
    counts = []
    now = datetime.now()
    for i in range(5, -1, -1):
        month = now - timedelta(days=30*i)
        month_str = month.strftime('%b %Y')
        months.append(month_str)
        # Count records that fall in this month
        count = 0
        for record in history:
            record_date = datetime.strptime(record['date'], '%Y-%m-%d %H:%M:%S')
            if record_date.strftime('%b %Y') == month_str:
                count += 1
        counts.append(count)
    
    return render_template('analysis.html',
                           disease_labels=disease_labels,
                           disease_counts=disease_counts,
                           confidence_avg=round(confidence_avg, 1),
                           monthly_labels=months,
                           monthly_counts=counts)

@app.route('/result/<record_id>')
@login_required
def view_result(record_id):
    user_id = session['user_id']
    history_list = load_history(user_id)
    record = next((r for r in history_list if r['id'] == record_id), None)
    if not record:
        return "Record not found", 404
    # For simplicity, re-render result with stored data
    # You may need to regenerate treatment if not stored; here we assume it's stored
    # But we didn't store treatment text in history, so maybe regenerate or store.
    # For now, we'll just show basic info.
    return render_template(
        'result_view.html',
        img_path=record['image'],
        prediction=record['disease'],
        confidence=record['confidence'],
        shop=record
    )

if __name__ == '__main__':
    from datetime import datetime  # imported here for simplicity
    app.run(debug=True)