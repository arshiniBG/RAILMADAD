from flask import Flask, render_template, request, jsonify
import joblib
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json
import random
import string
from datetime import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from google import genai


app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Gemini Client Setup
GEMINI_API_KEY = "AIzaSyA63rNXtj54YDAjFkjhNf8wN2IpqHaBNRw"
gemini_client = genai.Client(api_key='AIzaSyA63rNXtj54YDAjFkjhNf8wN2IpqHaBNRw')

GEMINI_MODEL = "gemini-2.5-flash"   # Change if your list shows different model

# Load models
text_model = joblib.load("railway_text_model.pkl")
image_model = tf.keras.models.load_model("railway_image_classifier.h5")

# ✅ CORRECT IMAGE CLASS ORDER (matches training)
# This order comes from flow_from_directory (alphabetical)
IMAGE_CLASSES = [
    "cleanliness",
    "electrical",
    "food",
    "seat",
    "toilet",
    "water"
]

# Email configuration
SMTP_SERVER = "smtp.gmail.com"  # Change if using different provider
SMTP_PORT = 587
SENDER_EMAIL = "example@gmail.com"  # Change this
SENDER_PASSWORD = "abcd efgh ijkl mnop"  # Change this (use App Password for Gmail)

# Email templates
EMAIL_SUBJECT = "RailCare - Your Complaint Has Been Received"
EMAIL_TEMPLATE = """
Dear {name},

Thank you for submitting your complaint to RailCare. We have received your complaint and our AI system has processed it.

**Complaint Details:**
- Reference ID: {reference_id}
- Text Analysis Result: {text_pred}
- Image Analysis Result: {image_pred}
- Final Category: {final_pred}
- Submission Time: {submission_time}

Your complaint has been categorized and forwarded to the relevant department for resolution. 
You will receive updates on the status of your complaint.

**Important Note:** {match_note}

Thank you for helping us improve railway services.

Best regards,
RailCare Team
Indian Railways Complaint Management System
1800-123-RAIL (7245)
support@railcare.com
"""

def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def generate_reference_id():
    """Generate a unique reference ID"""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    random_chars = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"RC-{timestamp}-{random_chars}"

def send_confirmation_email(recipient_email, name, reference_id, text_pred, image_pred, final_pred, predictions_match):
    """Send confirmation email to the user"""
    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = recipient_email
        msg['Subject'] = EMAIL_SUBJECT
        
        # Add note about prediction match
        if predictions_match:
            match_note = "Our AI models confirmed the issue category with high confidence."
        else:
            match_note = "Note: Our AI models detected different categories in text and image. Our team will review manually."
        
        # Format email body
        email_body = EMAIL_TEMPLATE.format(
            name=name,
            reference_id=reference_id if reference_id else "Not assigned (under review)",
            text_pred=text_pred if text_pred else "Not provided",
            image_pred=image_pred if image_pred else "Not provided",
            final_pred=final_pred,
            submission_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            match_note=match_note
        )
        
        msg.attach(MIMEText(email_body, 'plain'))
        
        # Connect to SMTP server and send email
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
        
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False

@app.route("/", methods=["GET", "POST"])
def index():
    text_pred = ""
    image_pred = ""
    final_pred = ""
    reference_id = ""
    predictions_match = False
    email_sent = False
    name = ""
    email = ""

    if request.method == "POST":
        # Get form data
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        complaint_text = request.form.get("complaint_text", "")
        image_file = request.files.get("image")

        # Validate required fields
        if not name or not email or not complaint_text:
            final_pred = "Please fill all required fields: Name, Email, and Complaint Description"
            return render_template(
                "index.html",
                text_pred=text_pred,
                image_pred=image_pred,
                final_pred=final_pred,
                reference_id=reference_id,
                predictions_match=predictions_match,
                email_sent=email_sent,
                name=name,
                email=email
            )

        # Validate email format
        if "@" not in email or "." not in email:
            final_pred = "Please enter a valid email address"
            return render_template(
                "index.html",
                text_pred=text_pred,
                image_pred=image_pred,
                final_pred=final_pred,
                reference_id=reference_id,
                predictions_match=predictions_match,
                email_sent=email_sent,
                name=name,
                email=email
            )

        # ---- TEXT MODEL ----
        if complaint_text.strip():
            text_pred = text_model.predict([complaint_text])[0]
            print(f"Text prediction: {text_pred}")  # Debug print

        # ---- IMAGE MODEL ----
        if image_file and image_file.filename != "":
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], image_file.filename)
            image_file.save(image_path)

            img = preprocess_image(image_path)
            prediction = image_model.predict(img)
            class_index = int(np.argmax(prediction))
            image_pred = IMAGE_CLASSES[class_index]
            print(f"Image prediction: {image_pred}")  # Debug print

        # ---- DEBUG: Check what we have ----
        print(f"Text: '{text_pred}', Image: '{image_pred}'")
        
        # ---- FINAL MERGE & REFERENCE ID GENERATION ----
        # Check if we have both text and image predictions
        if text_pred and image_pred:
            print(f"Comparing: '{text_pred}' == '{image_pred}'? {text_pred == image_pred}")
            if text_pred == image_pred:
                final_pred = text_pred
                predictions_match = True
                # Generate reference ID only when predictions match
                reference_id = generate_reference_id()
                print(f"Predictions match! Reference ID: {reference_id}")
            else:
                final_pred = f"Text: {text_pred}, Image: {image_pred} - Categories don't match"
                predictions_match = False
                print("Predictions don't match")
        # If we only have text prediction
        elif text_pred and not image_pred:
            final_pred = text_pred
            predictions_match = True
            reference_id = generate_reference_id()
            print(f"Only text prediction. Reference ID: {reference_id}")
        # If we only have image prediction
        elif image_pred and not text_pred:
            final_pred = image_pred
            predictions_match = True
            reference_id = generate_reference_id()
            print(f"Only image prediction. Reference ID: {reference_id}")
        # If we have neither
        else:
            final_pred = "Unable to analyze complaint. Please provide clearer description or image."
            predictions_match = False
            print("No predictions generated")

        # ---- SEND CONFIRMATION EMAIL ----
        # Send email only when we have a valid final prediction and reference ID
        if email and final_pred and reference_id and "don't match" not in final_pred:
            print(f"Attempting to send email to {email}")
            email_sent = send_confirmation_email(
                recipient_email=email,
                name=name,
                reference_id=reference_id,
                text_pred=text_pred,
                image_pred=image_pred,
                final_pred=final_pred,
                predictions_match=predictions_match
            )
            print(f"Email sent: {email_sent}")
        else:
            email_sent = False
            print(f"Not sending email. Conditions: email={bool(email)}, final_pred={final_pred}, reference_id={reference_id}")

    return render_template(
        "index.html",
        text_pred=text_pred,
        image_pred=image_pred,
        final_pred=final_pred,
        reference_id=reference_id,
        predictions_match=predictions_match,
        email_sent=email_sent,
        name=name,
        email=email
    )

@app.route("/chatbot", methods=["POST"])
def chatbot():
    try:
        user_message = request.json.get("message")

        if not user_message:
            return jsonify({"reply": "Please enter a message."})

        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=f"""
            You are RailCare AI Assistant for Indian Railways.
            Help users with railway complaints, ticket issues, refund info,
            cleanliness issues, electrical faults, food complaints,
            seat problems, toilet issues, and water issues.

            User: {user_message}
            """
        )

        return jsonify({"reply": response.text})

    except Exception as e:
        print("Chatbot error:", e)
        return jsonify({"reply": "Sorry, chatbot is temporarily unavailable."})

if __name__ == "__main__":
    app.run(debug=True)