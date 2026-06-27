import os
import uuid
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.utils.extmath import softmax
from sklearn.metrics import confusion_matrix, classification_report
from collections import Counter

app = Flask(__name__)

# Create folder for temporary batch uploads
os.makedirs("temp_uploads", exist_ok=True)

# =================================================
# LOAD MODEL & DATASET ON STARTUP
# =================================================
model = joblib.load("svm_sentiment_pipeline.pkl")
df = pd.read_csv("fingili.csv")

# Fill NaNs in columns to prevent issues
df['kalimat'] = df['kalimat'].fillna('')
df['wiI7pd'] = df['wiI7pd'].fillna('')
df['d4r55'] = df['d4r55'].fillna('Anonim')
df['RfnDt'] = df['RfnDt'].fillna('Pengunjung Gili')
df['rsqaWe'] = df['rsqaWe'].fillna('')
df['score label'] = df['score label'].fillna(1.0)
df['topic'] = df['topic'].fillna(0)

# =================================================
# STATISTICAL PRE-CALCULATIONS
# =================================================

# 1. Global KPI Metrics
total_reviews = len(df)
sentiment_counts = df['label tranformers'].value_counts().to_dict()
pos_count = sentiment_counts.get('Positive', 0)
neu_count = sentiment_counts.get('Neutral', 0)
neg_count = sentiment_counts.get('Negative', 0)

pos_pct = round((pos_count / total_reviews) * 100, 1)
neu_pct = round((neu_count / total_reviews) * 100, 1)
neg_pct = round((neg_count / total_reviews) * 100, 1)

# Average confidence of dataset transformer tags
avg_confidence = round(float(df['score label'].mean()) * 100, 1)

# 2. Extract Top Keywords per Sentiment
def get_top_keywords(df_in, sentiment, top_n=10):
    subset = df_in[df_in['label tranformers'] == sentiment]['kalimat'].dropna().astype(str)
    all_text = " ".join(subset)
    words = all_text.split()
    custom_stopwords = {
        'di', 'yang', 'dan', 'ke', 'dengan', 'ada', 'ini', 'itu', 'untuk', 'dari', 
        'ya', 'aja', 'saja', 'juga', 'saya', 'kami', 'kita', 'mereka', 'dia', 
        'adalah', 'gili', 'trawangan', 'pulau', 'pantai', 'sangat', 'banyak', 
        'bisa', 'lebih', 'karena', 'sudah', 'tapi', 'tidak', 'dengan', 'atau'
    }
    words = [w for w in words if len(w) > 2 and w not in custom_stopwords]
    counts = Counter(words)
    return [word for word, count in counts.most_common(top_n)]

pos_words = get_top_keywords(df, 'Positive')
neu_words = get_top_keywords(df, 'Neutral')
neg_words = get_top_keywords(df, 'Negative')

# 3. Sentiment Trend over Time
def categorize_time(time_str):
    if not isinstance(time_str, str):
        return "Lainnya"
    t = time_str.lower().replace("diedit ", "").strip()
    if "hari" in t or "minggu" in t or t == "baru":
        return "< 1 Bulan"
    elif "sebulan" in t:
        return "1 Bulan"
    elif "bulan" in t:
        try:
            num = int(t.split()[0])
            return f"{num} Bulan"
        except:
            return "Bulan Lainnya"
    elif "setahun" in t:
        return "1 Tahun"
    elif "tahun" in t:
        try:
            num = int(t.split()[0])
            return f"{num} Tahun"
        except:
            return "Tahun Lainnya"
    return "Lainnya"

df['time_cat'] = df['rsqaWe'].apply(categorize_time)

def get_time_weight(cat_str):
    if cat_str == "< 1 Bulan":
        return 0
    if cat_str == "1 Bulan":
        return 1
    if cat_str == "1 Tahun":
        return 12
    if "Bulan" in cat_str:
        try:
            return int(cat_str.split()[0])
        except:
            return 999
    if "Tahun" in cat_str:
        try:
            return int(cat_str.split()[0]) * 12
        except:
            return 999
    return 999

unique_cats = [c for c in df['time_cat'].unique() if c not in ["Lainnya", "Bulan Lainnya", "Tahun Lainnya"]]
unique_cats.sort(key=get_time_weight, reverse=True)

trend_labels = unique_cats
trend_pos = []
trend_neu = []
trend_neg = []

for cat in unique_cats:
    cat_df = df[df['time_cat'] == cat]
    counts = cat_df['label tranformers'].value_counts()
    trend_pos.append(int(counts.get('Positive', 0)))
    trend_neu.append(int(counts.get('Neutral', 0)))
    trend_neg.append(int(counts.get('Negative', 0)))

# 4. Reviews list for the Explorer
reviews_list = []
for _, row in df.iterrows():
    reviews_list.append({
        'username': str(row['d4r55']),
        'meta': str(row['RfnDt']),
        'time': str(row['rsqaWe']),
        'text': str(row['wiI7pd']),
        'sentiment': str(row['label tranformers']),
        'score': float(row['score label']),
        'topic': int(row['topic']),
        'clean_text': str(row['kalimat'])
    })

# 5. SVM Model Performance (Confusion Matrix & Classification Report)
y_true = df['label tranformers'].values
y_pred = model.predict(df['kalimat'].astype(str).values)

cm = confusion_matrix(y_true, y_pred, labels=['Negative', 'Neutral', 'Positive'])
cm_list = cm.tolist()
report_dict = classification_report(y_true, y_pred, output_dict=True)

# =================================================
# WEB CONTROLLER / ROUTES
# =================================================

# 1. OVERVIEW DASHBOARD
@app.route("/")
@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        total_reviews=total_reviews,
        pos_count=pos_count,
        pos_pct=pos_pct,
        neu_count=neu_count,
        neu_pct=neu_pct,
        neg_count=neg_count,
        neg_pct=neg_pct,
        avg_confidence=avg_confidence,
        trend_labels=trend_labels,
        trend_pos=trend_pos,
        trend_neu=trend_neu,
        trend_neg=trend_neg,
        pos_words=pos_words,
        neu_words=neu_words,
        neg_words=neg_words
    )

# 2. REVIEW EXPLORER
@app.route("/explorer")
def explorer():
    return render_template("explorer.html", reviews=reviews_list)

# 3. SINGLE SENTIMENT PREDICTOR
@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    confidence = None
    class_probs = None
    text_input = ""

    if request.method == "POST":
        text_input = request.form.get("text", "")
        if text_input:
            prediction = model.predict([text_input])[0]
            decision = model.decision_function([text_input])
            probs = softmax(decision)[0]
            confidence = float(np.max(probs))
            
            # Map probabilities to classes
            class_probs = {
                'Negative': float(probs[0]),
                'Neutral': float(probs[1]),
                'Positive': float(probs[2])
            }

    return render_template(
        "predict.html",
        prediction=prediction,
        confidence=confidence,
        class_probs=class_probs,
        text_input=text_input
    )

# 4. BATCH FILE PROCESSING PAGE
@app.route("/batch")
def batch():
    return render_template("batch.html")

# 5. BATCH ANALYSIS API
@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'File tidak ditemukan dalam request'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Nama file kosong'}), 400
    
    user_col = request.form.get('column', '').strip()
    
    try:
        df_upload = pd.read_csv(file)
        
        # Auto detect review text column
        col_name = None
        if user_col and user_col in df_upload.columns:
            col_name = user_col
        else:
            candidates = ['ulasan', 'text', 'review', 'kalimat', 'comment', 'content', 'message']
            for cand in candidates:
                for col in df_upload.columns:
                    if cand in col.lower():
                        col_name = col
                        break
                if col_name:
                    break
            
            if not col_name:
                obj_cols = df_upload.select_dtypes(include=['object']).columns
                if len(obj_cols) > 0:
                    col_name = obj_cols[0]
                else:
                    col_name = df_upload.columns[0]
        
        # Predict on all texts
        texts = df_upload[col_name].astype(str).tolist()
        predictions = model.predict(texts)
        decisions = model.decision_function(texts)
        probs = softmax(decisions)
        confidences = np.max(probs, axis=1)
        
        # Add output columns
        df_upload['Predicted Sentiment'] = predictions
        df_upload['Confidence Score'] = confidences
        
        # Calculate stats
        total_rows = len(df_upload)
        counts = df_upload['Predicted Sentiment'].value_counts().to_dict()
        
        # First 5 rows preview
        preview_data = []
        preview_df = df_upload.head(5)
        for _, row in preview_df.iterrows():
            preview_data.append({
                'text': str(row[col_name]),
                'sentiment': str(row['Predicted Sentiment']),
                'confidence': float(row['Confidence Score'])
            })
            
        # Save output file to temporary folder
        file_id = str(uuid.uuid4())
        temp_path = os.path.join("temp_uploads", f"{file_id}.csv")
        df_upload.to_csv(temp_path, index=False)
        
        return jsonify({
            'status': 'success',
            'total_rows': total_rows,
            'sentiment_counts': {
                'Positive': int(counts.get('Positive', 0)),
                'Neutral': int(counts.get('Neutral', 0)),
                'Negative': int(counts.get('Negative', 0))
            },
            'avg_confidence': float(confidences.mean()),
            'file_id': file_id,
            'preview': preview_data
        })
        
    except Exception as e:
        return jsonify({'error': f"Gagal memproses file: {str(e)}"}), 500

# 6. DOWNLOAD COMPLETED CSV
@app.route("/download/<file_id>")
def download_file(file_id):
    temp_path = os.path.join("temp_uploads", f"{file_id}.csv")
    if os.path.exists(temp_path):
        return send_file(temp_path, as_attachment=True, download_name="hasil_analisis_sentimen.csv")
    else:
        return "File tidak ditemukan", 404

# 7. MODEL DETAILS PAGE
@app.route("/model")
def model_details():
    return render_template("model.html", report=report_dict, cm=cm_list)

# 8. DEVELOPER API HUB PAGE
@app.route("/developer")
def developer():
    return render_template("developer.html")

# =================================================
# CLIENT API ENDPOINTS
# =================================================
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({
            'status': 'error',
            'message': 'Missing parameter: JSON request body must contain a "text" key.'
        }), 400
    
    text = data['text']
    try:
        prediction = model.predict([text])[0]
        decision = model.decision_function([text])
        probs = softmax(decision)[0]
        confidence = float(np.max(probs))
        
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'confidence': confidence,
            'class_probabilities': {
                'Negative': float(probs[0]),
                'Neutral': float(probs[1]),
                'Positive': float(probs[2])
            }
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f"Model processing error: {str(e)}"
        }), 500

if __name__ == "__main__":
    app.run(debug=True)
