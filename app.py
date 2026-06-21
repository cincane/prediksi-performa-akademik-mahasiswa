# from flask import Flask, request, jsonify, render_template
# import joblib
# import numpy as np
# import os

# app = Flask(__name__)

# # ── Load model, label encoder, dan median values ──
# model         = joblib.load('models/lightgbm_model1.pkl')
# le            = joblib.load('models/label_encoder.pkl')
# median_values = joblib.load('models/median_values.pkl')
# ordinal_encoder = joblib.load('models/ordinal_encoder.pkl')

# # ── Semua 36 fitur (urutan HARUS sama dengan saat training) ──
# ALL_FEATURES = [
#     'Marital status', 'Application mode', 'Application order', 'Course',
#     'Daytime/evening attendance', 'Previous qualification',
#     'Previous qualification (grade)', 'Nacionality',
#     "Mother's qualification", "Father's qualification",
#     "Mother's occupation", "Father's occupation",
#     'Admission grade', 'Displaced', 'Educational special needs',
#     'Debtor', 'Tuition fees up to date', 'Gender', 'Scholarship holder',
#     'Age at enrollment', 'International',
#     'Curricular units 1st sem (credited)', 'Curricular units 1st sem (enrolled)',
#     'Curricular units 1st sem (evaluations)', 'Curricular units 1st sem (approved)',
#     'Curricular units 1st sem (grade)', 'Curricular units 1st sem (without evaluations)',
#     'Curricular units 2nd sem (credited)', 'Curricular units 2nd sem (enrolled)',
#     'Curricular units 2nd sem (evaluations)', 'Curricular units 2nd sem (approved)',
#     'Curricular units 2nd sem (grade)', 'Curricular units 2nd sem (without evaluations)',
#     'Unemployment rate', 'Inflation rate', 'GDP'
# ]

# # ── 18 Fitur Terbaik (Top 18 Feature Importance LightGBM) ──
# # Fitur yang ditampilkan di form — user wajib mengisi semua 18 fitur ini
# # Sisa 18 fitur lainnya diisi otomatis dengan median dari data training
# TOP18_FEATURES = [
#     'Admission grade',                          # Rank 1
#     'Previous qualification (grade)',           # Rank 2
#     'Curricular units 2nd sem (grade)',         # Rank 3
#     'Curricular units 1st sem (grade)',         # Rank 4
#     'Age at enrollment',                        # Rank 5
#     'Curricular units 2nd sem (approved)',      # Rank 6
#     'Unemployment rate',                        # Rank 7
#     'Inflation rate',                           # Rank 8
#     'GDP',                                      # Rank 9
#     'Curricular units 2nd sem (evaluations)',   # Rank 10
#     'Curricular units 1st sem (evaluations)',   # Rank 11
#     'Curricular units 1st sem (approved)',      # Rank 12
#     'Application order',                        # Rank 13
#     'Curricular units 2nd sem (enrolled)',      # Rank 14 — NOTE: di gambar rank 14 = "1st sem enrolled"
#     'Curricular units 1st sem (enrolled)',      # Rank 15 — sesuaikan jika urutan berbeda
#     'Tuition fees up to date',                  # Rank 15
#     'Gender',                                   # Rank 17
#     'Displaced',                                # Rank 18
# ]

# @app.route('/')
# def index():
#     return render_template('index2.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         data = request.get_json()

#         # Bangun vektor input 36 fitur:
#         # - 18 fitur TOP18 → dari input user
#         # - 18 fitur sisanya → median dari data training
#         values = []
#         for feat in ALL_FEATURES:
#             if feat in data:
#                 values.append(float(data[feat]))
#             else:
#                 values.append(float(median_values.get(feat, 0)))

#         X_input = np.array(values).reshape(1, -1)

#         prediction      = model.predict(X_input)[0]
#         probabilities   = model.predict_proba(X_input)[0]
#         predicted_label = le.inverse_transform([prediction])[0]
#         proba_dict      = {
#             le.classes_[i]: round(float(p) * 100, 2)
#             for i, p in enumerate(probabilities)
#         }

#         return jsonify({
#             'success':       True,
#             'prediction':    predicted_label,
#             'probabilities': proba_dict,
#             'confidence':    round(float(max(probabilities)) * 100, 2)
#         })

#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 400

# if __name__ == '__main__':
#     app.run(debug=True, port=8080)

# from flask import Flask, request, jsonify, render_template
# import pandas as pd
# import joblib
# import numpy as np

# app = Flask(__name__)

# # Load model dan encoder
# model = joblib.load('models/lightgbm_model2.pkl')
# label_encoder = joblib.load('models/label_encoder.pkl')
# ordinal_encoder = joblib.load('models/ordinal_encoder.pkl')

# ALL_FEATURES = [
#     'Marital status', 'Application mode', 'Application order', 'Course',
#     'Daytime/evening attendance', 'Previous qualification',
#     'Previous qualification (grade)', 'Nacionality',
#     "Mother's qualification", "Father's qualification",
#     "Mother's occupation", "Father's occupation",
#     'Admission grade', 'Displaced', 'Educational special needs',
#     'Debtor', 'Tuition fees up to date', 'Gender', 'Scholarship holder',
#     'Age at enrollment', 'International',
#     'Curricular units 1st sem (credited)',
#     'Curricular units 1st sem (enrolled)',
#     'Curricular units 1st sem (evaluations)',
#     'Curricular units 1st sem (approved)',
#     'Curricular units 1st sem (grade)',
#     'Curricular units 1st sem (without evaluations)',
#     'Curricular units 2nd sem (credited)',
#     'Curricular units 2nd sem (enrolled)',
#     'Curricular units 2nd sem (evaluations)',
#     'Curricular units 2nd sem (approved)',
#     'Curricular units 2nd sem (grade)',
#     'Curricular units 2nd sem (without evaluations)',
#     'Unemployment rate',
#     'Inflation rate',
#     'GDP'
# ]

# CATEGORICAL_FEATURES = [
#     'Marital status',
#     'Application mode',
#     'Course',
#     'Daytime/evening attendance',
#     'Previous qualification',
#     'Nacionality',
#     "Mother's qualification",
#     "Father's qualification",
#     "Mother's occupation",
#     "Father's occupation",
#     'Displaced',
#     'Educational special needs',
#     'Debtor',
#     'Tuition fees up to date',
#     'Gender',
#     'Scholarship holder',
#     'International'
# ]

# @app.route('/')
# def index():
#     return render_template('index2.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         data = request.get_json()

#         # Build dataframe
#         input_data = {}

#         for feat in ALL_FEATURES:
#             value = data.get(feat)

#             # categorical -> string
#             if feat in CATEGORICAL_FEATURES:
#                 input_data[feat] = [str(value)]

#             else:
#                 input_data[feat] = [float(value)]

#         df_input = pd.DataFrame(input_data)

#         # Apply ordinal encoder
#         df_input[CATEGORICAL_FEATURES] = ordinal_encoder.transform(
#             df_input[CATEGORICAL_FEATURES]
#         )

#         # Prediction
#         prediction = model.predict(df_input)[0]

#         probabilities = model.predict_proba(df_input)[0]

#         predicted_label = label_encoder.inverse_transform([prediction])[0]

#         proba_dict = {
#             label_encoder.classes_[i]: round(float(p) * 100, 2)
#             for i, p in enumerate(probabilities)
#         }

#         return jsonify({
#             'success': True,
#             'prediction': predicted_label,
#             'probabilities': proba_dict,
#             'confidence': round(float(max(probabilities)) * 100, 2)
#         })

#     except Exception as e:
#         return jsonify({
#             'success': False,
#             'error': str(e)
#         }), 400

# if __name__ == '__main__':
#     app.run(debug=True, port=8080)

from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load model and encoders
model           = joblib.load('models/lightgbm_model2.pkl')
label_encoder   = joblib.load('models/label_encoder.pkl')
ordinal_encoder = joblib.load('models/ordinal_encoder.pkl')

# All 36 features – order must match exactly with training
ALL_FEATURES = [
    'Marital status', 'Application mode', 'Application order', 'Course',
    'Daytime/evening attendance', 'Previous qualification',
    'Previous qualification (grade)', 'Nacionality',
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
    'Admission grade', 'Displaced', 'Educational special needs',
    'Debtor', 'Tuition fees up to date', 'Gender', 'Scholarship holder',
    'Age at enrollment', 'International',
    'Curricular units 1st sem (credited)',
    'Curricular units 1st sem (enrolled)',
    'Curricular units 1st sem (evaluations)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Curricular units 1st sem (without evaluations)',
    'Curricular units 2nd sem (credited)',
    'Curricular units 2nd sem (enrolled)',
    'Curricular units 2nd sem (evaluations)',
    'Curricular units 2nd sem (approved)',
    'Curricular units 2nd sem (grade)',
    'Curricular units 2nd sem (without evaluations)',
    'Unemployment rate',
    'Inflation rate',
    'GDP'
]

# Categorical features that require ordinal encoding
# These must match the columns used during OrdinalEncoder.fit()
CATEGORICAL_FEATURES = [
    'Marital status',
    'Application mode',
    'Course',
    'Daytime/evening attendance',
    'Previous qualification',
    'Nacionality',
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    'Displaced',
    'Educational special needs',
    'Debtor',
    'Tuition fees up to date',
    'Gender',
    'Scholarship holder',
    'International'
]


@app.route('/')
def index():
    return render_template('index3.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({'success': False, 'error': 'No JSON body received.'}), 400

        # Build input dict – all 36 features must be present
        input_data = {}
        missing = []

        for feat in ALL_FEATURES:
            value = data.get(feat)
            if value is None:
                missing.append(feat)
                continue

            if feat in CATEGORICAL_FEATURES:
                # Keep as string for OrdinalEncoder
                input_data[feat] = [str(value)]
            else:
                input_data[feat] = [float(value)]

        if missing:
            return jsonify({
                'success': False,
                'error': f'Missing features: {missing}'
            }), 400

        df_input = pd.DataFrame(input_data)

        # Apply ordinal encoder to categorical columns
        df_input[CATEGORICAL_FEATURES] = ordinal_encoder.transform(
            df_input[CATEGORICAL_FEATURES]
        )

        # Ensure column order matches training
        df_input = df_input[ALL_FEATURES]

        # Predict
        prediction    = model.predict(df_input)[0]
        probabilities = model.predict_proba(df_input)[0]

        predicted_label = label_encoder.inverse_transform([prediction])[0]

        proba_dict = {
            label_encoder.classes_[i]: round(float(p) * 100, 2)
            for i, p in enumerate(probabilities)
        }

        return jsonify({
            'success':       True,
            'prediction':    predicted_label,
            'probabilities': proba_dict,
            'confidence':    round(float(max(probabilities)) * 100, 2)
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error':   str(e)
        }), 400


if __name__ == '__main__':
    app.run(debug=True, port=8080)