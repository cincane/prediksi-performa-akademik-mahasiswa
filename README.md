# Flask App — Prediksi Status Akademik Mahasiswa
## Ahmad Dhani Difiera · 222102030 · Informatika UNJANI Yogyakarta

---

## Struktur Folder

```
flask_app/
├── app.py                  ← Backend Flask (API + routing)
├── requirements.txt        ← Daftar library
├── templates/
│   └── index.html          ← Tampilan web
└── models/                 ← Folder model (dari hasil Colab)
    ├── lightgbm_model.pkl
    └── label_encoder.pkl
```

---

## Cara Menjalankan

### Step 1 — Download model dari Google Colab
Setelah menjalankan notebook, download file ZIP dari Step 12.
Extract file ZIP tersebut, lalu ambil 2 file dari folder `models/`:
- `lightgbm_model.pkl`
- `label_encoder.pkl`

Letakkan kedua file tersebut ke dalam folder `models/` di project Flask ini.

### Step 2 — Install Python
Pastikan Python 3.9+ sudah terinstall.
Cek dengan: `python --version`

### Step 3 — Buat virtual environment (direkomendasikan)
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Jalankan Flask
```bash
python app.py
```

### Step 6 — Buka di browser
Buka: http://127.0.0.1:5000

---

## Cara Pakai Aplikasi

1. Isi semua kolom data mahasiswa di form
2. Klik tombol **"Prediksi Sekarang"**
3. Hasil prediksi muncul di bawah form, berisi:
   - **Status prediksi**: Dropout / Graduate / Enrolled
   - **Confidence**: persentase keyakinan model
   - **Probabilitas**: bar chart untuk setiap kelas

---

## API Endpoint

### POST /predict
**Request body (JSON):**
```json
{
  "Marital status": 1,
  "Application mode": 17,
  "Admission grade": 127.3,
  "Age at enrollment": 20,
  ...
}
```

**Response:**
```json
{
  "success": true,
  "prediction": "Graduate",
  "confidence": 87.5,
  "probabilities": {
    "Dropout": 5.2,
    "Enrolled": 7.3,
    "Graduate": 87.5
  }
}
```
