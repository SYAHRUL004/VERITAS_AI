# VERITAS AI — Indonesian AI Text Detector (MVP)

VERITAS AI is a runnable starter project for an Indonesian AI-vs-human text classifier.
It includes:
- FastAPI inference API
- Trainable word + character TF-IDF / Logistic Regression baseline
- Sentence-level exploratory scoring
- React + TypeScript frontend
- CSV dataset template and evaluation script
- Docker configuration

## Important limitations
This is a research MVP, not a reliable authorship verifier. It estimates patterns learned from the training data. It can produce false positives and false negatives, especially on short, edited, paraphrased, or out-of-domain text. Scores are model probabilities, not proof of authorship.

The model is NOT trained when you first download this project. Until you train it, the API returns HTTP 503 with a clear message rather than inventing a result.

## 1. Requirements
- Python 3.10+
- Node.js 20+
- npm
- (Optional) Docker Desktop

## 2. Backend setup

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Put your labeled data in `data/train.csv` using this format:

```csv
text,label
"Contoh tulisan yang ditulis manusia...",human
"Contoh teks yang dihasilkan model AI...",ai
```

Labels accepted: `human`, `ai`, `0`, `1` (human=0, ai=1).

Recommended dataset practices:
- Use many independent authors and AI model families.
- Keep train/test documents separate by author/source where possible.
- Avoid duplicate or near-duplicate texts across splits.
- Balance domains and document lengths.
- Obtain permission for data you collect.
- Do not train and test on paraphrases of the same source document.

Train:

```bash
python train.py --input data/train.csv --model-dir artifacts
```

Start API:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

## 3. Frontend setup

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the URL shown by Vite. By default, the frontend calls `http://localhost:8000`.
To change it, create `frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
```

## 4. API

`POST /api/v1/detect`

```json
{
  "text": "Masukkan teks yang ingin dianalisis di sini."
}
```

The API returns:
- classification (`AI`, `HUMAN`, or `UNCERTAIN`)
- estimated AI and human probabilities
- word and sentence counts
- exploratory sentence scores
- model metadata

`GET /api/v1/health` checks service/model readiness.

## 5. Evaluation

After preparing a held-out dataset in the same CSV format:

```bash
python evaluate.py --input data/test.csv --model-dir artifacts
```

The report includes accuracy, precision, recall, F1, ROC-AUC (when calculable), confusion matrix, and false-positive rate.

Do not report test metrics from training data as model performance.

## 6. Cloud deployment outline

- Deploy the FastAPI backend to Render or Railway.
- Set `CORS_ORIGINS` to your deployed frontend origin.
- Build and deploy the frontend to Vercel.
- Store the trained `artifacts/` model as a deployment artifact or download it securely during container startup.
- Use managed PostgreSQL only when you add accounts and history. This MVP intentionally does not persist submitted text.
- Do not commit private datasets, credentials, or user documents to Git.

## 7. Next research milestones
1. Collect a representative Indonesian dataset with clear provenance.
2. Establish author/source-separated train, validation, and test sets.
3. Compare TF-IDF baseline against fine-tuned multilingual transformer models.
4. Calibrate probabilities on a validation set.
5. Test robustness against paraphrasing, human editing, and domain shifts.
6. Add persistence only with explicit user consent and retention controls.

## License
Use and modify this starter project for your research. Verify licenses of any datasets and pretrained models you add.
