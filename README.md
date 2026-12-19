# Heart Disease Predictor – Team 7 CardioML (Final Exam App)

A Streamlit web app that loads a saved logistic regression pipeline (`model.joblib`)
and predicts heart disease from 13 clinical measurements (UCI Cleveland data).
It is a web app, so it opens in Chrome on Android, iPhone or any computer.

## Files
| File | What it is |
|---|---|
| `app.py` | the Streamlit app (loads the model, never retrains) |
| `model.joblib` | saved scikit-learn Pipeline (preprocessing + logistic regression) |
| `requirements.txt` | libraries for Streamlit Cloud (scikit-learn pinned to 1.9.1) |
| `train_model.py` | rebuilds `model.joblib` with the notebook's exact pipeline (optional) |
| `processed.cleveland.data` | dataset, only needed by `train_model.py` |
| `.streamlit/config.toml` | small theme/server settings |

## A) See the demo on your Android phone right now (before deploying)
1. Laptop and phone on the same Wi-Fi.
2. On the laptop: `pip install -r requirements.txt`
3. Start the app so other devices can reach it:
   `streamlit run app.py --server.address 0.0.0.0`
4. Find the laptop's IP (Windows: `ipconfig`, Mac/Linux: `ifconfig` / `ip a`), e.g. 192.168.1.23.
5. On the phone, open Chrome and go to `http://192.168.1.23:8501`.
   (If it does not load, allow Python/Streamlit through the laptop firewall.)

## B) Put it online (this is what the exam requires: a public link)
1. Check your scikit-learn version: `python -c "import sklearn; print(sklearn.__version__)"`.
   It should be 1.9.1 (same as your slides). If not, `pip install scikit-learn==1.9.1`
   and run `python train_model.py` again.
2. Create a **public** GitHub repository. Upload `app.py`, `model.joblib`,
   `requirements.txt` (and optionally `train_model.py`, `processed.cleveland.data`, `README.md`,
   the `.streamlit` folder). Keep `app.py` in the repository root.
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**,
   pick the repository, branch `main`, main file `app.py`, then **Deploy**.
   (Under *Advanced settings* choose Python 3.12 if asked.)
4. Open the link on your Android phone (no login) and click both examples.
5. Submit the link on the assignment.
6. On exam day (19/12/2026, 5:00 PM, room 367): open the link 15-30 minutes before your
   slot, and keep `streamlit run app.py` running on a laptop as the backup.

## 3-minute demo script (every member speaks)
| Time | Who | Say / do |
|---|---|---|
| 0:00-0:30 | Olzhas | Problem: predict whether heart disease is present from 13 routine measurements. Data: Cleveland, 303 patients, 46% with disease. |
| 0:30-1:00 | Ramil | Model: logistic regression pipeline (mode imputation, one-hot, log + standard scaling, 22 columns). Test set of 61 patients: accuracy 0.852, F1 0.847, recall 0.893. |
| 1:00-2:00 | Kaisar | Live demo: **Example 1** (67-year-old man, asymptomatic chest pain, 3 vessels) -> Predict -> disease, about 99.7%. **Example 2** (41-year-old woman, atypical angina, 0 vessels) -> Predict -> no disease, about 3.4%. Both are real dataset patients and the model agrees with their recorded diagnosis. Say what pushes the prediction up: male sex, more coloured vessels (ca), asymptomatic chest pain, reversible thallium defect. |
| 2:00-3:00 | Olzhas | Does well: found 25 of 28 patients with disease. Limitation: only 61 test patients, one clinic, 6 false alarms among 33 healthy patients; missed 3 patients with disease; not for real medical use. |

## Likely questions
* **Why logistic regression, not KNN?** KNN had test F1 0.867 vs 0.847 (one patient), but CV F1 was almost identical (0.803 vs 0.805); we chose the simpler model with readable coefficients.
* **Does the app retrain?** No. It loads `model.joblib` once; the Pipeline contains all preprocessing, so raw inputs work.
* **What does the probability mean?** `predict_proba` output; "disease" when it is 0.5 or higher.
* **What are the 13 inputs?** age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise angina, ST depression, ST slope, vessels coloured (0-3), thallium result.
* **What are the model's biggest weights?** sex (+1.31), ca (+1.12), asymptomatic chest pain (+0.96), reversible thallium defect (+0.82).
* **Where does it go wrong?** Patients whose markers disagree with their label, e.g. a 60-year-old man with normal thallium and no coloured vessels who has disease (all three models missed him).
* **What would you improve?** Lower the decision threshold to miss fewer sick patients and test on another hospital's data.
