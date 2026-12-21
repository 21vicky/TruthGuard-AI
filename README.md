<p align="center">
  <img src="assets/hero.svg" alt="TruthGuard AI - Fake News Detection System" width="100%"/>
</p>

<p align="center">
  An AI-powered Fake News Detection application built with <b>Python, Scikit-learn, TF-IDF, Logistic Regression</b> and <b>Streamlit</b>.<br/>
  It analyzes submitted news content and classifies it as <b>Real News</b> or <b>Fake News</b> using Natural Language Processing (NLP) and Machine Learning.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/NLP-TF--IDF-a78bfa?style=flat-square" alt="TF-IDF"/>
  <img src="https://img.shields.io/badge/Model-Logistic%20Regression-f59e0b?style=flat-square" alt="Logistic Regression"/>
  <img src="https://img.shields.io/badge/Test%20Accuracy-98.97%25-22c55e?style=flat-square" alt="Accuracy"/>
</p>

> [!WARNING]
> This is an **educational ML classifier**, not an independent fact-checking system. Predictions may be incorrect.

---

## 🗂️ Case File

<div align="center">

| 📰 Articles | 🔤 TF-IDF features | 🎯 Test accuracy | 📏 Test Macro F1 |
|:---:|:---:|:---:|:---:|
| **38,826** | **20,000** | **98.97%** | **98.96%** |

</div>

### 🚀 What it does

| | Capability |
|---|---|
| 📰 | News headline and article analysis |
| 🤖 | Machine Learning-based classification |
| 🔍 | Text preprocessing and cleaning |
| 📊 | TF-IDF feature extraction |
| 🧠 | Logistic Regression classifier |
| 📈 | Real vs Fake model score distribution |
| 📝 | Input quality and vocabulary coverage analysis |
| 🌐 | Interactive Streamlit web interface |

---

## 🔬 The Investigation Pipeline

<p align="center">
  <img src="assets/pipeline.svg" alt="TruthGuard AI pipeline" width="100%"/>
</p>

1. **Data Collection:** Load real and fake news articles from the dataset.
2. **Preprocessing:** Clean text, remove URLs and unnecessary characters, and remove duplicates.
3. **Feature Extraction:** Convert text into numerical features using TF-IDF with unigrams and bigrams.
4. **Model Training:** Train a Logistic Regression classifier.
5. **Prediction:** Transform user-submitted content and predict its category.
6. **Visualization:** Display the prediction, model score distribution, and input quality metrics.

---

## 🧾 The Evidence: Model Performance

The model was trained using the Kaggle Fake and Real News dataset.

<p align="center">
  <img src="assets/confusion-matrix.svg" alt="Confusion matrix" width="70%"/>
</p>

| Metric | Result |
|---|---:|
| Total processed articles | 38,826 |
| TF-IDF features | 20,000 |
| Cross-validation folds | 3 |
| Cross-validation Macro F1 | 98.89% |
| Test Accuracy | 98.97% |
| Test Macro F1 | 98.96% |

<details>
<summary><b>🔢 Confusion matrix as a table</b></summary>

<br/>

| Actual / Predicted | Real | Fake |
|---|---:|---:|
| Real | 4,166 | 20 |
| Fake | 60 | 3,520 |

</details>

> [!NOTE]
> These results are from a held-out split of the same dataset. They do not guarantee equivalent performance on independent or real-world news. Dataset patterns and source-specific language may influence the results.

---

## 📸 Case Screenshots

<table>
  <tr>
    <td align="center"><b>🏠 Dashboard</b><br/><img src="screenshots/dashboard.png" alt="TruthGuard AI Dashboard"/></td>
    <td align="center"><b>📊 Input Quality Analysis</b><br/><img src="screenshots/input-quality.png" alt="Input Quality Analysis"/></td>
  </tr>
  <tr>
    <td align="center"><b>🟢 Real News Detection</b><br/><img src="screenshots/real-news.png" alt="Real News Detection"/></td>
    <td align="center"><b>🔴 Fake News Detection</b><br/><img src="screenshots/fake-news.png" alt="Fake News Detection"/></td>
  </tr>
</table>

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| 🐍 Python | Core programming |
| 🐼 Pandas | Data processing |
| 🤖 Scikit-learn | Machine Learning |
| 🔤 TF-IDF | Text feature extraction |
| 📈 Logistic Regression | Classification |
| 🖥️ Streamlit | Web interface |
| 💾 Joblib | Model serialization |

## 📚 Dataset

[Fake and Real News Dataset – Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

The original dataset contains separate real and fake news CSV files. Raw dataset files are not included in this repository.

## ⚙️ Run It Locally

```bash
# 1. Clone
git clone https://github.com/21vicky/Fake-News-Detection.git
cd Fake-News-Detection

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1      # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python -m streamlit run app.py
```

The application will open in your browser.

## 📂 Project Structure

<details>
<summary><b>Click to expand</b></summary>

```text
Fake-News-Detection/
│
├── assets/                 # README hero, pipeline and matrix animations
│
├── dataset/
│   └── processed_news.csv
│
├── models/
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── screenshots/
│   ├── dashboard.png
│   ├── real-news.png
│   ├── fake-news.png
│   └── input-quality.png
│
├── app.py
├── predict.py
├── train_model.py
├── preprocess.py
├── explore_dataset.py
├── text_cleaner.py
├── requirements.txt
└── README.md
```

</details>

## 🔮 Future Improvements

- [ ] Test with independent, more recent news datasets
- [ ] Improve detection of unfamiliar news sources and topics
- [ ] Add explainable AI to highlight influential words
- [ ] Integrate trusted fact-checking sources
- [ ] Deploy the application publicly

---

## 👨‍💻 Author

<table>
  <tr>
    <td>
      <b>Vignesh U</b><br/>
      Aspiring AI/ML Engineer | Full Stack Developer<br/>
      <sub>Built as part of the 30 Days – 30 AI Projects Challenge</sub><br/><br/>
      <a href="https://github.com/21vicky"><img src="https://img.shields.io/badge/GitHub-21vicky-181717?style=flat-square&logo=github"/></a>
      <a href="https://linkedin.com/in/vignesh1121"><img src="https://img.shields.io/badge/LinkedIn-vignesh1121-0A66C2?style=flat-square&logo=linkedin&logoColor=white"/></a>
    </td>
  </tr>
</table>

<p align="center"><sub>🛡️ If you find this project interesting, consider giving the repository a star!</sub></p>
