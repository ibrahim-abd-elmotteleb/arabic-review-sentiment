# Arabic review sentiment

Tells whether an Arabic company review is positive or negative. Built by a team of four for the
Digital Egypt Pioneers Initiative (DEPI), AWS Machine Learning track.

**Result:** 85% accuracy on the test set.

[Demo video](demo/demo.mkv) · [Report](description/report.docx) ·
[Slides](description/Arabic%20Sentiment%20Anlysis.pptx)

## How it works

1. **Clean:** normalize the Arabic text and remove stopwords, but keep negation words such as
   "مش" and "لا".
2. **Check that it is an opinion:** a subjectivity model (`GroNLP/mdebertav3-subjectivity-arabic`)
   filters out plain facts.
3. **Embed:** MARBERT, a language model for Arabic and its dialects, turns the text into a vector.
4. **Classify:** logistic regression predicts positive or negative.

A Flask API serves the model, and a Streamlit page in Arabic calls it.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then, in a second terminal with the same environment:

```bash
streamlit run UI.py
```

On Windows, `run_app.bat` starts both once the packages are installed in `venv`. The first run
downloads the two language models from Hugging Face.

## Files

| Path | Contents |
| --- | --- |
| `app.py` | Flask API with a `/predict` endpoint |
| `UI.py` | Streamlit page |
| `wrangle_utils.py` | Arabic text cleaning |
| `subjectivity.py`, `embedding.py` | Language models |
| `models/` | Trained classifier and decision threshold |
| `notebooks/train_model.ipynb` | Training code (the dataset is not included) |
