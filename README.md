# Arabic review sentiment

Tells whether an Arabic company review is positive or negative. Built by a team of four for the
Digital Egypt Pioneers Initiative (DEPI), AWS Machine Learning track.

**Result:** 85% accuracy on the 20% of reviews held back for testing. The dataset is not included, so
this number cannot be reproduced from this repository alone.

[Demo video](demo/demo.mkv) · [Report](description/report.docx) ·
[Slides](description/Arabic%20Sentiment%20Anlysis.pptx)

## How it works

1. **Clean:** normalize the Arabic text and remove stopwords, but keep negation words such as
   "مش" and "لا".
2. **Check that it is an opinion:** a subjectivity model (`GroNLP/mdebertav3-subjectivity-arabic`)
   filters out plain facts.
3. **Embed:** MARBERT, a language model for Arabic and its dialects, turns the text into a vector.
4. **Classify:** logistic regression predicts positive or negative. It says positive only when it is
   at least 75% sure, so doubtful reviews count as negative.

A Flask API serves the model, and a Streamlit page in Arabic calls it.

## Run it

You need about 5 GB of free space. Tested with Python 3.12. The first run downloads two language models
from Hugging Face, which can take several minutes.

```bash
git clone https://github.com/ibrahim-abd-elmotteleb/arabic-review-sentiment.git
cd arabic-review-sentiment
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then, in a second terminal with the same environment:

```bash
streamlit run UI.py
```

On Windows, `run_app.bat` starts both once the packages are installed.

## Test it

The tests replace the language models, so they finish in seconds.

```bash
pip install pytest
pytest
```

## Files

| Path | Contents |
| --- | --- |
| `app.py` | Flask API with a `/predict` endpoint |
| `UI.py` | Streamlit page |
| `wrangle_utils.py` | Arabic text cleaning |
| `subjectivity.py`, `embedding.py` | Language models |
| `classifier.py`, `models/classifier.json` | Trained classifier and its threshold |
| `notebooks/train_model.ipynb` | Training code (the dataset is not included) |

## Limits

- The subjectivity model was trained on news sentences, so it can mistake a complaint written as a plain
  statement for a fact. For example, "تأخر الطلب ساعتين والاكل بارد" (the order was two hours late and the
  food was cold) is rejected as "not an opinion".
- Both language models read at most 512 tokens, so the end of a very long review is ignored.
