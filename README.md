# Text Summarizer using T5

I fine-tuned `t5-small` on the SAMSum chat dataset and built a small FastAPI app around it. Paste a conversation into the page and it returns a short summary.

## Demo

![Web app showing a generated summary](screenshots/app.png)


## Project Structure

```
.
├── app.py                  # FastAPI backend and inference
├── index.html              # Web interface
├── text_summarizer.ipynb   # Data preparation, training and testing
└── saved_summary_model/    # Fine-tuned model and tokenizer (created by the notebook)
```

## Getting Started

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch transformers sentencepiece accelerate pandas fastapi uvicorn jinja2 jupyter
```

### 2. Train the model

Skip this step if you already have the `saved_summary_model/` folder.

1. Download the SAMSum dataset and place `samsum-train.csv` and `samsum-validation.csv` in the project folder.
2. Run all cells in `text_summarizer.ipynb`. The model is saved to `./saved_summary_model`.

A GPU is recommended.

### 3. Run the app

```bash
uvicorn app:app --reload
```

Open http://127.0.0.1:8000 in your browser. Interactive API documentation is at http://127.0.0.1:8000/docs.

## API Usage

```bash
curl -X POST http://127.0.0.1:8000/summarize/ \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Amanda: I baked cookies. Do you want some? Jerry: Sure! Amanda: I will bring you some tomorrow."}'
```

Response format:

```json
{ "summary": "..." }
```

## Model Training

| Setting | Value |
|---|---|
| Base model | `t5-small` |
| Dataset | SAMSum |
| Training samples | 4,000 (of 14,732) |
| Validation samples | 500 (of 818) |
| Epochs | 6 |
| Batch size | 8 |
| Warmup steps | 500 |
| Weight decay | 0.01 |
| Max input length | 512 tokens |
| Max summary length | 150 tokens |

In the recorded run, training took about 29 minutes on a CUDA GPU (3,000 steps), with an average training loss of 0.91.


![Training and validation loss per epoch](screenshots/training_loss.png)


### Preprocessing

Line breaks and extra spaces are normalized, HTML-like tags are removed and text is converted to lowercase. Summaries are generated with beam search (4 beams).

## Limitations

- The model is trained on short chat dialogues, so results on articles or formal documents may be weaker.
- Input longer than 512 tokens is cut off.
- Summaries are in lowercase because of preprocessing.
- Summary quality has not been measured with metrics such as ROUGE.

## To do

- Check summary quality with ROUGE
- Set padding tokens in the labels to `-100` and retrain

## Author

Vivek Pansuriya
