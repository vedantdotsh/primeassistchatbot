# Prime Assist Chatbot

A customer-support chatbot built around an intent classifier I trained myself. A two-layer bidirectional LSTM in PyTorch classifies each message into one of 27 support intents. A Flask API serves the model, asks follow-up questions, and looks up orders, refunds and accounts in a sample SQLite database.

The chat path needs no API key and makes no model calls to outside services.

## Results

The classifier was trained on the [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset): 26,872 synthetic support queries across 27 intents.

| Measure | Result |
|---|---:|
| 5-fold cross-validation accuracy | 99.25% (standard deviation 0.13 points) |
| Per-fold accuracy | 99.39%, 99.24%, 99.01%, 99.33%, 99.29% |
| Validation accuracy (5,375 queries, 20% split) | 99% |

The recorded numbers are in [model/config.json](model/config.json). The per-intent precision and recall, confusion matrix and training curves for each of the three training runs are in [model/runs](model/runs/).

**How to read these numbers.** The 20% validation split guided learning-rate adjustments and checkpoint selection. The vocabulary was built before splitting the data. The dataset is synthetic and built from templates, so test queries closely resemble training queries. The accuracy shows the model learned this dataset. It does not show how it handles the way real customers write. The server's keyword fallback exists because the model was unsure about common phrasings such as "where is my order".

## How it works

1. **Preprocessing** ([train_rnn.py](train_rnn.py), [app/rnn_matcher.py](app/rnn_matcher.py)): lowercasing, punctuation removal, stop-word removal that keeps question words, and Porter stemming with NLTK.
2. **Model**: embedding (128) → two-layer bidirectional LSTM (hidden size 128, dropout 0.5) → linear layer over 27 intents. Training uses early stopping and a learning-rate schedule that reduces on plateau.
3. **Low-confidence fallback** ([server.py](server.py)): when the model's confidence is below 0.75, keyword rules for orders, refunds, cancellations and passwords can override the predicted intent.
4. **Conversation engine** ([app/conversation.py](app/conversation.py)): keeps per-session state, asks for an order number or email when an intent needs one, and reads the answer from SQLite.
5. **Storage**: the sample orders, refunds and accounts live in SQLite ([db/schema.sql](db/schema.sql), [db/seed.py](db/seed.py)). Chat history is written to JSON files, one per session.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use `source .venv/bin/activate` on Linux or macOS
pip install -r requirements.txt
python -m nltk.downloader stopwords
python db/seed.py             # create the sample database
python server.py              # http://localhost:5000
```

The trained weights are included in `model/chatbot_rnn.pth`, so the server runs without training. To retrain, run `python train_rnn.py`. It downloads the dataset from Hugging Face and runs the 5-fold cross-validation before the final fit.

Try "where is my order", then answer with `ORD-1003`. A terminal version without the web interface is `python -m app.main`.

## Repository layout

| Path | Contents |
|---|---|
| `train_rnn.py` | Data loading, preprocessing, cross-validation, training and evaluation |
| `app/rnn_matcher.py` | Loads the trained model and predicts an intent |
| `app/conversation.py` | Multi-turn state and database lookups |
| `server.py`, `static/` | Flask API and the browser chat interface |
| `db/` | SQLite schema, seed script and sample database |
| `model/` | Vocabulary, intent mappings, metrics and plots from training |

## Earlier version

The project started as an FAQ assistant that matched questions against a Markdown table and asked a Groq-hosted LLM through LangChain to phrase the answer. That code is still in `app/bot.py`, `app/matcher.py`, `app/data_loader.py` and `app/prompts.py`. The server and the terminal app no longer use it, and `GROQ_API_KEY` is only needed if you run that older path.
