# AI Message Analyzer (Model Integration Prototype)

A small prototype that integrates two pre-trained **Hugging Face Transformers** models:

| Task | Model |
|------|-------|
| Spam detection | `mrm8488/bert-tiny-finetuned-sms-spam-detection` |
| Sentiment analysis | `distilbert-base-uncased-finetuned-sst-2-english` |

**Problem:** Quickly flag spam/scam messages and understand their tone.
**No secret API keys** are used. Models are public and run locally (uses Apple M1 GPU via MPS when available).

## Setup (MacBook Air M1, VS Code)

1. Install Python 3.10–3.12 (check: `python3 --version`).
2. Open this folder in VS Code (`File > Open Folder`), then open the terminal (`Ctrl + ~`).
3. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. In VS Code press `Cmd+Shift+P` > **Python: Select Interpreter** > choose `./venv/bin/python`.

## Run

Command line:
```bash
python main.py --text "You won a free prize! Click now"
python main.py --file examples/sample_inputs.txt
python main.py            # interactive
```

Web UI:
```bash
streamlit run app.py
```
(opens at http://localhost:8501)

The first run downloads the models (~300 MB total), so it needs internet once.

## Example

Input: `Congratulations! You have won a free iPhone. Click this link now to claim your prize.`

Output (format):
```
Spam?     : SPAM (xx.xx%)
Sentiment : POSITIVE (xx.xx%)
```
Running `python main.py --file examples/sample_inputs.txt` saves real results to
`examples/sample_outputs.json`. Commit that file so reviewers can see example inputs and outputs.

## Project structure
```
analyzer.py   # model loading + analysis logic
main.py       # CLI
app.py        # Streamlit UI
examples/     # sample inputs / outputs
```

## Limitations
Small models can make mistakes, especially on non-English or very short text.
# SWYNEXAPI
