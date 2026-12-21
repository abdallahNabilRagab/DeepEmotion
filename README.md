# DeepEmotion

DeepEmotion is a deep-learning project for classifying English text into six emotion categories: sadness, joy, love, anger, fear, and surprise. It compares SimpleRNN, LSTM, GRU, and 1D CNN models, selects a model using validation macro-F1, and serves the trained model in a Streamlit application.

> **Use responsibly:** the classifier predicts a label from text. It does not determine a person's actual feelings, provide mental-health advice, or support consequential decisions.

![DeepEmotion application banner](assets/deepemotion_cover.png)

## Live application

Open the existing [DeepEmotion Streamlit app](https://deepemotion-8bw35g93girc3sfmjjruhj.streamlit.app/). It uses the checked-in selected model and does not train at runtime.

The app has five pages:

1. **Analyze text** - predict one sentence and inspect scores for all six classes.
2. **Batch analysis** - analyze up to 50 pasted sentences or CSV rows and download results.
3. **Model performance** - review held-out test metrics, all validation experiments, and evaluation figures.
4. **About & methods** - read the methodology and limitations and view aggregate exploratory plots.
5. **About the Developer** - project information and a link to the developer's GitHub profile.

The selected model's runtime status is shown only after its model and preprocessing artifacts load successfully. Batch and single-text predictions use the same inference implementation.

## Project results

### Selected model

Experiment **E08 (CNN)** was selected by highest validation macro-F1, then validation accuracy, then experiment ID. Its validation macro-F1 was **90.763%**. The separately held-out test results are:

| Metric | Held-out test |
| --- | ---: |
| Accuracy | 92.346% |
| Macro precision | 88.200% |
| Macro recall | 85.738% |
| Macro F1 | 86.903% |

These are the saved evaluation results; no model was retrained to prepare this repository. Validation and test scores come from different splits and are not interchangeable.

### Validation experiment comparison

The table below reproduces the saved values from [`results/validation_comparison.csv`](results/validation_comparison.csv). E01-E04 compare the four baseline architectures. E05-E08 tune the CNN baseline winner.

| ID | Architecture / change | Units | Dropout | Learning rate | Batch size | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E01 | SimpleRNN baseline | 64 | 0.2 | 0.001 | 64 | 83.978% | 81.402% | 75.336% | 77.226% |
| E02 | LSTM baseline | 64 | 0.2 | 0.001 | 64 | 91.512% | 89.850% | 87.160% | 88.407% |
| E03 | GRU baseline | 64 | 0.2 | 0.001 | 64 | 92.466% | 92.246% | 87.771% | 89.687% |
| E04 | CNN baseline | 64 | 0.2 | 0.001 | 64 | 93.019% | 92.005% | 89.109% | 90.318% |
| E05 | CNN, 128 units | 128 | 0.2 | 0.001 | 64 | 93.471% | 92.089% | 89.477% | 90.694% |
| E06 | CNN, dropout 0.4 | 64 | 0.4 | 0.001 | 64 | 92.516% | 91.552% | 88.335% | 89.752% |
| E07 | CNN, learning rate 0.0005 | 64 | 0.2 | 0.0005 | 64 | 93.370% | 91.949% | 88.983% | 90.327% |
| **E08** | **CNN, batch size 32 (selected)** | **64** | **0.2** | **0.001** | **32** | **93.320%** | **92.138%** | **89.566%** | **90.763%** |

Selection is based on macro-F1 rather than accuracy alone, so E08 is selected even though E05 has a slightly higher validation accuracy. The saved E08 checkpoint has 780,742 parameters; its best validation epoch was 2, with 4 epochs run.

![Validation accuracy and macro-F1 across experiments](results/validation_comparison.png)

![Held-out test confusion matrix](results/test_confusion_matrix.png)

![Training and validation loss](results/training_curves.png)

## Method and system diagrams

### A. Data and experiment pipeline

```mermaid
flowchart LR
    A["DAIR-AI Emotion<br/>official split"] --> B["Audit and normalize<br/>text and labels"]
    B --> C["Fit vocabulary<br/>on training text only"]
    C --> D["Encode to 64-token<br/>sequences"]
    D --> E["Compare E01-E04<br/>SimpleRNN, LSTM, GRU, CNN"]
    E --> F["Tune CNN<br/>experiments E05-E08"]
    F --> G["Select by validation<br/>macro-F1, then accuracy, then ID"]
    G --> H["Evaluate selected model<br/>on held-out test split"]
    H --> I["Save model, metadata,<br/>metrics, and plots"]
```

### B. Production inference

```mermaid
flowchart LR
    A["User text"] --> B["Streamlit input validation"]
    B --> C["Shared tokenizer"]
    C --> D["Train-fitted vocabulary<br/>and 64-token encoding"]
    D --> E["Cached EmotionPredictor"]
    E --> F["artifacts/selected/model.keras"]
    E --> G["artifacts/selected/preprocessing.json"]
    F --> H["Six-class softmax scores"]
    G --> H
    H --> I["Predicted label and<br/>per-class scores"]
    I --> J["UI and CSV download"]
```

### C. Existing Streamlit Community Cloud deployment

```mermaid
flowchart LR
    A["Private GitHub repository<br/>main branch"] --> B["Existing Streamlit<br/>Community Cloud app"]
    B --> C["Python 3.11<br/>requirements.txt"]
    C --> D["app.py"]
    D --> E["Load checked-in selected<br/>model and preprocessing"]
    E --> F["Interactive prediction,<br/>batch, and results pages"]
    G["Evaluation figures<br/>and aggregate metrics"] --> F
```

### D. Selected E08 CNN architecture

```mermaid
flowchart LR
    A["Input<br/>64 token IDs"] --> B["Embedding<br/>dimension 64"]
    B --> C["Conv1D<br/>64 filters, kernel 3<br/>ReLU, same padding"]
    C --> D["Global max pooling"]
    D --> E["Dropout<br/>rate 0.2"]
    E --> F["Dense<br/>6 units, softmax"]
```

E08 uses the project vocabulary, the 64-dimensional embedding, Adam with learning rate 0.001, and batch size 32. The CNN embedding uses the existing model configuration (`mask_zero=False`). The architecture and hyperparameters are defined in [`src/models.py`](src/models.py); preprocessing is implemented in [`src/preprocessing.py`](src/preprocessing.py).

## Repository contents

```text
app.py                              Streamlit application entry point
main.py                             Project CLI (including tests and prediction)
src/                                Data, preprocessing, model, and inference code
tests/                              Unit tests
artifacts/selected/                 E08 deployment model and required metadata
artifacts/runs/                     All eight experiment checkpoints and run records
results/                            Saved aggregate metrics, tables, reports, and plots
notebooks/                          Project notebook with saved outputs cleared
assets/                             Application cover artwork
.streamlit/config.toml              Streamlit theme and browser settings
requirements.txt                    Runtime and project dependencies
```

## Run locally

Python 3.11 is used for the deployed app. From the project root on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run the existing tests without training:

```powershell
.\.venv\Scripts\python.exe main.py test
```

The CLI also provides `predict`, `prepare`, `eda`, `train`, `evaluate`, and `report` commands. Do not run `train` or a full training workflow merely to launch the app; the selected trained model is already included.

## Artifacts and reproducibility

- [`artifacts/selected/model.keras`](artifacts/selected/model.keras) is the selected Keras checkpoint.
- [`artifacts/selected/preprocessing.json`](artifacts/selected/preprocessing.json) contains the matching inference vocabulary, labels, and sequence length.
- [`artifacts/selected/selection.json`](artifacts/selected/selection.json) records E08 and its selection criterion.
- [`artifacts/runs/`](artifacts/runs/) retains all eight experiment checkpoints and their run metadata.
- [`results/test_metrics.json`](results/test_metrics.json), [`results/test_classification_report.csv`](results/test_classification_report.csv), and [`results/test_confusion_matrix.png`](results/test_confusion_matrix.png) contain the saved held-out evaluation.

The application does not download the dataset or retrain the model during inference. Keep the model and preprocessing metadata together; they must correspond to the same selected run.

## Dataset, privacy, and limitations

The project uses the `split` configuration of the [DAIR-AI Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion). Its dataset card identifies the license as **other** and does not provide clear redistribution terms. This repository therefore excludes cached raw dataset CSVs and per-example test-error text. The notebook's saved outputs were cleared to avoid publishing dataset-derived text. Trained checkpoints and aggregate evaluation artifacts are retained. Review the upstream dataset terms before downloading or using the data.

The model was developed for English text and predicts one predominant label. Sarcasm, mixed emotions, ambiguous wording, and text unlike the training data can lead to incorrect predictions. Output scores are not calibrated probabilities of a person's emotional state. Do not use this app for diagnosis, crisis response, or consequential decisions.

## Developer and references

**Abdullah Nabil Ragab** · [GitHub profile](https://github.com/abdallahNabilRagab) · [Project repository](https://github.com/abdallahNabilRagab/DeepEmotion)

- Dataset card: [DAIR-AI Emotion on Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)
- Model and inference implementation: [`src/models.py`](src/models.py), [`src/inference.py`](src/inference.py)
- Saved evaluation artifacts: [`results/`](results/)
- Application framework: [Streamlit documentation](https://docs.streamlit.io/)

No separate project license is included. Dataset terms remain those of the upstream source.
