"""DeepEmotion — professional Streamlit interface.
UI-only update. Uses the existing trained model and shared preprocessing.
"""
from pathlib import Path
import base64
import json
import math
import io
import pandas as pd
import altair as alt
import streamlit as st
from src.config import ARTIFACTS, RESULTS, LABELS
from src.inference import EmotionPredictor

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ARTIFACTS / "selected"
COVER = ROOT / "assets" / "deepemotion_cover.png"
EMOTIONS = {
    "joy": ("😊", "#16a34a", "Joy"),
    "sadness": ("😢", "#2563eb", "Sadness"),
    "anger": ("😠", "#dc2626", "Anger"),
    "fear": ("😨", "#7c3aed", "Fear"),
    "love": ("❤️", "#db2777", "Love"),
    "surprise": ("😲", "#d97706", "Surprise"),
}
EXAMPLES = {
    "Joy": "I feel happy and proud of my achievement today.",
    "Sadness": "I feel lonely and sad because I miss my best friend.",
    "Anger": "I am furious about the way they treated me.",
    "Fear": "I am terrified of what might happen tomorrow.",
    "Love": "I love you deeply with all my heart.",
    "Surprise": "I never expected this incredible surprise!",
}
MAX_BATCH = 50
MAX_CHARS = 5000
PAGE_OPTIONS = {
    ":material/edit_note: Analyze text": "Analyze text",
    ":material/table_chart: Batch analysis": "Batch analysis",
    ":material/monitoring: Model performance": "Model performance",
    ":material/info: About & methods": "About & methods",
    ":material/person: About the Developer": "About the Developer",
}
GITHUB_PROFILE = "https://github.com/abdallahNabilRagab"
GITHUB_REPOSITORY = "https://github.com/abdallahNabilRagab/DeepEmotion"
LIVE_APP = "https://deepemotion-8bw35g93girc3sfmjjruhj.streamlit.app/"

st.set_page_config(page_title="DeepEmotion | Emotion Intelligence", page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(135,151,177,.23);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {font-size:1.8rem;}
[data-testid="stMetric"] {border:1px solid rgba(135,151,177,.25);border-radius:16px;padding:16px 18px;}
[data-testid="stMetricValue"] {font-size:1.85rem;}
.stButton button, .stDownloadButton button {border-radius:10px;min-height:42px;}
.stTextArea textarea {border-radius:12px;}
.de-hero {position:relative;overflow:hidden;border-radius:22px;min-height:296px;
 padding:42px 38px;display:flex;flex-direction:column;justify-content:center;
 background-color:#111e35;background-position:right center;background-size:cover;
 color:white;margin-bottom:20px;border:1px solid #304563;}
.de-hero h1 {font-size:clamp(2.1rem,5vw,3.75rem);line-height:1.08;margin:0 0 12px;color:white;font-weight:800;letter-spacing:-.04em;}
.de-hero p {font-size:1.1rem;color:#d7e7f8;max-width:420px;margin:0 0 5px;line-height:1.5;}
.de-hero .de-label {font-size:.78rem;letter-spacing:.17em;text-transform:uppercase;color:#7ee4e0;font-weight:700;margin-bottom:12px;}
.de-result {border-radius:16px;padding:22px 24px;background:rgba(85,150,180,.09);
 border:1px solid rgba(135,151,177,.28);margin:6px 0 14px;}
.de-result .name {font-size:2rem;font-weight:750;line-height:1.1;margin:6px 0 8px;}
.de-result .small {font-size:.8rem;color:inherit;opacity:.75;text-transform:uppercase;letter-spacing:.1em;}
@media(max-width:700px){.de-hero{padding:26px 22px;min-height:230px}.de-hero p{max-width:280px}}
</style>
""", unsafe_allow_html=True)

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

def fmt(value):
    try:
        number = float(value)
        return f"{number:.1%}" if math.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"

def hero():
    bg = "linear-gradient(110deg,#101b31 12%,#203b57 68%,#30345d)"
    if COVER.is_file():
        encoded = base64.b64encode(COVER.read_bytes()).decode("ascii")
        bg = f"linear-gradient(90deg,rgba(12,22,44,.96) 0%,rgba(12,22,44,.84) 38%,rgba(12,22,44,.18) 100%),url(data:image/png;base64,{encoded})"
    st.markdown(f'<div class="de-hero" style="background-image:{bg}"><div class="de-label">Natural Language Processing</div><h1>DeepEmotion</h1><p>Discover the emotion expressed in English text with a trained neural network.</p></div>', unsafe_allow_html=True)

def fingerprint():
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                 for p in (MODEL_DIR/"model.keras", MODEL_DIR/"preprocessing.json"))

@st.cache_resource
def load_predictor(artifact_key):
    return EmotionPredictor()

def predictor():
    if not all((MODEL_DIR/f).is_file() for f in ("model.keras", "preprocessing.json")):
        raise ValueError("Selected model or preprocessing file is missing. Keep artifacts/selected from the original trained project.")
    return load_predictor(fingerprint())

def classify(text):
    text = str(text).strip()
    if not text:
        raise ValueError("Enter an English sentence.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Each input must be at most {MAX_CHARS:,} characters.")
    return predictor().predict(text)

def csv_bytes(frame):
    # Protect spreadsheet users against formula-like text values.
    safe = frame.copy()
    for column in safe.select_dtypes(include=["object", "string"]).columns:
        safe[column] = safe[column].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
    return safe.to_csv(index=False).encode("utf-8-sig")

def score_chart(predictions):
    table = pd.DataFrame(predictions, columns=["emotion", "score"])
    table["Emotion"] = table.emotion.map(lambda x: EMOTIONS[x][2])
    table["Color"] = table.emotion.map(lambda x: EMOTIONS[x][1])
    order = table.Emotion.tolist()
    chart = alt.Chart(table).mark_bar(cornerRadiusEnd=6, size=23).encode(
        x=alt.X("score:Q", title="Model score", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format=".0%", tickCount=5)),
        y=alt.Y("Emotion:N", sort=order, title=None),
        color=alt.Color("Color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("Emotion:N"), alt.Tooltip("score:Q", format=".2%")]
    ).properties(height=245)
    st.altair_chart(chart, width="stretch", alt="Scores for all six emotion categories, ordered from highest to lowest.")

def show_prediction(text, predictions):
    label, value = predictions[0]
    emoji, color, title = EMOTIONS[label]
    st.markdown(f'<div class="de-result" style="border-left:5px solid {color}"><div class="small">Predicted emotion</div><div class="name">{emoji} {title}</div><div>Model score: <strong>{value:.1%}</strong></div></div>', unsafe_allow_html=True)
    st.subheader("Emotion scores")
    score_chart(predictions)
    with st.expander("Exact scores"):
        st.dataframe(pd.DataFrame({"Emotion":[EMOTIONS[n][2] for n,p in predictions],
                                   "Model score":[f"{p:.2%}" for n,p in predictions]}),
                     hide_index=True, width="stretch",
                     alt="Model scores for each of the six emotion categories.")
    result = {"text":text, "predicted_emotion":label, "model_score":value}
    result.update({n:p for n,p in predictions})
    st.download_button("Download prediction · CSV", csv_bytes(pd.DataFrame([result])),
                       file_name="deepemotion_prediction.csv", mime="text/csv")
    st.caption("Scores describe the model's output, not calibrated confidence about a person's real feelings.")

def set_example():
    st.session_state["sentence"] = EXAMPLES[st.session_state["example_choice"]]
    st.session_state.pop("single_result", None)

def reset_single():
    st.session_state["sentence"] = ""
    st.session_state.pop("single_result", None)

selection = read_json(MODEL_DIR/"selection.json").get("selected", {})
try:
    with st.spinner("Loading the selected trained model..."):
        predictor()
except Exception as exc:
    model_ready = False
    model_error = f"{type(exc).__name__}: {exc}"
else:
    model_ready = True
    model_error = None

with st.sidebar:
    st.markdown("## 🧠 DeepEmotion")
    st.caption("Emotion recognition from text")
    page_option = st.radio(
        "Navigation",
        tuple(PAGE_OPTIONS),
        label_visibility="collapsed",
    )
    page = PAGE_OPTIONS[page_option]
    st.divider()
    st.markdown("**Model status**")
    if model_ready:
        st.success("Selected model loaded and ready")
        if selection.get("architecture"):
            st.write("Architecture: " + str(selection["architecture"]))
        if selection.get("id"):
            st.caption("Selected experiment: " + str(selection["id"]))
    else:
        st.error("Selected model could not be loaded")
        with st.expander("Model load details"):
            st.code(model_error)
    st.divider()
    st.markdown("**Supported emotions**")
    st.write(" ".join([f"{EMOTIONS[k][0]} {EMOTIONS[k][2]}" for k in EMOTIONS]))
    st.divider()
    st.caption("Deep Learning Final Project")
    st.write("Abdullah Nabil Ragab")
    st.caption("English text · Six emotion classes · Educational use")

if page == "Analyze text":
    hero()
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Analyze a sentence")
        e1, e2 = st.columns([2,1])
        with e1:
            st.selectbox("Try an example", list(EXAMPLES), key="example_choice")
        with e2:
            st.write("")
            st.button("Load example", on_click=set_example, width="stretch")
        text = st.text_area("Your English text", placeholder="Type a sentence, review or short message...",
                            key="sentence", height=155, max_chars=MAX_CHARS)
        st.caption(f"{len(text):,} / {MAX_CHARS:,} characters")
        c1,c2 = st.columns([3,1])
        with c1:
            clicked = st.button("Analyze emotion", type="primary", width="stretch", disabled=not model_ready)
        with c2:
            st.button("Clear", on_click=reset_single, width="stretch")
        if clicked:
            try:
                with st.spinner("Analyzing your text..."):
                    st.session_state["single_result"] = (text,classify(text))
            except Exception as exc:
                st.session_state.pop("single_result", None)
                st.error(f"Prediction unavailable: {exc}")
        st.caption("Best suited to English sentences that express one predominant emotion.")
    with right:
        saved = st.session_state.get("single_result")
        if saved and saved[0] == text:
            show_prediction(*saved)
        else:
            st.subheader("Prediction")
            st.info("Enter text and select Analyze emotion to see the predicted label and all six model scores.")

elif page == "Batch analysis":
    st.title("Batch analysis")
    st.write("Analyze up to 50 text samples at once and export the results.")
    method = st.radio("Input method", ["Paste text", "Upload CSV"], horizontal=True)
    samples = []
    if method == "Paste text":
        pasted = st.text_area("One sentence per line", height=200, max_chars=100000,
                              placeholder="I am really happy today.\nI am scared of the interview.")
        samples = [s.strip() for s in pasted.splitlines() if s.strip()]
    else:
        file = st.file_uploader("CSV file", type=["csv"])
        st.caption("Choose the column containing English text.")
        if file is not None:
            try:
                if file.size > 2_000_000:
                    raise ValueError("Maximum CSV file size: 2 MB.")
                df = pd.read_csv(io.BytesIO(file.getvalue()), nrows=MAX_BATCH+1, keep_default_na=False)
                if not len(df.columns):
                    raise ValueError("CSV must include a header.")
                col = st.selectbox("Text column", df.columns.tolist(), index=df.columns.tolist().index("text") if "text" in df.columns else 0)
                samples = df[col].astype(str).tolist()
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
    st.caption(f"{len(samples)} input rows · maximum {MAX_BATCH}")
    if len(samples) > MAX_BATCH:
        st.warning("Reduce the number of input rows to 50 or fewer.")
    if st.button("Analyze batch", type="primary", disabled=not model_ready or not samples or len(samples)>MAX_BATCH):
        rows=[]
        bar=st.progress(0)
        for i,text in enumerate(samples):
            try:
                p=classify(text)
                rows.append({"text":text, "emotion":p[0][0], "model_score":p[0][1], **dict(p), "status":"OK"})
            except Exception as exc:
                rows.append({"text":text,"emotion":"","model_score":None,"status":str(exc)})
            bar.progress((i+1)/len(samples))
        bar.empty()
        st.session_state["batch_result"] = (tuple(samples), rows)
    saved=st.session_state.get("batch_result")
    if saved and saved[0] == tuple(samples):
        df=pd.DataFrame(saved[1])
        ok=df[df.status=="OK"]
        cols=st.columns(3)
        cols[0].metric("Processed",len(df));cols[1].metric("Successful",len(ok));cols[2].metric("Errors",len(df)-len(ok))
        if not ok.empty:
            counts=ok.emotion.value_counts().rename_axis("Emotion").reset_index(name="Count")
            st.bar_chart(counts.set_index("Emotion"),
                         alt="Counts of each predicted emotion in the successful batch results.")
        st.dataframe(df, hide_index=True, width="stretch",
                     alt="Predicted emotion and scores for each submitted text row.")
        st.download_button("Download batch results · CSV",csv_bytes(df),"deepemotion_batch.csv","text/csv")
    st.caption("Inputs are held only in this app session; do not submit sensitive or confidential text.")

elif page == "Model performance":
    st.title("Model performance")
    st.write("Actual metrics from the completed training pipeline. Validation selection is separate from held-out test evaluation.")
    metrics = read_json(RESULTS/"test_metrics.json")
    if selection:
        st.info(f"Validation-selected experiment: {selection.get('id','—')} · {selection.get('architecture','—')}")
    if metrics:
        st.subheader("Held-out test results")
        cols=st.columns(4)
        for col,(label,key) in zip(cols,[("Accuracy","accuracy"),("Macro F1","macro_f1"),("Macro precision","macro_precision"),("Macro recall","macro_recall")]):
            col.metric(label,fmt(metrics.get(key)))
    else:
        st.warning("Test metrics file not available. Copy results/test_metrics.json from the completed run.")
    path=RESULTS/"validation_comparison.csv"
    if path.is_file():
        st.subheader("Validation experiments")
        df=pd.read_csv(path)
        st.dataframe(df, hide_index=True, width="stretch",
                     alt="Validation metrics for each of the eight model experiments.")
        if {"id","accuracy","macro_f1"} <= set(df.columns):
            long=df[["id","accuracy","macro_f1"]].melt("id",var_name="Metric",value_name="Score")
            chart=alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("id:N",title="Experiment"),
                y=alt.Y("Score:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%")),
                color=alt.Color("Metric:N",scale=alt.Scale(range=["#397b9e","#6554c0"])),
                tooltip=["id","Metric",alt.Tooltip("Score:Q",format=".2%")]).properties(height=320)
            st.altair_chart(chart, width="stretch",
                            alt="Validation accuracy and macro F1 across the eight experiments.")
        st.download_button("Download comparison · CSV",path.read_bytes(),"validation_comparison.csv","text/csv")
    for file,title in [("training_curves.png","Training and validation loss"),("test_confusion_matrix.png","Held-out confusion matrix")]:
        path=RESULTS/file
        if path.is_file():
            st.subheader(title)
            alt_text = ("Training and validation loss across epochs." if file == "training_curves.png"
                        else "Held-out test confusion matrix across emotion classes.")
            st.image(str(path), width="stretch", alt=alt_text)
    report=RESULTS/"test_classification_report.csv"
    if report.is_file():
        with st.expander("Per-class classification report"):
            st.dataframe(pd.read_csv(report), width="stretch",
                         alt="Precision, recall, and F1 scores for each emotion category.")
    if not metrics and not (RESULTS/"validation_comparison.csv").is_file():
        st.caption("Run the original training pipeline to generate measured results; no placeholder metrics are displayed.")

elif page == "About & methods":
    hero()
    st.subheader("About the project")
    st.write("DeepEmotion is a supervised English multi-class emotion classifier developed as a Deep Learning final project. Its goal is to compare neural architectures and deploy the validation-selected model.")
    st.markdown("**Dataset:** [DAIR-AI Emotion](https://huggingface.co/datasets/dair-ai/emotion), official split configuration.")
    st.markdown("**Modeling:** SimpleRNN, LSTM, GRU and 1D CNN, followed by targeted tuning experiments.")
    st.markdown("**Method:** audit and clean → train-only vocabulary → neural training → validation selection → held-out test → inference.")
    st.markdown("**Limitations:** one predominant label per input; sarcasm, mixed emotions, unfamiliar language and ambiguous wording may be misclassified. Not a mental-health assessment.")
    st.subheader("Data exploration")
    audit=RESULTS/"eda"/"data_audit.csv"
    if audit.is_file():
        st.dataframe(pd.read_csv(audit), hide_index=True, width="stretch",
                     alt="Aggregate data-quality audit counts by dataset split.")
    for image in sorted((RESULTS/"eda").glob("*.png")):
        with st.expander(image.stem.replace("_"," ").capitalize()):
            description = image.stem.replace("_", " ")
            st.image(str(image), width="stretch",
                     alt=f"Aggregate exploratory analysis of {description}.")
else:
    hero()
    st.title("About the Developer")
    profile, details = st.columns([1, 2], gap="large")
    with profile:
        with st.container(border=True):
            st.markdown("## AN")
            st.subheader("Abdullah Nabil Abdelrahman Ragab")
            st.markdown(
                "**AI & ML Engineer | Applied AI Researcher | "
                "Intelligent Systems & Full-Stack Software Engineer**"
            )
            st.caption("M.Sc. in Business Information Systems")
            st.caption(
                "Faculty of Commerce and Business Administration, "
                "Capital University, Egypt"
            )
            st.markdown(
                "**Co-Founder & Chief Executive Officer (CEO)**  \n"
                "Gradient Academy"
            )
            st.link_button(
                "GitHub profile",
                GITHUB_PROFILE,
                icon=":material/open_in_new:",
                width="stretch",
            )
    with details:
        with st.container(border=True):
            st.subheader("Professional profile")
            st.write(
                "Abdullah Nabil Abdelrahman Ragab is an Artificial Intelligence "
                "and Machine Learning Engineer, Applied AI Researcher, and "
                "Intelligent Systems and Full-Stack Software Engineer with an "
                "interdisciplinary background in artificial intelligence, "
                "business information systems, data science, and advanced "
                "software engineering."
            )
            st.write(
                "He holds a Master's degree in Business Information Systems "
                "from the Faculty of Commerce and Business Administration, "
                "Capital University, Egypt."
            )
            st.write(
                "His work bridges theoretical research and practical "
                "engineering through intelligent, reliable, explainable, "
                "scalable, and production-ready AI systems. It combines "
                "computational methods, statistical modeling, machine learning, "
                "deep learning, scientific research, and modern software "
                "engineering to address real-world challenges and support "
                "evidence-based decision-making."
            )

    academic, leadership = st.columns(2, gap="large")
    with academic:
        st.subheader("Academic background")
        st.markdown(
            "**Master of Science (M.Sc.)**  \n"
            "Business Information Systems  \n"
            "Faculty of Commerce and Business Administration  \n"
            "Capital University, Egypt"
        )
        st.write(
            "This background integrates business information systems, "
            "computational intelligence, data analytics, artificial "
            "intelligence, intelligent decision support, and applied "
            "scientific research. His approach emphasizes methodological "
            "rigor, experimental validation, reproducibility, model "
            "reliability, and practical application."
        )
    with leadership:
        st.subheader("Professional leadership")
        st.markdown("**Co-Founder & Chief Executive Officer (CEO)**  \nGradient Academy")
        st.write(
            "At Gradient Academy, Abdullah contributes to professional "
            "technology education, artificial intelligence training, technical "
            "mentorship, and project-based learning. His educational interests "
            "include preparing learners and aspiring engineers in AI, machine "
            "learning, data science, deep learning, and modern software "
            "development, connecting academic knowledge with professional "
            "engineering practice and applied projects."
        )

    st.subheader("Scientific research interests")
    research_interests = [
        "Artificial Intelligence",
        "Computational Intelligence",
        "Machine Learning",
        "Deep Learning",
        "Natural Language Processing",
        "Generative Artificial Intelligence",
        "Large Language Models",
        "Explainable Artificial Intelligence",
        "Intelligent Decision Support Systems",
        "Fuzzy Logic and Fuzzy Clustering",
        "Adaptive and Weighted Fuzzy Intelligence",
        "Intelligent Recommendation Systems",
        "Predictive Maintenance",
        "Remaining Useful Life Estimation",
        "Industrial Risk Assessment",
        "Financial Fraud Detection",
        "Supply Chain Risk Intelligence",
        "Predictive Analytics",
        "Uncertainty Quantification",
        "Model Calibration and Reliability",
        "Information Governance",
        "Data Leakage Prevention",
        "AI-Driven Materials Research",
        "Intelligent Software Systems",
    ]
    interest_columns = st.columns(3, gap="large")
    interest_groups = (
        research_interests[:8],
        research_interests[8:16],
        research_interests[16:],
    )
    for column, interests in zip(interest_columns, interest_groups):
        with column:
            st.markdown("\n".join(f"- {interest}" for interest in interests))

    st.subheader("Selected research and development areas")
    research_areas = [
        (
            "A. Intelligent Recommendation Systems",
            "Research and development of product recommendation frameworks "
            "integrating metadata-driven representations, fuzzy clustering, "
            "membership-based information, similarity-based retrieval, and "
            "systematic recommendation performance evaluation.",
        ),
        (
            "B. Predictive Maintenance and Industrial Intelligence",
            "Predictive maintenance frameworks integrating machine learning, "
            "deep learning, remaining useful life estimation, latent "
            "health-state modeling, uncertainty quantification, calibration, "
            "and operational reliability assessment.",
        ),
        (
            "C. Financial Fraud Detection",
            "Multi-stage intelligent fraud detection incorporating behavioral "
            "analysis, machine learning, abnormality assessment, model "
            "reliability, risk governance, and evidence-based decision support.",
        ),
        (
            "D. Supply Chain Risk Intelligence",
            "Early delivery-delay prediction, leakage-aware machine learning, "
            "explainable AI, predictive analytics, and intelligent operational "
            "risk assessment.",
        ),
        (
            "E. Intelligent Safety and Decision Support",
            "Research-oriented intelligent systems for risk assessment, "
            "inspection prioritization, multi-endpoint prediction, and "
            "industrial safety decision support.",
        ),
        (
            "F. Fuzzy Computational Intelligence",
            "Fuzzy C-Means, Adaptive Fuzzy C-Means, Weighted Fuzzy C-Means, "
            "membership-based representations, intelligent clustering, and "
            "uncertainty-aware computational approaches.",
        ),
        (
            "G. AI-Driven Materials and Scientific Applications",
            "Interdisciplinary interests in data-driven materials analysis, "
            "AI applications in advanced materials and nanotechnology, "
            "computational modeling, and collaborative scientific research.",
        ),
        (
            "H. Natural Language Processing and Generative AI",
            "Intelligent text-processing systems, emotion recognition, "
            "sentiment analysis, deep learning architectures, language models, "
            "generative AI, and production-oriented NLP applications.",
        ),
    ]
    area_columns = st.columns(2, gap="large")
    for index, (title, description) in enumerate(research_areas):
        with area_columns[index % 2]:
            st.markdown(f"**{title}**\n\n{description}")

    st.subheader("Technical expertise")
    skill_groups = [
        (
            "Artificial Intelligence and Machine Learning",
            [
                "Supervised and Unsupervised Learning",
                "Classification and Regression",
                "Deep Learning and Artificial Neural Networks",
                "Convolutional and Recurrent Neural Networks",
                "LSTM and GRU Architectures",
                "Transformer Architectures",
                "Natural Language Processing",
                "Generative AI and Large Language Models",
                "Explainable AI and Predictive Analytics",
                "Fuzzy Computational Intelligence",
                "Model Calibration and Uncertainty Quantification",
                "Intelligent Decision Support",
            ],
        ),
        (
            "Data Science and Computational Tools",
            [
                "Python, NumPy, Pandas, and Scikit-learn",
                "TensorFlow, Keras, and Jupyter Notebook",
                "Statistical Analysis and Exploratory Data Analysis",
                "Data Visualization and Feature Engineering",
                "Model Evaluation and Experimental Benchmarking",
            ],
        ),
        (
            "Software Engineering and MLOps",
            [
                "Full-Stack Software Engineering",
                "Intelligent Software Systems and Modular Architecture",
                "API Development and Database Systems",
                "Git, GitHub, Visual Studio Code, and Linux",
                "Docker and Computer Networking",
                "Software Testing and Model Deployment",
                "Cloud Computing, Streamlit, and MLOps",
                "Production AI Systems",
            ],
        ),
        (
            "Scientific Research and Methodology",
            [
                "Scientific Research Methodology and Experimental Design",
                "Statistical Evaluation and Scientific Writing",
                "Technical Documentation and Research Reproducibility",
                "Leakage-Aware Experimental Design and Model Validation",
                "Reliability Assessment and Comparative Benchmarking",
                "Information Governance",
                "Evidence-Based Scientific Reporting",
            ],
        ),
    ]
    skill_columns = st.columns(2, gap="large")
    for index, (category, skills) in enumerate(skill_groups):
        with skill_columns[index // 2]:
            st.markdown(f"**{category}**")
            st.markdown("\n".join(f"- {skill}" for skill in skills))

    vision, contribution = st.columns(2, gap="large")
    with vision:
        st.subheader("Professional vision")
        st.write(
            "Abdullah's vision is to advance artificial intelligence through "
            "scientifically rigorous research, interdisciplinary collaboration, "
            "innovative engineering, and practical intelligent systems. He "
            "believes successful AI combines predictive performance, scientific "
            "transparency, engineering reliability, responsible development, "
            "and real-world value. His long-term interests include research-"
            "driven AI, intelligent computational frameworks, scientific "
            "contribution, and supporting the next generation of AI engineers "
            "and researchers."
        )
    with contribution:
        st.subheader("Contribution to DeepEmotion")
        st.write(
            "Abdullah Nabil Abdelrahman Ragab developed DeepEmotion, an "
            "educational deep learning application for recognizing emotions "
            "expressed in English text. The project integrates natural language "
            "processing, neural network experimentation, text preprocessing, "
            "model evaluation, software engineering, and cloud deployment in a "
            "modular, production-oriented application. It reflects his interest "
            "in turning machine learning experiments into accessible, "
            "interactive, and practically deployable AI systems."
        )

    st.subheader("Contact and professional networks")
    contact_columns = st.columns(2, gap="medium")
    contact_links = (
        (
            "abdallah.nabil.ragab94@gmail.com",
            "mailto:abdallah.nabil.ragab94@gmail.com",
            ":material/mail:",
        ),
        (
            "+20 101 895 6526",
            "tel:+201018956526",
            ":material/call:",
        ),
        (
            "github.com/abdallahNabilRagab",
            GITHUB_PROFILE,
            ":material/code:",
        ),
        (
            "linkedin.com/in/abdullah-nabil-51a6a727a",
            "https://www.linkedin.com/in/abdullah-nabil-51a6a727a/",
            ":material/business:",
        ),
    )
    for index, (label, url, icon) in enumerate(contact_links):
        with contact_columns[index % 2]:
            st.link_button(label, url, icon=icon, width="stretch")

st.divider()
st.caption("DeepEmotion · Educational text classification · Powered by TensorFlow and Streamlit")
st.markdown(
    f"[GitHub repository]({GITHUB_REPOSITORY}) · "
    f"[Developer profile]({GITHUB_PROFILE}) · "
    f"[Live application]({LIVE_APP})"
)
