import streamlit as st
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
import os

# Use Plotly for charts (lazy import inside functions to reduce cold-start)

# --- Page config ---
st.set_page_config(
    page_title="Crop Recommendation 🌾",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model(model_path: str = "models/crop_model.pkl"):
    """Load and cache the ML model. Returns None if model not found."""
    import pickle
    p = Path(model_path)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


@st.cache_data(ttl=60 * 60)
def load_data(csv_path: str = "data/Crop_recommendation.csv") -> pd.DataFrame:
    p = Path(csv_path)
    if not p.exists():
        return pd.DataFrame()
    # Try utf-8 first, fall back to cp1252 (common on Windows)
    try:
        return pd.read_csv(p)
    except UnicodeDecodeError:
        try:
            return pd.read_csv(p, encoding='cp1252')
        except Exception:
            # Last resort: read with latin1 to avoid crashes (may mangle characters)
            return pd.read_csv(p, encoding='latin1')


MODEL = load_model()
DATA = load_data()


def inject_css(primary='#0ea5a4', accent='#10b981'):
    """Inject a small, colourful CSS theme that respects the chosen primary/accent colors."""
    css = f"""
    <style>
    .stApp {{ background: linear-gradient(180deg, #f7fffb 0%, #ffffff 100%); }}
    .header {{ background: linear-gradient(90deg, {primary}, {accent}); padding: 18px; border-radius:12px; color: white; }}
    h1, h2, h3 {{ color: #064e3b; }}
    .stButton>button {{ background-color: {accent}; color: white; border-radius: 8px; padding: 8px 16px; }}
    .stButton>button:hover {{ opacity: 0.9 }}
    .card {{ border-radius:10px; padding:12px; background: #ffffff; box-shadow: 0 1px 8px rgba(16,24,40,0.06); }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def main():
    st.markdown("<div class='header'><h1>🌾 AI Crop Recommender</h1><p>Predict the most suitable crop for given soil & weather inputs.</p></div>", unsafe_allow_html=True)

    # Sidebar controls
    st.sidebar.header("🧾 Input Parameters")
    st.sidebar.markdown("Choose a color theme and enter input parameters below.")

    primary = st.sidebar.color_picker("Primary color", value="#0ea5a4")
    accent = st.sidebar.color_picker("Accent color", value="#10b981")
    inject_css(primary=primary, accent=accent)

    st.sidebar.markdown("---")

    # Presets to quickly fill inputs
    preset = st.sidebar.selectbox("Presets", ["Custom", "Fertile (High NPK)", "Sandy (Low moisture)", "Clay (High moisture)"], index=0)
    if st.sidebar.button("Apply preset"):
        if preset == "Fertile (High NPK)":
            st.session_state.update({"N": 140, "P": 90, "K": 120, "temperature": 27.0, "humidity": 65.0, "ph": 6.8, "rainfall": 120.0})
        elif preset == "Sandy (Low moisture)":
            st.session_state.update({"N": 40, "P": 30, "K": 20, "temperature": 30.0, "humidity": 30.0, "ph": 6.0, "rainfall": 20.0})
        elif preset == "Clay (High moisture)":
            st.session_state.update({"N": 80, "P": 70, "K": 90, "temperature": 22.0, "humidity": 80.0, "ph": 7.2, "rainfall": 180.0})

    # Ensure session state defaults exist so number_inputs reflect them
    defaults = {"N": 50, "P": 50, "K": 50, "temperature": 25.0, "humidity": 60.0, "ph": 6.5, "rainfall": 100.0}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    with st.sidebar.form(key="input_form"):
        N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=st.session_state.get("N", 50), step=1, key="N")
        P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=st.session_state.get("P", 50), step=1, key="P")
        K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=st.session_state.get("K", 50), step=1, key="K")
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=st.session_state.get("temperature", 25.0), step=0.5, key="temperature")
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=st.session_state.get("humidity", 60.0), step=0.5, key="humidity")
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=st.session_state.get("ph", 6.5), step=0.1, key="ph")
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=st.session_state.get("rainfall", 100.0), step=1.0, key="rainfall")
        submitted = st.form_submit_button("🔍 Recommend Crop")

    # Initialize variables used in tabs
    train_clicked = False
    download_model = False

    # Add Training tab
    tab1, tab2, tab3 = st.tabs(["Prediction 🌱", "Training 🔧", "Dataset Insights 📊"])
    
    # Tab 1: Prediction
    with tab1:
        st.markdown("### Prediction 🌱")
        if MODEL is None:
            st.warning("Model not found. Run `python train_model.py` to generate the model, then refresh (Ctrl+R).")
        else:
            if submitted:
                input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
                # scikit-learn warns when passing raw arrays if the model was fit with feature names.
                # Wrap into a DataFrame with the same column names used during training.
                cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
                input_df = pd.DataFrame(input_data, columns=cols)
                try:
                    # Prefer session model if a new model was trained in this session
                    model_for_pred = st.session_state.get("MODEL", MODEL)
                    prediction = model_for_pred.predict(input_df)[0]
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    prediction = None

                if prediction is not None:
                    st.success(f"🌱 Recommended Crop: **{str(prediction).capitalize()}**")

                    if hasattr(model_for_pred, "predict_proba"):
                        proba = model_for_pred.predict_proba(input_df)[0]
                        # Prefer the classes_ attribute from the model actually used for prediction
                        crops = getattr(model_for_pred, "classes_", None)
                        if crops is None:
                            crops = [f"class_{i}" for i in range(len(proba))]
                        # If lengths mismatch, truncate to the minimum to avoid DataFrame construction errors
                        if len(crops) != len(proba):
                            minlen = min(len(crops), len(proba))
                            crops = list(crops)[:minlen]
                            proba = proba[:minlen]
                        df = pd.DataFrame({"Crop": crops, "Probability (%)": np.round(proba * 100, 2)})
                        df = df.sort_values("Probability (%)", ascending=False)
                        st.markdown("#### Model Confidence")
                        st.dataframe(df, hide_index=True, use_container_width=True)

                        import plotly.express as px

                        fig = px.bar(df, x="Probability (%)", y="Crop", orientation="h",
                                     color="Probability (%)", color_continuous_scale=[primary, accent])
                        fig.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=0, r=0, t=20, b=20))
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("ℹ️ This model does not provide probability estimates.")

                    # Save prediction to history in session_state
                    if "history" not in st.session_state:
                        st.session_state["history"] = []
                    st.session_state["history"].append({
                        "N": N, "P": P, "K": K, "temperature": temperature, "humidity": humidity, "ph": ph, "rainfall": rainfall, "prediction": str(prediction)
                    })

    # Tab 2: Training and Model Management
    with tab2:
        st.markdown("### Model Training & Management")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            #### Training Options
            1. Choose model type (RandomForest or ExtraTrees)
            2. Upload custom dataset (optional)
            3. Click 'Train model' to start training
            """)
            
            model_choice = st.selectbox("Model type", ["RandomForest", "ExtraTrees"], 
                                      help="RandomForest is more robust, ExtraTrees is faster")
            
            uploaded = st.file_uploader("Upload dataset (CSV)", type=["csv"],
                                      help="Must have same columns as original dataset")
            
        with col2:
            st.markdown("#### Actions")
            train_clicked = st.button("Train model", use_container_width=True)
            if MODEL or "MODEL" in st.session_state:
                download_model = st.button("Download model", use_container_width=True)
        
        # Training process
        if train_clicked:
            # Determine training dataset
            if uploaded is not None:
                try:
                    # First try UTF-8
                    train_df = pd.read_csv(uploaded)
                except UnicodeDecodeError:
                    try:
                        # If UTF-8 fails, try with cp1252 (Windows default)
                        train_df = pd.read_csv(uploaded, encoding='cp1252')
                    except Exception as e:
                        st.error(f"Failed to read the uploaded file. Please ensure it's a valid CSV file. Error: {str(e)}")
                        return
            else:
                train_df = DATA.copy()
                
            # Quick diagnostics before training
            if not train_df.empty:
                st.markdown("**Dataset diagnostics (pre-training)**")
                # show head and label distribution
                st.dataframe(train_df.head(5), use_container_width=True)
                if 'label' in train_df.columns:
                    vc = train_df['label'].value_counts()
                    st.markdown(f"- Classes: {len(vc)} | Total rows: {len(train_df)}")
                    import plotly.express as px
                    # Build a simple two-column DataFrame safely to avoid duplicate column-name issues
                    vc_df = vc.reset_index()
                    vc_df.columns = ['label', 'count']
                    fig_vc = px.bar(vc_df, x='label', y='count', title='Label distribution')
                    st.plotly_chart(fig_vc, use_container_width=True)
                # duplicates and missing
                dup_count = train_df.duplicated().sum()
                na_counts = train_df.isna().sum()
                st.markdown(f"- Duplicate rows: {dup_count}")
                st.markdown("- Missing values per column:")
                st.dataframe(na_counts[na_counts>0], use_container_width=True)

            if train_df.empty:
                st.error("No dataset available. Upload a CSV or ensure data/Crop_recommendation.csv exists.")
            else:
                try:
                    required_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]
                    missing_cols = [col for col in required_cols if col not in train_df.columns]
                    if missing_cols:
                        st.error(f"Dataset missing required columns: {', '.join(missing_cols)}")
                        return
                    
                    from sklearn.model_selection import train_test_split
                    if model_choice == "RandomForest":
                        from sklearn.ensemble import RandomForestClassifier
                        clf = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample', random_state=42)
                    else:
                        from sklearn.ensemble import ExtraTreesClassifier
                        clf = ExtraTreesClassifier(n_estimators=300, class_weight='balanced_subsample', random_state=42)
                    
                    X = train_df.drop('label', axis=1)
                    y = train_df['label']
                    # stratify to preserve class distribution
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
                    
                    with st.spinner('Training model...'):
                        clf.fit(X_train, y_train)
                        
                    from sklearn.metrics import accuracy_score, classification_report, balanced_accuracy_score
                    acc = accuracy_score(y_test, clf.predict(X_test))
                    bal_acc = balanced_accuracy_score(y_test, clf.predict(X_test))
                    os.makedirs('models', exist_ok=True)
                    with open('models/crop_model.pkl', 'wb') as f:
                        pickle.dump(clf, f)
                    
                    st.success(f"✅ Model trained successfully!")
                    
                    # Show metrics
                    st.markdown("#### Training Results")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Accuracy", f"{acc*100:.1f}%")
                    with col2:
                        st.metric("Balanced Accuracy", f"{bal_acc*100:.1f}%")
                    with col3:
                        st.metric("Test Set Size", f"{len(X_test):,}")
                    
                    # Feature importance
                    importances = pd.DataFrame({
                        'feature': X.columns,
                        'importance': clf.feature_importances_
                    }).sort_values('importance', ascending=False)
                    
                    st.markdown("#### Feature Importance")
                    
                    import plotly.express as px
                    fig = px.bar(importances, x='importance', y='feature', orientation='h',
                                title='Which factors matter most?')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed classification report
                    st.markdown("#### Detailed Performance")
                    y_pred = clf.predict(X_test)
                    report = classification_report(y_test, y_pred)
                    st.text(report)
                    
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
                    return
                
                # Store in session for immediate use
                st.session_state['MODEL'] = clf
                # Keep a copy of the dataset used to train this model so the UI can show it
                try:
                    st.session_state['TRAIN_DF'] = train_df.copy()
                except Exception:
                    st.session_state['TRAIN_DF'] = train_df
                # store metrics for UI
                try:
                    st.session_state['TRAIN_METRICS'] = {
                        'accuracy': float(acc),
                        'balanced_accuracy': float(bal_acc)
                    }
                except Exception:
                    st.session_state['TRAIN_METRICS'] = {'accuracy': None, 'balanced_accuracy': None}
        
        if download_model:
            # pick the in-session model first
            m = st.session_state.get('MODEL', MODEL)
            if m is None:
                st.error('No model available to download')
            else:
                # Ensure models directory exists and, if model was trained in-session,
                # save a copy to disk so users can also find it locally.
                try:
                    os.makedirs('models', exist_ok=True)
                    if 'MODEL' in st.session_state:
                        # Save a named copy for this session to avoid overwriting the on-disk model
                        session_path = Path('models/crop_model_session.pkl')
                        with open(session_path, 'wb') as _f:
                            pickle.dump(m, _f)
                        st.info(f"A local copy was saved to: {session_path.resolve()}")
                except Exception:
                    # If saving fails, proceed with download anyway
                    pass

                b = pickle.dumps(m)
                st.download_button(
                    label='Download model (.pkl)', 
                    data=b,
                    file_name='crop_model.pkl',
                    mime='application/octet-stream',
                    use_container_width=True
                )

    # Tab 3: Dataset Insights
    with tab3:
        st.markdown("### Dataset Insights 📊")
        # Allow user to choose which dataset to inspect: the built-in DATA or the last in-app TRAIN_DF
        train_df_session = st.session_state.get('TRAIN_DF', None)
        data_choice = "Built-in dataset"
        if train_df_session is not None:
            data_choice = st.radio("Dataset to inspect", ["Built-in dataset", "Current training dataset (in-session)"], index=1)

        ds = DATA if data_choice == "Built-in dataset" else train_df_session

        if ds is None or ds.empty:
            st.warning("No dataset available to inspect.")
            return

        st.markdown(f"Showing: **{data_choice}** — rows: {len(ds)} | columns: {len(ds.columns)}")
        st.dataframe(ds.head(10), use_container_width=True)

        params = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

        st.markdown("#### Input vs Dataset Distributions")
        import plotly.express as px

        for param in params:
            if param not in ds.columns:
                continue
            fig = px.histogram(ds, x=param, nbins=20, title=f"{param} Distribution",
                               color_discrete_sequence=[accent])
            # add vline for user's input
            user_val = locals().get(param, None)
            if user_val is not None:
                fig.add_vline(x=user_val, line_color="red", line_width=2,
                              annotation_text="Your Input", annotation_position="top right")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Correlation Heatmap")
        corr = ds[params].corr()
        import plotly.graph_objects as go

        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale=[[0, '#ffffff'], [1, accent]]
        ))
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # Show training metadata if available
        st.markdown("#### Model / Training Info")
        active_model = st.session_state.get('MODEL', MODEL)
        if active_model is None:
            st.info("No model loaded in session. The app will use the on-disk model if available.")
        else:
            st.write(f"Active model type: {type(active_model).__name__}")
        # show saved metadata if present
        import json
        meta_path = Path('models/metadata.json')
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                st.json(meta)
            except Exception:
                st.text('Failed to read models/metadata.json')


if __name__ == "__main__":
    main()
