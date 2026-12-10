from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from anomaly import VIDEO_EXTENSIONS, fit_normal_model, video_features


FORMATS = sorted(extension[1:] for extension in VIDEO_EXTENSIONS)
DEMO = Path(__file__).parent / "demo"


@contextmanager
def local_videos(uploads):
    with TemporaryDirectory() as directory:
        paths = []
        for index, upload in enumerate(uploads):
            suffix = Path(upload.name).suffix.lower()
            if suffix not in VIDEO_EXTENSIONS:
                raise ValueError(f"Desteklenmeyen video uzantısı: {suffix}")
            path = Path(directory) / f"video_{index}{suffix}"
            path.write_bytes(upload.getbuffer())
            paths.append(path)
        yield paths


def train_from_paths(training, validation):
    training_features = [row[2] for path in training for row in video_features(path)]
    validation_features = [row[2] for path in validation for row in video_features(path)]
    return fit_normal_model(np.asarray(training_features), np.asarray(validation_features))


def analyze(path, model, threshold):
    frames, times, features = zip(*video_features(path))
    scores = -model.score_samples(features)
    return pd.DataFrame({
        "Kare": frames,
        "Zaman (sn)": times,
        "Anomali skoru": scores,
        "Alarm eşiği": threshold,
        "Alarm": scores > threshold,
    })


def load_demo():
    model, threshold = train_from_paths([DEMO / "egitim.avi"], [DEMO / "dogrulama.avi"])
    result = analyze(DEMO / "test.avi", model, threshold)
    st.session_state.analysis = ("Sentetik örnek", result)


def show_results(name, table):
    candidates = table.loc[table["Alarm"]]
    st.subheader(name)
    if name == "Sentetik örnek":
        st.caption("Yapay hareket örneği. Gerçek kamera performansı bu örnekle ölçülmez.")
    total, alerts, threshold = st.columns(3)
    total.metric("Puanlanan kare", len(table))
    alerts.metric("Alarm verilen kare", len(candidates))
    threshold.metric("Alarm eşiği", f"{table['Alarm eşiği'].iloc[0]:.4f}")
    st.line_chart(table, x="Zaman (sn)", y=["Anomali skoru", "Alarm eşiği"], color=["#12877f", "#cc6339"])
    st.subheader("Kare sonuçları")
    only_alerts = st.checkbox("Yalnızca alarm verilen kareleri göster")
    st.dataframe(candidates if only_alerts else table, hide_index=True)
    st.download_button("Tüm sonuçları CSV olarak indir", table.to_csv(index=False).encode("utf-8-sig"),
                       "anomali_sonuclari.csv", "text/csv")


st.set_page_config(page_title="Video anomali tespiti", page_icon="🎞️", layout="wide")
st.title("Video anomali tespiti")
st.caption("Sabit kamera kayıtlarında normal hareketten sapan kareleri incele.")
if st.button("Sentetik örneği çalıştır"):
    with st.spinner("Örnek analiz ediliyor…"):
        try:
            load_demo()
        except (OSError, ValueError, cv2.error) as error:
            st.error(f"Örnek çalıştırılamadı. {error}")

with st.form("video_upload_form"):
    normal_column, test_column = st.columns(2)
    with normal_column:
        st.subheader("Normal kayıtlar")
        normal = st.file_uploader("Normal eğitim videoları", type=FORMATS, accept_multiple_files=True)
        validation = st.file_uploader("Normal doğrulama videoları", type=FORMATS, accept_multiple_files=True)
        st.caption("Eğitim ve doğrulama için ayrı kayıtlar seç.")
    with test_column:
        st.subheader("Test kaydı")
        test = st.file_uploader("Analiz edilecek video", type=FORMATS)
        st.caption("Aynı kamera açısı ve kare hızıyla çekilmiş kısa klipler kullan.")
    submitted = st.form_submit_button("Eğit ve analiz et", type="primary")

if submitted:
    st.session_state.pop("analysis", None)
    if not normal or not validation or test is None:
        st.warning("En az bir eğitim videosu, bir doğrulama videosu ve bir test videosu yükle.")
    else:
        with st.spinner("Model eğitiliyor ve test videosu analiz ediliyor…"):
            try:
                with local_videos([*normal, *validation, test]) as paths:
                    model, threshold = train_from_paths(paths[:len(normal)], paths[len(normal):-1])
                    table = analyze(paths[-1], model, threshold)
                st.session_state.analysis = (test.name, table)
            except (OSError, ValueError, cv2.error) as error:
                st.error(f"Analiz tamamlanamadı. {error}")

if "analysis" in st.session_state:
    show_results(*st.session_state.analysis)
