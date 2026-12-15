"""Local, synthetic credit risk lab."""
import streamlit as st
import pandas as pd
from src.prediction import PRESETS, MODEL, MONTHS, RiskModel, features, LABELS
from src.views import STYLE, num, summary, history, waterfall
from src.llm import summarize
from src.retrieval import Library

st.set_page_config(page_title="Kredi riski analizi", layout="wide")


@st.cache_resource
def load_model(version):
    return RiskModel()


@st.cache_resource
def load_library():
    return Library()


def html(text):
    st.markdown(text, unsafe_allow_html=True)


html(STYLE)
html('<div class="brand"><i><svg aria-hidden="true" viewBox="0 0 32 32" width="30" height="30"><path d="M1 5H14V15H23V26H31" stroke="currentColor" stroke-width="4" fill="none"/><path d="M1 15H9V26H17" stroke="currentColor" stroke-width="4" fill="none"/></svg></i> RİSK LAB<span class="meta"> /　Kredi kartları</span><span class="dot">● Yerel çalışma</span></div>')
left, right = st.columns([1.65,1])
with left:
    html('<div class="headline" role="heading" aria-level="1">Kredi riski analizi</div><div class="sub">Tayvan · Nisan – Eylül 2005 · Sentetik senaryo</div>')
with right:
    scenario = st.selectbox("Örnek senaryo", list(PRESETS))
limit, bills, paid, status = PRESETS[scenario]
with st.expander("Senaryoyu düzenle"):
    st.caption("Tutarlar Yeni Tayvan doları (NT$). Pozitif durum kodu gecikme ayını gösterir. −2, −1 ve 0 modelde ayrı kodlardır. Gerçek kişi verisi girmeyin.")
    limit = st.number_input("Kart limiti (NT$)", 10000, 1000000, limit, 1000, key=scenario+"limit")
    data = pd.DataFrame({"Ay": MONTHS, "Ekstre": bills, "Ödeme": paid, "Durum": status})
    field = st.column_config.NumberColumn
    edited = st.data_editor(data, hide_index=True, disabled=["Ay"], key=scenario+"months",
                            column_config={"Ekstre": field(required=True,step=1),
                                           "Ödeme": field(required=True,min_value=0,step=1),
                                           "Durum": field(required=True,min_value=-2,max_value=8,step=1)})
    bills, paid, status = [edited[c].tolist() for c in ["Ekstre","Ödeme","Durum"]]
    st.caption("Sabit profil kodları · Yaş 35 · SEX 2 · EDUCATION 2 · MARRIAGE 2")
if not MODEL.exists():
    st.error("Model bulunamadı. README adımlarını izleyerek notebook'tan yerel modeli oluşturun.")
    st.stop()
try:
    frame = features(limit, bills, paid, status)
    score, base, ranked = load_model(MODEL.stat().st_mtime_ns).explain(frame)
except (TypeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

a,b = st.columns([1,1.45])
with a:
    html(summary(score, limit, bills, paid, status))
with b:
    html(waterfall(base, ranked, score))
    with st.expander("Tüm katkıları incele"):
        st.dataframe(pd.DataFrame([(LABELS.get(k,k),k,round(v*100,4)) for k,v in ranked],
                                  columns=["Değişken","Kod","Yüzde puan"]), hide_index=True)
c,d = st.columns([1.18,1])
with c:
    html(history(bills, paid))
with d:
    with st.container(border=False):
        html('<div class="report"><div class="tt">Türkçe senaryo raporu</div><div class="sub">Bilge-embedding-1B　·　Qwen3 8B　·　Ollama</div></div>')
        top = [(LABELS.get(k,k),v) for k,v in ranked[:3]]
        facts = "\n".join(f"{name}  {v*100:+.2f} puan" for name,v in top)
        st.text(facts)
        key = (scenario,tuple(frame.iloc[0]),score)
        if st.session_state.get("scenario_key") != key:
            st.session_state.scenario_key = key
            st.session_state.pop("report",None)
        direction = "artırdı" if top[0][1] > 0 else "azalttı" if top[0][1] < 0 else "değiştirmedi"
        insight = (f"En büyük katkı {top[0][0].lower()} değişkeninden geldi. "
                   f"Bu değişken skoru {num(abs(top[0][1])*100,2)} yüzde puan {direction}.")
        if st.button("Yerel rapor oluştur", type="primary",width="stretch"):
            notes, answer, issue = [], "", ""
            with st.spinner("Bilge proje notlarını arıyor…"):
                try:
                    notes = load_library().search(" ".join(name for name,v in top))
                except Exception as exc:
                    issue = f"Bilge yüklenemedi ({type(exc).__name__}). Yerel model kurulumunu kontrol edin."
            if notes:
                with st.spinner("Qwen ilgili açıklamayı seçiyor…"):
                    try:
                        effects = ", ".join(name + (" artırdı" if v>0 else " azalttı" if v<0 else " değiştirmedi") for name,v in top)
                        answer = summarize(effects, notes)
                    except (OSError, ValueError, KeyError):
                        issue = "Qwen özeti alınamadı. Ollama ve qwen3:8b kurulumunu kontrol edin."
            st.session_state.report = notes, answer, issue
        if "report" in st.session_state:
            notes, answer, issue = st.session_state.report
            st.write(insight)
            if issue:
                st.warning(issue)
            if answer:
                st.caption("Qwen’in seçtiği proje notu · Yorum hatalı olabilir. Katkıları grafikten doğrulayın.")
                st.write(answer)
            sources = "\n\n".join(f"{title} — {body}" for title, body in notes)
            if sources:
                with st.expander("Bilge’nin bulduğu proje notları"):
                    st.text(sources)
            report = f"Sentetik eğitim örneği · {scenario}\nSkor %{num(score*100)} · Referans %{num(base*100,2)}\nEn büyük üç SHAP katkısı\n{facts}\n{insight}\n\n{issue or 'Qwen’in seçtiği proje notu (doğrulanmalıdır)'}\n{answer}\n\n{sources}\nKredi kararı için kullanılamaz."
            st.download_button("Raporu indir", report.encode("utf-8-sig"),"senaryo.txt","text/plain")
        else:
            st.caption("Bilge ilgili proje notlarını bulur. Qwen değişken adlarına ve katkı yönlerine göre bir açıklama seçer. İlk yükleme zaman alabilir.")
st.caption("Eğitim demosu · Skor kalibre edilmedi. SHAP model davranışını açıklar. Gerçek kredi kararlarında kullanılamaz.")
with st.expander("Model performansı ve sınırlar"):
    st.write("Testte 995 temerrüdün 362’si tespit edildi. Model 633 vakayı kaçırdı ve 205 yanlış alarm verdi. Doğruluk %81,38, temerrüt sınıfında recall %36,38.")
    st.write("Tarihsel Tayvan verisi Türkiye için doğrulanmadı. Model demografik değişkenler içeriyor. Gruplar arası adalet testi yapılmadı. Örnek senaryolar, kaydedilmiş modelin davranışını incelemek içindir.")
