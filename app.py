import streamlit as st
from rag_engine import create_rag_engine

# 1. Konfigurácia stránky
st.set_page_config(
    page_title="CafeCentral | Sémantický AI Asistent",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Vlastný kaviarenský dizajn (CSS)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

    /* Hlavné pozadie a písmo */
    .stApp {
        background-color: #FAF7F2;
        color: #2C1E16;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Skrytie štandardného horného pásika Streamlit */
    header[data-testid="stHeader"] {
        background-color: rgba(250, 247, 242, 0.8);
    }

    /* Bočný panel (Sidebar) */
    section[data-testid="stSidebar"] {
        background-color: #EFE8DD;
        border-right: 1px solid #DFD3C3;
    }

    /* Hlavička / Hero sekcia */
    .hero-card {
        background: linear-gradient(135deg, #2C1E16 0%, #4A3222 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        color: #FAF7F2;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 25px rgba(44, 30, 22, 0.12);
    }
    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        color: #F5E6D3;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #D7C4B0;
        margin: 0;
        font-weight: 400;
    }

    /* Štatistické kartičky (Metriky) */
    .metric-box {
        background-color: #FFFFFF;
        border: 1px solid #E8DFD3;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        text-align: left;
        box-shadow: 0 4px 12px rgba(44, 30, 22, 0.04);
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #8C7362;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #2C1E16;
    }

    /* Karta s odpoveďou AI */
    .answer-card {
        background-color: #FFFFFF;
        border-left: 5px solid #9C6644;
        border-top: 1px solid #E8DFD3;
        border-right: 1px solid #E8DFD3;
        border-bottom: 1px solid #E8DFD3;
        border-radius: 14px;
        padding: 1.6rem 1.8rem;
        margin-top: 1rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(44, 30, 22, 0.06);
        line-height: 1.65;
        font-size: 1.03rem;
        color: #2C1E16;
    }
    .answer-header {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #9C6644;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }

    /* Štýlové tlačidlá */
    .stButton > button {
        background-color: #7F5539;
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.6rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        transition: all 0.2s ease;
        box-shadow: 0 4px 10px rgba(127, 85, 57, 0.2);
    }
    .stButton > button:hover {
        background-color: #5E3D28;
        color: #FFFFFF;
        transform: translateY(-1px);
    }

    /* Input polia */
    .stTextInput > div > div > input, .stSelectbox > div > div {
        background-color: #FFFFFF;
        border-radius: 10px;
        border: 1px solid #D5C7B8;
        color: #2C1E16;
    }
</style>
""", unsafe_allow_html=True)

# 3. Inicializácia RAG enginu
@st.cache_resource
def init_system():
    return create_rag_engine()

# 4. Bočný panel (Sidebar)
with st.sidebar:
    st.markdown("### ☕ CafeCentral AI")
    st.caption("Hybridný sémantický RAG systém prepájajúci OWL/Turtle znalostný graf s internou dokumentáciou.")
    
    st.markdown("---")
    st.markdown("**Architektúra systému**")
    st.markdown("""
    - **Ontológia:** `kaviaren.ttl` (RDFLib)
    - **Dokumenty:** `data_pdf/` (10 súborov)
    - **Vektorový index:** LlamaIndex
    - **Jazykový model:** Ollama (`llama3.2`)
    """)
    
    st.markdown("---")
    st.markdown("**Stav systému**")
    st.success("● Lokálny režim aktívny")

# 5. Hlavná hlavička stránky (Hero Banner)
st.markdown("""
<div class="hero-card">
    <h1 class="hero-title">CafeCentral — Sémantický Asistent</h1>
    <p class="hero-subtitle">Inteligentné vyhľadávanie nad ontológiou prevádzky a prevádzkovou dokumentáciou</p>
</div>
""", unsafe_allow_html=True)

# Načítanie dát s indikátorom
try:
    with st.spinner("Pripravujem znalostný graf a vektorovú databázu..."):
        query_engine, ontology_preview = init_system()
except Exception as e:
    st.error(f"Chyba pri inicializácii: {e}")
    st.stop()

# 6. Prehľadové karty (Metriky projektu)
pocet_trojic = len(ontology_preview.splitlines())
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Ontológia</div>
        <div class="metric-value">{pocet_trojic} faktov</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-box">
        <div class="metric-label">Dokumentácia</div>
        <div class="metric-value">10 PDF súborov</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-box">
        <div class="metric-label">LLM Engine</div>
        <div class="metric-value">Llama 3.2 (Local)</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-box">
        <div class="metric-label">Režim vyhľadávania</div>
        <div class="metric-value">Graph + Vector</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 7. Sekcia pre dopytovanie
st.markdown("### Opýtajte sa na prevádzku, ponuku alebo objednávky")

ukazkove_otazky = [
    "Kto v kaviarni CafeCentral pracuje ako barista, kto ako čašníčka a kto je manažér?",
    "Kto pripravuje Cappuccino, aké ingrediencie používa a na akú teplotu sa šľahá mlieko?",
    "Pri akom stole sedí Marek, čo si objednal a akým spôsobom platil?",
    "Ktoré nápoje v ponuke CafeCentral neobsahujú žiadne alergény a sú vhodné pre vegánov?",
    "Aké sú otváracie hodiny kaviarne CafeCentral počas týždňa a cez víkend?"
]

vybrana = st.selectbox("Vyberte pripravený scenár alebo napíšte vlastnú otázku nižšie:", ["— Vyberte vzorovú otázku —"] + ukazkove_otazky)
predvoleny_text = "" if vybrana == "— Vyberte vzorovú otázku —" else vybrana

otazka = st.text_input("Vaša otázka:", value=predvoleny_text, placeholder="Napr. Kto je manažér kaviarne a za čo zodpovedá?")

if st.button("Vyhľadať odpoveď") and otazka.strip():
    with st.spinner("Analyzujem ontológiu kaviaren.ttl a prehľadávam PDF dokumenty..."):
        response = query_engine.query(otazka)
        
        # Karta s odpoveďou
        st.markdown(f"""
        <div class="answer-card">
            <div class="answer-header">✦ Odpoveď asistenta CafeCentral</div>
            {response.response}
        </div>
        """, unsafe_allow_html=True)
        
        # Zdroje a ontológia vedľa seba v záložkách
        tab1, tab2 = st.tabs(["📄 Použité zdroje z PDF", "🕸️ Kontext z ontológie (kaviaren.ttl)"])
        
        with tab1:
            for i, node in enumerate(response.source_nodes, 1):
                subor = node.metadata.get("file_name", "Neznámy súbor")
                skore = round(node.score, 3) if node.score else "N/A"
                with st.container(border=True):
                    st.markdown(f"**{i}. Dokument:** `{subor}`  |  **Zhoda:** `{skore}`")
                    st.caption(node.text[:400] + "...")
                    
        with tab2:
            st.caption("Tieto štruktúrované vzťahy boli extrahované z WebProtégé ontológie a poskytnuté modelu:")
            st.code(ontology_preview, language="text")
else:
    # V rozložení bez položenej otázky je stále dostupný náhľad ontológie
    with st.expander("🕸️ Zobraziť štruktúru načítanej ontológie (kaviaren.ttl)"):
        st.code(ontology_preview, language="text")