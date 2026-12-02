# ☕ CafeCentral — Lokálny Ontologický RAG Systém

Tento projekt implementuje lokálny **Retrieval-Augmented Generation (RAG)** systém pre doménu kaviarne **CafeCentral**, ktorý prepája sémantické znalosti z OWL/Turtle ontológie (`kaviaren.ttl`) s neštruktúrovanými údajmi z 10 interných PDF dokumentov. Celý systém beží 100 % lokálne bez potreby platených externých API kľúčov.

## Architektúra systému
1. **Spracovanie ontológie (`rdflib`):** Načítanie súboru `kaviaren.ttl`, extrakcia hierarchie tried, vzťahov medzi entitami (zamestnanci, zákazníci, produkty, stoly) a automatický prepočet cien objednávok.
2. **Extrakcia a indexovanie PDF (`pypdf` + `LlamaIndex`):** Čítanie 10 prevádzkových PDF dokumentov zo zložky `data_pdf/`, rozdelenie na textové bloky a vytvorenie perzistentného vektorového indexu (`storage_clean_pdf/`).
3. **Viacjazyčné embeddingy (`HuggingFace`):** Lokálny model `intfloat/multilingual-e5-small` (spúšťaný na CPU pre úsporu grafickej pamäte) na sémantické vyhľadávanie v slovenskom jazyku.
4. **Lokálny jazykový model (`Ollama`):** Model `llama3.2` spúšťaný lokálne, ktorý kombinuje extrahované fakty z ontológie s najrelevantnejšími úsekmi z PDF dokumentov.
5. **Používateľské rozhranie (`Streamlit`):** Webová aplikácia s kaviarenským vizuálnym dizajnom, metrikami systému, predpripravenými testovacími scenármi a náhľadom zdrojových dokumentov i trojíc z ontológie.

## Štruktúra projektu
- `data_pdf/` — Priečinok obsahujúci 10 doménových PDF dokumentov kaviarne CafeCentral (ponuka nápojov a dezertov, receptúry, alergény, tím zamestnancov, platobné podmienky, záznamy objednávok, hygienický poriadok atď.).
- `kaviaren.ttl` — Doménová ontológia kaviarne vytvorená vo formáte Turtle (RDF/OWL).
- `rag_engine.py` — Backend logika načítania ontológie, extrakcie PDF cez `pypdf`, tvorby vektorového indexu a spracovania hybridných dopytov (`OntologyRAG`).
- `app.py` — Grafické webové rozhranie postavené na frameworku Streamlit.
- `storage_clean_pdf/` — Automaticky vygenerovaný lokálny priečinok s uloženým vektorovým indexom pre rýchle opakované spúšťanie.

## Požiadavky a inštalácia

### 1. Príprava lokálneho LLM (Ollama)
Nainštalujte nástroj [Ollama](https://ollama.com) a stiahnite model `llama3.2`:
```bash
ollama pull llama3.2