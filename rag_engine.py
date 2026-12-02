import os
import glob
from pypdf import PdfReader
from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL
from llama_index.core import (
    Document,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage,
    PromptTemplate,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Definícia základného menného priestoru (URI) ontológie kaviarne
KAV = Namespace("http://www.semanticweb.org/kaviaren/ontologies/2026/10/kaviaren#")


def _clean(val):
    """Očistí URI adresy ontologii (ponechá iba názov entity za '#' alebo '/') a literály prevedie na text."""
    return str(val) if isinstance(val, Literal) else str(val).split("#")[-1].split("/")[-1]


def load_clean_pdfs(pdf_dir="data_pdf"):
    """Prečíta text zo všetkých PDF súborov pomocou pypdf a vráti zoznam dokumentov pre LlamaIndex."""
    docs = []
    for path in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
        text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages).strip()
        if text:
            docs.append(Document(text=text, metadata={"file_name": os.path.basename(path)}))
    return docs


def load_ontology_facts(ttl_path="kaviaren.ttl"):
    """Načíta triedy, hierarchiu, vzťahy, inštancie aj prepočítané objednávky v kompaktnom tvare."""
    g = Graph()
    g.parse(ttl_path, format="ttl")
    facts = []

    # 1. Triedy a ich hierarchia (podtriedy)
    for cls in g.subjects(RDF.type, OWL.Class):
        c_name = _clean(cls)
        if c_name and not c_name.startswith("N"):
            parents = [_clean(p) for p in g.objects(cls, RDFS.subClassOf) if not _clean(p).startswith("N")]
            if parents:
                facts.append(f"TRIEDA: {c_name} (podtrieda: {', '.join(parents)})")
            else:
                facts.append(f"TRIEDA: {c_name}")

    # 2. Vzťahy (ObjectProperty) a atribúty (DatatypeProperty)
    obj_props = sorted({_clean(p) for p in g.subjects(RDF.type, OWL.ObjectProperty) if not _clean(p).startswith("N")})
    data_props = sorted({_clean(p) for p in g.subjects(RDF.type, OWL.DatatypeProperty) if not _clean(p).startswith("N")})
    if obj_props:
        facts.append(f"VZŤAHY V ONTOLÓGII: {', '.join(obj_props)}")
    if data_props:
        facts.append(f"ATRIBÚTY V ONTOLÓGII: {', '.join(data_props)}")

    # 3. Všetci jedinci (inštancie) a ich priradenie do tried (okrem už spracovaných objednávok)
    ignored_types = {"Class", "ObjectProperty", "DatatypeProperty", "Ontology", "NamedIndividual"}
    for subj in sorted(set(g.subjects(RDF.type, None)), key=_clean):
        s_name = _clean(subj)
        if not s_name or s_name.startswith("N"):
            continue
        types = [_clean(t) for t in g.objects(subj, RDF.type) if _clean(t) not in ignored_types and not _clean(t).startswith("N")]
        if types:
            facts.append(f"INŠTANCIA: {s_name} -> {', '.join(sorted(set(types)))}")

    # 4. Konkrétne doménové väzby (ceny, ingrediencie, alergény, príprava, sedenie)
    for s, p, o in g:
        subj, pred, obj = _clean(s), _clean(p), _clean(o)
        if not subj or not pred or not obj or subj.startswith("N") or obj.startswith("N"):
            continue
        if pred == "maCenu":
            facts.append(f"CENA: {subj} = {float(obj):.2f} EUR")
        elif pred in {"pracujeV", "pripravuje", "pouzivaIngredienciu", "obsahujeAlergen", "sediPri"}:
            facts.append(f"VÄZBA: {subj} -> {pred} -> {obj}")

    # 5. Prepočítané zhrnutia objednávok (presné sumy a spôsob platby)
    for zak in g.subjects(KAV.objednal, None):
        stol = next((_clean(s) for s in g.objects(zak, KAV.sediPri)), "neznámy stôl")
        for obj in g.objects(zak, KAV.objednal):
            polozky, suma = [], 0.0
            for p in g.objects(obj, KAV.obsahuje):
                c = float(next(g.objects(p, KAV.maCenu), 0.0))
                suma += c
                polozky.append(f"{_clean(p)} ({c:.2f} EUR)")

            platba = next(g.objects(obj, KAV.maPlatbu), None)
            typ = next((_clean(t) for t in g.objects(platba, RDF.type) if _clean(t) in ["Hotovost", "PlatobnaKarta"]), "neznáma") if platba else "neznáma"
            facts.append(f"OBJEDNÁVKA: {_clean(zak)} (stôl {stol}) – {', '.join(polozky)}, spolu {suma:.2f} EUR, platba: {typ}")

    return sorted(set(facts))


def create_rag_engine(pdf_dir="data_pdf", ttl_path="kaviaren.ttl", persist_dir="storage_clean_pdf"):
    """Inicializuje lokálne modely, načíta ontológiu aj vektorový index a vráti hotový query_engine."""
    Settings.llm = Ollama(
        model="llama3.2",
        request_timeout=180.0,
        context_window=8192,  
        temperature=0.0,
        additional_kwargs={"num_predict": 200},
    )
    Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small", device="cpu")
    Settings.chunk_size = 450
    Settings.chunk_overlap = 50

    ontology_text = "\n".join(load_ontology_facts(ttl_path))

    if os.path.exists(persist_dir):
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))
    else:
        index = VectorStoreIndex.from_documents(load_clean_pdfs(pdf_dir))
        index.storage_context.persist(persist_dir=persist_dir)

    qa_template = PromptTemplate(
        "Si presný asistent kaviarne CafeCentral. Odpovedaj v spisovnej slovenčine (max 3 vety).\n"
        "Dodržiavaj striktne fakty z ONTOLÓGIE a DOKUMENTOV. Nikdy nezamieňaj mená a role!\n\n"
        f"=== ONTOLÓGIA KAVIARNE (kaviaren.ttl) ===\n{ontology_text}\n\n"
        "=== TEXT Z PDF DOKUMENTOV ===\n{context_str}\n\n"
        "Otázka: {query_str}\n"
        "Odpoveď:"
    )

    query_engine = index.as_query_engine(
        similarity_top_k=3,
        response_mode="compact",
        text_qa_template=qa_template,
    )
    return query_engine, ontology_text