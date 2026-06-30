"""
generate_educational_corpus.py
================================
Extrait des sections de manuels OpenStax depuis des PDF téléchargés
localement (licence CC BY) et produit deux types de résultats :

1. ÉVALUATION PAR SECTION (CONFIG['SECTIONS']) :
   pour chaque section, génère Version A (aléatoire), Version B (RST),
   Version C (ordre original) + scores de cohérence + paires d'évaluation.

2. DOCUMENTS COMPOSITES PAR THÈME (CONFIG['THEMES']) :
   regroupe des paragraphes venant de PLUSIEURS sources traitant du
   même sujet (ex: 3 manuels sur la photosynthèse), produit :
     - Version A (mélange aléatoire des paragraphes de toutes les sources)
     - Version B (réordonnancement RST du système)
   et exporte chaque version en document HTML mis en forme + PDF
   (badges de relation RST entre paragraphes, source d'origine indiquée).
   Pas de "Version C" ici : il n'existe pas d'ordre original unique
   quand les paragraphes proviennent de documents différents.

PRÉREQUIS :
  1. Télécharger 1 ou plusieurs manuels PDF depuis https://openstax.org
     (bouton "Download a PDF" sur la page de chaque livre, gratuit, CC BY)
  2. Placer les PDF dans PDF_DIR (par défaut : 'openstax_pdfs/')
  3. Renseigner les pages de chaque section dans CONFIG['SECTIONS']
     et/ou regrouper des sections par thème dans CONFIG['THEMES']
     (numéro de page de début/fin tel qu'affiché dans le PDF)

Sortie :
  data/educational_corpus/
      articles_raw.json          ← sections brutes segmentées (ordre original)
      version_A_random.json      ← ordre aléatoire (par section)
      version_B_rst.json         ← ordre RST prédit (par section)
      version_C_original.json    ← ordre original OpenStax (référence, par section)
      evaluation_pairs.json      ← paires pour évaluateurs (A vs B vs C, par section)
      themes/<theme>_version_A.html / .pdf   ← document composite mélangé
      themes/<theme>_version_B.html / .pdf   ← document composite réordonné RST

CONVERSION PDF :
  Le script tente d'utiliser pdfkit (wkhtmltopdf) pour convertir le HTML
  en PDF. Si wkhtmltopdf n'est pas installé, le HTML est généré quand
  même et un message explique comment installer l'outil ou ouvrir le
  HTML dans un navigateur puis "Imprimer → PDF".
"""

import json
import random
import pickle
import re
import os
import html
import shutil
import torch
import numpy as np
from pathlib import Path
from collections import Counter

try:
    import pdfplumber
except ImportError:
    os.system("pip install pdfplumber --break-system-packages")
    import pdfplumber

try:
    import pdfkit
    PDFKIT_AVAILABLE = True
except ImportError:
    PDFKIT_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    os.system("pip install sentence-transformers --break-system-packages")
    try:
        from sentence_transformers import SentenceTransformer
        SBERT_AVAILABLE = True
    except ImportError:
        SBERT_AVAILABLE = False

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'PDF_DIR': 'openstax_pdfs',   # dossier contenant les PDF OpenStax téléchargés

    # MODE AUTOMATIQUE : si True, le script scanne TOUS les PDF présents
    # dans PDF_DIR, détecte automatiquement les sections (par taille de
    # police des titres) et traite chacune d'elles (S0/S1/S2/S3).
    # Aucune configuration manuelle de CONFIG['SECTIONS'] nécessaire.
    # Si False, seules les sections listées dans CONFIG['SECTIONS'] sont
    # traitées (mode manuel, contrôle fin).
    'AUTO_SCAN': True,

    # Limite de sécurité : nombre max de sections détectées par PDF.
    # None = aucune limite (traite tout le document, peut être long sur
    # un manuel de 1000+ pages : potentiellement 50-150+ sections).
    'MAX_SECTIONS_PER_PDF': None,

    # Sections à extraire MANUELLEMENT (ignoré si AUTO_SCAN=True) :
    # (nom_lisible, fichier_pdf, page_debut, page_fin)
    # Les numéros de page sont ceux affichés DANS le PDF (pas le numéro
    # de page du lecteur, qui inclut souvent la couverture/préface en décalage).
    'SECTIONS': [
        # ('Cell Structure',          'biology_2e.pdf',        45,  52),
        # ('Photosynthesis',          'biology_2e.pdf',        201, 210),
        # ('DNA Replication',         'biology_2e.pdf',        330, 338),
        # ('Algorithms Intro',        'intro_cs.pdf',          12,  20),
        # ('Newtonian Mechanics',     'university_physics_1.pdf', 88, 96),
        # --- décommente / complète avec tes propres PDF et pages (mode manuel) ---
    ],

    # Documents composites multi-sources, même thème.
    # Chaque thème regroupe plusieurs (fichier_pdf, page_debut, page_fin)
    # traitant du MÊME SUJET dans des manuels/cours différents.
    # Les paragraphes de toutes les sources sont fusionnés en un seul pool,
    # puis mélangés (Version A) ou réordonnés par RST (Version B).
    #
    # Format : { 'Nom du thème': [(fichier_pdf, page_debut, page_fin), ...] }
    #
    # Exemple :
    # 'THEMES': {
    #     'Photosynthesis': [
    #         ('biology_2e.pdf',          201, 206),
    #         ('concepts_of_biology.pdf', 150, 154),
    #         ('ap_biology.pdf',          88,  92),
    #     ],
    # },
    'THEMES': {
        # --- complète avec tes propres PDF et pages ---
    },

    'MIN_WORDS':       40,    # paragraphe minimum
    'MAX_WORDS':       200,   # paragraphe maximum
    'MIN_PARAGRAPHS':  5,     # minimum paragraphes par section
    'MAX_PARAGRAPHS':  10,    # maximum paragraphes à garder

    # Pour les THEMES, on accepte plus de paragraphes par source car ils
    # seront fusionnés (le pool final peut dépasser MAX_PARAGRAPHS).
    'THEME_MAX_PARAGRAPHS_PER_SOURCE': 6,
    'THEME_MIN_TOTAL_PARAGRAPHS':      4,

    'MODEL_PATH':      'deberta_rst_model',
    'MAX_LENGTH':      128,
    'SEUIL_MARKER':    0.60,
    'SEUIL_EDU':       0.60,

    # Baseline S2 : ordonnancement par similarité sémantique (Sentence-BERT)
    'SBERT_MODEL_NAME': 'all-MiniLM-L6-v2',

    'OUTPUT_DIR':      'data/educational_corpus',
    'THEMES_SUBDIR':   'themes',   # sous-dossier pour les documents composites
    'SEED':            42,

    # Chemin vers wkhtmltopdf si non présent dans le PATH système
    # (laisser None si 'wkhtmltopdf' est accessible directement)
    'WKHTMLTOPDF_PATH': None,
}

random.seed(CONFIG['SEED'])

# ============================================================================
# MARQUEURS DISCURSIFS
# ============================================================================

MARQUEURS = {
    'elaboration-additional': [
        'Furthermore', 'Moreover', 'In addition', 'Additionally', 'Also'
    ],
    'elaboration-attribute': [
        'For example', 'For instance', 'Such as', 'Namely', 'Specifically'
    ],
    'causal-cause': [
        'Because', 'Since', 'Due to', 'As a result of', 'Owing to'
    ],
    'causal-result': [
        'Therefore', 'Thus', 'Hence', 'Consequently', 'As a result'
    ],
    'adversative-antithesis': [
        'However', 'Nevertheless', 'Nonetheless', 'But', 'Yet'
    ],
    'adversative-concession': [
        'Although', 'Even though', 'Despite', 'Admittedly'
    ],
    'comparison-contrast': [
        'Similarly', 'Likewise', 'In contrast', 'On the other hand'
    ],
    'temporal-sequence': [
        'First', 'Then', 'Next', 'Finally', 'Subsequently', 'Afterwards'
    ],
    'purpose-goal': [
        'In order to', 'So that', 'To achieve', 'With the aim of'
    ],
    'context-background': [
        'Historically', 'Traditionally', 'Originally', 'In the past'
    ],
    'restatement-partial': [
        'In other words', 'That is', 'In summary', 'To summarize'
    ],
}


def detect_marker(text):
    text_lower = text.strip().lower()
    for relation, markers in MARQUEURS.items():
        for marker in sorted(markers, key=len, reverse=True):
            pattern = rf'^{re.escape(marker.lower())}[,\s]'
            if re.match(pattern, text_lower):
                conf = min(0.95, 0.70 + len(marker) * 0.02)
                return relation, conf, marker
    return None, 0.0, None


def clean_text(text):
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\{\{.*?\}\}', '', text)
    text = ' '.join(text.split())
    return text.strip()


def count_words(text):
    return len(text.split())


# ============================================================================
# EXTRACTION OPENSTAX (PDF LOCAL)
# ============================================================================

def extract_text_from_pages(pdf_path, page_start, page_end):
    """Extrait le texte brut des pages [page_start, page_end] (1-indexées,
    numéros affichés dans le PDF) avec pdfplumber."""
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        start = max(1, page_start)
        end = min(n_pages, page_end)
        for i in range(start - 1, end):
            page_text = pdf.pages[i].extract_text() or ''
            text_parts.append(page_text)
    return '\n'.join(text_parts)


def segment_into_paragraphs(raw_text, min_words, max_words, max_para):
    """Découpe un texte brut en paragraphes valides (40-200 mots typiquement).

    Stratégie en deux temps :
    1. Essai par blocs séparés par une ligne vide (\\n\\s*\\n). Fonctionne
       pour les PDF où pdfplumber préserve les sauts de paragraphe.
    2. Si cela produit trop peu de blocs valides (cas fréquent : pdfplumber
       aplatit tout en un flux de lignes sans ligne vide détectable),
       fallback : on nettoie le texte en un flux continu, on découpe en
       phrases, puis on regroupe des phrases consécutives jusqu'à
       atteindre [min_words, max_words] — ce qui reconstitue des
       "paragraphes" de taille pédagogique même sans repère typographique.
    """
    cleaned_full = _clean_pdf_text(raw_text)

    # --- Tentative 1 : blocs séparés par ligne vide ---
    blocks = re.split(r'\n\s*\n', raw_text)
    valid = []
    for block in blocks:
        text = _clean_pdf_text(' '.join(block.split()))
        if not text or _looks_like_noise(text):
            continue
        n = count_words(text)
        if min_words <= n <= max_words:
            valid.append(text)

    if len(valid) >= 2:
        return valid[:max_para]

    # --- Tentative 2 : regroupement de phrases ---
    # Découpe en phrases : point/!/? suivi d'espace + majuscule (ou fin de texte)
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', cleaned_full)
    sentences = [s.strip() for s in sentences if s.strip()]

    valid = []
    current_words = []
    for sent in sentences:
        if _looks_like_noise(sent):
            continue
        current_words.extend(sent.split())
        n = len(current_words)

        if n >= min_words:
            text = ' '.join(current_words)
            if n <= max_words:
                valid.append(text)
            else:
                # Trop long : on prend les min_words..max_words premiers mots
                valid.append(' '.join(current_words[:max_words]))
            current_words = []

        if len(valid) >= max_para:
            break

    return valid[:max_para]


def _clean_pdf_text(text):
    """Normalise un texte extrait de PDF : espaces multiples, tirets de
    fin de ligne, retours à la ligne."""
    text = text.replace('\n', ' ')
    text = re.sub(r'-\s+', '', text)   # mots coupés en fin de ligne ("photo- synthesis")
    text = re.sub(r'\s+', ' ', text)
    return clean_text(text.strip())


def _looks_like_noise(text):
    """Détecte les fragments probablement non pertinents : légendes de
    figure/tableau, numéros de page isolés, titres courts en majuscules."""
    if re.match(r'^(Figure|Table|FIGURE|TABLE)\s*\d', text):
        return True
    if re.match(r'^\d+(\.\d+)*$', text):
        return True
    if text.isupper() and count_words(text) < 8:
        return True
    return False


def detect_sections_by_font_size(pdf_path, max_pages=None):
    """
    Détecte automatiquement les frontières de section dans un PDF en
    repérant les lignes dont la taille de police est significativement
    plus grande que le corps de texte (heuristique typographique).

    Retourne une liste de tuples (titre_detecte, page_debut, page_fin)
    couvrant tout le document (1-indexé, inclusif).
    """
    with pdfplumber.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        if max_pages:
            n_pages = min(n_pages, max_pages)

        # Passe 1 : collecter toutes les tailles de police pour estimer
        # la taille du corps de texte (la plus fréquente).
        size_counter = Counter()
        for page in pdf.pages[:n_pages]:
            for ch in page.chars:
                size_counter[round(ch['size'], 1)] += 1

        if not size_counter:
            return [("Document entier", 1, n_pages)]

        body_size = size_counter.most_common(1)[0][0]
        # Seuil : un titre est notablement plus grand que le corps de texte
        title_threshold = body_size * 1.25

        # Passe 2 : pour chaque page, regrouper les caractères en lignes
        # (par position verticale 'top' arrondie) et repérer les lignes
        # dont la taille moyenne dépasse le seuil.
        headings = []  # (page_num, texte_titre)

        for page_idx, page in enumerate(pdf.pages[:n_pages]):
            page_num = page_idx + 1
            lines = {}
            for ch in page.chars:
                key = round(ch['top'], 0)
                lines.setdefault(key, []).append(ch)

            for top, chars in sorted(lines.items()):
                avg_size = sum(c['size'] for c in chars) / len(chars)
                if avg_size >= title_threshold:
                    text = ''.join(c['text'] for c in chars).strip()
                    text = re.sub(r'\s+', ' ', text)
                    # Filtrer le bruit : titres trop courts (1-2 car.)
                    # ou trop longs (probablement un paragraphe en gras)
                    if 3 <= len(text) <= 120:
                        headings.append((page_num, text))

    # Construire les sections à partir des frontières détectées
    sections = []
    if not headings:
        return [("Document entier", 1, n_pages)]

    # Dédupliquer les titres consécutifs sur la même page
    dedup = []
    seen = set()
    for page_num, text in headings:
        key = (page_num, text)
        if key not in seen:
            dedup.append((page_num, text))
            seen.add(key)

    for i, (page_num, title) in enumerate(dedup):
        start = page_num
        end = dedup[i + 1][0] if i + 1 < len(dedup) else n_pages
        # Une section doit couvrir au moins 1 page
        end = max(end, start)
        sections.append((title, start, end))

    return sections


def discover_sections(pdf_dir, max_sections_per_pdf=None):
    """
    Scanne tous les fichiers .pdf de pdf_dir, détecte automatiquement
    les sections de chacun (via detect_sections_by_font_size), et
    retourne une liste au même format que CONFIG['SECTIONS'] :
        (nom_section, fichier_pdf, page_debut, page_fin)

    Le nom de section combine le titre détecté et le nom du fichier
    pour rester lisible et traçable même si plusieurs PDF ont des
    titres similaires.
    """
    pdf_dir_path = Path(pdf_dir)
    if not pdf_dir_path.exists():
        print(f"   ❌ Dossier introuvable : {pdf_dir_path}")
        return []

    pdf_files = sorted(pdf_dir_path.glob('*.pdf'))
    if not pdf_files:
        print(f"   ❌ Aucun fichier .pdf trouvé dans {pdf_dir_path}")
        return []

    discovered = []
    for pdf_path in pdf_files:
        print(f"   🔍 Analyse de {pdf_path.name}...")
        try:
            sections = detect_sections_by_font_size(pdf_path)
        except Exception as e:
            print(f"      ❌ erreur lors de la détection ({e}) — fichier ignoré")
            continue

        if max_sections_per_pdf:
            sections = sections[:max_sections_per_pdf]

        print(f"      → {len(sections)} sections détectées")

        for title, start, end in sections:
            section_name = f"{title} [{pdf_path.stem}]"
            discovered.append((section_name, pdf_path.name, start, end, title))

    return discovered


def extract_section(name, pdf_filename, page_start, page_end,
                    pdf_dir, min_words, max_words, min_para, max_para,
                    heading_text=None):
    """Extrait et segmente une section d'un manuel OpenStax PDF local.

    Si heading_text est fourni (titre de section détecté automatiquement),
    il est retiré du début du texte brut avant segmentation, pour éviter
    qu'il ne soit fusionné avec le premier paragraphe.
    """
    pdf_path = Path(pdf_dir) / pdf_filename

    if not pdf_path.exists():
        print(f"   ❌ {name} : fichier introuvable ({pdf_path})")
        return None

    try:
        raw_text = extract_text_from_pages(pdf_path, page_start, page_end)
    except Exception as e:
        print(f"   ❌ {name} : erreur de lecture PDF ({e})")
        return None

    if heading_text:
        # Retire la première occurrence du titre (avec espaces normalisés)
        pattern = re.escape(' '.join(heading_text.split()))
        raw_text = re.sub(pattern, '', raw_text, count=1)

    valid = segment_into_paragraphs(raw_text, min_words, max_words, max_para)

    if len(valid) < min_para:
        print(f"   ⚠️  {name} : seulement {len(valid)} paragraphes valides "
              f"(pages {page_start}-{page_end})")
        return None

    print(f"   ✅ {name} : {len(valid)} paragraphes (pages {page_start}-{page_end})")
    return {
        'topic':       name,
        'source':      'OpenStax (CC BY)',
        'pdf_file':    pdf_filename,
        'pages':       f"{page_start}-{page_end}",
        'paragraphs':  valid[:max_para],
    }


def extract_theme_source(pdf_filename, page_start, page_end, pdf_dir,
                          min_words, max_words, max_para_per_source):
    """Extrait les paragraphes valides d'une source pour un document
    composite thématique. Pas de seuil min_para strict ici : chaque
    paragraphe valide est conservé (jusqu'à max_para_per_source),
    annoté avec sa source d'origine pour traçabilité."""
    pdf_path = Path(pdf_dir) / pdf_filename

    if not pdf_path.exists():
        print(f"      ❌ fichier introuvable ({pdf_path})")
        return []

    try:
        raw_text = extract_text_from_pages(pdf_path, page_start, page_end)
    except Exception as e:
        print(f"      ❌ erreur de lecture PDF ({e})")
        return []

    valid = segment_into_paragraphs(raw_text, min_words, max_words,
                                     max_para_per_source)

    print(f"      ✅ {pdf_filename} (pages {page_start}-{page_end}) : "
          f"{len(valid)} paragraphes")

    source_label = f"{pdf_filename} (p. {page_start}-{page_end})"
    return [
        {'text': text, 'source': source_label}
        for text in valid
    ]


# ============================================================================
# PRÉDICTION RST HYBRIDE
# ============================================================================

def load_model(model_path):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer     = AutoTokenizer.from_pretrained(model_path)
    device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model         = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    with open(Path(model_path) / 'label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    return model, tokenizer, label_encoder, device


def predict_deberta(model, tokenizer, label_encoder, device, text1, text2):
    encoding = tokenizer(
        text1, text2,
        add_special_tokens=True,
        max_length=CONFIG['MAX_LENGTH'],
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids      = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=1)

    top_val, top_idx = torch.topk(probs[0], k=3)
    top3 = [
        (label_encoder.inverse_transform([i.item()])[0], v.item())
        for i, v in zip(top_idx, top_val)
    ]
    return top3[0][0], top3[0][1], top3


def predict_pair_hybrid(para1, para2, model, tokenizer,
                        label_encoder, device):
    """Prédit la relation RST entre deux paragraphes."""
    # S1 : marqueur
    marker_rel, marker_conf, marker = detect_marker(para2)
    if marker_rel and marker_conf > CONFIG['SEUIL_MARKER']:
        return marker_rel, 'S1_marker', marker_conf, marker

    # S2 : boundary EDU
    sent1 = re.split(r'(?<=[.!?])\s+', para1.strip())
    sent2 = re.split(r'(?<=[.!?])\s+', para2.strip())
    edu1  = sent1[-1] if sent1 else para1
    edu2  = sent2[0]  if sent2 else para2

    edu_rel, edu_conf, _ = predict_deberta(
        model, tokenizer, label_encoder, device, edu1, edu2)
    if edu_conf > CONFIG['SEUIL_EDU']:
        return edu_rel, 'S2_edu', edu_conf, None

    # S3 : full context
    full_rel, full_conf, _ = predict_deberta(
        model, tokenizer, label_encoder, device, para1, para2)
    return full_rel, 'S3_full', full_conf, None


# ============================================================================
# ORDONNANCEMENT RST
# ============================================================================

# Relations qui signalent une progression logique pédagogique
PEDAGOGICAL_ORDER = {
    'context-background':      1,   # contexte d'abord
    'elaboration-additional':  2,   # puis élaboration
    'elaboration-attribute':   2,
    'explanation-evidence':    3,   # puis preuves
    'explanation-justify':     3,
    'causal-cause':            4,   # puis causes
    'causal-result':           4,
    'adversative-antithesis':  5,   # puis nuances
    'adversative-concession':  5,
    'comparison-contrast':     5,
    'purpose-goal':            6,   # puis objectifs
    'evaluation-comment':      7,   # puis évaluation
    'restatement-partial':     8,   # résumé en dernier
}


def compute_coherence_score(paragraphs, model, tokenizer,
                             label_encoder, device):
    """
    Calcule un score de cohérence RST pour une séquence de paragraphes.
    Score = moyenne des confiances des prédictions RST entre paires consécutives.
    """
    if len(paragraphs) < 2:
        return 0.0, []

    scores    = []
    relations = []

    for i in range(len(paragraphs) - 1):
        rel, strategy, conf, marker = predict_pair_hybrid(
            paragraphs[i], paragraphs[i+1],
            model, tokenizer, label_encoder, device
        )
        scores.append(conf)
        relations.append({
            'para_from': i,
            'para_to':   i+1,
            'relation':  rel,
            'strategy':  strategy,
            'confidence': round(conf, 3),
            'marker':    marker,
        })

    return float(np.mean(scores)), relations


def order_paragraphs_by_rst(paragraphs, model, tokenizer,
                             label_encoder, device):
    """
    Ordonne les paragraphes selon la logique RST pédagogique.
    Stratégie : greedy — à chaque étape, choisir le paragraphe suivant
    qui maximise la cohérence avec le paragraphe courant.
    """
    if len(paragraphs) <= 1:
        return paragraphs, []

    ordered   = [paragraphs[0]]
    remaining = list(range(1, len(paragraphs)))
    all_rels  = []

    while remaining:
        current    = ordered[-1]
        best_idx   = None
        best_score = -1
        best_rel   = None

        for idx in remaining:
            candidate = paragraphs[idx]
            rel, _, conf, _ = predict_pair_hybrid(
                current, candidate,
                model, tokenizer, label_encoder, device
            )
            # Bonus pédagogique selon le type de relation
            ped_bonus  = PEDAGOGICAL_ORDER.get(rel, 5) / 10.0
            final_score = conf + (0.1 * ped_bonus)

            if final_score > best_score:
                best_score = final_score
                best_idx   = idx
                best_rel   = rel

        ordered.append(paragraphs[best_idx])
        all_rels.append(best_rel)
        remaining.remove(best_idx)

    return ordered, all_rels


# ============================================================================
# BASELINE S2 — ORDONNANCEMENT PAR SIMILARITÉ SÉMANTIQUE (Sentence-BERT)
# ============================================================================

def load_sbert_model(model_name):
    """Charge un modèle Sentence-BERT pour la baseline S2."""
    if not SBERT_AVAILABLE:
        return None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return SentenceTransformer(model_name, device=str(device))


def order_paragraphs_by_similarity(paragraphs, sbert_model):
    """
    Baseline S2 : ordonne les paragraphes par similarité sémantique
    (Sentence-BERT + similarité cosinus), avec une stratégie gloutonne
    identique dans son principe à order_paragraphs_by_rst (S3) — à
    chaque étape, on choisit le paragraphe restant le plus similaire
    au paragraphe courant.

    Cela teste si un simple regroupement par proximité thématique
    suffit à produire un ordre cohérent, sans tenir compte des
    relations rhétoriques (cause, contraste, élaboration, etc.).
    """
    if len(paragraphs) <= 1 or sbert_model is None:
        return list(paragraphs), []

    embeddings = sbert_model.encode(paragraphs, convert_to_numpy=True)

    # Normaliser pour similarité cosinus = produit scalaire
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    embeddings = embeddings / norms

    ordered_idx = [0]
    remaining   = list(range(1, len(paragraphs)))
    sims        = []

    while remaining:
        current_emb = embeddings[ordered_idx[-1]]
        best_idx = None
        best_sim = -2.0

        for idx in remaining:
            sim = float(np.dot(current_emb, embeddings[idx]))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        ordered_idx.append(best_idx)
        sims.append(round(best_sim, 3))
        remaining.remove(best_idx)

    ordered = [paragraphs[i] for i in ordered_idx]
    return ordered, sims


def order_theme_items_by_similarity(items, sbert_model):
    """Variante de order_paragraphs_by_similarity pour items
    {'text': ..., 'source': ...} (mode THEMES)."""
    if len(items) <= 1 or sbert_model is None:
        return list(items), []

    texts = [it['text'] for it in items]
    ordered_texts, sims = order_paragraphs_by_similarity(texts, sbert_model)

    # Reconstituer les items dans le nouvel ordre (texte → item)
    # On suppose les textes uniques ; sinon on retombe sur un mapping par index.
    text_to_item = {}
    for it in items:
        text_to_item.setdefault(it['text'], []).append(it)

    ordered_items = []
    for text in ordered_texts:
        ordered_items.append(text_to_item[text].pop(0))

    return ordered_items, sims


def order_theme_items_by_rst(items, model, tokenizer, label_encoder, device):
    """
    Variante de order_paragraphs_by_rst pour des items au format
    {'text': ..., 'source': ...} (provenant de plusieurs documents).
    Retourne la liste des items réordonnés + la séquence de relations.
    """
    if len(items) <= 1:
        return items, []

    ordered   = [items[0]]
    remaining = list(range(1, len(items)))
    all_rels  = []

    while remaining:
        current_text = ordered[-1]['text']
        best_idx   = None
        best_score = -1
        best_rel   = None

        for idx in remaining:
            candidate_text = items[idx]['text']
            rel, _, conf, _ = predict_pair_hybrid(
                current_text, candidate_text,
                model, tokenizer, label_encoder, device
            )
            ped_bonus   = PEDAGOGICAL_ORDER.get(rel, 5) / 10.0
            final_score = conf + (0.1 * ped_bonus)

            if final_score > best_score:
                best_score = final_score
                best_idx   = idx
                best_rel   = rel

        ordered.append(items[best_idx])
        all_rels.append(best_rel)
        remaining.remove(best_idx)

    return ordered, all_rels


def compute_theme_coherence(items, model, tokenizer, label_encoder, device):
    """Comme compute_coherence_score mais pour items {'text','source'}."""
    if len(items) < 2:
        return 0.0, []

    scores    = []
    relations = []

    for i in range(len(items) - 1):
        rel, strategy, conf, marker = predict_pair_hybrid(
            items[i]['text'], items[i+1]['text'],
            model, tokenizer, label_encoder, device
        )
        scores.append(conf)
        relations.append({
            'para_from': i,
            'para_to':   i+1,
            'relation':  rel,
            'strategy':  strategy,
            'confidence': round(conf, 3),
            'marker':    marker,
        })

    return float(np.mean(scores)), relations


# ============================================================================
# EXPORT HTML / PDF — DOCUMENTS COMPOSITES PAR THÈME
# ============================================================================

RELATION_LABELS_FR = {
    'elaboration-additional': 'Élaboration (ajout)',
    'elaboration-attribute':  'Élaboration (exemple)',
    'causal-cause':           'Cause',
    'causal-result':          'Conséquence',
    'adversative-antithesis': 'Contraste',
    'adversative-concession': 'Concession',
    'comparison-contrast':    'Comparaison',
    'temporal-sequence':      'Séquence temporelle',
    'purpose-goal':           'Objectif',
    'context-background':     'Contexte',
    'restatement-partial':    'Résumé',
}


def render_theme_html(theme_name, items, relations, score, version_label,
                       version_desc):
    """Génère le HTML d'un document composite (Version A ou B) pour un thème."""
    rows = []
    for i, item in enumerate(items):
        text_esc = html.escape(item['text'])
        source_esc = html.escape(item['source'])
        rows.append(
            f'<div class="paragraph">\n'
            f'  <div class="source-tag">Source : {source_esc}</div>\n'
            f'  <p>{text_esc}</p>\n'
            f'</div>'
        )
        if i < len(relations):
            rel = relations[i]
            rel_key = rel['relation'] if isinstance(rel, dict) else rel
            rel_label = RELATION_LABELS_FR.get(rel_key, rel_key or '—')
            conf = rel.get('confidence') if isinstance(rel, dict) else None
            conf_str = f" (confiance {conf:.2f})" if conf is not None else ""
            rows.append(
                f'<div class="relation-badge">↓ {html.escape(rel_label)}'
                f'{conf_str}</div>'
            )

    body = '\n'.join(rows)
    score_str = f"{score:.3f}" if score else "—"

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>{html.escape(theme_name)} — {html.escape(version_label)}</title>
<style>
  body {{
    font-family: Georgia, 'Times New Roman', serif;
    max-width: 760px;
    margin: 40px auto;
    padding: 0 20px;
    line-height: 1.6;
    color: #222;
  }}
  h1 {{ font-size: 1.6em; margin-bottom: 0; }}
  .subtitle {{ color: #666; margin-top: 4px; margin-bottom: 24px; }}
  .meta {{
    background: #f4f4f4;
    border-left: 4px solid #888;
    padding: 10px 14px;
    margin-bottom: 30px;
    font-size: 0.9em;
    color: #444;
  }}
  .paragraph {{ margin-bottom: 4px; }}
  .source-tag {{
    font-size: 0.75em;
    color: #999;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
  }}
  .relation-badge {{
    display: inline-block;
    font-size: 0.8em;
    color: #1a5276;
    background: #eaf2f8;
    border-radius: 4px;
    padding: 2px 10px;
    margin: 6px 0 14px 0;
  }}
  p {{ margin: 0 0 14px 0; text-align: justify; }}
</style>
</head>
<body>
<h1>{html.escape(theme_name)}</h1>
<div class="subtitle">{html.escape(version_label)} — {html.escape(version_desc)}</div>
<div class="meta">
  Score de cohérence (auto, modèle DeBERTa) : {score_str}<br>
  Nombre de paragraphes : {len(items)} &middot; Sources distinctes :
  {len(set(it['source'] for it in items))}
</div>
{body}
</body>
</html>"""


def export_html_and_pdf(html_content, out_path_html):
    """Écrit le fichier HTML et tente une conversion PDF avec pdfkit/wkhtmltopdf."""
    with open(out_path_html, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f"      💾 {out_path_html}")

    out_path_pdf = out_path_html.with_suffix('.pdf')

    wkhtmltopdf_path = CONFIG.get('WKHTMLTOPDF_PATH')
    wkhtmltopdf_found = wkhtmltopdf_path or shutil.which('wkhtmltopdf')

    if not PDFKIT_AVAILABLE:
        print(f"      ⚠️  pdfkit non installé — PDF non généré pour "
              f"{out_path_html.name}")
        print(f"         (pip install pdfkit, + installer wkhtmltopdf)")
        return

    if not wkhtmltopdf_found:
        print(f"      ⚠️  wkhtmltopdf introuvable — PDF non généré pour "
              f"{out_path_html.name}")
        print(f"         Installe-le depuis https://wkhtmltopdf.org/downloads.html "
              f"ou ouvre le HTML dans un navigateur puis 'Imprimer → PDF'.")
        return

    try:
        config = (pdfkit.configuration(wkhtmltopdf=wkhtmltopdf_path)
                  if wkhtmltopdf_path else None)
        if config:
            pdfkit.from_string(html_content, str(out_path_pdf), configuration=config)
        else:
            pdfkit.from_string(html_content, str(out_path_pdf))
        print(f"      💾 {out_path_pdf}")
    except Exception as e:
        print(f"      ⚠️  Conversion PDF échouée pour {out_path_html.name} : {e}")
        print(f"         Le HTML reste disponible — ouvre-le dans un "
              f"navigateur puis 'Imprimer → PDF'.")


def generate_theme_documents(model, tokenizer, label_encoder, device):
    """Pour chaque thème de CONFIG['THEMES'], extrait les paragraphes de
    toutes les sources, génère Version A (mélange) et Version B (RST),
    et exporte chacune en HTML + PDF."""
    if not CONFIG['THEMES']:
        return

    themes_dir = Path(CONFIG['OUTPUT_DIR']) / CONFIG['THEMES_SUBDIR']
    themes_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📑 Génération des documents composites par thème...")

    for theme_name, sources in CONFIG['THEMES'].items():
        print(f"\n   [{theme_name}]")

        pool = []
        for pdf_filename, page_start, page_end in sources:
            pool.extend(extract_theme_source(
                pdf_filename, page_start, page_end, CONFIG['PDF_DIR'],
                CONFIG['MIN_WORDS'], CONFIG['MAX_WORDS'],
                CONFIG['THEME_MAX_PARAGRAPHS_PER_SOURCE']
            ))

        if len(pool) < CONFIG['THEME_MIN_TOTAL_PARAGRAPHS']:
            print(f"   ⚠️  {theme_name} : seulement {len(pool)} paragraphes "
                  f"au total (minimum {CONFIG['THEME_MIN_TOTAL_PARAGRAPHS']}) "
                  f"— thème ignoré.")
            continue

        # Version A : mélange aléatoire de tous les paragraphes (toutes sources)
        pool_shuffled = pool.copy()
        random.shuffle(pool_shuffled)
        score_A, rels_A = compute_theme_coherence(
            pool_shuffled, model, tokenizer, label_encoder, device)
        print(f"      Version A (mélange)  : cohérence = {score_A:.3f}")

        # Version B : réordonnancement RST sur le pool fusionné
        pool_rst, rst_seq = order_theme_items_by_rst(
            pool, model, tokenizer, label_encoder, device)
        score_B, rels_B = compute_theme_coherence(
            pool_rst, model, tokenizer, label_encoder, device)
        print(f"      Version B (RST)      : cohérence = {score_B:.3f} "
              f"({'↑' if score_B > score_A else '↓'} vs A "
              f"{abs(score_B-score_A):.3f})")

        safe_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', theme_name)

        html_A = render_theme_html(
            theme_name, pool_shuffled, rels_A, score_A,
            "Version A", "paragraphes mélangés aléatoirement, multi-sources")
        export_html_and_pdf(html_A, themes_dir / f"{safe_name}_version_A.html")

        html_B = render_theme_html(
            theme_name, pool_rst, rels_B, score_B,
            "Version B", "réordonnancement RST, multi-sources")
        export_html_and_pdf(html_B, themes_dir / f"{safe_name}_version_B.html")

        # Sauvegarder aussi les données brutes (traçabilité)
        theme_json = {
            'theme': theme_name,
            'sources': [f"{f} (p. {s}-{e})" for f, s, e in sources],
            'version_A': {
                'order': 'random_multi_source',
                'coherence_score': round(score_A, 3),
                'items': pool_shuffled,
                'rst_relations': rels_A,
            },
            'version_B': {
                'order': 'rst_multi_source',
                'coherence_score': round(score_B, 3),
                'items': pool_rst,
                'rst_relations': rels_B,
            },
            'delta_B_vs_A': round(score_B - score_A, 3),
        }
        json_path = themes_dir / f"{safe_name}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(theme_json, f, ensure_ascii=False, indent=2)
        print(f"      💾 {json_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("""
============================================================
  GÉNÉRATION CORPUS ÉDUCATIF RST — OPENSTAX (PDF locaux, CC BY)
  Mode 1 (SECTIONS) : S0/S1/S2/S3 + scores par section
  Mode 2 (THEMES)   : documents composites multi-sources → HTML/PDF
============================================================""")

    Path(CONFIG['OUTPUT_DIR']).mkdir(parents=True, exist_ok=True)

    # ── Déterminer la liste de sections à traiter ─────────────────────────────
    sections_to_process = []

    if CONFIG['AUTO_SCAN']:
        print(f"\n🔎 Mode automatique : scan de '{CONFIG['PDF_DIR']}/'...")
        sections_to_process = discover_sections(
            CONFIG['PDF_DIR'], CONFIG['MAX_SECTIONS_PER_PDF'])
        print(f"   ✅ {len(sections_to_process)} sections détectées au total "
              f"(tous PDF confondus)")
        if not sections_to_process:
            print(f"""
❌ Aucune section détectée.

   Vérifie que :
     - le dossier '{CONFIG['PDF_DIR']}/' existe et contient au moins un .pdf
     - les PDF sont lisibles par pdfplumber (pas des scans image sans texte)
""")
    else:
        # Normaliser au format à 5 éléments (heading_text=None pour le
        # mode manuel, puisque le titre n'a pas été détecté automatiquement)
        sections_to_process = [
            (name, pdf_filename, page_start, page_end, None)
            for name, pdf_filename, page_start, page_end in CONFIG['SECTIONS']
        ]
        if not sections_to_process:
            print(f"""
❌ CONFIG['AUTO_SCAN'] est False et CONFIG['SECTIONS'] est vide — rien à faire.

   Soit :
     - mets CONFIG['AUTO_SCAN'] = True pour traiter automatiquement tous
       les PDF de '{CONFIG['PDF_DIR']}/', ou
     - remplis CONFIG['SECTIONS'] manuellement :
       ('Nom de la section', 'fichier.pdf', page_debut, page_fin)
""")

    if not sections_to_process and not CONFIG['THEMES']:
        return

    # Charger le modèle une seule fois pour les deux modes
    if not Path(CONFIG['MODEL_PATH']).exists():
        print(f"\n❌ Modèle introuvable : {CONFIG['MODEL_PATH']}")
        print("   Lancez d'abord : python fine_tune_deberta_rst.py")
        return

    print(f"\n🤖 Chargement modèle RST...")
    model, tokenizer, label_encoder, device = load_model(CONFIG['MODEL_PATH'])
    print(f"   ✅ {model.config.num_labels} relations | device={device}")

    # Modèle Sentence-BERT pour la baseline S2 (similarité sémantique)
    sbert_model = None
    if sections_to_process:
        print(f"\n🤖 Chargement modèle Sentence-BERT ({CONFIG['SBERT_MODEL_NAME']})"
              f" pour la baseline S2...")
        sbert_model = load_sbert_model(CONFIG['SBERT_MODEL_NAME'])
        if sbert_model is None:
            print("   ⚠️  sentence-transformers indisponible — baseline S2 "
                  "ignorée (S0/S1/S3 seulement).")
        else:
            print("   ✅ Sentence-BERT chargé")

    # ── MODE 1 : ÉVALUATION PAR SECTION (Versions S0/S1/S2/S3) ────────────────
    if not sections_to_process:
        print("\n⏭️  Aucune section à traiter — mode évaluation par section ignoré.")
    else:
        run_sections_mode(model, tokenizer, label_encoder, device,
                          sections_to_process, sbert_model)

    # ── MODE 2 : DOCUMENTS COMPOSITES PAR THÈME (HTML/PDF) ────────────────────
    if not CONFIG['THEMES']:
        print("\n⏭️  CONFIG['THEMES'] vide — génération de documents composites ignorée.")
    else:
        generate_theme_documents(model, tokenizer, label_encoder, device)


def run_sections_mode(model, tokenizer, label_encoder, device,
                       sections_to_process, sbert_model=None):
    """Mode 1 : pour chaque section, génère 4 versions et leurs scores :
       S0 (original OpenStax), S1 (aléatoire), S2 (similarité Sentence-BERT),
       S3 (réordonnancement RST, ta méthode)."""

    # ── 1. Extraire les sections OpenStax (PDF) ───────────────────────────────
    print(f"\n📚 Extraction du contenu ({len(sections_to_process)} sections "
          f"à traiter)...")

    articles = []
    for name, pdf_filename, page_start, page_end, heading_text in sections_to_process:
        print(f"   → {name}...", end=' ')
        article = extract_section(
            name, pdf_filename, page_start, page_end,
            CONFIG['PDF_DIR'],
            CONFIG['MIN_WORDS'], CONFIG['MAX_WORDS'],
            CONFIG['MIN_PARAGRAPHS'], CONFIG['MAX_PARAGRAPHS'],
            heading_text=heading_text
        )
        if article:
            articles.append(article)

    print(f"\n   ✅ {len(articles)} sections exploitables "
          f"(sur {len(sections_to_process)} détectées/configurées)")

    if not articles:
        print("\n❌ Aucune section exploitable. Causes possibles : sections "
              "détectées trop courtes (< MIN_PARAGRAPHS paragraphes valides "
              "de 40-200 mots), ou pages contenant surtout figures/exercices.")
        return

    # Sauvegarder articles bruts
    raw_path = Path(CONFIG['OUTPUT_DIR']) / 'articles_raw.json'
    with open(raw_path, 'w', encoding='utf-8') as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
    print(f"   💾 Articles bruts : {raw_path}")

    # ── 2. Générer S0 (original), S1 (aléatoire), S2 (similarité), S3 (RST) ──
    print(f"\n🔀 Génération des quatre méthodes (S0/S1/S2/S3)...")
    version_S0 = []   # original OpenStax (référence humaine)
    version_S1 = []   # ordre aléatoire (baseline triviale)
    version_S2 = []   # similarité sémantique Sentence-BERT (baseline)
    version_S3 = []   # réordonnancement RST (méthode proposée)
    eval_pairs = []

    for article in articles:
        topic = article['topic']
        paras = article['paragraphs']

        print(f"\n   [{topic}]")

        # S0 : ordre original OpenStax (référence)
        score_S0, rels_S0 = compute_coherence_score(
            paras, model, tokenizer, label_encoder, device)
        print(f"   S0 (original)         : cohérence = {score_S0:.3f}")

        # S1 : ordre aléatoire (baseline triviale)
        paras_shuffled = paras.copy()
        random.shuffle(paras_shuffled)
        score_S1, rels_S1 = compute_coherence_score(
            paras_shuffled, model, tokenizer, label_encoder, device)
        print(f"   S1 (aléatoire)        : cohérence = {score_S1:.3f}")

        # S2 : ordre par similarité sémantique (Sentence-BERT)
        if sbert_model is not None:
            paras_sbert, sbert_sims = order_paragraphs_by_similarity(
                paras, sbert_model)
            score_S2, rels_S2 = compute_coherence_score(
                paras_sbert, model, tokenizer, label_encoder, device)
            print(f"   S2 (similarité SBERT) : cohérence = {score_S2:.3f}")
        else:
            paras_sbert, sbert_sims = list(paras), []
            score_S2, rels_S2 = 0.0, []
            print(f"   S2 (similarité SBERT) : ignoré (sentence-transformers indisponible)")

        # S3 : réordonnancement RST (méthode proposée)
        paras_rst, rst_rels = order_paragraphs_by_rst(
            paras, model, tokenizer, label_encoder, device)
        score_S3, rels_S3 = compute_coherence_score(
            paras_rst, model, tokenizer, label_encoder, device)
        print(f"   S3 (RST, proposé)     : cohérence = {score_S3:.3f} "
              f"({'↑' if score_S3 > score_S1 else '↓'} vs S1 "
              f"{abs(score_S3-score_S1):.3f} | "
              f"{'↑' if score_S3 > score_S0 else '↓'} vs S0 "
              f"{abs(score_S3-score_S0):.3f} | "
              f"{'↑' if score_S3 > score_S2 else '↓'} vs S2 "
              f"{abs(score_S3-score_S2):.3f})")

        common_meta = {
            'topic':    topic,
            'source':   article['source'],
            'pdf_file': article['pdf_file'],
            'pages':    article['pages'],
        }

        version_S0.append({
            **common_meta,
            'paragraphs':      paras,
            'order':           'original',
            'coherence_score': round(score_S0, 3),
            'rst_relations':   rels_S0,
        })

        version_S1.append({
            **common_meta,
            'paragraphs':      paras_shuffled,
            'order':           'random',
            'coherence_score': round(score_S1, 3),
            'rst_relations':   rels_S1,
        })

        version_S2.append({
            **common_meta,
            'paragraphs':      paras_sbert,
            'order':           'sbert_similarity',
            'coherence_score': round(score_S2, 3),
            'rst_relations':   rels_S2,
            'sbert_similarities': sbert_sims,
        })

        version_S3.append({
            **common_meta,
            'paragraphs':      paras_rst,
            'order':           'rst',
            'coherence_score': round(score_S3, 3),
            'rst_relations':   rels_S3,
            'rst_sequence':    rst_rels,
        })

        # Quadruplet pour évaluation humaine
        eval_pairs.append({
            **common_meta,
            'version_S0':    paras,
            'version_S1':    paras_shuffled,
            'version_S2':    paras_sbert,
            'version_S3':    paras_rst,
            'score_S0_auto': round(score_S0, 3),
            'score_S1_auto': round(score_S1, 3),
            'score_S2_auto': round(score_S2, 3),
            'score_S3_auto': round(score_S3, 3),
            'delta_S3_vs_S0': round(score_S3 - score_S0, 3),
            'delta_S3_vs_S1': round(score_S3 - score_S1, 3),
            'delta_S3_vs_S2': round(score_S3 - score_S2, 3),
        })

    # ── 3. Sauvegarder ───────────────────────────────────────────────────────
    for fname, data in [
        ('version_S0_original.json',   version_S0),
        ('version_S1_random.json',     version_S1),
        ('version_S2_sbert.json',       version_S2),
        ('version_S3_rst.json',         version_S3),
        ('evaluation_pairs.json',       eval_pairs),
    ]:
        path = Path(CONFIG['OUTPUT_DIR']) / fname
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n   💾 {path}")

    # ── 4. Statistiques ───────────────────────────────────────────────────────
    scores_S0 = [a['coherence_score'] for a in version_S0]
    scores_S1 = [a['coherence_score'] for a in version_S1]
    scores_S2 = [a['coherence_score'] for a in version_S2]
    scores_S3 = [a['coherence_score'] for a in version_S3]

    delta_S3_S0 = np.mean(scores_S3) - np.mean(scores_S0)
    delta_S3_S1 = np.mean(scores_S3) - np.mean(scores_S1)
    delta_S3_S2 = np.mean(scores_S3) - np.mean(scores_S2)
    delta_S0_S1 = np.mean(scores_S0) - np.mean(scores_S1)

    s2_active = sbert_model is not None

    print(f"""
============================================================
  📊 RÉSULTATS AUTOMATIQUES — COMPARAISON S0/S1/S2/S3
============================================================

  Sections traitées     : {len(articles)}
  Paragraphes total      : {sum(len(a['paragraphs']) for a in version_S0)}

  Cohérence moyenne (auto, jugée par le modèle DeBERTa-RST) :
    S0 (original OpenStax)        : {np.mean(scores_S0):.3f}
    S1 (aléatoire)                 : {np.mean(scores_S1):.3f}
    S2 (similarité Sentence-BERT)  : {np.mean(scores_S2):.3f}{'' if s2_active else '  (ignoré)'}
    S3 (RST, méthode proposée)     : {np.mean(scores_S3):.3f}

  Deltas clés :
    S3 - S0 (RST vs original)      : {delta_S3_S0:+.3f}
    S3 - S1 (RST vs aléatoire)      : {delta_S3_S1:+.3f}
    S3 - S2 (RST vs similarité)     : {delta_S3_S2:+.3f}{'' if s2_active else '  (ignoré)'}
    S0 - S1 (sanity check original vs aléatoire) : {delta_S0_S1:+.3f}

    {'✅ RST améliore la cohérence vs aléatoire' if delta_S3_S1 > 0 else '⚠️  RST ne surpasse pas aléatoire'}
    {'✅ RST se rapproche / dépasse l ordre original' if delta_S3_S0 >= 0 else '⚠️  RST reste sous l ordre original (attendu, sert de borne haute)'}
    {('✅ RST apporte un gain au-delà de la simple similarité sémantique' if delta_S3_S2 > 0 else '⚠️  RST n a pas d avantage mesurable sur la similarité sémantique seule') if s2_active else 'ℹ️  S2 ignoré — pas de comparaison RST vs similarité sémantique'}
    {'✅ Sanity check : original > aléatoire (cohérent)' if delta_S0_S1 > 0 else '⚠️  Sanity check : original <= aléatoire (suspect, vérifier le modèle)'}

  Par section :
    {'Section':<25} {'S0':>7} {'S1':>7} {'S2':>7} {'S3':>7} {'S3-S0':>7} {'S3-S1':>7} {'S3-S2':>7}
    {'-'*90}""")

    for a0, a1, a2, a3 in zip(version_S0, version_S1, version_S2, version_S3):
        d30 = a3['coherence_score'] - a0['coherence_score']
        d31 = a3['coherence_score'] - a1['coherence_score']
        d32 = a3['coherence_score'] - a2['coherence_score']
        print(f"    {a0['topic']:<25} {a0['coherence_score']:>7.3f} "
              f"{a1['coherence_score']:>7.3f} {a2['coherence_score']:>7.3f} "
              f"{a3['coherence_score']:>7.3f} {d30:>+7.3f} {d31:>+7.3f} {d32:>+7.3f}")

    print(f"""
============================================================
  🎯 PROCHAINES ÉTAPES
============================================================

  1. Lancer l'évaluation humaine :
     → Ouvrir human_evaluation_form.html dans un navigateur
     → Partager avec 3-5 collègues

  2. Lancer l'évaluation automatique complète :
     python evaluate_rst_coherence.py

  3. Analyser les résultats :
     python analyze_evaluation_results.py
============================================================
""")


if __name__ == "__main__":
    main()
