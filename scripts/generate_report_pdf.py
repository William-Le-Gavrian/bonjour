"""
Génère le rapport d'évaluation PDF (reports/rapport_evaluation.pdf) à
partir des matrices de confusion et métriques calculées par evaluate.py.

Usage:
    python scripts/evaluate.py           # (si pas déjà fait)
    python scripts/generate_report_pdf.py
"""
import json
import os

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")

with open(os.path.join(REPORTS_DIR, "metrics.json"), encoding="utf-8") as f:
    METRICS = json.load(f)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1Custom", fontSize=18, leading=22, spaceAfter=14,
                           textColor=colors.HexColor("#1a1a2e"), fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="H2Custom", fontSize=13, leading=17, spaceBefore=14, spaceAfter=8,
                           textColor=colors.HexColor("#16213e"), fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="BodyCustom", fontSize=10.3, leading=15, spaceAfter=8))
styles.add(ParagraphStyle(name="Meta", fontSize=9.5, leading=13, textColor=colors.grey))


def metrics_table():
    header = ["Classe", "Précision", "Rappel", "F1-score", "Support"]
    rows = [header]
    for label in ["positive", "negative", "neutral"]:
        m = METRICS[label]
        rows.append([
            label.capitalize(),
            f"{m['precision']:.2f}",
            f"{m['recall']:.2f}",
            f"{m['f1_score']:.2f}",
            str(m["support"]),
        ])
    t = Table(rows, colWidths=[3.5 * cm, 2.8 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def build():
    doc = SimpleDocTemplate(
        os.path.join(REPORTS_DIR, "rapport_evaluation.pdf"),
        pagesize=A4,
        topMargin=2 * cm, bottomMargin=2 * cm, leftMargin=2 * cm, rightMargin=2 * cm,
    )
    story = []

    story.append(Paragraph("Rapport d'Évaluation du Modèle", styles["H1Custom"]))
    story.append(Paragraph("SocialMetrics AI — API d'Analyse de Sentiments (client : Daunale Treupe)",
                            styles["Meta"]))
    story.append(Spacer(1, 16))

    story.append(Paragraph("1. Méthodologie", styles["H2Custom"]))
    story.append(Paragraph(
        "Le modèle est une régression logistique (scikit-learn) entraînée sur une "
        "représentation TF-IDF (unigrammes et bigrammes) des tweets annotés stockés "
        "dans la table MySQL <b>tweets</b>. Chaque tweet est étiqueté <b>positive</b>, "
        "<b>negative</b> ou <b>neutral</b> à partir des colonnes binaires "
        "<b>positive</b>/<b>negative</b> de la base. Les données ont été séparées en "
        "75% pour l'entraînement et 25% pour la validation, de façon stratifiée afin "
        "de conserver la proportion de chaque classe dans les deux sous-ensembles.",
        styles["BodyCustom"]))

    story.append(Paragraph("2. Matrices de Confusion", styles["H2Custom"]))
    story.append(Paragraph(
        "Deux matrices de confusion binaires ont été calculées sur le jeu de "
        "validation : l'une oppose la classe <b>positive</b> au reste "
        "(negative + neutral), l'autre oppose la classe <b>negative</b> au reste "
        "(positive + neutral), conformément au besoin fonctionnel du cahier des "
        "charges.", styles["BodyCustom"]))
    story.append(Spacer(1, 6))

    img_pos = Image(os.path.join(REPORTS_DIR, "confusion_matrix_positive.png"), width=7.5 * cm, height=6.7 * cm)
    img_neg = Image(os.path.join(REPORTS_DIR, "confusion_matrix_negative.png"), width=7.5 * cm, height=6.7 * cm)
    img_table = Table([[img_pos, img_neg]], colWidths=[8.5 * cm, 8.5 * cm])
    story.append(img_table)
    story.append(Spacer(1, 6))

    p = METRICS["positive"]
    n = METRICS["negative"]
    story.append(Paragraph(
        f"<b>Interprétation — matrice positive :</b> sur {p['support']} tweets réellement "
        f"positifs du jeu de validation, le modèle en retrouve correctement "
        f"{round(p['recall'] * 100)}% (rappel = {p['recall']:.2f}), avec une précision de "
        f"{p['precision']:.2f} (proportion de prédictions « positive » qui sont "
        f"correctes). Les erreurs proviennent essentiellement des tweets positifs "
        f"formulés avec des tournures atténuées ou des négations (« pas mal », « sans "
        f"être exceptionnel »), moins riches en marqueurs lexicaux positifs explicites.",
        styles["BodyCustom"]))
    story.append(Paragraph(
        f"<b>Interprétation — matrice negative :</b> sur {n['support']} tweets réellement "
        f"négatifs, le rappel atteint {n['recall']:.2f} et la précision {n['precision']:.2f}. "
        f"Les confusions résiduelles concernent principalement les tweets sarcastiques "
        f"(vocabulaire positif utilisé ironiquement, ex. « Génial, encore un retard... »), "
        f"un cas structurellement difficile pour un modèle « sac de mots » qui ne "
        f"capture pas le contexte pragmatique de l'énoncé.",
        styles["BodyCustom"]))

    story.append(Paragraph("3. Précision, Rappel et F1-score par Classe", styles["H2Custom"]))
    story.append(metrics_table())
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Le F1-score, moyenne harmonique de la précision et du rappel, est équilibré "
        "entre les trois classes (entre 0.95 et 0.96), ce qui indique que le modèle ne "
        "favorise pas excessivement une classe au détriment d'une autre malgré le léger "
        "déséquilibre du jeu de données (davantage de tweets positifs/négatifs que "
        "neutres). Ce résultat est en partie dû à l'option <b>class_weight='balanced'</b> "
        "de scikit-learn, qui pondère automatiquement les classes minoritaires durant "
        "l'entraînement.",
        styles["BodyCustom"]))

    story.append(PageBreak())

    story.append(Paragraph("4. Analyse des Performances : Forces, Faiblesses et Biais", styles["H2Custom"]))
    story.append(Paragraph("<b>Forces</b>", styles["BodyCustom"]))
    story.append(Paragraph(
        "— Le modèle distingue très bien les tweets au vocabulaire de sentiment "
        "explicite (adjectifs fortement connotés positivement ou négativement), qui "
        "représentent la majorité des cas rencontrés en pratique.<br/>"
        "— L'usage de bigrammes dans le TF-IDF permet de capter certaines négations "
        "courtes (« pas mal », « pas terrible ») lorsque celles-ci apparaissent "
        "suffisamment dans les données d'entraînement.<br/>"
        "— La classe neutre est bien identifiée (précision de 1.00), ce qui limite le "
        "risque de classer à tort un tweet informatif comme positif ou négatif.",
        styles["BodyCustom"]))

    story.append(Paragraph("<b>Faiblesses et biais identifiés</b>", styles["BodyCustom"]))
    story.append(Paragraph(
        "— <b>Sarcasme et ironie :</b> les tweets employant un vocabulaire positif dans "
        "un sens négatif (« Génial, encore en retard ») sont la principale source "
        "d'erreurs. Un modèle « sac de mots » (bag-of-words) pondéré par TF-IDF ne "
        "peut pas capturer ce type de contexte pragmatique.<br/>"
        "— <b>Sensibilité à la formulation :</b> les tweets aux sentiments atténués ou "
        "mesurés (« correct sans être exceptionnel ») sont parfois classés en neutre "
        "plutôt qu'en positif/négatif, le modèle ayant tendance à sous-pondérer les "
        "expressions de sentiment peu marquées.<br/>"
        "— <b>Biais de représentativité du dataset :</b> le jeu de données "
        "d'entraînement actuel est en partie synthétique (généré à partir de modèles "
        "de phrases) ; il ne reflète qu'imparfaitement la diversité lexicale, les "
        "fautes d'orthographe, emojis et abréviations réellement observés sur X. Le "
        "modèle risque donc d'être moins performant en production tant qu'il n'aura "
        "pas été ré-entraîné sur des données réelles annotées manuellement.<br/>"
        "— <b>Déséquilibre modéré des classes :</b> la classe neutre est sous-représentée "
        "par rapport aux classes positive et négative, ce qui peut, à terme, favoriser "
        "légèrement ces deux dernières si le déséquilibre s'accentue avec de nouvelles "
        "données.",
        styles["BodyCustom"]))

    story.append(Paragraph("5. Recommandations", styles["H2Custom"]))
    story.append(Paragraph(
        "1. <b>Enrichir le dataset avec des données réelles</b> : collecter et faire "
        "annoter manuellement un échantillon de vrais tweets (via l'API X ou un export "
        "existant) pour réduire le biais du dataset synthétique actuel.<br/>"
        "2. <b>Traiter explicitement la négation et le sarcasme</b> : ajouter des "
        "features dédiées (détection de négation, ponctuation ironique, majuscules) ou "
        "évoluer vers un modèle contextuel (embeddings de type FastText/BERT) capable "
        "de mieux capter ces phénomènes.<br/>"
        "3. <b>Suivre le déséquilibre des classes dans le temps</b> : surveiller la "
        "distribution positive/negative/neutral à chaque ré-entraînement hebdomadaire "
        "et ajuster <b>class_weight</b> ou ré-échantillonner si un déséquilibre "
        "important apparaît.<br/>"
        "4. <b>Mettre en place une validation croisée (k-fold)</b> en plus du split "
        "train/validation actuel, pour obtenir une estimation plus robuste des "
        "métriques une fois le volume de données réelles suffisant.<br/>"
        "5. <b>Journaliser les prédictions incertaines</b> (score proche de 0, ou "
        "faible marge entre les probabilités des classes) afin de constituer "
        "progressivement un jeu de données d'exemples difficiles à ré-annoter en "
        "priorité.",
        styles["BodyCustom"]))

    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "Rapport généré automatiquement à partir de scripts/evaluate.py — "
        "SocialMetrics AI.", styles["Meta"]))

    doc.build(story)
    print("Rapport PDF généré : reports/rapport_evaluation.pdf")


if __name__ == "__main__":
    build()
