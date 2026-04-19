import re


BLOC_PATTERNS = {
    "bloc_1_perceptif": r"BLOC 1.+?(?=BLOC 2|$)",
    "bloc_2_exploitation": r"BLOC 2.+?(?=BLOC 3|$)",
    "bloc_3_contre_narratif": r"BLOC 3.+?$",
}


def segment_report(text: str) -> dict[str, str]:
    """
    Segmente un rapport Lynx_Argos en trois blocs structurels.
    Retourne un dict vide pour les blocs non trouvés.
    """
    chunks = {}
    for bloc_name, pattern in BLOC_PATTERNS.items():
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        chunks[bloc_name] = match.group(0).strip() if match else ""
    return chunks


def clean_chunk(text: str) -> str:
    """
    Nettoyage minimal : retire les artefacts markdown,
    normalise les espaces. Conserve chiffres et ponctuation.
    """
    text = re.sub(r'#{1,4}\s', '', text)
    text = re.sub(r'\*{1,2}', '', text)
    text = re.sub(r'\|[-:]+\|', '', text)
    text = re.sub(r'^\s*\|', '', text, flags=re.MULTILINE)
    text = re.sub(r'\|\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()