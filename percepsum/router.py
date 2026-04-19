PROFILE_CHUNK_PRIORITY: dict[str, list[str]] = {
    "decision_maker": ["bloc_2_exploitation", "bloc_3_contre_narratif"],
    "creative":       ["bloc_1_perceptif", "bloc_3_contre_narratif"],
    "analyst":        ["bloc_3_contre_narratif", "bloc_2_exploitation"],
}

PROFILE_TEMPERATURES: dict[str, float] = {
    "decision_maker": 0.1,
    "creative":       0.5,
    "analyst":        0.1,
}

VALID_PROFILES = list(PROFILE_CHUNK_PRIORITY.keys())


def get_context_for_profile(
    profile: str,
    chunks: dict[str, str]
) -> str:
    """
    Construit le contexte retrieval pour un profil donné
    en respectant l'ordre de priorité des blocs.
    """
    if profile not in PROFILE_CHUNK_PRIORITY:
        raise ValueError(
            f"Profil inconnu : {profile}. "
            f"Valeurs valides : {VALID_PROFILES}"
        )

    priority = PROFILE_CHUNK_PRIORITY[profile]
    parts = []
    for chunk_name in priority:
        if chunk_name in chunks and chunks[chunk_name]:
            parts.append(
                f"[{chunk_name.upper()}]\n{chunks[chunk_name]}"
            )
    return "\n\n".join(parts)