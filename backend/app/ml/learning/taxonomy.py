"""The action and interaction classes the camera models can learn, with alert severities.

One list for the whole system: training (training/actions), dataset import (scripts/import_videos.py,
scripts/import_skeletons.py), default labels (config.py) and default alert severities (services/events.py)
all read from here. A trained model only predicts the classes it was trained on, so a class with no data
simply stays out of the model.

Labels are grouped the way an operator thinks about them. Fine-grained public-dataset classes that look
alike from a CCTV camera (reading vs writing, phone call vs texting) are merged so the model can be
accurate; everything that is harmless and not worth a label is "other".
"""
from __future__ import annotations

# ---------------------------------------------------------------- one person ("action" task)
# label: (group, description, default alert severity or None = recorded as an event but no alert)
ACTIONS: dict[str, tuple[str, str, str | None]] = {
    # posture and movement
    "standing": ("posture", "standing still", None),
    "walking": ("posture", "walking", None),
    "running": ("posture", "running", None),
    "sitting": ("posture", "sitting", None),
    "lying": ("posture", "lying on the floor or a bed", None),
    "sitting_down": ("posture", "sitting down", None),
    "standing_up": ("posture", "getting up from a seat or the floor", None),
    "squatting": ("posture", "squatting or crouching", None),
    "picking_up": ("posture", "bending to pick something up", None),
    "jumping": ("posture", "jumping or hopping", None),
    "climbing": ("posture", "climbing (ladder, wall, fence, rope)", "medium"),
    "exercising": ("posture", "exercise, stretching, push-ups", None),
    # safety and health
    "falling": ("safety", "falling down", "critical"),
    "staggering": ("safety", "staggering, losing balance", "medium"),
    "medical_distress": ("safety", "holding head, chest, back or neck in pain; vomiting", "high"),
    "coughing_sneezing": ("safety", "coughing, sneezing, blowing nose", None),
    # gestures
    "hands_up": ("gesture", "both hands raised (surrender, cheering)", "medium"),
    "waving": ("gesture", "waving a hand (calling for attention)", None),
    "pointing": ("gesture", "pointing at something", None),
    "clapping": ("gesture", "clapping", None),
    # aggression and suspicious behaviour
    "punching": ("aggression", "punching or striking", "high"),
    "kicking": ("aggression", "kicking", "high"),
    "throwing": ("aggression", "throwing an object", "medium"),
    "weapon_handling": ("aggression", "handling a gun, knife or sword", "critical"),
    "dropping_object": ("suspicious", "dropping or leaving an object", "low"),
    "reaching_into_pocket": ("suspicious", "reaching into a pocket", None),
    "bag_handling": ("suspicious", "putting on, taking off, filling or emptying a bag", None),
    "carrying_heavy": ("suspicious", "moving a heavy object", None),
    # everyday
    "using_phone": ("everyday", "phone call, texting, selfie", None),
    "eating_drinking": ("everyday", "eating or drinking", None),
    "smoking": ("everyday", "smoking", "low"),
    "other": ("everyday", "any other harmless activity", None),
}

# ---------------------------------------------------------------- two people ("interaction" task)
INTERACTIONS: dict[str, tuple[str, str, str | None]] = {
    "no_interaction": ("neutral", "two people near each other, not interacting", None),
    "approaching": ("movement", "walking towards each other", None),
    "walking_apart": ("movement", "walking away from each other", None),
    "following": ("movement", "one person following the other", "low"),
    "talking": ("social", "talking, whispering, socializing", None),
    "handshake": ("social", "shaking hands", None),
    "hug": ("social", "hugging", None),
    "high_five": ("social", "high five", None),
    "pat_on_back": ("social", "patting on the back", None),
    "helping": ("social", "supporting or helping someone walk", "medium"),
    "giving_object": ("exchange", "handing over or exchanging an object", None),
    "carrying_together": ("exchange", "carrying an object together", None),
    "pointing_at": ("conflict", "pointing a finger at someone (argument)", "low"),
    "pushing": ("conflict", "pushing or knocking someone over", "medium"),
    "fighting": ("conflict", "punching, slapping, kicking, stepping on each other", "high"),
    "hit_with_object": ("conflict", "hitting someone with an object", "critical"),
    "knife_threat": ("conflict", "threatening someone with a knife", "critical"),
    "gun_threat": ("conflict", "pointing a gun at someone", "critical"),
    "armed_threat": ("conflict", "threatening or hitting someone with a weapon or object (coarse class)", "critical"),
    "pickpocketing": ("theft", "hand in someone else's pocket or bag", "high"),
    "snatching": ("theft", "grabbing someone's belongings", "high"),
    "theft": ("theft", "pickpocketing or snatching (coarse class)", "high"),
}

# actions that are not stored as events at all (everything else is logged and searchable; only labels
# with a severity above raise an alert by default)
QUIET_ACTIONS = frozenset({"standing", "walking", "kneeling", "using_phone", "unknown", "other"})

# the old 9 + 6 label defaults (kept so existing datasets/models stay valid)
LEGACY_ACTIONS = ["standing", "walking", "running", "sitting", "lying", "falling", "hands_up", "punching", "kicking"]
LEGACY_INTERACTIONS = ["no_interaction", "talking", "handshake", "hug", "pushing", "fighting"]


def labels(task: str) -> list[str]:
    return list(ACTIONS if task == "action" else INTERACTIONS)


def default_severity(task: str, label: str) -> str | None:
    table = ACTIONS if task == "action" else INTERACTIONS
    return table.get(label, (None, None, None))[2]


def default_alerts() -> dict[tuple[str, str], str]:
    """Default alert severities for the new learned classes. The legacy labels are left out: the rule-based
    v0 also produces them and its punching / hands_up guesses were a source of false alarms, so their alerting
    stays as configured in services/events.py (falling, fighting, pushing) or by an operator's alert rule."""
    out: dict[tuple[str, str], str] = {}
    for task, table, legacy in (("action", ACTIONS, LEGACY_ACTIONS), ("interaction", INTERACTIONS, LEGACY_INTERACTIONS)):
        for lab, (_, _, sev) in table.items():
            if sev and lab not in legacy:
                out[(task, lab)] = sev
    return out
