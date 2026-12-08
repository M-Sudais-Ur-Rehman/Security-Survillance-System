"""Public dataset classes -> our taxonomy (app/ml/learning/taxonomy.py).

Each map gives, for a dataset's class, (task, label). Classes that are missing are not used. "other" is the
harmless catch-all for the action model, so the model learns what NOT to alert on.
"""
from __future__ import annotations

A, I = "action", "interaction"

# ---------------------------------------------------------------- NTU RGB+D 60 / 120 (label = A-number - 1)
NTU: dict[int, tuple[str, str]] = {
    # daily actions
    1: (A, "eating_drinking"), 2: (A, "eating_drinking"), 3: (A, "other"), 4: (A, "other"),
    5: (A, "dropping_object"), 6: (A, "picking_up"), 7: (A, "throwing"), 8: (A, "sitting_down"),
    9: (A, "standing_up"), 10: (A, "clapping"), 11: (A, "other"), 12: (A, "other"), 13: (A, "other"),
    14: (A, "other"), 15: (A, "other"), 16: (A, "other"), 17: (A, "other"), 18: (A, "other"),
    19: (A, "other"), 20: (A, "other"), 21: (A, "other"), 22: (A, "hands_up"), 23: (A, "waving"),
    24: (A, "kicking"), 25: (A, "reaching_into_pocket"), 26: (A, "jumping"), 27: (A, "jumping"),
    28: (A, "using_phone"), 29: (A, "using_phone"), 30: (A, "other"), 31: (A, "pointing"),
    32: (A, "using_phone"), 33: (A, "other"), 34: (A, "other"), 35: (A, "other"), 36: (A, "other"),
    37: (A, "other"), 38: (A, "other"), 39: (A, "other"), 40: (A, "other"),
    # medical conditions
    41: (A, "coughing_sneezing"), 42: (A, "staggering"), 43: (A, "falling"), 44: (A, "medical_distress"),
    45: (A, "medical_distress"), 46: (A, "medical_distress"), 47: (A, "medical_distress"),
    48: (A, "medical_distress"), 49: (A, "other"),
    # mutual actions
    50: (I, "fighting"), 51: (I, "fighting"), 52: (I, "pushing"), 53: (I, "pat_on_back"), 54: (I, "pointing_at"),
    55: (I, "hug"), 56: (I, "giving_object"), 57: (I, "pickpocketing"), 58: (I, "handshake"),
    59: (I, "approaching"), 60: (I, "walking_apart"),
    # NTU 120 additions
    61: (A, "other"), 62: (A, "other"), 63: (A, "throwing"), 64: (A, "other"), 65: (A, "other"), 66: (A, "other"),
    67: (A, "other"), 68: (A, "other"), 69: (A, "other"), 70: (A, "other"), 71: (A, "other"), 72: (A, "other"),
    73: (A, "other"), 74: (A, "other"), 75: (A, "other"), 76: (A, "other"), 77: (A, "other"),
    78: (A, "eating_drinking"), 79: (A, "other"), 80: (A, "squatting"), 81: (A, "other"), 82: (A, "other"),
    83: (A, "other"), 84: (A, "other"), 85: (A, "other"), 86: (A, "other"), 87: (A, "bag_handling"),
    88: (A, "bag_handling"), 89: (A, "bag_handling"), 90: (A, "bag_handling"), 91: (A, "other"),
    92: (A, "carrying_heavy"), 93: (A, "other"), 94: (A, "throwing"), 95: (A, "hands_up"), 96: (A, "other"),
    97: (A, "exercising"), 98: (A, "exercising"), 99: (A, "exercising"), 100: (A, "exercising"),
    101: (A, "exercising"), 102: (A, "kicking"), 103: (A, "other"), 104: (A, "exercising"),
    105: (A, "coughing_sneezing"),
    106: (I, "hit_with_object"), 107: (I, "knife_threat"), 108: (I, "pushing"), 109: (I, "snatching"),
    110: (I, "gun_threat"), 111: (I, "fighting"), 112: (I, "high_five"), 113: (I, "talking"),
    114: (I, "carrying_together"), 115: (I, "talking"), 116: (I, "following"), 117: (I, "talking"),
    118: (I, "giving_object"), 119: (I, "helping"), 120: (I, "talking"),
}

# ---------------------------------------------------------------- HMDB51 (class folder / class name)
HMDB51: dict[str, tuple[str, str]] = {
    "sit": (A, "sitting_down"), "stand": (A, "standing_up"), "walk": (A, "walking"), "run": (A, "running"),
    "fall_floor": (A, "falling"), "punch": (A, "punching"), "kick": (A, "kicking"), "kick_ball": (A, "kicking"),
    "climb": (A, "climbing"), "jump": (A, "jumping"), "throw": (A, "throwing"), "pick": (A, "picking_up"),
    "wave": (A, "waving"), "clap": (A, "clapping"), "smoke": (A, "smoking"), "drink": (A, "eating_drinking"),
    "eat": (A, "eating_drinking"), "shoot_gun": (A, "weapon_handling"), "draw_sword": (A, "weapon_handling"),
    "sword_exercise": (A, "weapon_handling"), "pushup": (A, "exercising"), "situp": (A, "exercising"),
    "pullup": (A, "exercising"), "talk": (A, "other"), "turn": (A, "other"), "brush_hair": (A, "other"),
    "chew": (A, "other"), "laugh": (A, "other"), "smile": (A, "other"), "pour": (A, "other"),
    "hug": (I, "hug"), "shake_hands": (I, "handshake"), "push": (I, "pushing"), "hit": (I, "fighting"),
}
HMDB51_ORDER = ["brush_hair", "cartwheel", "catch", "chew", "clap", "climb", "climb_stairs", "dive", "draw_sword",
                "dribble", "drink", "eat", "fall_floor", "fencing", "flic_flac", "golf", "handstand", "hit", "hug",
                "jump", "kick", "kick_ball", "kiss", "laugh", "pick", "pour", "pullup", "punch", "push", "pushup",
                "ride_bike", "ride_horse", "run", "shake_hands", "shoot_ball", "shoot_bow", "shoot_gun", "sit",
                "situp", "smile", "smoke", "somersault", "stand", "swing_baseball", "sword", "sword_exercise",
                "talk", "throw", "turn", "walk", "wave"]

# ---------------------------------------------------------------- UCF101 (only the useful classes)
UCF101: dict[str, tuple[str, str]] = {
    "Punch": (A, "punching"), "BoxingPunchingBag": (A, "punching"), "BoxingSpeedBag": (A, "punching"),
    "RockClimbingIndoor": (A, "climbing"), "RopeClimbing": (A, "climbing"), "PushUps": (A, "exercising"),
    "JumpingJack": (A, "exercising"), "Lunges": (A, "exercising"), "BodyWeightSquats": (A, "squatting"),
    "WalkingWithDog": (A, "walking"), "HandstandWalking": (A, "other"), "JumpRope": (A, "jumping"),
    "TaiChi": (A, "exercising"), "MoppingFloor": (A, "other"), "Typing": (A, "other"), "WritingOnBoard": (A, "other"),
}
UCF101_ORDER = ["ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "BalanceBeam", "BandMarching",
                "BaseballPitch", "Basketball", "BasketballDunk", "BenchPress", "Biking", "Billiards", "BlowDryHair",
                "BlowingCandles", "BodyWeightSquats", "Bowling", "BoxingPunchingBag", "BoxingSpeedBag", "BreastStroke",
                "BrushingTeeth", "CleanAndJerk", "CliffDiving", "CricketBowling", "CricketShot", "CuttingInKitchen",
                "Diving", "Drumming", "Fencing", "FieldHockeyPenalty", "FloorGymnastics", "FrisbeeCatch",
                "FrontCrawl", "GolfSwing", "Haircut", "Hammering", "HammerThrow", "HandstandPushups",
                "HandstandWalking", "HeadMassage", "HighJump", "HorseRace", "HorseRiding", "HulaHoop", "IceDancing",
                "JavelinThrow", "JugglingBalls", "JumpingJack", "JumpRope", "Kayaking", "Knitting", "LongJump",
                "Lunges", "MilitaryParade", "Mixing", "MoppingFloor", "Nunchucks", "ParallelBars", "PizzaTossing",
                "PlayingCello", "PlayingDaf", "PlayingDhol", "PlayingFlute", "PlayingGuitar", "PlayingPiano",
                "PlayingSitar", "PlayingTabla", "PlayingViolin", "PoleVault", "PommelHorse", "PullUps", "Punch",
                "PushUps", "Rafting", "RockClimbingIndoor", "RopeClimbing", "Rowing", "SalsaSpin", "ShavingBeard",
                "Shotput", "SkateBoarding", "Skiing", "Skijet", "SkyDiving", "SoccerJuggling", "SoccerPenalty",
                "StillRings", "SumoWrestling", "Surfing", "Swing", "TableTennisShot", "TaiChi", "TennisSwing",
                "ThrowDiscus", "TrampolineJumping", "Typing", "UnevenBars", "VolleyballSpiking", "WalkingWithDog",
                "WallPushups", "WritingOnBoard", "YoYo"]

# ---------------------------------------------------------------- Kinetics-400 (only the useful classes)
KINETICS400: dict[str, tuple[str, str]] = {
    "smoking": (A, "smoking"), "smoking hookah": (A, "smoking"), "texting": (A, "using_phone"),
    "climbing ladder": (A, "climbing"), "climbing a rope": (A, "climbing"), "rock climbing": (A, "climbing"),
    "punching bag": (A, "punching"), "side kick": (A, "kicking"), "high kick": (A, "kicking"),
    "drop kicking": (A, "kicking"), "faceplanting": (A, "falling"), "jogging": (A, "running"),
    "push up": (A, "exercising"), "situp": (A, "exercising"), "squat": (A, "squatting"),
    "jumping jacks": (A, "exercising"), "stretching arm": (A, "exercising"), "stretching leg": (A, "exercising"),
    "sneezing": (A, "coughing_sneezing"), "drinking": (A, "eating_drinking"), "clapping": (A, "clapping"),
    "punching person (boxing)": (I, "fighting"), "slapping": (I, "fighting"), "headbutting": (I, "fighting"),
    "wrestling": (I, "fighting"), "hugging": (I, "hug"), "shaking hands": (I, "handshake"),
    "high fiving": (I, "high_five"),
}

DATASETS = {"ntu60": NTU, "ntu120": NTU, "hmdb51": HMDB51, "ucf101": UCF101, "k400": KINETICS400}


def class_name(dataset: str, label_index: int, names: list[str] | None = None) -> str | int:
    """The dataset's own class key for an integer label from a skeleton pickle."""
    if dataset.startswith("ntu"):
        return label_index + 1
    if names is not None:
        return names[label_index]
    if dataset == "hmdb51":
        return HMDB51_ORDER[label_index]
    if dataset == "ucf101":
        return UCF101_ORDER[label_index]
    raise ValueError(f"{dataset}: pass the class-name list (e.g. --classes kinetics_400_labels.txt)")


def lookup(dataset: str, key) -> tuple[str, str] | None:
    return DATASETS[dataset].get(key)
