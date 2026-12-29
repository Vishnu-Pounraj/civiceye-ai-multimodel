"""Domain constants, enums, department mappings, and explainable AI weights."""

from enum import Enum
from typing import Dict, List


class UserRole(str, Enum):
    CITIZEN = "citizen"
    STAFF = "staff"
    ADMIN = "admin"


class ProcessingStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowStatus(str, Enum):
    OPEN = "open"
    NEEDS_MANUAL_TRIAGE = "needs_manual_triage"
    DUPLICATE_LINKED = "duplicate_linked"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    RESOLUTION_SUBMITTED = "resolution_submitted"
    RESOLVED = "resolved"
    REJECTED = "rejected"
    REOPENED = "reopened"


class PriorityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class MediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    RESOLUTION_IMAGE = "resolution_image"


class VerificationStatus(str, Enum):
    PENDING = "pending"
    AI_VERIFIED = "ai_verified"
    MANUAL_REVIEW = "manual_review"


# Core 5 civic issue classes aligned with the project abstract + safe fallback
CIVIC_CATEGORIES: List[str] = [
    "pothole",
    "garbage",
    "water_leakage",
    "damaged_road",
    "drainage_issue",
    "other",
]

# Prototype descriptions used by sentence-transformers zero-shot categorization
CATEGORY_PROTOTYPES: Dict[str, str] = {
    "pothole": "deep pothole hole crater on asphalt road street dangerous for bikes cars traffic",
    "garbage": "garbage pile trash dump waste litter overflowing dustbin uncollected rubbish foul smell",
    "water_leakage": "water pipe leak burst flooding clean water wasting puddle broken pipeline valve",
    "damaged_road": "cracked broken damaged road surface uneven asphalt erosion cave-in construction debris",
    "drainage_issue": "blocked drain sewer overflow open manhole stagnant dirty sewage water clogging gutter",
    "other": "general public civic maintenance issue safety concern municipal complaint",
}

# Keyword hints used both as NLP fallback and category confidence booster
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "pothole": ["pothole", "pot hole", "crater", "road hole", "pit on road", "bump hole", "dig"],
    "garbage": ["garbage", "trash", "waste", "rubbish", "litter", "dustbin", "dump", "plastic", "smell", "bin"],
    "water_leakage": ["water leak", "leakage", "pipe burst", "broken pipe", "leaking", "water waste", "pipeline", "tap leak"],
    "damaged_road": ["damaged road", "broken road", "cracked road", "uneven road", "asphalt", "tar", "footpath", "pavement"],
    "drainage_issue": ["drain", "drainage", "sewer", "sewage", "manhole", "gutter", "clogged", "blocked drain", "stagnant", "overflow"],
}

# Label normalization map for YOLO class names from custom Roboflow datasets
YOLO_CLASS_ALIASES: Dict[str, str] = {
    "pothole": "pothole",
    "pot_hole": "pothole",
    "hole": "pothole",
    "garbage": "garbage",
    "trash": "garbage",
    "waste": "garbage",
    "litter": "garbage",
    "rubbish": "garbage",
    "water_leakage": "water_leakage",
    "water_leak": "water_leakage",
    "leak": "water_leakage",
    "pipe_leak": "water_leakage",
    "damaged_road": "damaged_road",
    "road_damage": "damaged_road",
    "crack": "damaged_road",
    "road_crack": "damaged_road",
    "alligator_crack": "damaged_road",
    "drainage_issue": "drainage_issue",
    "drainage": "drainage_issue",
    "drain": "drainage_issue",
    "open_manhole": "drainage_issue",
    "manhole": "drainage_issue",
    "sewer": "drainage_issue",
    "flooding": "drainage_issue",
}

# Base risk weight (0-20) per category for explainable severity score
CATEGORY_BASE_RISK: Dict[str, float] = {
    "drainage_issue": 18.0,
    "water_leakage": 16.0,
    "pothole": 15.0,
    "damaged_road": 13.0,
    "garbage": 12.0,
    "other": 8.0,
}

# Duplicate detection radius (meters) per category
DUPLICATE_RADIUS_METERS: Dict[str, float] = {
    "pothole": 50.0,
    "drainage_issue": 50.0,
    "water_leakage": 50.0,
    "garbage": 75.0,
    "damaged_road": 75.0,
    "other": 60.0,
}

# SLA duration (hours) per priority tier
SLA_HOURS_BY_PRIORITY: Dict[PriorityLevel, int] = {
    PriorityLevel.CRITICAL: 24,
    PriorityLevel.HIGH: 48,
    PriorityLevel.MEDIUM: 120,   # 5 days
    PriorityLevel.LOW: 240,      # 10 days
}

# Category -> Department code mapping
CATEGORY_TO_DEPT_CODE: Dict[str, str] = {
    "pothole": "ROADS",
    "damaged_road": "ROADS",
    "garbage": "SANITATION",
    "water_leakage": "WATER",
    "drainage_issue": "DRAINAGE",
    "other": "GENERAL",
}

# Seed department definitions
DEFAULT_DEPARTMENTS: List[Dict[str, object]] = [
    {
        "name": "Road & Infrastructure Dept",
        "code": "ROADS",
        "contact_email": "roads@civiceye.ai",
        "default_sla_hours": 48,
    },
    {
        "name": "Sanitation & Waste Management",
        "code": "SANITATION",
        "contact_email": "sanitation@civiceye.ai",
        "default_sla_hours": 48,
    },
    {
        "name": "Water Supply Board",
        "code": "WATER",
        "contact_email": "water@civiceye.ai",
        "default_sla_hours": 24,
    },
    {
        "name": "Drainage & Sewerage Dept",
        "code": "DRAINAGE",
        "contact_email": "drainage@civiceye.ai",
        "default_sla_hours": 24,
    },
    {
        "name": "General Municipal Triage",
        "code": "GENERAL",
        "contact_email": "triage@civiceye.ai",
        "default_sla_hours": 120,
    },
]

# Urgency keywords and additive boost weights (clamped to 1.0 inside NLP analyzer)
URGENCY_KEYWORDS: Dict[str, float] = {
    "accident": 0.35,
    "injury": 0.35,
    "injured": 0.35,
    "crash": 0.30,
    "school": 0.25,
    "hospital": 0.25,
    "clinic": 0.20,
    "college": 0.15,
    "emergency": 0.35,
    "urgent": 0.25,
    "immediate": 0.25,
    "danger": 0.25,
    "dangerous": 0.25,
    "severe": 0.22,
    "deep": 0.20,
    "huge": 0.18,
    "massive": 0.22,
    "flood": 0.30,
    "flooded": 0.30,
    "flooding": 0.30,
    "overflow": 0.25,
    "overflowing": 0.25,
    "open manhole": 0.40,
    "electric": 0.30,
    "blocked": 0.20,
    "children": 0.25,
    "elderly": 0.20,
    "main road": 0.20,
    "highway": 0.25,
    "burst": 0.25,
    "wasting": 0.15,
    "disease": 0.22,
    "mosquito": 0.18,
    "foul": 0.15,
    "days": 0.12,
    "weeks": 0.18,
}

# Multimodal fusion base weights (normalized across whichever modalities are present)
MODALITY_BASE_WEIGHTS: Dict[str, float] = {
    "video": 0.40,
    "image": 0.35,
    "text": 0.15,
    "voice": 0.10,
}

# Allowed media MIME types and extensions
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".webm", ".m4a", ".aac"}
