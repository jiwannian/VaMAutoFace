from __future__ import annotations

import math
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

GenerationMode = Literal["face", "hair", "combined"]

VIEWS = ("front", "left", "right", "top", "back")
LANDMARKS = (
    "chin", "jaw_left", "jaw_right", "cheek_left", "cheek_right",
    "temple_left", "temple_right", "forehead", "nose_bridge", "nose_tip",
    "nose_left", "nose_right", "nose_bottom", "eye_left_outer", "eye_left_inner",
    "eye_left_top", "eye_left_bottom", "eye_right_outer", "eye_right_inner",
    "eye_right_top", "eye_right_bottom", "brow_left_inner", "brow_left_outer",
    "brow_right_inner", "brow_right_outer", "mouth_left", "mouth_right",
    "lip_top", "lip_bottom", "ear_left", "ear_right",
)


FaceRegion = Literal["left_eye", "right_eye", "left_brow", "right_brow", "nose", "mouth",
                     "left_jaw", "right_jaw", "chin", "left_cheek", "right_cheek", "forehead"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProviderConfig(StrictModel):
    protocol: Literal["openai_chat", "openai_responses", "claude"] = "openai_chat"
    base_url: str = "https://api.openai.com/v1"
    model: str = ""
    reasoning_effort: str = "default"
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: float = Field(default=120, ge=5, le=600)
    max_output_tokens: int = Field(default=12000, ge=512, le=32000)

    @field_validator("reasoning_effort")
    @classmethod
    def validate_effort(cls, value: str) -> str:
        value = value.strip().lower() or "default"
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", value):
            raise ValueError("推理档位须为不超过 32 位的英文标识，例如 default、high、xhigh")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        url = urlsplit(value)
        if url.scheme not in ("http", "https") or not url.netloc or url.username or url.password:
            raise ValueError("API 地址必须是 http/https 地址，不能包含账号密码")
        if url.query or url.fragment:
            raise ValueError("API 地址不能包含查询参数或片段")
        return value

    @field_validator("headers")
    @classmethod
    def validate_headers(cls, value: dict[str, str]) -> dict[str, str]:
        for key, item in value.items():
            if not key or any(c in key + item for c in "\r\n"):
                raise ValueError("请求头格式无效")
            if key.lower() in {"host", "content-length", "connection"}:
                raise ValueError("不支持覆盖传输请求头")
        return value


class Point(StrictModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    confidence: float = Field(default=1, ge=0, le=1)
    visible: bool = True
    inferred: bool = False


class Cosmetic(StrictModel):
    kind: Literal["lip", "eyeliner", "eyeshadow", "brow", "blush", "skin"]
    polygon: list[Point] = Field(min_length=3, max_length=100)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    opacity: float = Field(default=0.6, ge=0, le=1)
    side: Literal["left", "right"] | None = None
    confidence: float = Field(default=.8, ge=0, le=1)


class RegionEvidence(StrictModel):
    visibility: Literal["visible", "partial", "occluded", "unknown"]
    completion: Literal["other_view", "mirror", "preserve"] | None = None


class FaceObservation(StrictModel):
    face_count: int = Field(ge=0, le=30)
    usable: bool
    reason: str = Field(default="", max_length=600)
    landmarks: dict[str, Point] = Field(default_factory=dict, max_length=50)
    face_outline: list[Point] = Field(default_factory=list, max_length=100)
    face_outline_closed: bool = False
    skin_regions: list[list[Point]] = Field(default_factory=list, max_length=20,
        description="Closed polygons of actually visible skin, excluding eyes, lips, hair and background")
    occlusions: list[list[Point]] = Field(default_factory=list, max_length=20,
                                         description="Visible hair, hands, glasses or other occluders inside the face outline; each polygon has 3-100 points")
    cosmetics: list[Cosmetic] = Field(default_factory=list, max_length=20)
    # Recognition is separate from whether this image contributes any geometry.
    head_confirmed: bool | None = None
    regions: dict[FaceRegion, RegionEvidence] = Field(default_factory=dict, max_length=12)

    @field_validator("occlusions", "skin_regions")
    @classmethod
    def bounded_occlusions(cls, value: list[list[Point]]) -> list[list[Point]]:
        if any(not 3 <= len(polygon) <= 100 for polygon in value):
            raise ValueError("遮挡轮廓须包含 3 至 100 个点")
        return value

    @field_validator("landmarks")
    @classmethod
    def known_landmarks(cls, value: dict[str, Point]) -> dict[str, Point]:
        unknown = set(value) - set(LANDMARKS)
        if unknown:
            raise ValueError("未知关键点: " + ", ".join(sorted(unknown)))
        return value


class HairObservation(StrictModel):
    face_count: int = Field(ge=0, le=30)
    usable: bool
    reason: str = Field(default="", max_length=600)
    landmarks: dict[str, Point] = Field(default_factory=dict, max_length=50)
    hair_outline: list[Point] = Field(default_factory=list, max_length=100)
    hairline: list[Point] = Field(default_factory=list, max_length=100)

    _known_landmarks = field_validator("landmarks")(classmethod(FaceObservation.known_landmarks.__func__))


class Observation(FaceObservation):
    hair_outline: list[Point] = Field(default_factory=list, max_length=100)
    hairline: list[Point] = Field(default_factory=list, max_length=100)


class HairSpec(StrictModel):
    style: Literal["short", "straight", "wavy", "ponytail", "half_up"] = "straight"
    color: str = Field(default="#38261d", pattern=r"^#[0-9a-fA-F]{6}$")
    tip_color: str = Field(default="#38261d", pattern=r"^#[0-9a-fA-F]{6}$")
    length_cm: float = Field(default=30, ge=1, le=100)
    part: float = Field(default=0, ge=-1, le=1)
    bangs: Literal["none", "blunt", "side", "curtain"] = "none"
    bang_length_cm: float = Field(default=8, ge=1, le=30)
    curl: float = Field(default=0.2, ge=0, le=1)
    volume: float = Field(default=0.5, ge=0, le=1)
    hairline_height: float = Field(default=0.4, ge=0, le=1)
    ponytail_height: float = Field(default=0.4, ge=0, le=1)


class IrisSpec(StrictModel):
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    confidence: float = Field(default=0, ge=0, le=1)
    view: Literal["front", "left", "right"] | None = None
    sample: Point | None = None


class FaceAnalysis(StrictModel):
    observations: dict[str, FaceObservation]
    reference_landmarks: dict[str, dict[str, Point]]
    skin_color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    iris: IrisSpec | None = None
    notes: str = Field(default="", max_length=1200)

    @model_validator(mode="after")
    def check_views(self) -> "FaceAnalysis":
        if set(self.observations) - set(VIEWS) or set(self.reference_landmarks) - set(VIEWS):
            raise ValueError("未知照片方向")
        if "front" not in self.observations or "front" not in self.reference_landmarks:
            raise ValueError("缺少正面照片或基准关键点")
        for mapping in self.reference_landmarks.values():
            if set(mapping) - set(LANDMARKS):
                raise ValueError("基准包含未知关键点")
        front = self.observations["front"]
        if front.face_count != 1 or front.head_confirmed is False or (not front.usable and front.head_confirmed is not True):
            raise ValueError("正面照片不可用: " + (front.reason or "需要可辨认的单人正面头部；若五官被挡，请补充清晰偏侧照"))
        if any(view.face_count > 1 for view in self.observations.values()):
            raise ValueError("照片包含多人，请替换为单人头部照片")
        return self


class Analysis(FaceAnalysis):
    """Legacy combined analysis (including previously saved evidence)."""
    observations: dict[str, Observation]
    hair: HairSpec

    @model_validator(mode="after")
    def require_legacy_combined_front(self) -> "Analysis":
        front = self.observations["front"]
        if not front.usable or sum(p.visible and p.confidence >= .3 for p in front.landmarks.values()) < 12:
            raise ValueError("联合生成的正面照片有效五官关键点不足 12 个")
        return self


class HairAnalysis(StrictModel):
    observations: dict[str, HairObservation]
    reference_landmarks: dict[str, dict[str, Point]] = Field(default_factory=dict)
    hair: HairSpec
    notes: str = Field(default="", max_length=1200)

    @model_validator(mode="after")
    def check_views(self) -> "HairAnalysis":
        if set(self.observations) - set(VIEWS) or set(self.reference_landmarks) - set(VIEWS):
            raise ValueError("未知照片方向")
        for mapping in self.reference_landmarks.values():
            if set(mapping) - set(LANDMARKS):
                raise ValueError("基准包含未知关键点")
        front = self.observations.get("front")
        if not front or not front.usable or front.face_count > 1:
            raise ValueError("需要一张能辨认单人发型的正面照片")
        if sum(p.visible and p.confidence >= .3 for p in front.hair_outline) < 6:
            raise ValueError("正面照片可见发型轮廓不足")
        return self


ANALYSIS_TYPES = {"face": FaceAnalysis, "hair": HairAnalysis, "combined": Analysis}


class JobInput(StrictModel):
    mode: GenerationMode = "combined"  # Only for compatibility with pre-split local clients.
    photos: dict[str, str]
    scene_path: str
    reference_frames: dict[str, str]
    max_calls: int = Field(default=6, ge=1, le=6)
    geometry_feedback: bool = False  # Legacy v1 clients remain usable; v2 plugin requires feedback.
    seam_feedback: bool = False  # Only matched face-mode clients capture the extra local passes.

    @model_validator(mode="after")
    def check_input(self) -> "JobInput":
        if self.seam_feedback and (self.mode != "face" or not self.geometry_feedback):
            raise ValueError("脸颈渲染反馈只适用于支持实际网格的容貌模式")
        if not self.photos.get("front"):
            raise ValueError("必须上传一张正面头部照片")
        if set(self.photos) - set(VIEWS) or set(self.reference_frames) - set(VIEWS):
            raise ValueError("未知照片方向")
        if not self.reference_frames.get("front"):
            raise ValueError("缺少游戏正面基准预览")
        if set(self.reference_frames) != set(self.photos):
            raise ValueError("游戏基准预览方向必须与照片方向一致")
        return self


def finite_tree(value, *, limit=2_000_000) -> None:
    """Reject non-finite and unreasonable wire values before NumPy/Unity see them."""
    count = 0
    stack = [value]
    while stack:
        item = stack.pop()
        count += 1
        if count > limit:
            raise ValueError("数据规模超出上限")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("数据包含非有限数值")
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
