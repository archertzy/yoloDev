from pydantic import BaseModel, Field


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionInput(BaseModel):
    label: str = "cow"
    box: Box


class TrainStartRequest(BaseModel):
    epochs: int = Field(default=20, ge=1, le=300)
    batch: int = Field(default=4, ge=1, le=64)
    imgsz: int = Field(default=640, ge=128, le=2048)
    device: str = "cpu"
    dataset_name: str = "default"
    model_name: str | None = None


class ActivateModelRequest(BaseModel):
    model_name: str


class DatasetCreateRequest(BaseModel):
    name: str


class DatasetRenameRequest(BaseModel):
    old_name: str
    new_name: str


class ImportSamplesRequest(BaseModel):
    source_dataset: str = "default"
    source_split: str = "train"
    target_split: str = "train"
    filenames: list[str]


class RenameModelRequest(BaseModel):
    old_name: str
    new_name: str


class AnnotationSaveRequest(BaseModel):
    image_id: str
    dataset_name: str = "default"
    split: str = "train"
    detections: list[DetectionInput]


class LoginRequest(BaseModel):
    username: str
    password: str


class AdminUserCreateRequest(BaseModel):
    username: str
    password: str = Field(min_length=6)
    nickname: str = ""
    role: str = "admin"


class AdminUserStatusRequest(BaseModel):
    status: int = Field(ge=0, le=1)


class AdminUserResetPasswordRequest(BaseModel):
    password: str = Field(min_length=6)
