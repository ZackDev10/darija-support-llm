from typing import List
from pydantic import BaseModel, Field, computed_field

class EvaluationCriteria(BaseModel):
    accuracy_score: int = Field(..., ge=1, le=5, description="1: Inaccurate. 3: Partial. 5: Complete accuracy.")
    dialect_authenticity_score: int = Field(..., ge=1, le=5, description="1: Rigid MSA. 3: Unnatural Darija. 5: Native Moroccan Arabizi/Darija.")
    tone_score: int = Field(..., ge=1, le=5, description="1: Robotic/Dismissive. 3: Polite but transactional. 5: Warm and solution-focused.")
    missed_key_points: List[str] = Field(default_factory=list)
    detected_penalties: List[str] = Field(default_factory=list)
    justification: str = Field(..., description="One or two sentences justifying the assigned scores.")

    @computed_field
    def composite_score(self) -> float:
        return round((self.accuracy_score * 0.45) + (self.dialect_authenticity_score * 0.35) + (self.tone_score * 0.20), 2)

class EvaluationResult(BaseModel):
    test_case_id: str
    category: str
    model_identifier: str
    user_query: str
    model_output: str
    metrics: EvaluationCriteria