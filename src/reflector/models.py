"""
reflector/models.py - Pydantic schemas for the reflector.
"""
from pydantic import BaseModel, Field

class ReflectionSchema(BaseModel):
    accuracy_by_type: dict[str, float] = Field(..., description="Mapping from question category to accuracy (0.0 to 1.0)")
    failure_patterns: list[str] = Field(..., description="List of observed error patterns")
    hypothesis: str = Field(..., description="A concrete, testable hypothesis for why the strategy failed")
    summary: str = Field(..., description="One-paragraph prose summary of the reflection")
