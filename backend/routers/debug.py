from fastapi import APIRouter

router = APIRouter(
    prefix="/debug",
    tags=["debug"]
)

@router.get("/health")
async def health_check():
    return {"status": "ok", "message": "Backend is running"}
