import logging

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.utils.image_upload_handler import validate_image_extension, validate_magic_bytes
from app.utils.upload_handler import read_and_validate_size, remove_temp_file, save_temp_file
from app.utils.error_handlers import MSG_IMAGE_ERROR, MSG_IMAGE_INVALID

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/transcreverImagem")
async def describe_image(
    request: Request,
    image: UploadFile = File(...),
) -> JSONResponse:
    """
    POST /transcreverImagem

    Recebe arquivo de imagem, valida, gera descrição e retorna texto.

    Returns:
        200: {"success": true, "description": str}
        400: {"success": false, "error": "Arquivo inválido."}
        500: {"success": false, "error": "Erro ao analisar a imagem."}
        507: {"success": false, "error": "Erro ao analisar a imagem."}
    """
    temp_path = None
    try:
        # --- Validation phase (no disk writes) ---
        # 1. Validate extension → ValueError → 400
        # 2. Read and validate size → ValueError → 400
        # 3. Validate magic bytes → ValueError → 400
        try:
            ext = validate_image_extension(image.filename)
            content = await read_and_validate_size(image)
            validate_magic_bytes(content)
        except ValueError as exc:
            logger.warning("Validação de imagem falhou: %s", exc)
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": MSG_IMAGE_INVALID},
            )

        # 4. Save temp file → OSError → 507
        try:
            temp_path = save_temp_file(content, ext)
        except OSError as exc:
            logger.exception("Falha de escrita em disco: %s", exc)
            return JSONResponse(
                status_code=507,
                content={"success": False, "error": MSG_IMAGE_ERROR},
            )

        # 5. Call VisionService.describe() → any exception → 500
        vision_service = request.app.state.vision_service
        result = vision_service.describe(str(temp_path))

        return JSONResponse(content={"success": True, "description": result})

    except Exception as exc:
        logger.exception("Erro inesperado ao analisar imagem: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": MSG_IMAGE_ERROR},
        )

    finally:
        # 6. Always remove temp file (safe even if temp_path is None)
        remove_temp_file(temp_path)
