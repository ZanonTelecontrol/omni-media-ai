from fastapi.responses import JSONResponse

from app.utils.upload_handler import accepted_audio_formats_label


def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "erro": message},
    )


def image_error_response(status_code: int = 500) -> JSONResponse:
    """Resposta de erro para rotas de imagem (500/507)."""
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR},
    )


# Mensagens padronizadas
MSG_FIELD_MISSING = "Campo 'audio' ausente ou inválido."
MSG_FORMAT_INVALID = (
    "Formato de arquivo não suportado. "
    f"Formatos aceitos: {accepted_audio_formats_label()}."
)
MSG_TOO_LARGE = "Arquivo muito grande. Tamanho máximo permitido: 100 MB."
MSG_DISK_FULL = "Espaço insuficiente para processar o arquivo."
MSG_AUDIO_CORRUPT = (
    "O arquivo de áudio não pôde ser decodificado. "
    "Verifique se o arquivo não está corrompido."
)
MSG_SERVICE_UNAVAIL = "Serviço de transcrição indisponível. Tente novamente em instantes."
MSG_INTERNAL_ERROR = "Erro interno ao processar o áudio."

MSG_IMAGE_INVALID = "Arquivo inválido."
MSG_IMAGE_ERROR = "Erro ao analisar a imagem."

MSG_DOCUMENT_INVALID = "Arquivo de documento inválido ou formato não suportado."
MSG_DOCUMENT_STORAGE_ERROR = "Não foi possível armazenar o documento para análise."
MSG_DOCUMENT_PROCESSING_ERROR = "Não foi possível analisar o documento."
MSG_DOCUMENT_INTERPRETATION_ERROR = "Não foi possível interpretar o documento estruturado."
MSG_DOCUMENT_EMPTY = "Nenhum conteúdo estruturado foi identificado no documento."

# Gate de Segurança: mensagem única para qualquer falha de verificação (fail-closed)
MSG_SAFETY_UNVERIFIED = "Não foi possível verificar a segurança da imagem. Exibição bloqueada."
