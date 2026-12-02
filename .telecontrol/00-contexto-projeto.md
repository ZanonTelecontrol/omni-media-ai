---
inclusion: auto
---

# Contexto do Projeto — omni-media-ai (API IA)

## Identificacao

| Campo | Valor |
|-------|-------|
| Nome | omni-media-ai (API IA) |
| Repositorio | https://github.com/ZanonTelecontrol/omni-media-ai |
| Stack backend | Python 3.10+ + FastAPI (uvicorn), app em `app/` |
| Stack frontend | Nao ha (API REST) |
| Banco de dados | Nao ha banco relacional; DynamoDB e S3 apenas no deploy AWS |
| Cache/Filas | SQS (deploy AWS) |
| Deploy | AWS SAM (`template.yaml`) + imagem Lambda (`Dockerfile.lambda`) |

## Como Executar Localmente

### Backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/production.txt
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Dependencias de desenvolvimento e testes: `pip install -r requirements/development.txt`.
GPU: `requirements/gpu.txt`. Lambda: `requirements/lambda.txt`.

### Frontend
Nao aplicavel.

### Banco de dados
Nao aplicavel. Requer Tesseract OCR local (`tesseract-ocr` e `tesseract-ocr-por`) para `/extrairTextoImagem`.

## URLs e Portas

| Ambiente | URL |
|----------|-----|
| Backend local | http://localhost:8000 |
| Swagger local | http://localhost:8000/docs |
| Backend producao | Definido pelo API Gateway no deploy AWS (ver `template.yaml`). Apenas referencia |

## Variaveis de Ambiente Importantes

| Variavel | Descricao | Exemplo local |
|----------|-----------|---------------|
| GROQ_API_KEY | Chave do Groq para `/interpretarTexto` | valor pessoal, nunca versionar |

Variaveis ficam no `.env` na raiz (gitignored). Nunca commitar valores.

## Servidor de Producao

| Campo | Valor |
|-------|-------|
| Host | Nao registrado neste arquivo |
| Acesso | Deploy AWS via SAM |
| Processo | AWS Lambda (imagem Docker) + API Gateway HTTP |
| Restart | Via novo deploy SAM |
| Logs | CloudWatch Logs |

**IMPORTANTE:** O agente NUNCA executa comandos no servidor. Apenas sugere.

## Estrutura de Pastas (resumo)

```
app/            codigo da API (FastAPI, servicos de IA)
tests/          unit/, integration/, property/
requirements/   dependencias por perfil (base, production, development, gpu, lambda, llama-cpp)
scripts/        benchmarks locais
docs/           documentacao do projeto (api/, arquitetura/, operacao/)
template.yaml   infraestrutura AWS SAM
Dockerfile.lambda  imagem da Lambda
```

## Particularidades

- Rotas de imagem passam pelo gate de seguranca NSFW/NSFL antes do processamento. O campo de formulario `usar_safety=false` desliga o gate apenas em testes.
- Modelos (Hugging Face) sao baixados no primeiro uso. Requer ~16 GB de RAM para rodar tudo local.
- A imagem Lambda usa Paddle (PP-StructureV3) e nao inclui Tesseract.
- Documentacao tecnica completa em `docs/api/documentacao-tecnica.md`.

## Integracoes Externas

| Servico | Uso | Docs |
|---------|-----|------|
| Groq | Interpretacao de texto (`TEXT_BACKEND=groq`) | `docs/api/documentacao-tecnica.md` (secao Configuracao) |
| Hugging Face | Download de modelos de visao, CLIP e Whisper | `docs/api/documentacao-tecnica.md` (secao Modelos de IA) |
| AWS (Lambda, S3, DynamoDB, SQS, API Gateway) | Deploy | `template.yaml` |

## Comandos Uteis

| Acao | Comando |
|------|---------|
| Rodar testes | `pytest` (ou `pytest tests/unit/`) |
| Rodar lint | Nao configurado no repositorio |
| Build producao | Nao documentado; ver `Dockerfile.lambda` e `README.lambda.md` |
| Benchmark | `python scripts/benchmark_text_local.py` |
