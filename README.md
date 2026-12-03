# omni-transcription-api

API REST de transcrição de áudio (PT-BR) e serviços legados de mídia. **Nome anterior:** `omni-media-ai` (ex-`api-ia`). Direção atual: especializar em áudio; análise de imagem via outros endpoints Telecontrol.

> Documentação técnica em [documentacao-tecnica.md](docs/api/documentacao-tecnica.md) · Swagger local: `http://localhost:8000/docs`  
> Repositório: https://github.com/ZanonTelecontrol/omni-transcription-api

---

## O que a API faz

| Rota | O que faz |
|---|---|
| `POST /descreverImagem` | Descreve uma imagem ou extrai campos específicos (ex: danos, produtos, cartão) |
| `POST /extrairTextoImagem` | Lê texto da imagem via OCR e identifica CPF, CNPJ, RG e cartão de crédito |
| `POST /classificarImagem` | Detecta se um conceito está presente na imagem (ex: "credit card", "damage") |
| `POST /verificarSeguranca` | Verifica se a imagem tem conteúdo sensível (NSFW/NSFL) |
| `POST /interpretarTexto` | Recebe um texto e retorna um JSON com as informações extraídas |
| `POST /transcreverAudio` | Transcreve áudio para texto e extrai CPF/CNPJ/RG do conteúdo |
| `GET /health` | Status de todos os serviços |

---

## Pré-requisitos

- Python 3.10+
- Tesseract OCR instalado:

```bash
sudo apt install tesseract-ocr tesseract-ocr-por
```

---

## Como rodar

**1. Clone e entre no projeto**
```bash
git clone https://github.com/ZanonTelecontrol/omni-transcription-api.git
cd omni-transcription-api
```

**2. Crie o ambiente virtual**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Instale as dependências**
```bash
pip install -r requirements/production.txt
```

**4. Configure o `.env`**

Copie `.env.example` para `.env` na raiz do host (o `.env` **não** vai para o git). O mínimo para a API subir:

```env
# Obrigatória — sem ela o processo não inicia
TRANSCRIPTION_API_KEY=gere_com_openssl_rand_hex_32

# Só se for usar /interpretarTexto (perfil local completo)
# GROQ_API_KEY=sua_chave_aqui
```

Gere a key no servidor, por exemplo: `openssl rand -hex 32`. Demais variáveis têm padrões em `.env.example`.

**5. Suba o servidor**
```bash
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Aguarde o startup carregar os modelos. Quando aparecer `Application startup complete`, a API está pronta.

**Swagger UI:** `http://localhost:8000/docs` (exige o mesmo token da API)

### Autenticação (obrigatória)

Todas as rotas de uso exigem token. `GET /health` permanece aberto (sem header).

| Header | Exemplo |
|--------|---------|
| `X-API-Key` | `X-API-Key: <TRANSCRIPTION_API_KEY>` |
| `Authorization` | `Authorization: Bearer <TRANSCRIPTION_API_KEY>` |

A key fica **somente** no `.env` do host. Sem `TRANSCRIPTION_API_KEY` preenchida, a aplicação **não sobe**.

### Só transcrição de áudio (PT-BR)

O perfil padrão (sem `APP_RUNTIME`) é `local_audio`: carrega apenas o Whisper (sem visão, OCR, CLIP, safety e texto), com uploads em `/tmp/uploads` e limite de 25 MB. Para a stack completa, defina `APP_RUNTIME=local`. Exemplo explícito:

```bash
APP_RUNTIME=local_audio WHISPER_MODEL=base \
  .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Alternativa: `APP_RUNTIME=local ENABLED_SERVICES=transcription` (lista separada por vírgula; nomes desconhecidos são ignorados com aviso). `ENABLED_SERVICES` só vale para `local` e `local_audio`. Veja `.env.example`.

No startup e a cada `UPLOADS_CLEANUP_INTERVAL_SECONDS` (padrão 30 min), a API remove arquivos órfãos em `UPLOADS_DIR` com idade maior que `UPLOADS_CLEANUP_MAX_AGE_SECONDS` (padrão 60 min).

---

## Exemplos rápidos

**Descrever uma imagem:**
```bash
curl -X POST http://localhost:8000/descreverImagem \
  -F "image=@foto.jpg"
```

**Extrair texto e documentos:**
```bash
curl -X POST http://localhost:8000/extrairTextoImagem \
  -F "image=@documento.jpg"
```

**Verificar se tem cartão de crédito:**
```bash
curl -X POST http://localhost:8000/classificarImagem \
  -F "image=@foto.jpg" \
  -F 'tasks=["credit card"]'
```

**Verificar segurança:**
```bash
curl -X POST http://localhost:8000/verificarSeguranca \
  -F "image=@foto.jpg"
```

**Interpretar texto:**
```bash
curl -X POST http://localhost:8000/interpretarTexto \
  -F "texto=Nome: João Silva, CPF: 123.456.789-00"
```

**Transcrever áudio:**

Formatos aceitos: `mp3`, `wav`, `ogg`, `m4a`, `flac`, `oga`, `opus` (extensões WhatsApp `.oga`/`.opus` inclusive).

```bash
curl -X POST http://localhost:8000/transcreverAudio \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "audio=@gravacao.mp3"
```

```bash
curl -sS http://localhost:8000/health
curl -sS -o /dev/null -w '%{http_code}\n' -X POST http://localhost:8000/transcreverAudio
# 401 sem token
```

---

## Requisitos de hardware

Para rodar todos os serviços localmente: **16 GB de RAM recomendados**.

O modelo de visão (~4 GB) e o Whisper (~1.5 GB) são os mais pesados. O `/interpretarTexto` usa a API do Groq por padrão (sem consumo de RAM local).

Para servidor com GPU, use:
```bash
pip install -r requirements/gpu.txt
```

---

## Notas

- Todas as rotas de imagem passam por um **gate de segurança** automático que bloqueia conteúdo NSFW/NSFL antes de qualquer processamento. Use `usar_safety=false` para desabilitar em testes.
- Os modelos são baixados automaticamente do Hugging Face no primeiro uso.
- Documentação técnica detalhada (arquitetura, configurações, testes): [documentacao-tecnica.md](docs/api/documentacao-tecnica.md)
