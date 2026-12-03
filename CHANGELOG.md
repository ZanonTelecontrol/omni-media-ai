# Changelog

Todas as mudanças relevantes deste projeto são documentadas aqui.
Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/).

## [Unreleased]

### Adicionado
- Guia de consumo para integradores em `docs/api/guia-consumo.md` (produção nodeapps / `local_audio`).

### Alterado
- Guia de consumo e README: base URL pública com prefixo `/omni-transcription-api` (Nginx strip → `:8000`).
- Autenticação obrigatória por API token (`TRANSCRIPTION_API_KEY` no `.env` do host): `X-API-Key` ou `Authorization: Bearer` em `/transcreverAudio`, `/docs` e `/openapi.json`. `GET /health` permanece aberto.
- Contexto do projeto para agentes em `.telecontrol/00-contexto-projeto.md`.
- Setup do workspace Telecontrol para VS Code nativo (agents, prompt `/setup`, `AGENTS.md`).
- Extensões de áudio `oga` e `opus` em `POST /transcreverAudio` (Telezap / WhatsApp).

### Corrigido

### Alterado
- `MSG_FORMAT_INVALID` passa a derivar da lista `ACCEPTED_EXTENSIONS` (fonte única).
- Documentação reorganizada em `docs/` por tema: `api/`, `arquitetura/` e `operacao/`. `doc.md` foi movido para `docs/api/documentacao-tecnica.md`.
- Seção de processamento assíncrono de documentos extraída do runbook de deploy para `docs/arquitetura/pipeline-assincrono-documentos.md`.
- Índice de documentação em `docs/README.md`. `.docs/` fica restrito a notas locais de branch (`branchs/`, ignorado pelo git).

### Quebra de compatibilidade (BREAKING)
- `TRANSCRIPTION_API_KEY` passou a ser obrigatória: a API não inicia sem ela no `.env`; clientes de `/transcreverAudio` e `/docs` precisam enviar o token.
