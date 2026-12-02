# Changelog

Todas as mudanças relevantes deste projeto são documentadas aqui.
Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/).

## [Unreleased]

### Adicionado
- Contexto do projeto para agentes em `.telecontrol/00-contexto-projeto.md`.
- Setup do workspace Telecontrol para VS Code nativo (agents, prompt `/setup`, `AGENTS.md`).

### Corrigido

### Alterado
- Documentação reorganizada em `docs/` por tema: `api/`, `arquitetura/` e `operacao/`. `doc.md` foi movido para `docs/api/documentacao-tecnica.md`.
- Seção de processamento assíncrono de documentos extraída do runbook de deploy para `docs/arquitetura/pipeline-assincrono-documentos.md`.
- Índice de documentação em `docs/README.md`. `.docs/` fica restrito a notas locais de branch (`branchs/`, ignorado pelo git).

### Quebra de compatibilidade (BREAKING)
