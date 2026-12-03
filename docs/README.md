# Documentação técnica — omni-transcription-api

Documentação técnica versionada do projeto, disponível para todos os devs. Notas locais de branch ficam em `.docs/branchs/` (fora do git).

## Estrutura

- `api/`: contratos, configuração, modelos de IA e testes.
- `arquitetura/`: fluxos assíncronos e plano de escalabilidade (planejamento).
- `operacao/`: runbooks de deploy, validação e rollback.

## Documentos

- [Guia de consumo (integradores / produção áudio)](./api/guia-consumo.md)
- [Documentação técnica da API](./api/documentacao-tecnica.md)
- [Runbook de produção — AWS Lambda](./operacao/deploy-aws-lambda.md)
- [Processamento assíncrono de documentos](./arquitetura/pipeline-assincrono-documentos.md)
- [Plano de escalabilidade — AWS Lambda](./arquitetura/plano-escalabilidade-lambda.md)
