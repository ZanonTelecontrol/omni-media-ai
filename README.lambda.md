# Perfil AWS Lambda (legado documentos)

Stack SAM do **omni-transcription-api** para o perfil legado de documentos. O produto-alvo atual é transcrição de áudio PT-BR; este perfil permanece no repo até decisão de arquivar.

A imagem contém a API síncrona compatível, a API leve de jobs assíncronos e os workers SQS de análise e webhook. Nenhum recurso AWS é criado até um `sam deploy` explicitamente autorizado.

- [Deploy e contrato S3 → SQS → worker → resultado](docs/operacao/deploy-aws-lambda.md)
- [Plano de capacidade, filas e observabilidade](docs/arquitetura/plano-escalabilidade-lambda.md)
