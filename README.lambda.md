# Perfil AWS Lambda

A imagem contém a API síncrona compatível, a API leve de jobs assíncronos e os workers SQS de análise e webhook. Nenhum recurso AWS é criado até um `sam deploy` explicitamente autorizado.

- [Deploy e contrato S3 → SQS → worker → resultado](docs/deploy-aws-lambda.md)
- [Plano de capacidade, filas e observabilidade](docs/plano-escalabilidade-lambda.md)
