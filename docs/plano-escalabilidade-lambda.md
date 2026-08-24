# Plano de escalabilidade — API IA na AWS Lambda

## Objetivo
Este documento descreve as evoluções necessárias para que a API de análise documental opere com previsibilidade sob crescimento de tráfego. Ele cobre concorrência, filas, proteção de entrada, cache de modelos e observabilidade.

> **Estado atual do código:** o template e a aplicação já declaram o fluxo assíncrono S3 → SQS/DLQ → worker → S3/DynamoDB → status/webhook. Nenhum recurso foi publicado na AWS durante esta implementação; capacidade, p95 e custos ainda precisam de homologação com dados anonimizados antes de assumir qualquer meta de escala.

## Escopo
O plano contempla as rotas síncronas `POST /analisarDocumento`, `POST /analisarDocumentoInterpretado`, `POST /interpretarTexto`, `GET /health` e o fluxo assíncrono `POST /documentos/uploads`, `POST /documentos/jobs` e `GET /documentos/jobs/{job_id}`.

Ficam fora deste plano: modelos Qwen locais, Whisper, CLIP e Tesseract. Eles não pertencem ao perfil Lambda.

## Riscos atuais
| Lacuna | Impacto sem homologação e operação |
| --- | --- |
| Concorrência configurada sem benchmark | Os valores iniciais podem exceder capacidade/cota Groq ou ser insuficientes para o SLO. |
| Sem concorrência provisionada | Cold starts continuam afetando documentos críticos. |
| SQS/DLQ ainda não implantadas | A implementação não oferece resiliência até o `sam deploy` de homologação/produção. |
| Sem autenticação/rate limit por cliente | Um consumidor pode esgotar capacidade ou gerar custo excessivo. |
| Pesos podem baixar no cold start | O primeiro processamento pode ser lento ou falhar sem saída HTTPS. |
| Sem métricas p95 observadas | Não há base real para estimar capacidade, custo ou SLO. |

## Meta de capacidade
Não existe um número seguro de requisições sem medir duração e tamanho dos documentos. A capacidade deve ser calculada por:

```text
requisições por segundo sustentáveis ≈ concorrência efetiva / duração p95 em segundos
```

Exemplo: com 20 execuções concorrentes e p95 de 20 segundos, a projeção é cerca de 1 requisição por segundo. O número deve ser confirmado com teste de carga e limites contratados da Groq.

## 1. Concorrência reservada

### Decisão proposta
Definir `ReservedConcurrentExecutions` na função Lambda. O valor reserva capacidade para a API e, ao mesmo tempo, limita o máximo de execuções paralelas dela.

### Benefícios
- Evita que a API consuma toda a concorrência regional da conta AWS.
- Protege outras funções da mesma conta/região.
- Impõe um teto de custo e chamadas paralelas à Groq.
- Permite dimensionar workers de acordo com memória, duração p95 e rate limit externo.

### Implantação
Adicionar no recurso `ApiIaFunction` do `template.yaml`:

```yaml
ReservedConcurrentExecutions: 10
```

`10` é somente ponto inicial conservador; não deve ser adotado como meta final sem benchmark. Aumentos devem ocorrer gradualmente após acompanhar erros, duração p95, uso de memória e respostas `429`/`5xx` da Groq.

### Critério de aceite
- A função nunca ultrapassa o teto configurado.
- Outras funções da conta continuam com concorrência disponível.
- Throttles são observáveis por métrica e alarme.

## 2. Concorrência provisionada

### Quando usar
Concorrência provisionada mantém ambientes já inicializados para reduzir cold start. Deve ser considerada apenas para tráfego previsível, horário crítico ou SLO de baixa latência, pois há custo enquanto os ambientes permanecem prontos.

### Pré-requisitos técnicos
A função precisa publicar versão e alias estáveis. A evolução do SAM deve incluir, por exemplo:

```yaml
AutoPublishAlias: live
ProvisionedConcurrencyConfig:
  ProvisionedConcurrentExecutions: 2
```

O valor inicial sugerido para avaliação é `2`, não uma configuração definitiva. A capacidade deve ser ajustada após medir o tráfego por janela de tempo.

### Critério de aceite
- O p95 de cold start diminui de forma mensurável no período coberto.
- O custo incremental é aprovado.
- Há alarme para utilização próxima da concorrência provisionada.

## 3. Fila SQS e DLQ para processamento assíncrono

### Problema
A rota síncrona depende do tempo do PP-StructureV3 e da Groq. Processamentos longos podem exceder o timeout da integração HTTP API, e picos obrigam o cliente a repetir chamadas.

### Arquitetura proposta

```text
Cliente → URL pré-assinada S3 → POST /documentos/jobs
        → SQS principal → Lambda worker de análise
        → S3 ou banco de resultados → GET /documentos/jobs/{id}
        ↘ DLQ para mensagens esgotadas
```

### Componentes
- Bucket S3 privado para entrada e saída, com criptografia e ciclo de vida.
- Endpoint que registra o job e retorna `202 Accepted` com `job_id`.
- Fila SQS principal com visibility timeout maior que o timeout do worker.
- Lambda worker disparada pela fila, com `MaximumConcurrency` alinhada à concorrência reservada.
- DLQ para mensagens que excederem o máximo de tentativas.
- Tabela de status ou objeto no S3 com `pendente`, `processando`, `concluido` e `erro`.
- Idempotência por `job_id` para impedir cobrança/processamento duplicado.

### Benefícios
- Absorve picos sem perder solicitações.
- Permite retentativas controladas para falhas temporárias da Groq ou download de modelo.
- Evita timeout do cliente para documentos longos.
- Separa capacidade de entrada da capacidade de processamento.

### Critério de aceite
- Uma mensagem com falha repetida chega à DLQ e pode ser reprocessada de forma auditável.
- Picos não geram perda de jobs.
- O cliente consulta estado sem precisar reenviar o documento.

## 4. Limite de taxa por cliente

### Camadas recomendadas
1. **AWS WAF rate-based rule:** proteção de IP contra abuso e ataques volumétricos.
2. **Autenticação por JWT/API key:** identifica o consumidor de forma confiável.
3. **Rate limit por cliente:** token bucket em DynamoDB ou Redis, baseado no identificador autenticado, não somente no IP.
4. **Limite de tamanho e tipo de arquivo:** manter os 5 MB e validação atual do upload.

A limitação por IP isoladamente não é suficiente para clientes corporativos atrás de NAT. Limite por API key/JWT deve ser aplicado quando houver mais de um cliente consumidor.

### Política inicial para definir após benchmark
- Máximo de requisições simultâneas por cliente.
- Requisições por minuto por cliente.
- Limite diário de documentos e bytes processados.
- Resposta padronizada `429 Too Many Requests`, incluindo `Retry-After` quando aplicável.

### Critério de aceite
- Um único cliente não consegue esgotar a concorrência global.
- O bloqueio gera métricas sem registrar conteúdo do documento.
- Clientes autorizados recebem comportamento previsível ao atingir a cota.

## 5. Pesos PP-StructureV3 pré-embarcados

### Situação atual
O PP-StructureV3 pode baixar pesos na primeira inicialização. Isso exige saída HTTPS e aumenta o cold start. Arquivos em `/tmp` ajudam invocações quentes, mas não são garantia em um novo ambiente Lambda.

### Estratégia proposta
Criar estágio de build que inicialize o pipeline durante o build da imagem, baixe os pesos e copie o cache para a imagem final. O local exato do cache deve ser descoberto e fixado durante a implementação; não deve ser presumido nem depender do diretório `home` do desenvolvedor.

### Cuidados
- Confirmar licença e tamanho de cada modelo antes de incorporá-lo.
- Manter a imagem abaixo de 10 GB.
- Versionar a origem/versão dos pesos na documentação de build.
- Executar a imagem sem acesso externo para garantir que o cache seja suficiente.
- Avaliar custo de atualização da imagem quando os pesos mudarem.

### Critério de aceite
- Cold start de `/health` funciona sem saída externa para PaddleOCR/PaddleX.
- O tempo p95 do cold start é medido antes e depois.
- A imagem continua abaixo do limite Lambda.

## 6. Métricas p95 do documento e da Groq

### Métricas da aplicação
Emitir métricas estruturadas para CloudWatch, preferencialmente no formato Embedded Metric Format (EMF):

| Métrica | Dimensões sugeridas | Uso |
| --- | --- | --- |
| `DocumentProcessingDurationMs` | rota, tipo de arquivo, faixa de tamanho, páginas | p50/p95/p99 do fluxo total. |
| `PpStructureDurationMs` | rota, tipo de arquivo, páginas | Tempo do OCR/layout. |
| `GroqDurationMs` | rota, modelo, status | Tempo de interpretação remota. |
| `ColdStartDurationMs` | versão, runtime | Impacto da inicialização. |
| `UploadBytes` | rota, tipo de arquivo | Planejamento de limites e custo. |
| `DocumentSuccessCount` / `DocumentFailureCount` | rota, categoria de erro | Taxa de sucesso e falhas. |
| `GroqRateLimitCount` | modelo, código HTTP | Ajuste de concorrência e contrato do provedor. |
| `QueueAgeSeconds` | fila | SLA do processamento assíncrono. |
| `DlqMessageCount` | fila | Falhas que exigem intervenção. |

### Regras de privacidade
Não registrar conteúdo do documento, CPF/CNPJ, texto extraído, URL pré-assinada, token Groq ou nome original de arquivo nos logs e métricas. Para correlação, usar `request_id`/`job_id` aleatório.

### Alarmes mínimos
- Erros Lambda acima de limiar definido por período.
- Throttles Lambda maior que zero.
- Duração p95 próxima do timeout da integração HTTP.
- Uso de memória acima de 80% do configurado.
- Crescimento de `ApproximateAgeOfOldestMessage` e mensagens na DLQ.
- `GroqRateLimitCount` ou falhas de conexão acima da linha de base.

### Critério de aceite
- Dashboard exibe p50, p95 e p99 para processamento total, PP-StructureV3 e Groq.
- Alarmes chegam ao canal operacional responsável.
- Logs permitem diagnosticar erro por requisição sem expor dados pessoais.

## Sequência recomendada de implantação

| Fase | Entrega | Decisão baseada em dados |
| --- | --- | --- |
| 1 | Publicar a versão síncrona atual em homologação. | Confirmar cold start, p95 e limite Groq. |
| 2 | Instrumentar métricas e alarmes. | Obter linha de base de carga e custo. |
| 3 | Definir concorrência reservada. | Ajustar pelo p95 e rate limit externo. |
| 4 | Aplicar WAF e autenticação/limite por cliente. | Proteger custo e disponibilidade. |
| 5 | Implementar S3 + SQS + DLQ + endpoint de status. | Habilitar lotes, picos e retentativas. |
| 6 | Avaliar pesos pré-embarcados e concorrência provisionada. | Reduzir cold start quando o custo justificar. |
| 7 | Executar teste de carga progressivo. | Definir capacidade contratada e SLO. |

## Teste de carga obrigatório

Antes de prometer capacidade, execute em homologação um teste com documentos representativos, respeitando LGPD e usando dados anonimizados. Meça ao menos:

- 1, 5, 10, 20 e 50 requisições concorrentes;
- documentos PDF e imagem em diferentes tamanhos, páginas e qualidade;
- p50/p95/p99, erros, throttles, cold start, memória e custo;
- comportamento da Groq sob concorrência;
- recuperação de falha e reprocessamento via DLQ, quando a fila existir.

A carga deve aumentar gradualmente e ser interrompida se houver crescimento de erro, saturação de rate limit, tempo de fila acima do SLO ou custo inesperado.

## Decisões pendentes

1. SLO de resposta síncrona e prazo máximo aceitável por documento.
2. Volume esperado por hora e pico simultâneo por cliente.
3. Região AWS definitiva e disponibilidade da Groq nessa região/rede.
4. Limites contratados da Groq por modelo.
5. Destino persistente do resultado: S3, banco relacional ou DynamoDB.
6. Canal de alertas e responsáveis por DLQ/incidentes.
7. Orçamento máximo para concorrência provisionada e execução Lambda.

## Referências

- [Concorrência AWS Lambda](https://docs.aws.amazon.com/lambda/latest/dg/lambda-concurrency.html)
- [Quotas AWS Lambda](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html)
- [Quotas do API Gateway](https://docs.aws.amazon.com/apigateway/latest/developerguide/limits.html)
- [Configuração e deploy atual](deploy-aws-lambda.md)

As capacidades e limites AWS acima foram resumidos e reescritos a partir da documentação oficial para conformidade com licenciamento.
