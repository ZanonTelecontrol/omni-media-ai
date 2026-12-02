# Processamento assíncrono de documentos

Fluxo assíncrono de documentos da omni-transcription-api (legado SAM documentos) na AWS Lambda (SQS, worker e DynamoDB). Complementa o [runbook de deploy](../operacao/deploy-aws-lambda.md).

Além das rotas síncronas compatíveis, o template declara um fluxo assíncrono para documentos maiores ou para absorver picos. Ele **não é ativado localmente nem cria recursos por si só**: os recursos só passam a existir no `sam deploy` explicitamente autorizado.

```text
Cliente → POST /documentos/uploads → URL PUT pré-assinada
        → PUT privado no S3 → POST /documentos/jobs
        → SQS → AsyncDocumentWorkerFunction (PP-StructureV3 + Groq)
        → resultado JSON privado no S3 + status no DynamoDB
        → GET /documentos/jobs/{job_id}
        ↘ webhook HTTPS assinado (fila independente, opcional)
```

### 1. Rotas, contrato e estados

| Método | Rota | Retorno esperado |
| --- | --- | --- |
| `POST` | `/documentos/uploads` | `201`, identificador opaco, URL `PUT` temporária e cabeçalho obrigatório. |
| `POST` | `/documentos/jobs` | `202`, `job_id`, estado `queued` e `status_url`. |
| `GET` | `/documentos/jobs/{job_id}` | Estado `uploading`, `queue_pending`, `queued`, `processing`, `completed` ou `failed`. Em `completed`, inclui URL temporária do resultado. |

`POST /documentos/uploads` recebe somente `filename`, `content_type` e `size_bytes`. O servidor controla a chave S3 sob `inputs/`; nunca aceite do cliente uma chave, URL de resultado ou bucket arbitrário. O limite assíncrono é independente do upload síncrono: por padrão é 25 MB, ajustável por `AsyncDocumentMaxUploadSizeMb` no template.

A confirmação é deliberadamente separada em duas chamadas. Após receber a URL, o cliente faz um `PUT` diretamente no S3 e só depois envia `POST /documentos/jobs`; a API executa `HeadObject` e exige exatamente o tipo e tamanho declarados antes de publicar a mensagem. Isso impede o processamento de um upload que nunca terminou.

Exemplo de homologação, usando um documento não sensível e sem imprimir URLs pré-assinadas em logs:

```bash
API_URL='https://sua-api.execute-api.us-east-1.amazonaws.com'

curl --fail --silent --show-error --request POST "$API_URL/documentos/uploads" \
  --header 'Content-Type: application/json' \
  --data '{"filename":"Nfe.png","content_type":"image/png","size_bytes":12345}'

# Extraia upload_url da resposta em memória; envie o arquivo com PUT e o mesmo Content-Type.
curl --fail --request PUT "$UPLOAD_URL" \
  --header 'Content-Type: image/png' \
  --upload-file /home/usuario/Downloads/Nfe.png

curl --fail --request POST "$API_URL/documentos/jobs" \
  --header 'Content-Type: application/json' \
  --data '{"upload_id":"<upload_id>","idempotency_key":"<chave-unica-do-cliente>"}'

curl --fail "$API_URL/documentos/jobs/<job_id>"
```

O `idempotency_key` deve ser único por solicitação lógica. Repetir `POST /documentos/jobs` com a mesma combinação de upload e chave devolve o mesmo job e não inicia uma segunda análise.

### 2. Recursos e responsabilidades

| Recurso | Responsabilidade | Proteções aplicadas |
| --- | --- | --- |
| `DocumentStorageBucket` | Entradas em `inputs/` e resultados em `results/`. | Privado, ownership enforced, acesso público bloqueado, SSE-S3, retenção por ciclo de vida e retenção do bucket ao apagar stack. |
| `DocumentJobsTable` | Status, lease, tentativas e referência de resultado. | On-demand, PITR, criptografia e TTL. O conteúdo e JSON extraído não são gravados nela. |
| `DocumentQueue` / DLQ | Execução de documentos e mensagens esgotadas. | SQS criptografado, visibility timeout de 960 s, três tentativas e DLQ de 14 dias. |
| `AsyncDocumentApiFunction` | URLs pré-assinadas, confirmação e consulta. | 512 MB/30 s; não carrega PaddleOCR nem Groq. |
| `AsyncDocumentWorkerFunction` | Valida novamente, executa PP-StructureV3/Groq e persiste resultado. | 8 GB/900 s, `/tmp` de 2 GB, lease DynamoDB e concorrência reservada/máxima configurável. |
| `WebhookQueue` / DLQ | Entrega de callback após conclusão. | Retries independentes; falha não reverte o job concluído. |

A fila entrega mensagens ao menos uma vez. Por isso o worker faz transição condicional de `queued`/`queue_pending` para `processing`, registra um lease e ignora jobs terminais ou mensagens duplicadas. Erros de validação e JSON permanente terminam em `failed`; erros transitórios retornam somente o `messageId` correspondente em `batchItemFailures` para nova tentativa. Mensagens que terminarem na DLQ exigem reconciliação operacional, pois não devem ser apagadas automaticamente.

### 3. Segredos, webhook e segurança

Além de `GroqSecretName`, crie um segredo exclusivo para assinar callbacks, com a propriedade `signing_key`:

```bash
aws secretsmanager create-secret \
  --name omni-transcription-api/prod/webhook-signing \
  --secret-string '{"signing_key":"VALOR_ALEATORIO_DE_ALTA_ENTROPIA"}' \
  --region us-east-1
```

O webhook é opcional no corpo de criação do job. Ele aceita somente HTTPS, rejeita hosts resolvidos para endereços locais/privados, não segue redirecionamentos, usa timeout de cinco segundos e envia `X-Api-Ia-Timestamp` e `X-Api-Ia-Signature: sha256=<hmac>`. O payload tem apenas `job_id`, estado, horário e URL temporária de resultado. A aplicação nunca registra URL assinada, conteúdo, texto extraído, nome original, CPF/CNPJ ou segredos nos logs.

Para uso direto de navegador, configure CORS do bucket **somente** para a origem de frontend aprovada e para `PUT`/`Content-Type`; não use `*` em produção. Clientes de servidor, curl e Apidog não precisam de CORS.

### 4. Operação da fila e DLQ

Monitore `ApproximateAgeOfOldestMessage`, mensagens visíveis na fila e DLQ, `Errors`, `Throttles`, duração, memória e p95 do worker. A concorrência inicial do worker é cinco e é limitada tanto por `ReservedConcurrentExecutions` quanto por `MaximumConcurrency` do event source; ajuste os dois juntos após medir Groq, memória e p95 real.

Para investigar uma DLQ, identifique apenas o `job_id` aleatório, consulte o status e decida se a causa é documento inválido, indisponibilidade transitória ou configuração. Reenfileire somente após corrigir a causa e manter a evidência operacional. Não faça download, log ou cópia de documentos produtivos fora do processo aprovado pela LGPD.

### 5. Simulação local

`sam local start-api` valida a função HTTP, mas não fornece automaticamente S3, SQS e DynamoDB compatíveis. Não use serviços AWS reais em um teste local sem autorização. Para homologar o fluxo completo, a próxima etapa é usar uma conta de homologação aprovada com dados anonimizados, ou ambiente local dedicado (por exemplo LocalStack) configurado com endpoints e credenciais efêmeras. Antes disso, valide ao menos:

```bash
sam validate --template template.yaml --region us-east-1 --lint
sam build --template template.yaml --use-container
```
