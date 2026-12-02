---
inclusion: manual
scope: global
steering-version: "1.0.22"
---

# VS Code nativo — Chat/Agents Local + LiteLLM + MCP

Runbook do adaptador #449 / HD-16858922 (filha #381; #456–#458; alinhado wiki #498). Nao e always_on. Consulte quando o dev usar **VS Code Chat/Agents no harness Local** com LiteLLM, **sem** a extensao Roo Code.

**VS Code minimo:** `1.122` Stable (Custom Endpoint + chat/MCP). Abaixo disso, atualize. Instalacao Linux e wiki: `https://mcp.telecontrol.com.br/wiki#vscode` e `#vscode-nativo` (passo modelos: `#modelos-passo` / `#chatlm-json`).

## Nomenclatura (obrigatoria)

| ID MCP / health | Significado |
|---|---|
| `vscode-nativo` | Este adaptador: Chat nativo + Custom Endpoint LiteLLM + MCP piloto |
| `vscode` | **Sinonimo** de `vscode-nativo` no piloto (#458) — mesmo MCP/setup |
| `roo` | Pacote Roo (`.roo/`, rule 17) — **somente** com extensao RooCode ou pedido explicito |

Nunca use `vscode-chat`. Preferir o nome `vscode-nativo` na documentacao interna; no **chat do usuario**, so `setup telecontrol mcp` — **nao** peca `ide`. Agent chama com `ide: "vscode"` (= nativo). Sem sinal de Roo, **nao** pergunte nem assuma Roo.

## Custom Endpoint → LiteLLM (#498)

**Caminho feliz = UI** (nao editar o JSON na mao). Detalhe humano: wiki `#vscode-nativo`.

1. Command Palette → **Chat: Manage Language Models** → **Add Models** → **Custom Endpoint**.
2. **Name:** `LiteLLM` (exato — facilita achar na lista).
3. API type: **Chat Completions**.
4. URL do modelo (rota completa): `https://litellm.telecontrol.com.br/v1/chat/completions`
5. API key: virtual key do Coordenador no **Secret Storage** (nunca no git / chat / MCP JSON). Nao e o token MCP.
6. Modelos ja cadastrados no proxy (nao invente ID; nao cadastre novo sem OK):
   - Barato / Ask / setup: `OpenAI-20b-1:0` — nome amigavel: GPT-OSS 20B (Telecontrol)
   - Code / implementacao: `OpenAI-120b-1:0` — GPT-OSS 120B (Telecontrol)
7. Em cada modelo: `toolCalling: true`.
8. Preferencia Telecontrol: **harness Local**. Agent Host experimental nao e o caminho principal do piloto.

O VS Code grava em `~/.config/Code/User/chatLanguageModels.json`. Use so para **conferencia**. O campo `apiKey` deve permanecer como `${input:chat.lm.secret.<id-gerado-pelo-vscode>}` (ID da maquina) — **nao** substitua pela virtual key em claro e **nao** invente um id tipo `telecontrolLitellmKey`.

Exemplo de conferencia (sem secret; o `<id>` e o da maquina do dev):

```json
[
  {
    "name": "LiteLLM",
    "vendor": "customendpoint",
    "apiKey": "${input:chat.lm.secret.<id-gerado-pelo-vscode>}",
    "apiType": "chat-completions",
    "models": [
      {
        "id": "OpenAI-20b-1:0",
        "name": "GPT-OSS 20B (Telecontrol)",
        "url": "https://litellm.telecontrol.com.br/v1/chat/completions",
        "toolCalling": true
      },
      {
        "id": "OpenAI-120b-1:0",
        "name": "GPT-OSS 120B (Telecontrol)",
        "url": "https://litellm.telecontrol.com.br/v1/chat/completions",
        "toolCalling": true
      }
    ]
  }
]
```

## MCP nativo ≠ MCP do Roo

**Padrao piloto validado (#458):** `~/.copilot/mcp-config.json` (alias legado: `mcpconfig.json`) com chave **`mcpServers`** + `tools: ["*"]` + `codegraph` **antes** de `telecontrol-mcp`. Mesmo schema em `~/.config/Code/User/mcp.json`.

- **Nao** e o `mcp_settings.json` do Roo (`rooveterinaryinc.roo-cline`).
- `GET /config?ide=vscode-nativo` e o artefato `vscode-nativo.mcp` apontam para esse path Copilot (nao para `.vscode/mcp.json`).
- Templates: `templates/vscode-nativo.mcp.json` (piloto `mcpServers`) e `templates/vscode-nativo.vscode-mcp.json` (workspace **opcional** `.vscode/mcp.json` / `servers`).
- Ordem obrigatoria: chave `codegraph` **ANTES** de `telecontrol-mcp`.
- No bloco `telecontrol-mcp`: **`tools: ["*"]` obrigatorio** (#457) — sem isso o cliente fica sem tools / erro.
- Token Bearer: so local (nao git). Se vazou em print/chat, oriente rotacao.

- **Chave MCP `tc` (#467):** Bedrock (modelos do proxy) limita toolSpec.name a 64. Use chave `tc` (nao `telecontrol-mcp`). Se o JSON local ainda tiver a chave longa, renomeie → Refresh → New Task. A frase de chat `setup telecontrol mcp` nao muda.
- **Arquivo ausente e NORMAL** (#462): `~/.copilot/mcp-config.json` nao vem com o VS Code — `mkdir -p ~/.copilot` e criar. Path sempre `~`/`$HOME` (**errado:** `/.copilot/...`). Checar aliases antes de duplicar. Se tools de setup faltam: bloco **SETUP SEM MCP** do `00-onboarding-rapido`.
- Frase so `setup telecontrol mcp` (mesmo com UI Roo aberta): **nao** assumir `ide: "roo"` — chamar `ide: "vscode"` (= nativo). Roo so com pedido explicito ou insistencia no legado (#463).

### Nao sobrescrever MCP funcional (#457 / #458)

Se telecontrol-mcp **ja conecta** no notebook:

1. **NAO** regrave o JSON inteiro com o template.
2. Preserve a chave raiz existente (`mcpServers` **ou** `servers`).
3. Se faltar `tools: ["*"]` no telecontrol-mcp, **acrescente**.
4. Se faltar `codegraph`, insira a chave **antes** de `telecontrol-mcp`.
5. So use o template `servers` em **`.vscode/mcp.json` novo** se o **dev pedir** — nunca no Copilot/User.

### Paths e schemas (#458) — BLOQUEANTE

| Arquivo | Chave raiz | tools | Papel |
|---|---|---|---|
| `~/.copilot/mcp-config.json` (piloto) | **`mcpServers`** | **obrigatorio** `["*"]` | **Padrao** — Target do setup |
| `~/.copilot/mcpconfig.json` | `mcpServers` | `["*"]` | Alias: se **ja conecta**, use este — **nao** crie o outro em paralelo |
| `~/.config/Code/User/mcp.json` | **somente** `mcpServers` | **obrigatorio** `["*"]` | Perfil User |
| `.vscode/mcp.json` (workspace) | `servers` (+ `inputs` ok) | **obrigatorio** `["*"]` | **Opcional** |

- **PROIBIDO** renomear `mcpServers` → `servers` (o agente fazia isso e quebrava o notebook).
- **PROIBIDO** remover `tools`.
- **PROIBIDO** copiar o template workspace (`servers`) para Copilot/User.
- Preferir gravar/ajustar o piloto Copilot; so editar User se o MCP existir **apenas** la — e ai so merge, sem trocar schema.

### Primeira conexao = manual (#465) — BLOQUEANTE

Ordem obrigatoria (humano):

1. Criar/ajustar `~/.copilot/mcp-config.json` + Bearer local (comandos / `GET /config?ide=vscode-nativo`) — **nao** e o chat.
2. Refresh MCP ate `telecontrol-mcp` ficar verde.
3. **New Task**.
4. **So entao** digitar `setup telecontrol mcp` (sem ide). Health/setup: agent usa `ide: "vscode"`.

A frase no chat **nao substitui** os passos 1–3. Sem MCP conectado, `check_workspace_health` / `get_workspace_setup` nao existem.

## Custom agents (Ask / Code)

Workspace: `.github/agents/` (templates em `templates/vscode-nativo/agents/`).

| Agent | Model pinado | Ferramentas |
|---|---|---|
| `Telecontrol-Setup` | `OpenAI-20b-1:0` | setup/health + edit/terminal **so** para Targets oficiais (#472) |
| `Telecontrol-Ask` | `OpenAI-20b-1:0` | leitura / pergunta / diagnose — sem edicao |
| `Telecontrol-Code` | `OpenAI-120b-1:0` | implementacao (edit, terminal, MCP) |

Handoff Ask → Setup (setup) ou Code (demanda). 20B **nao** e fallback silencioso do Code.

## Prompts `.prompt.md`

Workspace: `.github/prompts/` (templates em `templates/vscode-nativo/prompts/`).

| Prompt | Model | Uso |
|---|---|---|
| `/setup` (`setup.prompt.md`) | **sempre** `OpenAI-20b-1:0` + agent `Telecontrol-Setup` | onboarding / health / Targets |
| `/pergunta` | `OpenAI-20b-1:0` | pergunta leve |
| `/diagnose` | `OpenAI-20b-1:0` | diagnose leve de runtime/MCP |

Setup/health com gravacao: **Telecontrol-Setup** ou `/setup` (GPT-OSS 20B). Validacao curta / pergunta: Ask. Se a sessao for Code/120B, recusa e pede troca (#452). 120B so em demanda de codigo.

## Bootstrap

`AGENTS.md` na raiz (template `templates/vscode-nativo-bootstrap.AGENTS.md`). Sem frontmatter. Versao no comentario `<!-- bootstrap-version: ... -->`.

## Health

`check_workspace_health(ide: "vscode")` / `get_workspace_setup(ide: "vscode")` — nao pedir ide ao usuario.

Targets tipicos (Agente 2 no MCP materializa a lista):

- Steering deste runbook via workspace-files
- Agents em `.github/agents/`
- Prompts em `.github/prompts/`
- MCP piloto: `~/.copilot/mcp-config.json` (`mcpServers`); workspace `.vscode/mcp.json` opcional

Path **nunca** `.kiro/hooks`, nem `mcp_settings.json` do Roo, para este ide.

### Setup sem perguntar (#469/#472)

`setup telecontrol mcp` com MCP verde = health + **bundle agora** via **Telecontrol-Setup** (raiz do clone com `.git`):
`curl -fsSL https://mcp.telecontrol.com.br/workspace-files/bundle?ide=vscode | bash -s -- .`

**Tool off** (MCP verde) → bundle/curl. **MCP vermelho** → `curl …/config?ide=vscode-nativo&format=file -o ~/.copilot/mcp-config.json` + Bearer local (nao cole o envelope `/config`). Chave `telecontrol-mcp` → `tc`. **PROIBIDO** inventar ou perguntar opcao.

### ACL / teto 128 tools (#517/#590)

Hard cap do VS Code: ~128 tools na **sessao**. O `tc` filtra por role + packs. Plataforma = teto; URL = so reduz.

- Setup 20B: URL `https://mcp.telecontrol.com.br/mcp?packs=core,setup` ou `?profile=programmer` no `~/.copilot/mcp-config.json` → Refresh → New Task.
- Admin dual: programar = default/`programmer`; plataforma (Cerebro/ops) = `?profile=platform` ou `?full=1`.
- Multi: `?profile=analyst,programmer`. Matriz: `/admin/tools-acl`. Wiki `#faq-tool-acl-packs`. Detalhe no onboarding.

### Nota futura — LiteLLM alias de tools (#474)

Catalogo grande pode fazer o modelo 20B omitir tools. Avaliar no proxy: alias curto / subset `setup-*` / allowlist por profile. Packs MCP (#517/#590) ja mitigam no servidor.

## Zero extensao de agente (#456)

- **Nao** instale Roo Code (`RooVeterinaryInc.roo-cline`), Continue nem outra extensao de agente de terceiros.
- **Nao** rode `code --install-extension …roo…` neste fluxo.
- **Nao** grave recommendation Roo em `.vscode/extensions.json`. Se o arquivo existir so com Roo (legado), **remova** a recommendation — o VS Code para de oferecer a instalacao.
- Setup/health com `ide: "vscode-nativo"` **nunca** pedem instalar Roo.

## CodeGraph sem Roo (#456) — altamente recomendavel

CodeGraph neste adaptador = CLI (`codegraph`) + indice `.codegraph/` + MCP do **VS Code nativo** (`~/.copilot/mcp-config.json`, chave `mcpServers`, `codegraph` antes de `tc`).

**No setup (`/setup` / `setup telecontrol mcp`):**
1. **Nao** instale CodeGraph no setup 20B (nao e Targets).
2. Apos health: 3 testes (CLI, `.codegraph/`, `codegraph serve` no MCP). Se **FALTA**, pergunte *"Posso instalar o CodeGraph neste notebook (CLI + indice local)?"* — **altamente recomendavel** aceitar.
3. Sem OK: nao `npx`. Com OK: `npm install -g --prefix "$HOME/.local" @colbymchenry/codegraph` + PATH + `codegraph init -y .`.
4. Template MCP ja traz a chave `codegraph`; falta so CLI+indice no notebook.

- **Nao** depende da extensao Roo Code.
- **Nao** use `mcp_settings.json` do Roo (`rooveterinaryinc.roo-cline`) neste caminho.
- **Nao** diga ao dev que CodeGraph “precisa” do Roo.
- Nao ligue indexing nativo do Roo nem Codebase Memory.

## Troubleshooting — `Sorry, no response was returned` (#501 / HD-16858922)

Sintoma no Chat/Agents Local: `Finished with N steps` e/ou diff Keep/Undo, depois **`Sorry, no response was returned`**. Output Copilot Chat costuma ter:

- `ERRORED in STREAM Got a cancellation error`
- `ERRORED in STREAM network request aborted`
- stack em `GitHub.copilot-chat` → `_provideLanguageModelResponse`

**O que NAO e:** MCP desconectado, Bearer ausente, chave `tc`, modelo sem `toolCalling`, nem “precisa logar no GitHub” para o BYOK LiteLLM. Se tools e diff ja rodaram, o MCP/LiteLLM no meio do loop **funcionou**; falhou o **fecho do stream** no cliente (comum em Remote/`~/.vscode-server` e loops longos). Log `[AgentHost] No signed-in session … api.github.com` e **ruido** — nao e causa do caminho Local + LiteLLM.

**Playbook (dev/suporte):**

1. Revisar Keep/Undo (plano parcial = Undo ou Keep so o certo).
2. **New Chat / New Task** — nao depender so do Try Again no turno vermelho.
3. Prompt curto de retomada: listar arquivos mantidos + “nao refaca o ok” + proximo passo; se Undo, refazer em fatia menor.
4. Preferir fatias curtas no Agent (ver Telecontrol-Code). Chat novo **nao** elimina a causa raiz se o proxy/cliente abortar de novo — mitiga contexto sujo.
5. Se repetir: anotar horario + Output Copilot Chat e cruzar spend LiteLLM (demanda #501 Fatia C) **antes** de mudar timeout no proxy.

Wiki humana: `#faq-no-response-stream-abort`.

## Relacao com a rule 17

`17-ide-vscode-roo` continua valido **apenas** com extensao RooCode ou pedido explicito (`ide: "roo"`). Este steering `20` e o caminho padrao. Nao apague a 17; no nativo, ignore o pacote Roo.
