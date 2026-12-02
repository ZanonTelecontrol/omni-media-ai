---
name: setup
description: Setup Telecontrol no VS Code nativo (health + Targets). Sempre GPT-OSS 20B.
agent: Telecontrol-Setup
model: OpenAI-20b-1:0
---

Configure este projeto para desenvolvimento com agentes AI no **VS Code nativo**.

O usuario digita so `setup telecontrol mcp` — **nao** peca `ide` no chat. Chame health/setup com `ide: "vscode"` (= `vscode-nativo` #458/#459). RooCode **somente** com extensao ou pedido explicito (`ide: "roo"`). Nao invente model ID. Nao cadastre modelo no LiteLLM.

**Zero extensao (#456):** nao instale Roo Code / Continue; nao rode `code --install-extension RooVeterinaryInc.roo-cline`; se `.vscode/extensions.json` recomendar Roo, remova a recommendation. CodeGraph **nao** depende do Roo — so CLI + MCP nativo.

**CodeGraph (altamente recomendavel):** nao instale no setup 20B. Apos health, 3 testes (CLI, `.codegraph/`, `codegraph serve`). Se FALTA: pergunte *"Posso instalar o CodeGraph neste notebook (CLI + indice local)?"* Sem OK, nao `npx`. Com OK: `npm install -g --prefix "$HOME/.local" @colbymchenry/codegraph` + PATH + `codegraph init -y .`. Wire `codegraph` ja vem no template MCP.

**MCP BLOQUEANTE (#458) — padrao piloto:**
- Target padrao: `~/.copilot/mcp-config.json` (alias: `mcpconfig.json`) com **`mcpServers`** + `tools: ["*"]` + codegraph **antes** de tc.
- PROIBIDO `mcpServers` → `servers`. PROIBIDO remover `tools: ["*"]`.
- `~/.config/Code/User/mcp.json`: so `mcpServers` + `tools`. Nunca schema `servers` nesse path.
- `.vscode/mcp.json` (workspace): `servers` + `tools` — **opcional**; so se o dev pedir.
- Se `tc` ja conecta: **nao** regrave o JSON — so acrescente `tools`/`codegraph` se faltar. Chave legada `telecontrol-mcp` → renomear para `tc`.
- **SETUP SEM MCP (#462/#477):** MCP vermelho → `mkdir -p ~/.copilot && curl -fsSL 'https://mcp.telecontrol.com.br/config?ide=vscode-nativo&format=file' -o ~/.copilot/mcp-config.json` + Bearer local + Refresh + New Task. Nao cole o envelope `/config`. Path nunca `/.copilot/`.
- **Tool desativada no chat (#472):** MCP **verde** + tool off → **bundle/curl** agora. Aviso de 1 linha so depois.

1. **BYOK:** confirme Custom Endpoint Chat Completions em `https://litellm.telecontrol.com.br/v1/chat/completions` com `OpenAI-20b-1:0` e `OpenAI-120b-1:0` (`toolCalling: true`). Sem secret no git.
2. **MCP nativo:** grave/ajuste o piloto Copilot se ausente. Token so local. Nao regrave MCP funcional.
3. **Health:** `check_workspace_health(ide: "vscode")` com versao, path e flags CodeGraph.
4. **FALTA/DESATUALIZADO:** **rode o bundle agora** na raiz do clone (`.git`):
   `curl -fsSL https://mcp.telecontrol.com.br/workspace-files/bundle?ide=vscode | bash -s -- .`
   Nao use Downloads/home sem `--force`. Alternativa: `get_workspace_setup(only: [ids])`.
5. **PROIBIDO** inventar AGENTS/agents/prompts ou perguntar "reativar vs inventar".
6. **CodeGraph FALTA:** pergunte instalacao (altamente recomendavel). Sem OK, nao instale.
7. **Pacote do projeto:** `.telecontrol/00-contexto-projeto.md`, `.ai/NEXT_PROMPT.md`, gitignore conforme `templates/workspace-pacote.md`.
8. **Agents/prompts:** garanta `Telecontrol-Setup`, `Telecontrol-Ask`, `Telecontrol-Code` e este `/setup` — **somente** via bundle/tool/curl oficial.

Ao final: resumo do que foi criado/atualizado e o que ficou pendente de OK do dev.
