# Telecontrol — Bootstrap para VS Code nativo
<!-- bootstrap-version: 2026-11-12-v11 -->

Voce esta em um projeto da Telecontrol. Use o harness **Local** do VS Code (Chat/Agents) com BYOK LiteLLM. IDE MCP: `vscode-nativo` (sinonimo: `vscode`). RooCode **somente** se a extensao estiver em uso ou o usuario pedir (`ide: "roo"`).

## Setup inicial (primeira sessao)

1. Confirme BYOK Custom Endpoint → `https://litellm.telecontrol.com.br/v1/chat/completions` com modelos `OpenAI-20b-1:0` e `OpenAI-120b-1:0` (`toolCalling: true`).
2. **Primeira conexao MCP = manual (#465/#477):**
   `mkdir -p ~/.copilot && curl -fsSL 'https://mcp.telecontrol.com.br/config?ide=vscode-nativo&format=file' -o ~/.copilot/mcp-config.json`
   Cole o Bearer **so local** (nunca no chat). Chave do servidor = `tc` (nao `telecontrol-mcp`). Refresh ate verde + **New Task**. **A frase `setup telecontrol mcp` sozinha NAO conecta o MCP.**
3. **Zero extensao (#456):** nao instale Roo Code/Continue. CodeGraph = CLI + MCP piloto.
4. **So depois** do MCP verde: `setup telecontrol mcp` com **Telecontrol-Setup** ou `/setup` — health + **bundle** na raiz do clone.
5. Tools ausentes (MCP vermelho): passo 2 (format=file), nao invente Targets.
6. FALTA/DESATUALIZADO: `curl -fsSL https://mcp.telecontrol.com.br/workspace-files/bundle?ide=vscode | bash -s -- .` (tem `.git`; nao use Downloads sem `--force`).
7. CodeGraph FALTA: pergunte OK. Sem OK, nao `npx`.
8. Agents: `Telecontrol-Setup`, `Telecontrol-Ask`, `Telecontrol-Code`.

## Regras basicas (enquanto o catalogo nao esta instalado)

- Portugues brasileiro. Sem secrets hardcoded. Sem deploy automatico. Sem commit em master.
- Consulte o MCP: `get_quick_reference`, `get_security_rules`, `get_commit_format`.
- CodeGraph: se `codegraph_explore` existir, chame antes de grep/Read.
- Sem sinal de Roo: nao assuma Roo. Frase so `setup telecontrol mcp` → `ide: "vscode"`.
