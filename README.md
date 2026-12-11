# Comparação do Tempo de Execução entre Python, Rust e C++ no CLBG

Repositório de reprodutibilidade do Projeto Final da disciplina **MCEQ 12576 — Métodos de Computação Experimental e Quantitativa** (Engenharia de Software, PUC-Campinas).

## Pergunta de Pesquisa (QP1)
Existem diferenças estatisticamente significativas no tempo de execução (`Time_ms`) entre Python, Rust e C++ nos algoritmos padronizados do *Computer Language Benchmarks Game* (CLBG)?

## Origem dos Dados
- **Base:** Energy-Languages (`greensoftwarelab/Energy-Languages`)
- **Link:** https://github.com/greensoftwarelab/Energy-Languages
- **Artigo / DOI:** Pereira et al. (2021), *Science of Computer Programming*, DOI: `10.1016/j.scico.2021.102609`
- **Data de acesso:** 03/12/2026
- **Amostra extraída:** `Python.csv` ($n = 100$), `Rust.csv` ($n = 100$) e `C++.csv` ($n = 200$), totalizando 400 execuções nos 10 benchmarks do CLBG.

## Como Reexecutar
1. Clone o repositório e acesse a pasta do projeto:
   ```bash
   git clone [https://github.com/otavigoto/mceq-rust-cpp.git](https://github.com/otavigoto/mceq-rust-cpp.git)
   cd mceq-rust-cpp