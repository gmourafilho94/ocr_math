// Lê do stdin uma lista JSON de blocos LaTeX e devolve [{ok, erro}] na mesma ordem.
// Uso: echo '["\\frac{1}{2}"]' | node katex_validar.mjs
//
// Por que existe: o motor alternativo do validador (validador.py --motor katex). O pdflatex é a
// definição oficial de "compila", mas exige uma instalação do TeX e leva quase um segundo por
// bloco; o KaTeX roda em milissegundos, só com node. Serviu para checar os rótulos e rodar os
// testes numa máquina sem TeX.
// Como foi usado: antes de o TeX estar instalado no WSL, os testes do validador rodaram por aqui.
// Na anotação, os rótulos foram checados com python validador.py dataset/rotulos/*.tex (pdflatex;
// com --motor katex, passa por este arquivo); rótulo que não compila é erro de anotação. Exemplo:
// '["x^{2"]' devolve [{"ok":false,"erro":"Expected '}', got 'EOF' ..."}].
import katex from "katex";

let entrada = "";
process.stdin.on("data", (c) => (entrada += c));
process.stdin.on("end", () => {
  const res = JSON.parse(entrada).map((src) => {
    try {
      katex.renderToString(src, { displayMode: true, throwOnError: true, strict: "ignore" });
      return { ok: true };
    } catch (e) {
      return { ok: false, erro: String(e.message).replace(/^KaTeX parse error: /, "") };
    }
  });
  process.stdout.write(JSON.stringify(res));
});
