// Lê do stdin uma lista JSON de blocos LaTeX e devolve [{ok, erro}] na mesma ordem.
// Uso: echo '["\\frac{1}{2}"]' | node katex_validar.mjs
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
